"""Generador sintético v2: fotos de documentos más creíbles (reemplaza lo que el usuario vio como «falso»).

Cambios sobre generar.py (críticas del usuario, 2026-11-08: bordes demasiado limpios y con dientes de sierra,
imagen incrustada muy notoria, fondos poco creíbles):
- Se dibuja al DOBLE de tamaño y se reduce (suavizado de bordes natural, como una cámara).
- Fondos con relieve: textura CC0 de ambientCG con su mapa de normales y de rugosidad, iluminada con una luz al
  azar (sombras y brillos reales), plano inclinado con perspectiva, desenfoque de profundidad.
- Papel con ligera ondulación (bordes no perfectamente rectos), bandas de luz suaves, borde algo más oscuro,
  sombra de contacto fina + sombra suave lejana.
- Misma luz y mismo tono de color para el papel y el fondo; después, desenfoque, ruido y JPEG de cámara.
Las esquinas y la regla de cortes son las de generar.py (se reutilizan sus funciones).

Salida (<CUSTOS_DATOS>/sinteticas2/): NNNNNN.jpg y sinteticas2.json [{ruta, q}].
Uso:  py -I generar2.py [--n 20000] [--semilla 2]
"""
import argparse, glob, io, json, math, os, sys
from multiprocessing import Pool
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..', 'entrenar')); sys.path.insert(0, AQUI)
import entrenar as E
import generar as G

FONDOS = os.path.join(AQUI, 'fondos2')
SALIDA = os.path.join(E.PRIV, 'sinteticas2')
REALES, P_REAL = [], 0.0   # páginas reales enderezadas y probabilidad de usarlas (ver --reales)
SS = 2   # supersampling


def tensor(im, canales=3):
    a = np.asarray(im, dtype=np.float32) / 255
    return torch.from_numpy(a if canales == 3 else a[..., None]).permute(2, 0, 1)[None].contiguous()


def desenfocar(x, sigma):
    if sigma < 0.3: return x
    k = int(sigma * 3) * 2 + 1; c = x.shape[1]
    ax = torch.arange(k, dtype=torch.float32) - k // 2; w = torch.exp(-ax ** 2 / (2 * sigma ** 2)); w = (w / w.sum())
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='replicate'), w.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode='replicate'), w.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)


def mover(x, dx, dy):
    dx, dy = int(round(dx)), int(round(dy)); h, w = x.shape[-2:]
    x = F.pad(x, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)))
    return x[..., max(-dy, 0):max(-dy, 0) + h, max(-dx, 0):max(-dx, 0) + w]


def fondo(W2, H2, rng, ids):
    """Superficie texturizada e iluminada. -> tensor (1,3,H2,W2) en [0,1] (sin exposición final)."""
    aid = ids[rng.integers(len(ids))]
    c = tensor(Image.open(aid + '_c.jpg').convert('RGB')); n = tensor(Image.open(aid + '_n.jpg').convert('RGB'))
    r = tensor(Image.open(aid + '_r.jpg').convert('L'), 1)
    # plano inclinado: giro, zoom (qué parte de la textura se ve) y perspectiva
    th = rng.uniform(0, 2 * math.pi); k = rng.uniform(0.35, 1.0) if rng.random() < 0.9 else rng.uniform(1.0, 1.5)
    px, py = rng.uniform(-0.45, 0.45, 2); off = rng.uniform(-1, 1, 2) * max(0, 1 - k)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, H2), torch.linspace(-1, 1, W2), indexing='ij')
    asp = W2 / H2
    w = 1 + px * xs + py * ys
    u = (math.cos(th) * xs * asp + math.sin(th) * ys) / w * k / max(asp, 1) + off[0]
    v = (-math.sin(th) * xs * asp + math.cos(th) * ys) / w * k / max(asp, 1) + off[1]
    g = torch.stack([u, v], -1)[None]
    mu = lambda t: F.grid_sample(t, g, mode='bilinear', padding_mode='reflection', align_corners=False)
    alb, nor, rug = mu(c), mu(n) * 2 - 1, mu(r)
    gris = alb.mean(1, keepdim=True); alb = gris + (alb - gris) * rng.uniform(0.2, 0.75)   # fotos reales: colores más apagados que las texturas
    # girar las normales como la textura
    nx, ny = nor[:, 0:1], nor[:, 1:2]
    nor = torch.cat([nx * math.cos(th) + ny * math.sin(th), -nx * math.sin(th) + ny * math.cos(th), nor[:, 2:3]], 1)
    nor = nor / nor.norm(dim=1, keepdim=True).clamp_min(1e-6)
    # luz
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(30, 80))
    L = torch.tensor([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]).view(1, 3, 1, 1)
    nl = (nor * L).sum(1, keepdim=True).clamp(0)
    amb, dif = rng.uniform(0.45, 0.7), rng.uniform(0.4, 0.9)
    shade = (amb + dif * nl) / (amb + dif * math.sin(el))
    Hh = L + torch.tensor([0., 0., 1.]).view(1, 3, 1, 1); Hh = Hh / Hh.norm(dim=1, keepdim=True)
    nh = (nor * Hh).sum(1, keepdim=True).clamp(0)
    spec = rng.uniform(0, 0.22) * (1 - rug) ** 2 * nh ** 24
    bg = alb * shade + spec
    if rng.random() < 0.5:   # desenfoque de profundidad: más borroso hacia un lado
        b = desenfocar(bg, rng.uniform(1.5, 4.0) * SS / 2); d = rng.uniform(0, 2 * math.pi)
        wgt = ((xs * math.cos(d) + ys * math.sin(d)) * rng.uniform(0.6, 1.4) + rng.uniform(-0.4, 0.4)).clamp(0, 1)[None, None]
        bg = bg * (1 - wgt) + b * wgt
    return bg


def generar_uno(args):
    i, semilla = args; rutas, ids = G.RUTAS, G.TEXTURAS
    rng = np.random.default_rng(semilla * 1_000_003 + i)
    try:
        W, H = G.TAMANOS[rng.choice(len(G.TAMANOS), p=G.PESOS)]; W2, H2 = W * SS, H * SS
        if REALES and rng.random() < P_REAL: pag = Image.open(REALES[rng.integers(len(REALES))]).convert('RGB')   # papel real de fotos de entrenamiento
        else: pag = G.pagina(rng, rutas)
        pw, ph = pag.size
        quiero = rng.choice(['dentro', 'leve', 'grande'], p=[0.72, 0.18, 0.10])
        for _ in range(80):
            q = G.cuadrilatero(W, H, ph / pw, rng)
            fuera = max(np.max(np.maximum(np.maximum(0, -q[:, 0]), q[:, 0] - W)) / W, np.max(np.maximum(np.maximum(0, -q[:, 1]), q[:, 1] - H)) / H) * 100
            tipo = 'dentro' if fuera <= 0.01 else ('leve' if fuera <= 2.2 else 'grande')
            if tipo != quiero: continue
            etiqueta = G.valido(q, W, H)
            if etiqueta is not None: break
        else:
            return None
        q2 = q * SS
        # --- escena común: exposición, tono de color y degradado de luz (iguales para fondo y papel)
        expo = rng.uniform(0.75, 1.15); ct = rng.uniform(-0.04, 0.04); cast = torch.tensor([1 + ct, 1.0, 1 - ct]).view(1, 3, 1, 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, H2), torch.linspace(-1, 1, W2), indexing='ij'); d = rng.uniform(0, 2 * math.pi)
        luz = 1 + (xs * math.cos(d) + ys * math.sin(d)) * rng.uniform(0, 0.3) - (xs ** 2 + ys ** 2) * rng.uniform(0, 0.25)
        luz = luz[None, None].clamp(0.45, 1.5) * expo * cast
        bg = fondo(W2, H2, rng, ids) * luz
        # --- papel: reducido a tamaño parecido, perspectiva + ondulación suave
        lado = max(np.linalg.norm(q2[0] - q2[1]), np.linalg.norm(q2[1] - q2[2]))
        f = min(1.0, 1.4 * lado / max(pw, ph)); pag = pag.resize((max(8, int(pw * f)), max(8, int(ph * f))), Image.LANCZOS); pw, ph = pag.size
        src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float)
        Hi = np.linalg.inv(E.homografia(src, q2))
        yy, xx = torch.meshgrid(torch.arange(H2, dtype=torch.float32) + 0.5, torch.arange(W2, dtype=torch.float32) + 0.5, indexing='ij')
        den = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
        px_ = (Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / den; py_ = (Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / den
        A = rng.uniform(0, 0.006); f1, f2, f3 = rng.uniform(0.3, 1.3, 3); p1, p2 = rng.uniform(0, 2 * math.pi, 2)
        nxp, nyp = px_ / pw, py_ / ph
        onda = torch.sin(2 * math.pi * (f1 * nxp + f2 * nyp) + p1)
        px_ = px_ + A * pw * onda; py_ = py_ + A * ph * torch.sin(2 * math.pi * (f2 * nxp - f3 * nyp) + p2)
        g = torch.stack([px_ / pw * 2 - 1, py_ / ph * 2 - 1], -1)[None]
        pc = F.grid_sample(tensor(pag), g, mode='bilinear', padding_mode='border', align_corners=False)
        m = F.grid_sample(torch.ones(1, 1, ph, pw), g, mode='bilinear', padding_mode='zeros', align_corners=False)
        m = desenfocar(m, rng.uniform(0.2, 0.6) * SS / 2)   # borde algo suave (óptica)
        bandas = 1 + rng.uniform(0, 0.08) * torch.sin(2 * math.pi * (f1 * nxp + f3 * nyp) + p2)[None, None]   # curvas de luz del papel
        borde = (m - desenfocar(m, 1.5 * SS)).clamp(0)
        pc = pc * bandas * luz * rng.uniform(0.9, 1.05) * (1 - borde * rng.uniform(0.0, 1.2))
        # --- sombras sobre el fondo: de contacto (fina) y ambiental (suave y lejana)
        dx, dy = rng.uniform(-2, 2) * SS, rng.uniform(0.5, 3) * SS
        sc = desenfocar(mover(m, dx, dy), rng.uniform(0.8, 1.8) * SS)
        sd = desenfocar(mover(m, rng.uniform(-9, 9) * SS, rng.uniform(3, 13) * SS), rng.uniform(5, 12) * SS)
        bg = bg * (1 - rng.uniform(0.2, 0.5) * sc) * (1 - rng.uniform(0.1, 0.4) * sd)
        out = bg * (1 - m) + pc * m
        # --- cámara: desenfoque, reducción (suaviza bordes), ruido, curva y JPEG
        out = desenfocar(out, rng.uniform(0.0, 0.5) * SS)
        out = F.avg_pool2d(out, SS)
        if rng.random() < 0.85:   # afilado típico del procesado de un celular (las fotos reales son más nítidas)
            out = out + rng.uniform(0.3, 1.0) * (out - desenfocar(out, rng.uniform(0.8, 1.6)))
        out = out.clamp(0, 1) ** rng.uniform(0.9, 1.1)
        out = out + torch.randn_like(out) * rng.uniform(0.0, 0.007) * (0.5 + out)
        a = (out.clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        buf = io.BytesIO(); Image.fromarray(a).save(buf, 'JPEG', quality=int(rng.integers(60, 94)))
        ruta = os.path.join(SALIDA, f'{i:06d}.jpg'); open(ruta, 'wb').write(buf.getvalue())
        return {'ruta': ruta, 'q': np.round(etiqueta, 2).tolist()}
    except Exception:
        return None


def iniciar(rutas, ids, reales=(), p_real=0.0, salida=None):
    global REALES, P_REAL, SALIDA
    torch.set_num_threads(1); G.RUTAS, G.TEXTURAS = rutas, ids
    REALES, P_REAL = list(reales), p_real
    if salida: SALIDA = salida


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20000); ap.add_argument('--semilla', type=int, default=2); ap.add_argument('--procesos', type=int, default=10); ap.add_argument('--reales', type=float, default=0.0, help='probabilidad de usar una página real enderezada'); ap.add_argument('--nombre', default='sinteticas2')
    a = ap.parse_args(); salida = os.path.join(E.PRIV, a.nombre); os.makedirs(salida, exist_ok=True)
    reales = sorted(glob.glob(os.path.join(E.PRIV, 'paginas-reales', '*.jpg'))) if a.reales > 0 else []
    print('páginas reales:', len(reales), '· probabilidad de usarlas:', a.reales)
    rutas = sorted(glob.glob(os.path.join(G.PAGINAS, '*.jpg')))
    ids = sorted(p[:-6] for p in glob.glob(os.path.join(FONDOS, '*_c.jpg')) if os.path.exists(p[:-6] + '_n.jpg') and os.path.exists(p[:-6] + '_r.jpg'))
    print('páginas:', len(rutas), '· texturas con relieve:', len(ids))
    res = []
    with Pool(a.procesos, initializer=iniciar, initargs=(rutas, ids, reales, a.reales, salida)) as p:
        for k, r in enumerate(p.imap(generar_uno, [(i, a.semilla) for i in range(a.n)], chunksize=16), 1):
            if r: res.append(r)
            if k % 1000 == 0: print(k, len(res), flush=True)
    json.dump(res, open(os.path.join(E.PRIV, a.nombre + '.json'), 'w'))
    print('generadas', len(res), 'de', a.n)
