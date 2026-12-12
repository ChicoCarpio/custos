"""Generador sintético v3: objetos planos que NO son documentos, con la regla del usuario (2026-11-08):
se marca el CONTENIDO, sin el marco.

Tipos (proporción):
  cuadro      0,28  pintura CC0 (pinturas/, Art Institute of Chicago) con marco de madera/dorado en relieve, a veces sin marco
  proyeccion  0,20  diapositiva o pintura proyectada: luminosa, bordes suaves, cuarto en penumbra, a veces sobre pantalla con borde
  pizarra     0,16  pizarra blanca (marcador, marco de aluminio) o de tiza (verde/negra, marco de madera), con brillos
  poster      0,14  afiche: pintura, diapositiva o página, sin marco, sobre pared
  rotulo      0,12  pizarrita de tiza con marco de madera (menús, avisos)
  pantalla    0,10  monitor o TV: imagen luminosa con bisel negro brillante

Se reutiliza la escena de generar2.py (fondo con relieve y luz, cámara, JPEG) y las esquinas de generar.py (cuadrilátero
y regla de cortes). La diferencia: el objeto se dibuja con su marco alrededor, pero la etiqueta son las esquinas del
contenido (la homografía va del rectángulo del contenido al cuadrilátero; el marco queda por fuera).

Salida: <CUSTOS_DATOS>/<nombre>/NNNNNN.jpg y <nombre>.json [{ruta, q, tipo}].
Uso:  py -I generar3.py [--n 10000] [--semilla 3] [--procesos 10] [--nombre sinteticas-objetos] [--muestra]
      --muestra: además arma una hoja de contacto con las 48 primeras y las esquinas dibujadas (para mirar a ojo)
"""
import argparse, glob, io, json, math, os, sys
from multiprocessing import Pool
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageFilter

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..', 'entrenar')); sys.path.insert(0, AQUI)
import entrenar as E
import generar as G
import generar2 as G2

PINTURAS = os.path.join(AQUI, 'pinturas')
FUENTES = [f for f in [r'C:\Windows\Fonts\arial.ttf', r'C:\Windows\Fonts\segoeui.ttf', r'C:\Windows\Fonts\calibri.ttf',
                       r'C:\Windows\Fonts\georgia.ttf', r'C:\Windows\Fonts\verdana.ttf'] if os.path.exists(f)]
MANO = [f for f in [r'C:\Windows\Fonts\segoepr.ttf', r'C:\Windows\Fonts\segoesc.ttf', r'C:\Windows\Fonts\comic.ttf', r'C:\Windows\Fonts\Inkfree.ttf'] if os.path.exists(f)]
PALABRAS = ('agenda reunión ventas meta resultado plan semana precio menú café hoy especial abierto horario proyecto idea '
            'datos objetivo equipo cliente servicio total nuevo oferta clase tema lunes martes análisis informe').split()
TIPOS = ['cuadro', 'proyeccion', 'pizarra', 'poster', 'rotulo', 'pantalla']
PESOS_T = [0.28, 0.20, 0.16, 0.14, 0.12, 0.10]
S = {'pinturas': [], 'texturas': []}


def fuente(lista, tam):
    return ImageFont.truetype(lista[np.random.randint(len(lista))], max(8, int(tam))) if lista else ImageFont.load_default()


def frase(rng, n):
    return ' '.join(rng.choice(PALABRAS, n)).capitalize()


def pintura(rng):
    im = Image.open(S['pinturas'][rng.integers(len(S['pinturas']))]).convert('RGB')
    if rng.random() < 0.3:   # recorte parcial: no siempre la obra completa
        w, h = im.size; f = rng.uniform(0.6, 0.95); cw, ch = int(w * f), int(h * rng.uniform(0.6, 0.95))
        x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1); im = im.crop((x0, y0, x0 + cw, y0 + ch))
    return im


def diapositiva(rng):
    W, H = (960, 540) if rng.random() < 0.75 else (800, 600)
    oscuro = rng.random() < 0.3
    fondo = tuple(int(v) for v in (rng.uniform(10, 60, 3) if oscuro else rng.uniform(215, 255, 3)))
    im = Image.new('RGB', (W, H), fondo); d = ImageDraw.Draw(im)
    acento = tuple(int(v) for v in rng.uniform(20, 230, 3))
    if rng.random() < 0.6: d.rectangle([0, 0, W, int(H * rng.uniform(0.12, 0.22))], fill=acento)
    tinta = (240, 240, 240) if oscuro else (30, 30, 40)
    d.text((W * 0.06, H * 0.04), frase(rng, rng.integers(2, 5)), font=fuente(FUENTES, H * 0.08), fill=(255, 255, 255) if rng.random() < 0.6 else tinta)
    y = H * 0.28
    con_imagen = rng.random() < 0.45
    for _ in range(rng.integers(2, 7)):
        if y > H * 0.9: break
        d.text((W * 0.08, y), '• ' + frase(rng, rng.integers(2, 6)), font=fuente(FUENTES, H * 0.05), fill=tinta); y += H * rng.uniform(0.09, 0.13)
    if con_imagen:
        p = pintura(rng); p.thumbnail((int(W * 0.38), int(H * 0.55))); im.paste(p, (int(W * 0.58), int(H * 0.3)))
    if rng.random() < 0.3:   # gráfico de barras
        x0 = W * 0.55
        for k in range(5):
            hh = H * rng.uniform(0.1, 0.45); d.rectangle([x0 + k * W * 0.07, H * 0.85 - hh, x0 + k * W * 0.07 + W * 0.05, H * 0.85], fill=acento)
    return im


def garabatos(d, W, H, rng, colores, fuentes_, grosor):
    for _ in range(rng.integers(3, 12)):
        col = colores[rng.integers(len(colores))]
        if rng.random() < 0.65:
            d.text((rng.uniform(0.03, 0.6) * W, rng.uniform(0.03, 0.85) * H), frase(rng, rng.integers(1, 5)), font=fuente(fuentes_, H * rng.uniform(0.05, 0.11)), fill=col)
        else:
            pts = [(rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.95) * H)]
            for _ in range(rng.integers(2, 6)): pts.append((pts[-1][0] + rng.normal(0, W * 0.12), pts[-1][1] + rng.normal(0, H * 0.12)))
            d.line(pts, fill=col, width=int(grosor * rng.uniform(0.6, 1.4)))


def pizarra_blanca(rng):
    W, H = (1200, 800) if rng.random() < 0.7 else (900, 900)
    base = rng.uniform(222, 250); im = Image.new('RGB', (W, H), (int(base), int(base), int(base + rng.uniform(-4, 4))))
    d = ImageDraw.Draw(im)
    for _ in range(rng.integers(0, 4)):   # borrones viejos
        x, y = rng.uniform(0, W), rng.uniform(0, H); d.ellipse([x, y, x + rng.uniform(80, 300), y + rng.uniform(30, 120)], fill=(int(base - 12),) * 3)
    im = im.filter(ImageFilter.GaussianBlur(12)); d = ImageDraw.Draw(im)
    garabatos(d, W, H, rng, [(20, 40, 160), (180, 20, 20), (20, 20, 20), (20, 120, 40)], MANO or FUENTES, H * 0.006)
    return im


def pizarra_tiza(rng, chica=False):
    W, H = ((700, 900) if rng.random() < 0.6 else (900, 650)) if chica else (1200, 700)
    base = (rng.uniform(25, 45), rng.uniform(55, 80), rng.uniform(45, 60)) if rng.random() < 0.5 else (rng.uniform(20, 40),) * 3
    a = np.ones((H, W, 3), np.float32) * np.array(base, np.float32)
    a += np.random.default_rng(int(rng.integers(1 << 30))).normal(0, 4, (H, W, 1))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for _ in range(rng.integers(1, 5)):   # nubes de tiza borrada
        x, y = rng.uniform(0, W), rng.uniform(0, H); d.ellipse([x, y, x + rng.uniform(100, 400), y + rng.uniform(40, 160)], fill=tuple(int(v + 25) for v in base))
    im = im.filter(ImageFilter.GaussianBlur(10)); d = ImageDraw.Draw(im)
    garabatos(d, W, H, rng, [(235, 235, 230), (240, 220, 120), (240, 160, 180), (150, 210, 240)], MANO or FUENTES, H * 0.007)
    return im


def textura_marco(rng, w, h):
    """Franja con textura de madera/metal de fondos2, en tono dorado, madera oscura, negro o blanco."""
    t = Image.open(S['texturas'][rng.integers(len(S['texturas']))] + '_c.jpg').convert('RGB').resize((max(w, 8), max(h, 8)))
    a = np.asarray(t, np.float32); g = a.mean(2, keepdims=True)
    tono = rng.choice(['dorado', 'madera', 'negro', 'blanco', 'plata'], p=[0.35, 0.3, 0.15, 0.1, 0.1])
    col = {'dorado': (200, 160, 70), 'madera': (110, 70, 40), 'negro': (25, 22, 20), 'blanco': (230, 228, 220), 'plata': (175, 175, 180)}[tono]
    a = g / max(g.mean(), 1) * np.array(col, np.float32) * rng.uniform(0.85, 1.1)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def enmarcar(cont, rng, grosor, estilo='cuadro'):
    """Pone un marco alrededor del contenido. -> (imagen completa, rectángulo del contenido [x0, y0, x1, y1])."""
    w, h = cont.size; m = max(2, int(grosor * min(w, h)))
    out = textura_marco(rng, w + 2 * m, h + 2 * m) if estilo == 'cuadro' else Image.new('RGB', (w + 2 * m, h + 2 * m), estilo)
    a = np.asarray(out, np.float32).copy(); H_, W_ = a.shape[:2]
    # relieve: lados de arriba/izquierda más claros, abajo/derecha más oscuros; bisel hacia adentro
    ys, xs = np.mgrid[0:H_, 0:W_]
    dist = np.minimum.reduce([xs, ys, W_ - 1 - xs, H_ - 1 - ys]).astype(np.float32) / m
    bisel = 1 + 0.35 * np.cos(np.clip(dist, 0, 1) * math.pi * rng.uniform(1, 3))
    lado = np.where(ys < xs * H_ / W_, np.where(ys < (W_ - xs) * H_ / W_, 1.15, 0.85), np.where(ys < (W_ - xs) * H_ / W_, 1.1, 0.8))
    a = a * (bisel * lado)[..., None]
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if estilo == 'cuadro' and rng.random() < 0.3:   # filete interior dorado fino
        ImageDraw.Draw(out).rectangle([m - 3, m - 3, m + w + 2, m + h + 2], outline=(210, 175, 90), width=3)
    out.paste(cont, (m, m))
    # sombra interior del marco sobre el contenido
    sh = np.ones((h, w), np.float32); k = max(2, int(m * rng.uniform(0.1, 0.35)))
    for i in range(k): f = 0.75 + 0.25 * i / k; sh[i, :] *= f; sh[:, i] *= f
    c = np.asarray(out.crop((m, m, m + w, m + h)), np.float32) * sh[..., None]; out.paste(Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)), (m, m))
    return out, [m, m, m + w, m + h]


def objeto(rng):
    """-> (imagen del objeto con su marco, rectángulo del contenido, tipo, emisivo)."""
    t = rng.choice(TIPOS, p=PESOS_T)
    if t == 'cuadro':
        c = pintura(rng)
        if rng.random() < 0.15: return c, [0, 0, *c.size], t, False   # tela sin marco
        return (*enmarcar(c, rng, rng.uniform(0.04, 0.16), 'cuadro'), t, False)
    if t == 'poster':
        r = rng.random(); c = pintura(rng) if r < 0.45 else (diapositiva(rng) if r < 0.75 else G.pagina(rng, G.RUTAS))
        if rng.random() < 0.3:   # margen blanco del papel: es parte del póster (el contenido es todo el papel)
            w, h = c.size; m = int(min(w, h) * rng.uniform(0.02, 0.08)); p = Image.new('RGB', (w + 2 * m, h + 2 * m), (242, 240, 235)); p.paste(c, (m, m)); c = p
        return c, [0, 0, *c.size], t, False
    if t == 'pizarra':
        if rng.random() < 0.6: return (*enmarcar(pizarra_blanca(rng), rng, rng.uniform(0.012, 0.03), (170, 172, 176)), t, False)
        return (*enmarcar(pizarra_tiza(rng), rng, rng.uniform(0.02, 0.05), 'cuadro'), t, False)
    if t == 'rotulo':
        return (*enmarcar(pizarra_tiza(rng, chica=True), rng, rng.uniform(0.03, 0.08), 'cuadro'), t, False)
    if t == 'pantalla':
        c = diapositiva(rng) if rng.random() < 0.6 else pintura(rng)
        return (*enmarcar(c, rng, rng.uniform(0.015, 0.06), tuple(int(v) for v in rng.uniform(5, 30, 3))), t, True)
    # proyección: la imagen proyectada; a veces dentro de una pantalla blanca con borde negro (la pantalla NO es contenido)
    c = diapositiva(rng) if rng.random() < 0.7 else pintura(rng)
    if rng.random() < 0.5:
        g = int(rng.uniform(120, 190)); o, r = enmarcar(c, rng, rng.uniform(0.04, 0.2), (g, g, g))
        o2, r2 = enmarcar(o, rng, rng.uniform(0.01, 0.03), (15, 15, 15)); off = r2[0]
        return o2, [r[0] + off, r[1] + off, r[2] + off, r[3] + off], t, True
    return c, [0, 0, *c.size], t, True


def generar_uno(args):
    i, semilla = args
    rng = np.random.default_rng(semilla * 1_000_003 + i); np.random.seed((semilla * 7919 + i) % (1 << 31))
    try:
        W, H = G.TAMANOS[rng.choice(len(G.TAMANOS), p=G.PESOS)]; W2, H2 = W * G2.SS, H * G2.SS
        obj, rc, tipo, emisivo = objeto(rng)
        cw, ch = rc[2] - rc[0], rc[3] - rc[1]
        quiero = rng.choice(['dentro', 'leve', 'grande'], p=[0.75, 0.17, 0.08])
        for _ in range(80):
            q = G.cuadrilatero(W, H, ch / cw, rng)
            fuera = max(np.max(np.maximum(np.maximum(0, -q[:, 0]), q[:, 0] - W)) / W, np.max(np.maximum(np.maximum(0, -q[:, 1]), q[:, 1] - H)) / H) * 100
            tt = 'dentro' if fuera <= 0.01 else ('leve' if fuera <= 2.2 else 'grande')
            if tt != quiero: continue
            etiqueta = G.valido(q, W, H)
            if etiqueta is not None: break
        else:
            return None
        q2 = q * G2.SS
        # escena (luz y tono comunes); en proyecciones y pantallas el cuarto suele estar en penumbra
        expo = rng.uniform(0.75, 1.15); ct = rng.uniform(-0.04, 0.04); cast = torch.tensor([1 + ct, 1.0, 1 - ct]).view(1, 3, 1, 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, H2), torch.linspace(-1, 1, W2), indexing='ij'); d = rng.uniform(0, 2 * math.pi)
        luz = 1 + (xs * math.cos(d) + ys * math.sin(d)) * rng.uniform(0, 0.3) - (xs ** 2 + ys ** 2) * rng.uniform(0, 0.25)
        luz = luz[None, None].clamp(0.45, 1.5) * expo * cast
        bg = G2.fondo(W2, H2, rng, S['texturas']) * luz
        if rng.random() < 0.4:   # pared lisa pintada (lo más común detrás de un cuadro o una pizarra)
            col = torch.tensor(rng.uniform(0.55, 0.95, 3) * rng.uniform(0.85, 1.0), dtype=torch.float32).view(1, 3, 1, 1)
            bg = bg * 0.15 + col * 0.85 * luz
        if emisivo: bg = bg * rng.uniform(0.15, 0.6)
        # objeto: escala parecida al tamaño final; homografía del rectángulo del CONTENIDO al cuadrilátero
        lado = max(np.linalg.norm(q2[0] - q2[1]), np.linalg.norm(q2[1] - q2[2]))
        f = min(1.0, 1.4 * lado / max(cw, ch)); ow, oh = obj.size
        obj = obj.resize((max(8, int(ow * f)), max(8, int(oh * f))), Image.LANCZOS); ow, oh = obj.size; rc = [v * f for v in rc]
        src = np.array([[rc[0], rc[1]], [rc[2], rc[1]], [rc[2], rc[3]], [rc[0], rc[3]]], float)
        Hi = np.linalg.inv(E.homografia(src, q2))
        yy, xx = torch.meshgrid(torch.arange(H2, dtype=torch.float32) + 0.5, torch.arange(W2, dtype=torch.float32) + 0.5, indexing='ij')
        den = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
        px_ = (Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / den; py_ = (Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / den
        detras = (den <= 0)[None, None]   # puntos detrás de la cámara (perspectiva extrema): fuera del objeto
        g = torch.stack([px_ / ow * 2 - 1, py_ / oh * 2 - 1], -1)[None]
        pc = F.grid_sample(G2.tensor(obj), g, mode='bilinear', padding_mode='border', align_corners=False)
        m = F.grid_sample(torch.ones(1, 1, oh, ow), g, mode='bilinear', padding_mode='zeros', align_corners=False) * (~detras)
        if emisivo and tipo == 'proyeccion' and rng.random() < 0.7:
            m = G2.desenfocar(m, rng.uniform(0.8, 3.0) * G2.SS)   # el borde de una proyección es difuso
        else:
            m = G2.desenfocar(m, rng.uniform(0.2, 0.6) * G2.SS / 2)
        if emisivo:
            pc = pc * rng.uniform(0.9, 1.4) * cast + rng.uniform(0, 0.08)   # luz propia: no depende de la luz del cuarto
            if rng.random() < 0.4:   # brillo de pantalla/reflejo
                cx, cy = rng.uniform(-1, 1, 2); pc = pc + rng.uniform(0.05, 0.25) * torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / rng.uniform(0.02, 0.2))[None, None]
        else:
            pc = pc * luz * rng.uniform(0.9, 1.05)
            if rng.random() < 0.35:   # reflejo de una lámpara en el vidrio / la pizarra
                cx, cy = rng.uniform(-1, 1, 2); pc = pc + rng.uniform(0.1, 0.45) * torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / rng.uniform(0.005, 0.08))[None, None]
            dx, dy = rng.uniform(-3, 3) * G2.SS, rng.uniform(1, 5) * G2.SS   # sombra del objeto sobre la pared
            sd = G2.desenfocar(G2.mover(m, dx, dy), rng.uniform(2, 8) * G2.SS)
            bg = bg * (1 - rng.uniform(0.15, 0.45) * sd)
        out = bg * (1 - m) + pc * m
        out = G2.desenfocar(out, rng.uniform(0.0, 0.5) * G2.SS)
        out = F.avg_pool2d(out, G2.SS)
        if rng.random() < 0.85: out = out + rng.uniform(0.3, 1.0) * (out - G2.desenfocar(out, rng.uniform(0.8, 1.6)))
        out = out.clamp(0, 1) ** rng.uniform(0.9, 1.1)
        out = out + torch.randn_like(out) * rng.uniform(0.0, 0.01) * (0.5 + out)
        a = (out.clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        buf = io.BytesIO(); Image.fromarray(a).save(buf, 'JPEG', quality=int(rng.integers(60, 94)))
        ruta = os.path.join(G2.SALIDA, f'{i:06d}.jpg'); open(ruta, 'wb').write(buf.getvalue())
        return {'ruta': ruta, 'q': np.round(etiqueta, 2).tolist(), 'tipo': str(tipo)}
    except Exception as e:
        if os.environ.get('GEN_DEPURAR'): raise
        return None


def iniciar(rutas, texturas, pinturas, salida):
    torch.set_num_threads(1); G.RUTAS = rutas; S['texturas'] = texturas; S['pinturas'] = pinturas; G2.SALIDA = salida


def hoja(res, ruta, n=48):
    cols, cel = 8, 220; filas = (min(n, len(res)) + cols - 1) // cols
    h = Image.new('RGB', (cols * cel, filas * (cel + 14)), (30, 30, 30)); dd = ImageDraw.Draw(h)
    for k, r in enumerate(res[:n]):
        im = Image.open(r['ruta']).convert('RGB'); f = (cel - 4) / max(im.size); im = im.resize((int(im.width * f), int(im.height * f)))
        pts = [(x / 100 * im.width, y / 100 * im.height) for x, y in r['q']]; ImageDraw.Draw(im).line(pts + [pts[0]], fill=(255, 0, 255), width=2)
        x, y = (k % cols) * cel, (k // cols) * (cel + 14); h.paste(im, (x + 2, y + 2)); dd.text((x + 4, y + cel - 2), r['tipo'], fill=(255, 255, 0))
    h.save(ruta, quality=88)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=10000); ap.add_argument('--semilla', type=int, default=3)
    ap.add_argument('--procesos', type=int, default=10); ap.add_argument('--nombre', default='sinteticas-objetos'); ap.add_argument('--muestra', action='store_true')
    a = ap.parse_args(); salida = os.path.join(E.PRIV, a.nombre); os.makedirs(salida, exist_ok=True)
    rutas = sorted(glob.glob(os.path.join(G.PAGINAS, '*.jpg')))
    texturas = sorted(p[:-6] for p in glob.glob(os.path.join(G2.FONDOS, '*_c.jpg')) if os.path.exists(p[:-6] + '_n.jpg') and os.path.exists(p[:-6] + '_r.jpg'))
    pinturas = sorted(glob.glob(os.path.join(PINTURAS, '*.jpg')))
    print('páginas:', len(rutas), '· texturas:', len(texturas), '· pinturas:', len(pinturas), '· fuentes:', len(FUENTES), '+', len(MANO))
    res = []
    if a.procesos <= 1:
        iniciar(rutas, texturas, pinturas, salida)
        for i in range(a.n):
            r = generar_uno((i, a.semilla))
            if r: res.append(r)
    else:
        with Pool(a.procesos, initializer=iniciar, initargs=(rutas, texturas, pinturas, salida)) as p:
            for k, r in enumerate(p.imap(generar_uno, [(i, a.semilla) for i in range(a.n)], chunksize=16), 1):
                if r: res.append(r)
                if k % 1000 == 0: print(k, len(res), flush=True)
    json.dump(res, open(os.path.join(E.PRIV, a.nombre + '.json'), 'w'))
    por = {}
    for r in res: por[r['tipo']] = por.get(r['tipo'], 0) + 1
    print('generadas', len(res), 'de', a.n, por)
    if a.muestra: hoja(res, os.path.join(E.PRIV, a.nombre + '-muestra.jpg')); print('hoja:', os.path.join(E.PRIV, a.nombre + '-muestra.jpg'))
