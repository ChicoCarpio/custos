"""Genera fotos sintéticas de documentos con las esquinas exactas.

Toma páginas planas ya recortadas (Imagenes-de-PDF, datos privados: PRIVADO) y las pega sobre texturas
CC0 (fondos/, ambientCG) con perspectiva, giro, sombra, luz desigual, desenfoque, ruido y JPEG. Incluye
documentos cortados por el borde y tiras largas y angostas.

Convención de esquinas (igual que el marcador): van en % de la foto, SOBRE el borde si el documento se corta.
Un corte solo se acepta si las 4 esquinas limitadas representan bien la parte visible (IoU >= 0,95); los demás
son los que el usuario descartaría con la tecla P.

Salida (<CUSTOS_DATOS>/sinteticas/): imágenes NNNNNN.jpg y sinteticas.json [{ruta, q}] (q en % ordenada).

Uso:  py -I generar.py [--n 20000] [--semilla 1]
"""
import argparse, glob, io, json, math, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..', 'entrenar'))
import entrenar as E

PAGINAS = os.environ.get('CUSTOS_PAGINAS', 'paginas')   # páginas planas recortadas (privadas)
FONDOS = os.path.join(AQUI, 'fondos')
SALIDA = os.path.join(E.PRIV, 'sinteticas')
# Medido en las 1.896 fotos reales: 96 % son verticales.
TAMANOS = [(336, 448), (299, 448), (252, 448), (448, 336), (448, 299)]
PESOS = [0.58, 0.24, 0.14, 0.03, 0.01]


def fondo(W, H, rng, texturas):
    if rng.random() < 0.12 or not texturas:   # superficie lisa con degradado
        c = rng.uniform(40, 220, 3); g = np.linspace(0, 1, W)[None, :, None] * rng.uniform(-30, 30)
        arr = np.ones((H, W, 3)) * c + g
        return np.clip(arr + rng.normal(0, 3, arr.shape), 0, 255)
    t = Image.open(texturas[rng.integers(len(texturas))]).convert('RGB')
    r = int(rng.uniform(380, 1500)); t = t.resize((r, r), Image.BILINEAR)
    a = np.asarray(t, dtype=np.float32)
    if r < max(W, H): a = np.tile(a, (math.ceil(H / r), math.ceil(W / r), 1))
    y, x = int(rng.integers(0, a.shape[0] - H + 1)), int(rng.integers(0, a.shape[1] - W + 1))
    a = a[y:y + H, x:x + W]
    if rng.random() < 0.5: a = a[:, ::-1]
    if rng.random() < 0.5: a = a[::-1]
    a = a * rng.uniform(0.55, 1.25) * rng.uniform(0.88, 1.12, 3)
    return np.clip(a, 0, 255)


def pagina(rng, rutas):
    im = Image.open(rutas[rng.integers(len(rutas))]).convert('RGB'); pw, ph = im.size
    if rng.random() < 0.12:   # tira larga y angosta (ticket, voucher); 11 % de las reales
        asp = rng.uniform(2.5, 6.0); w = pw * rng.uniform(0.18, 0.40); h = min(w * asp, ph * 0.98); w = h / asp
        x = rng.uniform(0, pw - w); y = rng.uniform(0, ph - h); im = im.crop((int(x), int(y), int(x + w), int(y + h)))
    a = np.asarray(im, dtype=np.float32) * rng.uniform(0.9, 1.0) * np.array([1.0, rng.uniform(0.96, 1.0), rng.uniform(0.88, 1.0)])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def cuadrilatero(W, H, aspecto, rng):
    """Esquinas del documento en la foto (px): tamaño, giro, inclinación y desplazamiento al azar."""
    # Área del documento como fracción de la foto: real mediana 59 %, p10 36 %, p90 81 %.
    A = float(np.clip(rng.normal(0.80, 0.2), 0.12, 1.15)); w = math.sqrt(A * W * H / aspecto); h = w * aspecto
    base = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    t = rng.uniform(0, 0.22) * rng.choice([-1, 1]); u = rng.uniform(0, 0.12) * rng.choice([-1, 1])   # inclinación (keystone)
    base[:, 0] *= 1 + t * (base[:, 1] / (h / 2)); base[:, 1] *= 1 + u * (base[:, 0] / (w / 2))
    ang = math.radians(rng.normal(0, 7) if rng.random() < 0.8 else rng.uniform(-40, 40))
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    q = base @ R.T + rng.normal(0, 0.035 * min(w, h), (4, 2))
    return q + np.array([W / 2, H / 2]) + rng.normal(0, 0.06, 2) * [W, H]


def valido(q, W, H):
    """Convexo, ángulos razonables, y lo visible se representa bien con las esquinas llevadas al borde."""
    for i in range(4):
        a, b, c = q[i - 1] - q[i], q[(i + 1) % 4] - q[i], None
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        if not (-0.6 < cos < 0.6): return None
    cruz = [(q[(i + 1) % 4] - q[i])[0] * (q[(i + 2) % 4] - q[(i + 1) % 4])[1] - (q[(i + 1) % 4] - q[i])[1] * (q[(i + 2) % 4] - q[(i + 1) % 4])[0] for i in range(4)]
    if not (all(c > 0 for c in cruz) or all(c < 0 for c in cruz)): return None
    pct = q / [W, H] * 100
    vis = E.recortar_poligono(q.tolist(), [[0, 0], [W, 0], [W, H], [0, H]])
    if len(vis) < 3: return None
    av, aq = E.area(vis), E.area(q)
    if av / aq < 0.6 or av / (W * H) < 0.08: return None
    lim = E.limitar(pct)
    if E.iou(lim / 100 * [W, H], np.array(vis)) < 0.95: return None
    return E.ordenar(lim)


RUTAS, TEXTURAS = [], []


def iniciar(rutas, texturas):   # cada proceso recibe las listas una sola vez
    global RUTAS, TEXTURAS
    RUTAS, TEXTURAS = rutas, texturas


def generar_uno(args):
    i, semilla = args; rutas, texturas = RUTAS, TEXTURAS
    rng = np.random.default_rng(semilla * 1_000_003 + i)
    try:
        W, H = TAMANOS[rng.choice(len(TAMANOS), p=PESOS)]
        pag = pagina(rng, rutas); pw, ph = pag.size
        # Cuánto se corta el documento: en las reales el 81 % queda entero dentro; aquí 72 % / 18 % leve / 10 % grande
        # (algo más de cortes a propósito: es el caso difícil). 'leve' = esquina fuera hasta 2,2 % de la foto.
        quiero = rng.choice(['dentro', 'leve', 'grande'], p=[0.72, 0.18, 0.10])
        for _ in range(80):
            q = cuadrilatero(W, H, ph / pw, rng)
            fuera = max(np.max(np.maximum(np.maximum(0, -q[:, 0]), q[:, 0] - W)) / W,
                        np.max(np.maximum(np.maximum(0, -q[:, 1]), q[:, 1] - H)) / H) * 100
            tipo = 'dentro' if fuera <= 0.01 else ('leve' if fuera <= 2.2 else 'grande')
            if tipo != quiero: continue
            etiqueta = valido(q, W, H)
            if etiqueta is not None: break
        else:
            return None
        bg = fondo(W, H, rng, texturas)
        # sombra
        sm = Image.new('L', (W, H), 0)
        dx, dy = rng.uniform(-9, 9), rng.uniform(2, 11)
        ImageDraw.Draw(sm).polygon([(x + dx, y + dy) for x, y in q], fill=255)
        sm = np.asarray(sm.filter(ImageFilter.GaussianBlur(rng.uniform(2, 8))), dtype=np.float32)[..., None] / 255
        bg = bg * (1 - rng.uniform(0.2, 0.6) * sm)
        # página reducida a un tamaño parecido al de destino, luego perspectiva
        lado_q = max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[1] - q[2]))
        f = min(1.0, 1.6 * lado_q / max(pw, ph)); pag = pag.resize((max(8, int(pw * f)), max(8, int(ph * f))), Image.LANCZOS); pw, ph = pag.size
        src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float)
        Hm = E.homografia(src, q); Hi = np.linalg.inv(Hm); Hi = (Hi / Hi[2, 2]).ravel()[:8]
        pg = np.asarray(pag.transform((W, H), Image.PERSPECTIVE, tuple(Hi), Image.BILINEAR), dtype=np.float32)
        mk = np.asarray(Image.new('L', (pw, ph), 255).transform((W, H), Image.PERSPECTIVE, tuple(Hi), Image.BILINEAR), dtype=np.float32)[..., None] / 255
        # luz desigual sobre el papel
        ang = rng.uniform(0, 2 * math.pi); gy, gx = np.mgrid[0:H, 0:W]
        grad = ((gx - W / 2) * math.cos(ang) + (gy - H / 2) * math.sin(ang)) / max(W, H)
        pg = pg * np.clip(rng.uniform(0.85, 1.12) + grad[..., None] * rng.uniform(-0.5, 0.5), 0.5, 1.4)
        out = bg * (1 - mk) + pg * mk
        im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        if rng.random() < 0.5: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.3)))
        a = np.asarray(im, dtype=np.float32) + rng.normal(0, rng.uniform(0, 5), (H, W, 3))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=int(rng.integers(55, 93)))
        ruta = os.path.join(SALIDA, f'{i:06d}.jpg'); open(ruta, 'wb').write(buf.getvalue())
        return {'ruta': ruta, 'q': np.round(etiqueta, 2).tolist()}
    except Exception:
        return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20000); ap.add_argument('--semilla', type=int, default=1)
    a = ap.parse_args(); os.makedirs(SALIDA, exist_ok=True)
    rutas = sorted(glob.glob(os.path.join(PAGINAS, '*.jpg'))); texturas = sorted(glob.glob(os.path.join(FONDOS, '*.jpg')))
    print('páginas:', len(rutas), '· fondos:', len(texturas))
    res = []
    with Pool(max(1, (os.cpu_count() or 4) - 4), initializer=iniciar, initargs=(rutas, texturas)) as p:
        for k, r in enumerate(p.imap(generar_uno, [(i, a.semilla) for i in range(a.n)], chunksize=32), 1):
            if r: res.append(r)
            if k % 2000 == 0: print(k, len(res), flush=True)
    json.dump(res, open(os.path.join(E.PRIV, 'sinteticas.json'), 'w'))
    print('generadas', len(res), 'de', a.n)
