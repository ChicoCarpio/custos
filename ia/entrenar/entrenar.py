"""Entrena un detector liviano de las 4 esquinas de un documento (PyTorch, desde cero).

Datos: lee las fotos marcadas de CUSTOS_DATASET (etiquetas.json + imagenes/; fotos privadas, no se publican) y
guarda caché y modelos en CUSTOS_DATOS.

Idea: a la foto se le agrega un margen gris del 25 % por lado (así una esquina fuera del cuadro cae
dentro del lienzo), se estira a 224x224 y una red tipo MobileNetV3-Small con decodificador pequeño
saca 4 mapas de calor (stride 4); la esquina es el soft-argmax de cada mapa.

Uso:
  py -I entrenar.py cache                 # reduce las fotos a 448 px (una vez)
  py -I entrenar.py train [--epocas 120]  # entrena y guarda el mejor modelo (por validación)
  py -I entrenar.py probar                # mide el mejor modelo en las fotos de PRUEBA y contra el motor v2

"""
import argparse, csv, json, math, os, sys, time, hashlib
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

AQUI = os.path.dirname(os.path.abspath(__file__))
PRIV = os.environ.get('CUSTOS_DATOS', os.path.abspath(os.path.join(AQUI, '..', 'datos')))
DATASET = os.environ.get('CUSTOS_DATASET', os.path.join(PRIV, 'dataset-marcado'))
OBJETOS_REALES = os.environ.get('FOTOS_OBJETOS', os.path.join(PRIV, 'objetos'))
LADO_CACHE = int(os.environ.get('CUSTOS_CACHE', 448))
CACHE = os.path.join(PRIV, f'cache{LADO_CACHE}')
MODELOS = os.path.join(PRIV, 'modelos')
S = 224            # lado de entrada
MARGEN = 0.25      # margen gris por lado, como fracción de la foto
HM = S // 4        # lado del mapa de calor
MEDIA_PRECISION = torch.float16
ESCALA = S / 224   # para que el desenfoque y la gaussiana del objetivo midan lo mismo en proporción
GRIS = (114, 114, 114)
MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32); DESV = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------- geometría
def ordenar(p):
    """4 puntos en sentido horario empezando por el más cercano a la esquina superior izquierda."""
    p = np.asarray(p, dtype=np.float64); c = p.mean(0)
    r = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(r, -int(np.argmin(r.sum(1))), axis=0)


def homografia(a, b):
    """H (3x3) con H·a = b para 4 puntos."""
    A, B = [], []
    for (x, y), (u, v) in zip(a, b):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(B, float))
    return np.append(h, 1).reshape(3, 3)


def aplicar(H, pts):
    pts = np.asarray(pts, float); q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def area(q):
    """Área de un polígono de cualquier número de vértices (la intersección de dos cuadriláteros tiene 3 a 8)."""
    n = len(q)
    return 0.5 * abs(sum(q[i][0] * q[(i + 1) % n][1] - q[(i + 1) % n][0] * q[i][1] for i in range(n)))


def recortar_poligono(sujeto, clip):
    """Sutherland-Hodgman: intersección de dos polígonos (clip convexo, en sentido horario o antihorario)."""
    def dentro(p, a, b): return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
    def cruce(p, q, a, b):
        x1, y1, x2, y2, x3, y3, x4, y4 = *p, *q, *a, *b
        d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(d) < 1e-12: return q
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    sal = [tuple(p) for p in sujeto]
    for i in range(len(clip)):
        a, b = tuple(clip[i]), tuple(clip[(i + 1) % len(clip)]); ent, sal = sal, []
        if not ent: break
        for j in range(len(ent)):
            p, q = ent[j], ent[(j + 1) % len(ent)]
            if dentro(q, a, b):
                if not dentro(p, a, b): sal.append(cruce(p, q, a, b))
                sal.append(q)
            elif dentro(p, a, b): sal.append(cruce(p, q, a, b))
    return sal


def iou(a, b):
    """IoU de dos cuadriláteros convexos (en el mismo sistema de coordenadas)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u, v = b[1] - b[0], b[2] - b[1]
    if u[0] * v[1] - u[1] * v[0] < 0: b = b[::-1]   # el clip debe ir en un solo sentido
    inter = recortar_poligono(a, b)
    ia = area(inter) if len(inter) >= 3 else 0.0
    u = area(a) + area(b) - ia
    return ia / u if u > 0 else 0.0


# ---------------------------------------------------------------- datos
def limitar(q):
    """Las esquinas no salen de la foto: se llevan al borde (decisión del usuario, 2026-11-08)."""
    return np.clip(np.asarray(q, float), 0, 100)


def cargar_etiquetas():
    lista = json.load(open(os.path.join(DATASET, 'etiquetas.json'), encoding='utf-8'))['aprobadas']
    for a in lista: a['q'] = limitar(a['q']).tolist()
    return lista


def ruta_cache(a): return a['ruta'] if 'ruta' in a else os.path.join(CACHE, a['sha256'][:24] + '.jpg')   # las sintéticas traen su ruta


def hacer_cache():
    os.makedirs(CACHE, exist_ok=True); n = 0
    for a in cargar_etiquetas():
        if os.path.exists(ruta_cache(a)): continue
        with Image.open(os.path.join(DATASET, 'imagenes', a['archivo'])) as im:
            im = ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((LADO_CACHE, LADO_CACHE), Image.LANCZOS); im.save(ruta_cache(a), quality=92)
        n += 1
    print('caché lista; nuevas:', n)


def lienzo(im, q_pct, recorte=None):
    """Foto + margen gris; devuelve (lienzo PIL, esquinas en px del lienzo). q_pct en % de la foto."""
    w, h = im.size; q = np.asarray(q_pct, float) / 100 * [w, h]
    if recorte is not None:   # recorte = (x0, y0, x1, y1) en px: simula un documento cortado por el borde
        x0, y0, x1, y1 = recorte; im = im.crop((x0, y0, x1, y1)); q = q - [x0, y0]; w, h = im.size
    mw, mh = w * MARGEN, h * MARGEN
    L = Image.new('RGB', (int(w + 2 * mw), int(h + 2 * mh)), GRIS); L.paste(im, (int(mw), int(mh)))
    return L, q + [int(mw), int(mh)]


def a_tensor(im):
    x = (np.asarray(im, dtype=np.float32) / 255 - MEDIA) / DESV
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class Datos(torch.utils.data.Dataset):
    def __init__(self, lista, aumentar):
        self.lista, self.aumentar = lista, aumentar
    def __len__(self): return len(self.lista)

    def __getitem__(self, i):
        a = self.lista[i]; im = Image.open(ruta_cache(a)).convert('RGB'); q = np.array(a['q'], float)
        rng = np.random
        if not self.aumentar:
            L, _ = lienzo(im, q); L = L.resize((S, S), Image.BILINEAR)
            return a_tensor(L), torch.tensor(ordenar(self._norm(im, q).reshape(4, 2)).ravel(), dtype=torch.float32)
        # --- aumento ---
        w, h = im.size; recorte = None
        if rng.rand() < 0.3:   # recorte que deja esquinas fuera de la foto
            f = rng.uniform(0.7, 1.0); cw, ch = w * f, h * rng.uniform(0.7, 1.0)
            x0 = rng.uniform(0, w - cw); y0 = rng.uniform(0, h - ch); r = (x0, y0, x0 + cw, y0 + ch)
            qq = q / 100 * [w, h] - [x0, y0]
            if (qq[:, 0] > -0.25 * cw).all() and (qq[:, 0] < 1.25 * cw).all() and (qq[:, 1] > -0.25 * ch).all() and (qq[:, 1] < 1.25 * ch).all():
                recorte = r
        L, qp = lienzo(im, q, recorte)
        cw, ch = L.size
        for _ in range(8):   # homografía aleatoria del lienzo completo al cuadro de 224
            ang = math.radians(rng.uniform(-18, 18)) if rng.rand() < 0.8 else 0.0
            esc = rng.uniform(0.82, 1.05)
            c = np.array([S / 2, S / 2]) + rng.uniform(-0.05, 0.05, 2) * S
            base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (S / 2) * esc
            R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            dst = base @ R.T + c + rng.uniform(-0.035, 0.035, (4, 2)) * S
            src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], float)
            H = homografia(src, dst); qd = aplicar(H, qp) / S
            if (qd > -0.03).all() and (qd < 1.03).all(): break
        else:
            H = homografia(src, np.array([[0, 0], [S, 0], [S, S], [0, S]], float)); qd = aplicar(H, qp) / S
        Hi = np.linalg.inv(H); Hi = (Hi / Hi[2, 2]).ravel()[:8]
        out = L.transform((S, S), Image.PERSPECTIVE, tuple(Hi), Image.BILINEAR, fillcolor=GRIS)
        if rng.rand() < 0.5:   # espejo horizontal
            out = ImageOps.mirror(out); qd = qd.copy(); qd[:, 0] = 1 - qd[:, 0]
        # color, desenfoque y ruido
        arr = np.asarray(out, dtype=np.float32)
        arr = arr * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)                          # contraste/brillo
        g = arr.mean(2, keepdims=True); arr = g + (arr - g) * rng.uniform(0.5, 1.4)       # saturación
        arr = arr * rng.uniform(0.9, 1.1, 3)                                              # balance de color
        arr = np.clip(arr, 0, 255).astype(np.uint8); out = Image.fromarray(arr)
        if rng.rand() < 0.3: out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.4) * ESCALA))
        if rng.rand() < 0.3:
            arr = np.asarray(out, dtype=np.float32) + rng.normal(0, rng.uniform(2, 8), (S, S, 3)); out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        qd = ordenar(qd)
        return a_tensor(out), torch.tensor(qd.ravel(), dtype=torch.float32)

    @staticmethod
    def _norm(im, q):
        """Esquinas (en % de la foto) en el dominio del lienzo con margen, normalizado a [0,1]."""
        t = (q / 100 + MARGEN) / (1 + 2 * MARGEN)
        return t.ravel()


# ---------------------------------------------------------------- modelo
class Red(nn.Module):
    def __init__(self):
        super().__init__()
        f = torchvision.models.mobilenet_v3_small(weights=None).features
        self.b = nn.ModuleList([f[0:2], f[2:4], f[4:9], f[9:13]])   # stride 4, 8, 16, 32
        ch, d = [16, 24, 48, 576], 48
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in ch])
        self.sal = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.BatchNorm2d(d), nn.ReLU(inplace=True), nn.Conv2d(d, 4, 1))

    def forward(self, x):
        fs = []
        for blq in self.b:
            x = blq(x); fs.append(x)
        y = self.lat[3](fs[3])
        for k in (2, 1, 0):
            y = F.interpolate(y, size=fs[k].shape[-2:], mode='bilinear', align_corners=False) + self.lat[k](fs[k])
        return self.sal(y)   # (B, 4, HM, HM)


def soft_argmax(hm):
    b, k, h, w = hm.shape
    p = F.softmax(hm.float().reshape(b, k, -1), dim=-1).reshape(b, k, h, w)
    xs = (torch.arange(w, device=hm.device).float() + 0.5) / w; ys = (torch.arange(h, device=hm.device).float() + 0.5) / h
    px, py = p.sum(2), p.sum(3)
    x = (px * xs).sum(-1); y = (py * ys).sum(-1)
    var = (px * (xs - x[..., None]) ** 2).sum(-1) + (py * (ys - y[..., None]) ** 2).sum(-1)
    return torch.stack([x, y], -1), var   # (B,4,2), (B,4)


def objetivo_mapa(y, sigma=None):
    """y (B,4,2) en [0,1] -> mapas gaussianos normalizados (B,4,HM*HM) para supervisar el mapa de calor."""
    if sigma is None: sigma = 1.6 * ESCALA ** 0.5   # 1,6 celdas a 224; a 448, ~2,3 celdas (más fina en proporción)
    c =(torch.arange(HM, device=y.device).float() + 0.5)
    gx = torch.exp(-((c[None, None, :] - y[..., 0:1] * HM) ** 2) / (2 * sigma ** 2))   # (B,4,HM)
    gy = torch.exp(-((c[None, None, :] - y[..., 1:2] * HM) ** 2) / (2 * sigma ** 2))
    t = (gy[..., :, None] * gx[..., None, :]).reshape(y.shape[0], 4, -1)
    return t / t.sum(-1, keepdim=True).clamp_min(1e-9)


def predecir(modelo, im):
    """im PIL (foto completa) -> 4 esquinas en % de la foto, en el orden de `ordenar`."""
    L, _ = lienzo(im, [[0, 0]] * 4); L = L.resize((S, S), Image.BILINEAR)
    with torch.no_grad():
        xy, _ = soft_argmax(modelo(a_tensor(L)[None].to(next(modelo.parameters()).device)))
    t = xy[0].cpu().numpy()
    return ordenar(limitar((t * (1 + 2 * MARGEN) - MARGEN) * 100))


# ---------------------------------------------------------------- entrenar y probar
def separar(lista):
    prueba = [a for a in lista if a['prueba']]
    resto = [a for a in lista if not a['prueba']]
    val = [a for a in resto if int(hashlib.md5(a['sha256'].encode()).hexdigest(), 16) % 10 == 0]
    ent = [a for a in resto if a not in val]
    return ent, val, prueba


def evaluar(modelo, lista):
    modelo.eval(); r = []
    for a in lista:
        im = Image.open(ruta_cache(a)).convert('RGB')
        r.append(iou(predecir(modelo, im), ordenar(a['q'])))
    return np.array(r)


def entrenar(epocas, nombre='mejor', sinteticas=0, pseudo=0, solo_ronda1=False, sint_archivo='sinteticas.json', lote=32, lr=3e-3,
             objetos=0, obj_archivo='sinteticas-objetos.json', reales_obj=0):
    os.makedirs(MODELOS, exist_ok=True)
    lista = cargar_etiquetas()
    if solo_ronda1: lista = [a for a in lista if a.get('ronda', 1) == 1]   # mismas fotos reales que Custos V1/V2 (para comparar)
    ent, val, prueba = separar(lista)
    if sinteticas:   # solo para entrenar: validación y prueba siguen siendo fotos reales
        sint = json.load(open(os.path.join(PRIV, sint_archivo)))
        sint = [{'ruta': x['ruta'], 'q': limitar(x['q']).tolist()} for x in sint[:sinteticas]]
        ent = ent + sint
        print(f'(+ {len(sint)} sintéticas)')
    if objetos:   # cuadros, pósters, rótulos, pizarras, proyecciones y pantallas (generar3.py; se marca el contenido sin el marco)
        ob = json.load(open(os.path.join(PRIV, obj_archivo)))
        ob = [{'ruta': x['ruta'], 'q': limitar(x['q']).tolist()} for x in ob[:objetos]]
        ent = ent + ob
        print(f'(+ {len(ob)} sintéticas de objetos)')
    if reales_obj:   # fotos reales de objetos (Objetos-entrenamiento/marcado, marcadas a mano); cada foto se repite `reales_obj` veces
        carpeta = os.path.join(OBJETOS_REALES, 'marcado')
        sel = {s['id']: s for s in json.load(open(os.path.join(carpeta, 'seleccion.json'), encoding='utf-8'))}
        ult = {}
        for l in open(os.path.join(carpeta, 'etiquetas.jsonl'), encoding='utf-8'):
            if l.strip(): r = json.loads(l); ult[r['id']] = r   # vale la última marca de cada foto
        ro = [{'ruta': os.path.join(carpeta, 'miniaturas', f"{i:06d}.jpg"), 'q': limitar(r['q']).tolist()} for i, r in ult.items() if r.get('estado') == 'ok' and i in sel]
        ent = ent + ro * reales_obj
        print(f'(+ {len(ro)} fotos reales de objetos x {reales_obj})')
    if pseudo:   # etiquetas aceptadas por la regla de consenso (modelo + v2): ~97 % de acierto medido con 100 controles
        humanas = {a['archivo_original'] for a in lista}
        ids_humanos = {json.loads(l)['id'] for l in open(os.path.join(PRIV, 'etiquetas2.jsonl'), encoding='utf-8') if l.strip()}
        ps = [json.loads(l) for l in open(os.path.join(PRIV, 'consenso.jsonl'), encoding='utf-8')]
        ps = [x for x in ps if x['estado'] != 'revisar' and x['id'] not in ids_humanos]
        np.random.RandomState(3).shuffle(ps)
        ps = [{'ruta': os.path.join(PRIV, 'miniaturas', f"{x['id']:06d}.jpg"), 'q': limitar(x['q']).tolist()} for x in ps[:pseudo]]
        ent = ent + ps
        print(f'(+ {len(ps)} con etiqueta automática)')
    print(f'entrenamiento {len(ent)} · validación {len(val)} · prueba {len(prueba)} (no se toca)')
    dl = torch.utils.data.DataLoader(Datos(ent, True), batch_size=lote, shuffle=True, num_workers=12, drop_last=True, persistent_workers=True)
    # Sin channels_last: en la RTX 3060 Ti hacía 8 veces más lento cada lote (1,08 s contra 0,14 s, MobileNetV3-Large a 448;
    # medido el 2026-11-09). Solo cambia la velocidad, no el resultado.
    torch.backends.cudnn.benchmark = True
    dev = 'cuda'; m = Red().to(dev)
    print('parámetros:', sum(p.numel() for p in m.parameters()))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    total = epocas * len(dl); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)
    esc = torch.amp.GradScaler(); mejor, t0 = -1, time.time()
    for ep in range(1, epocas + 1):
        m.train(); perd = 0; saltados = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev).reshape(-1, 4, 2)
            with torch.autocast('cuda', dtype=MEDIA_PRECISION):
                hm = m(x)
            xy, var = soft_argmax(hm)
            ce = -(objetivo_mapa(y) * F.log_softmax(hm.float().reshape(hm.shape[0], 4, -1), dim=-1)).sum(-1).mean()
            loss = ce + F.smooth_l1_loss(xy, y, beta=0.01) * 10 + var.mean() * 0.5
            if not torch.isfinite(loss): saltados += 1; opt.zero_grad(set_to_none=True); sch.step(); continue
            opt.zero_grad(set_to_none=True); esc.scale(loss).backward()
            esc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            esc.step(opt); esc.update(); sch.step(); perd += loss.item()
        if ep % 5 == 0 or ep == epocas:
            v = evaluar(m, val)
            print(f'época {ep:3d}  pérdida {perd / len(dl):.4f}  val IoU medio {v.mean():.3f}  >=0,9: {(v >= .9).mean() * 100:.0f}%  [{time.time() - t0:.0f}s]'
                  + (f'  lotes saltados (no finitos): {saltados}' if saltados else ''), flush=True)
            if not np.isfinite(perd) or saltados > len(dl) // 2: print('pérdida no finita: se corta'); break
            if v.mean() > mejor:
                mejor = v.mean(); torch.save(m.state_dict(), os.path.join(MODELOS, nombre + '.pt'))
    print('mejor IoU de validación:', round(float(mejor), 3))


def probar(nombre='mejor'):
    lista = cargar_etiquetas(); _, _, prueba = separar(lista)
    m = Red().to('cuda'); m.load_state_dict(torch.load(os.path.join(MODELOS, nombre + '.pt'))); m.eval()
    r = evaluar(m, prueba)
    print(f'MODELO en {len(prueba)} fotos de prueba: IoU medio {r.mean():.3f} · mediana {np.median(r):.3f} · >=0,90: {(r >= .9).mean() * 100:.0f}% · 0,80-0,90: {((r >= .8) & (r < .9)).mean() * 100:.0f}% · <0,80: {(r < .8).mean() * 100:.0f}%')
    # motor v2 en las mismas fotos (resultados ya calculados sobre las miniaturas)
    idx = {os.path.basename(f[1]): int(f[0]) for f in csv.reader(open(os.path.join(PRIV, 'indice.csv'), encoding='utf-8')) if f[0] != 'id'}
    pre = {}
    for l in open(os.path.join(PRIV, 'premarcado.jsonl'), encoding='utf-8'):
        x = json.loads(l); pre[x['id']] = x
    v2 = []
    for a in prueba:
        p = pre.get(idx.get(a['archivo_original']))
        q = ordenar(p['q']) if p and p['ok'] else np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)   # sin hallazgo = foto entera
        v2.append(iou(q, ordenar(a['q'])))
    v2 = np.array(v2)
    print(f'MOTOR v2 en las mismas:   IoU medio {v2.mean():.3f} · mediana {np.median(v2):.3f} · >=0,90: {(v2 >= .9).mean() * 100:.0f}% · 0,80-0,90: {((v2 >= .8) & (v2 < .9)).mean() * 100:.0f}% · <0,80: {(v2 < .8).mean() * 100:.0f}%')
    mejor = np.maximum(r, v2)
    print(f'si se pudiera elegir el mejor de los dos en cada foto: IoU medio {mejor.mean():.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('modo', choices=['cache', 'train', 'probar']); ap.add_argument('--epocas', type=int, default=120); ap.add_argument('--nombre', default='mejor'); ap.add_argument('--sinteticas', type=int, default=0); ap.add_argument('--pseudo', type=int, default=0); ap.add_argument('--ronda1', action='store_true'); ap.add_argument('--sint-archivo', default='sinteticas.json')
    ap.add_argument('--objetos', type=int, default=0); ap.add_argument('--obj-archivo', default='sinteticas-objetos.json'); ap.add_argument('--reales-obj', type=int, default=0); ap.add_argument('--lr', type=float, default=3e-3)
    a = ap.parse_args()
    {'cache': hacer_cache, 'train': lambda: entrenar(a.epocas, a.nombre, a.sinteticas, a.pseudo, a.ronda1, a.sint_archivo, objetos=a.objetos, obj_archivo=a.obj_archivo, reales_obj=a.reales_obj, lr=a.lr), 'probar': lambda: probar(a.nombre)}[a.modo]()
