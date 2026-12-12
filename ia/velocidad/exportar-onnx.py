"""Exporta un modelo Custos a ONNX para el navegador y deja una imagen SINTÉTICA de control.

El ONNX ya incluye el soft-argmax: entra la foto con margen en 224x224 (normalizada) y salen
xy (1,4,2) en [0,1] del lienzo con margen y var (1,4) (la «duda»). Así el JavaScript no repite cálculo.

También genera `prueba-sintetica.jpg` (una hoja dibujada, nada privado) y `referencia.json` con
lo que da PyTorch sobre ella, para comprobar que el navegador da lo mismo.

Uso:  py -I exportar-onnx.py [nombre del modelo]
      (la referencia de otro modelo va a referencia-<nombre>.json; la imagen de control es la misma)
"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..', 'entrenar'))
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFilter
import entrenar as E

nombre = sys.argv[1] if len(sys.argv) > 1 else 'custos'
SAL = os.path.join(AQUI, 'modelo'); os.makedirs(SAL, exist_ok=True)


class ConSalida(torch.nn.Module):
    def __init__(self, red): super().__init__(); self.red = red
    def forward(self, x): return E.soft_argmax(self.red(x))


red = E.Red(); red.load_state_dict(torch.load(os.path.join(E.MODELOS, nombre + '.pt'), map_location='cpu')); red.eval()
m = ConSalida(red).eval()
ruta = os.path.join(SAL, nombre + '.onnx')
torch.onnx.export(m, torch.zeros(1, 3, E.S, E.S), ruta, input_names=['imagen'], output_names=['xy', 'var'],
                  opset_version=17, dynamo=False)
print('ONNX:', ruta, f'{os.path.getsize(ruta) / 1e6:.2f} MB')

# --- imagen sintética de control: hoja clara inclinada sobre una mesa con veta
rng = np.random.default_rng(7)
W, H = 1200, 1600
fondo = np.zeros((H, W, 3), np.float32)
veta = np.sin(np.linspace(0, 40, W))[None, :] * 12 + rng.normal(0, 6, (H, W))
fondo[..., 0] = 120 + veta; fondo[..., 1] = 85 + veta; fondo[..., 2] = 55 + veta
im = Image.fromarray(np.clip(fondo, 0, 255).astype(np.uint8))
hoja = [(260, 230), (1010, 330), (930, 1420), (160, 1310)]
d = ImageDraw.Draw(im); d.polygon(hoja, fill=(236, 234, 228))
for k in range(18):   # renglones de «texto»
    t = 0.12 + k * 0.042
    a = [hoja[0][i] + (hoja[3][i] - hoja[0][i]) * t for i in (0, 1)]; b = [hoja[1][i] + (hoja[2][i] - hoja[1][i]) * t for i in (0, 1)]
    d.line([(a[0] + (b[0] - a[0]) * 0.1, a[1] + (b[1] - a[1]) * 0.1), (a[0] + (b[0] - a[0]) * 0.8, a[1] + (b[1] - a[1]) * 0.8)], fill=(60, 60, 70), width=7)
im = im.filter(ImageFilter.GaussianBlur(1.2))
im.save(os.path.join(AQUI, 'prueba-sintetica.jpg'), quality=92)

im = Image.open(os.path.join(AQUI, 'prueba-sintetica.jpg')).convert('RGB')
L, _ = E.lienzo(im, [[0, 0]] * 4); L = L.resize((E.S, E.S), Image.BILINEAR)
with torch.no_grad():
    xy, var = m(E.a_tensor(L)[None])
q = E.ordenar(E.limitar((xy[0].numpy() * (1 + 2 * E.MARGEN) - E.MARGEN) * 100))
verdad = np.array(hoja, float) / [W, H] * 100
ref = {'modelo': nombre, 'esquinas_pct': q.round(3).tolist(), 'duda': float(var.mean()), 'verdad_pct': verdad.round(3).tolist(),
       'iou_contra_verdad': round(E.iou(q, verdad), 4)}

# --- el ONNX da lo mismo que PyTorch (con onnxruntime de Python)
import onnxruntime as ort
s = ort.InferenceSession(ruta, providers=['CPUExecutionProvider'])
oxy, ovar = s.run(None, {'imagen': E.a_tensor(L)[None].numpy()})
ref['dif_max_onnx_vs_torch'] = float(np.abs(oxy - xy.numpy()).max())
ref['lado'] = E.S
json.dump(ref, open(os.path.join(AQUI, 'referencia.json' if nombre == 'custos-e3' else f'referencia-{nombre}.json'), 'w'), indent=1)
print(json.dumps(ref, indent=1))
