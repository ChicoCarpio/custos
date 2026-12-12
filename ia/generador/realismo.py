"""Medida de realismo: ¿puede una red pequeña distinguir fotos reales de sintéticas? (50 % = indistinguibles).
Entrena un clasificador (MobileNetV3-Small desde cero) real-vs-sintética y reporta el mejor acierto en validación.
Uso:  py -I realismo.py sinteticas.json sinteticas2.json
"""
import json, os, sys, random
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(AQUI, '..', 'entrenar'))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image
import entrenar as E

N_TOTAL = 1600   # misma cantidad para comparar generadores: 80 % entrena, 20 % valida
N_ENT = int(N_TOTAL * 0.8); N_VAL = N_TOTAL - N_ENT
def cargar(rutas):
    return torch.stack([torch.from_numpy(np.asarray(Image.open(r).convert('RGB').resize((224, 224), Image.BILINEAR))).permute(2, 0, 1) for r in rutas])
reales = [E.ruta_cache(a) for a in E.cargar_etiquetas()]; random.Random(1).shuffle(reales)
R = cargar(reales[:N_TOTAL]); print('reales', len(R))
def prueba(nombre):
    f = [x['ruta'] for x in json.load(open(os.path.join(E.PRIV, nombre)))]; random.Random(2).shuffle(f)
    S = cargar(f[:N_TOTAL])
    X = torch.cat([R[:N_ENT], S[:N_ENT]]); Y = torch.cat([torch.zeros(N_ENT), torch.ones(N_ENT)]).long()
    Xv = torch.cat([R[N_ENT:], S[N_ENT:]]); Yv = torch.cat([torch.zeros(len(R) - N_ENT), torch.ones(len(S) - N_ENT)]).long()
    torch.manual_seed(0); m = torchvision.models.mobilenet_v3_small(weights=None, num_classes=2).cuda()
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4); mejor = 0.5
    media = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda() * 255; desv = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda() * 255
    pre = lambda x: (x.cuda().float() - media) / desv
    for ep in range(12):
        m.train(); p = torch.randperm(len(X))
        for i in range(0, len(X) - 31, 32):
            b = p[i:i + 32]; x = pre(X[b]); x = torch.where(torch.rand(len(b), 1, 1, 1, device='cuda') < 0.5, x.flip(3), x)
            loss = F.cross_entropy(m(x), Y[b].cuda()); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): acc = np.mean([(m(pre(Xv[i:i + 100])).argmax(1).cpu() == Yv[i:i + 100]).float().mean().item() for i in range(0, len(Xv), 100)])
        mejor = max(mejor, acc)
    print(f'{nombre}: el detector acierta {mejor*100:.0f}% (50% = no distingue; 100% = se nota siempre)', flush=True)
for n in sys.argv[1:]: prueba(n)
