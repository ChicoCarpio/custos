"""Descarga texturas CC0 de ambientCG CON relieve (color + normales + rugosidad) para iluminarlas al generar.

Licencia: ambientCG publica todo bajo CC0 (https://ambientcg.com/). Guarda fondos2/<id>_c.jpg (color),
<id>_n.jpg (normales, convención OpenGL) y <id>_r.jpg (rugosidad), y fondos2/FONDOS-LICENCIA.txt.

Seguridad: los zip son datos ajenos; solo se extraen 3 archivos conocidos, con tope de tamaño, sin usar rutas del zip.

Uso:  py -I descargar-fondos2.py [--por-consulta 12]
"""
import argparse, io, json, os, re, time, urllib.parse, urllib.request, zipfile

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(AQUI, 'fondos2')
CONSULTAS = ['wood', 'planks', 'fabric', 'leather', 'concrete', 'tiles', 'carpet', 'marble', 'plaster', 'cardboard',
             'asphalt', 'ground', 'wallpaper', 'rug', 'paving', 'metal', 'plastic', 'laminate', 'rock', 'bricks']
SUFIJOS = {'_Color.jpg': '_c.jpg', '_NormalGL.jpg': '_n.jpg', '_Roughness.jpg': '_r.jpg'}
TOPE_ZIP = 40 * 1024 * 1024
TOPE_JPG = 25 * 1024 * 1024


def get(url, intentos=3):
    for k in range(intentos):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'MiniCookies-fondos/1.0'}), timeout=120) as r:
                return r.read(TOPE_ZIP + 1)
        except Exception:
            time.sleep(2 * (k + 1))
    return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--por-consulta', type=int, default=12); a = ap.parse_args()
    os.makedirs(SALIDA, exist_ok=True)
    registro = os.path.join(SALIDA, 'FONDOS-LICENCIA.txt')
    ya = set(re.findall(r'^(\S+)\t', open(registro, encoding='utf-8').read(), re.M)) if os.path.exists(registro) else set()
    if not os.path.exists(registro):
        open(registro, 'w', encoding='utf-8').write('Texturas de fondo (color, normales, rugosidad): ambientCG, licencia CC0 (dominio público).\n'
                                                    'Formato: id <TAB> página <TAB> licencia\n')
    for q in CONSULTAS:
        datos = get(f'https://ambientcg.com/api/v2/full_json?type=Material&q={urllib.parse.quote(q)}&limit={a.por_consulta}&sort=Popular&include=downloadData')
        if not datos: print('sin respuesta para', q); continue
        for it in json.loads(datos)['foundAssets']:
            aid = it['assetId']
            if aid in ya or not re.fullmatch(r'[A-Za-z0-9]+', aid): continue
            try:
                d = it['downloadFolders']['default']['downloadFiletypeCategories']['zip']['downloads']
                enlace = next(x['downloadLink'] for x in d if x['attribute'] == '1K-JPG')
            except Exception:
                continue
            z = get(enlace)
            if not z or len(z) > TOPE_ZIP: continue
            try:
                with zipfile.ZipFile(io.BytesIO(z)) as zf:
                    por_sufijo = {}
                    for n in zf.namelist():
                        for suf, dest in SUFIJOS.items():
                            if n.endswith(suf) and zf.getinfo(n).file_size <= TOPE_JPG: por_sufijo[dest] = n
                    if len(por_sufijo) < 3: continue   # hace falta color, normales y rugosidad
                    for dest, n in por_sufijo.items(): open(os.path.join(SALIDA, aid + dest), 'wb').write(zf.read(n))
            except Exception:
                continue
            open(registro, 'a', encoding='utf-8').write(f'{aid}\thttps://ambientcg.com/a/{aid}\tCC0\n'); ya.add(aid)
        print(q, '-> total', len(ya), flush=True)
    print('listo; total:', len(ya))
