"""Descarga texturas CC0 de ambientCG para usarlas de fondo en las fotos sintéticas.

Licencia: ambientCG publica todo bajo CC0 (https://ambientcg.com/ — sin atribución). Se guarda solo el mapa
de color (1K) y un registro (fondos/FONDOS-LICENCIA.txt) con el id, la página y la licencia de cada una.

Seguridad: los zip son datos ajenos; solo se extrae un archivo *_Color.jpg por zip, con tope de tamaño,
sin usar rutas del zip.

Uso:  py -I descargar-fondos.py [--por-consulta 8]
"""
import argparse, io, json, os, re, time, urllib.parse, urllib.request, zipfile

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(AQUI, 'fondos')
# Superficies donde se apoya un documento en una oficina, un carro, una casa o la calle.
CONSULTAS = ['wood', 'planks', 'fabric', 'leather', 'concrete', 'tiles', 'carpet', 'paper', 'marble', 'plaster',
             'cardboard', 'asphalt', 'metal plate', 'ground', 'wallpaper', 'rug']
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
    ap = argparse.ArgumentParser(); ap.add_argument('--por-consulta', type=int, default=8); a = ap.parse_args()
    os.makedirs(SALIDA, exist_ok=True)
    registro = os.path.join(SALIDA, 'FONDOS-LICENCIA.txt')
    ya = set(re.findall(r'^(\S+)\t', open(registro, encoding='utf-8').read(), re.M)) if os.path.exists(registro) else set()
    if not os.path.exists(registro):
        open(registro, 'w', encoding='utf-8').write('Texturas de fondo: ambientCG, licencia CC0 (dominio público). Sin atribución obligatoria.\n'
                                                    'Formato: id <TAB> página <TAB> licencia\n')
    nuevas = 0
    for q in CONSULTAS:
        url = f'https://ambientcg.com/api/v2/full_json?type=Material&q={urllib.parse.quote(q)}&limit={a.por_consulta}&sort=Popular&include=downloadData'
        datos = get(url)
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
                    nombre = next(n for n in zf.namelist() if n.endswith('_Color.jpg'))
                    info = zf.getinfo(nombre)
                    if info.file_size > TOPE_JPG: continue
                    open(os.path.join(SALIDA, aid + '.jpg'), 'wb').write(zf.read(nombre))
            except Exception:
                continue
            open(registro, 'a', encoding='utf-8').write(f'{aid}\thttps://ambientcg.com/a/{aid}\tCC0\n'); ya.add(aid); nuevas += 1
        print(q, '-> total', len(ya), flush=True)
    print('listo; nuevas:', nuevas, 'total:', len(ya))
