"""Descarga pinturas de DOMINIO PÚBLICO (CC0) del Art Institute of Chicago para las sintéticas de objetos.

Solo obras con is_public_domain = true (el museo las publica con licencia CC0). Guarda cada imagen a ~843 px de ancho
en pinturas/ y un registro de licencia (pinturas/LICENCIAS.csv: id, título, artista, URL). No envía nada nuestro.
API: https://api.artic.edu/docs/  ·  Imágenes: IIIF https://www.artic.edu/iiif/2/<image_id>/full/843,/0/default.jpg

Uso:  py -I descargar-pinturas.py [cantidad=1200]
"""
import csv, json, os, sys, time, urllib.request, urllib.parse

AQUI = os.path.dirname(os.path.abspath(__file__))
SAL = os.path.join(AQUI, 'pinturas'); os.makedirs(SAL, exist_ok=True)
CANT = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
CAB = {'User-Agent': 'MiniCookies-investigacion-escaner/1.0', 'AIC-User-Agent': 'MiniCookies-investigacion-escaner/1.0'}
REG = os.path.join(SAL, 'LICENCIAS.csv')


def pedir(url, intentos=4):
    for k in range(intentos):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=CAB), timeout=60) as r: return r.read()
        except Exception as e:
            if k == intentos - 1: raise
            time.sleep(3 * (k + 1))


hechas = set()
if os.path.exists(REG):
    hechas = {f['id'] for f in csv.DictReader(open(REG, encoding='utf-8'))}
nuevo = not os.path.exists(REG)
reg = open(REG, 'a', newline='', encoding='utf-8'); w = csv.writer(reg)
if nuevo: w.writerow(['id', 'titulo', 'artista', 'tipo', 'licencia', 'url_obra', 'archivo'])

consulta = {'query': {'bool': {'must': [{'term': {'is_public_domain': True}}, {'exists': {'field': 'image_id'}}],
                               'should': [{'match': {'artwork_type_title': 'Painting'}}, {'match': {'artwork_type_title': 'Print'}},
                                          {'match': {'artwork_type_title': 'Poster'}}], 'minimum_should_match': 1}},
            'fields': ['id', 'title', 'artist_title', 'artwork_type_title', 'image_id'], 'limit': 100}
pagina, n = 1, len(hechas)
while n < CANT and pagina <= 100:
    url = 'https://api.artic.edu/api/v1/artworks/search?params=' + urllib.parse.quote(json.dumps({**consulta, 'page': pagina}))
    try: datos = json.loads(pedir(url))['data']
    except Exception as e:   # el buscador del museo no pasa de ~1.000 resultados por consulta (403 en la página 11)
        print('el buscador no da más resultados:', e); break
    if not datos: break
    for o in datos:
        if n >= CANT: break
        if str(o['id']) in hechas or not o.get('image_id'): continue
        archivo = f"aic-{o['id']}.jpg"
        try:
            img = pedir(f"https://www.artic.edu/iiif/2/{o['image_id']}/full/843,/0/default.jpg")
        except Exception as e:
            print('sin imagen', o['id'], e); continue
        open(os.path.join(SAL, archivo), 'wb').write(img)
        w.writerow([o['id'], o.get('title', ''), o.get('artist_title', ''), o.get('artwork_type_title', ''), 'CC0 (dominio público, Art Institute of Chicago)',
                    f"https://www.artic.edu/artworks/{o['id']}", archivo]); reg.flush()
        n += 1; time.sleep(0.4)
        if n % 50 == 0: print(n, 'descargadas', flush=True)
    pagina += 1
print('listo:', n, 'en', SAL)
