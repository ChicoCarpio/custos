# Custos

**Custos** (latín: guardián) encuentra las cuatro esquinas de cada hoja, o de un objeto rectangular, en una foto, también cuando hay varias hojas. Es la IA del [escáner de documentos](https://www.minicookies.net/herramientas/escanear-documento) de [Mini Cookies](https://www.minicookies.net): con esas esquinas el escáner endereza y recorta la hoja. Corre en el navegador: la foto no sale de la computadora. Cómo funciona y qué hacer cuando falla: [guía de Custos](https://www.minicookies.net/guias/custos-esquinas-de-documentos).

Versión en el sitio: **Custos Phone V4** (unos 4,0 MB). Cuando la foto trae varias hojas, el escáner las ofrece como «Hoja 1», «Hoja 2»…, todas marcadas: se puede quitar o sumar cada una, y las marcadas se guardan por separado o todas juntas en una página; el paso «Recortar documento» de Flujos guarda solo la hoja principal, cada una por separado o todas juntas. Con la foto ya tomada, el escáner vuelve a mirar las hojas dudosas de cerca y, con «Esfuerzo alto» (activado por defecto), revisa también la foto por partes; en el video en vivo mira cada cuadro una sola vez. El modelo está en [`modelo/custos-phone-v4.onnx`](modelo/custos-phone-v4.onnx) (4,0 MB, SHA-256 `c68b5c417d8f4da3ceb0ed57e40dc3f5d7be8afaa7742fc76670319908c7a97f`), con los datos de autor y la licencia dentro del archivo (`metadata_props`); solo se puede usar dentro de las herramientas de minicookies.net.

## Cómo es
- **Arquitectura:** red tipo MobileNetV3-Small con un decodificador pequeño y tres cabezas, algo más de un millón de parámetros, sin pesos de terceros (Phone V3 se entrenó desde cero; Phone V4 parte de sus pesos).
- **Entrada:** la foto con un margen gris del 25 % por lado (por si una esquina quedó fuera del cuadro), reducida a 224 × 224.
- **Salida:** un tensor de 14 canales de 56 × 56: un mapa de centros (hoja suelta y hoja pegada sobre otra), los desplazamientos del centro a sus cuatro esquinas y cuatro mapas de esquinas que las afinan. La puntuación del centro es la confianza con la que el escáner decide si usa a Custos o a su motor clásico.
- **Resultados** (fotos que nunca se usaron para entrenar): una hoja, 196 fotos de documentos, coincidencia media con el recorte correcto de 0,914 y 87 % con 0,90 o más (Phone V3: 0,921 y 89 %); 39 fotos de objetos, 0,944.
- **Varias hojas** (67 fotos con 159 hojas), medido con la lógica del escáner, que acepta una hoja desde 0,9 de puntuación: mirando la foto una sola vez halla el 43 % de las hojas con un 84 % de acierto; confirmando de cerca las dudosas, el 62 % con 88 %; y con «Esfuerzo alto» (además, nueve recortes de la mitad del tamaño), el 65 % con 89 %. En 14 fotos de validación con varias hojas: 38 %, 65 % y 68 %, con 96 % de acierto.
- **Sin hoja:** en 250 imágenes sin papel (fotos de animales, paisajes, edificios y objetos), el escáner no inventa ninguna hoja en el 93 % de los casos con «Esfuerzo alto», y pierde menos del 2 % de las fotos con documento.

## Datos de entrenamiento
- Fotos privadas de documentos y páginas escaneadas de documentos privados (no se publican): unas marcadas a mano y otras marcadas automáticamente por versiones propias de Custos, solo donde coincidían.
- 1.543 fotos de objetos rectangulares (pizarras, pantallas, pósters, rótulos, proyecciones y cuadros) y 501 fotos sin documento, de Wikimedia Commons (CC0, dominio público y CC BY) y de Open Images (CC BY 2.0), marcadas a mano.
- Fotos sintéticas de un generador propio (`ia/generador/`): páginas y objetos pegados sobre texturas CC0 de [ambientCG](https://ambientcg.com) y pinturas de dominio público (CC0) del Art Institute of Chicago, con perspectiva, luz, sombras y defectos de cámara simulados. Las licencias de las texturas y las pinturas están en `ia/generador/fondos*/FONDOS-LICENCIA.txt` y `ia/generador/pinturas/LICENCIAS.csv`.
- Las fuentes y sus licencias están en los [créditos del sitio](https://www.minicookies.net/creditos).

## Qué hay aquí
- `modelo/custos-phone-v4.onnx`: el modelo publicado.
- La búsqueda en la foto capturada (`Custos.buscarHojas`: vista completa, confirmación de las hojas dudosas y recortes de «Esfuerzo alto») está en `assets/js/custos.js` del repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home).
- `ia/generador/`: los generadores de fotos sintéticas y los descargadores de texturas y pinturas. La ruta de las páginas se lee de la variable de entorno `CUSTOS_PAGINAS`.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.3](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Custos** finds the four corners of each sheet of paper, or of a rectangular object, in a photo, also when there are several sheets; it powers the Mini Cookies document scanner, fully inside the browser. Version on the site: **Custos Phone V4** (the model is in [`modelo/custos-phone-v4.onnx`](modelo/custos-phone-v4.onnx), 4.0 MB, SHA-256 `c68b5c417d8f4da3ceb0ed57e40dc3f5d7be8afaa7742fc76670319908c7a97f`, with the author data and the license inside the file in `metadata_props`; it may only be used inside the tools of minicookies.net). When a photo has several sheets, the scanner offers them as “Sheet 1”, “Sheet 2”…, all marked: each one can be removed or added back, and the marked ones are saved separately or all together on one page; the “Crop document” step of Flows keeps only the main sheet, each one separately, or all together. With the photo already taken, the scanner looks again up close at doubtful sheets and, with “High effort” (on by default), also checks the photo in parts; on the live video it looks at each frame once. The photo search (`Custos.buscarHojas`) is in `assets/js/custos.js` of the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository.

- MobileNetV3-Small-style network with a small decoder and three heads, a little over one million parameters (Phone V3 trained from scratch, Phone V4 starting from its weights). Input: the photo with a 25 % gray margin, at 224 × 224; output: a 14-channel 56 × 56 tensor (a centre map for loose sheets and sheets stuck on another, offsets from the centre to its four corners, and four corner maps that refine them). The centre score is the confidence the scanner uses.
- Trained on private document photos (not published; some hand-marked, others marked automatically by earlier versions of our own where they agreed) and pages of private documents, 1,543 hand-marked photos of rectangular objects and 501 photos with no document (Wikimedia Commons CC0, public domain and CC BY, and Open Images CC BY 2.0), and synthetic scenes (CC0 textures, public-domain paintings).
- Sources and licenses are in the [site credits](https://www.minicookies.net/en/creditos).
- On photos never used for training: one sheet, 196 document photos, average overlap with the correct crop 0.914 (87 % at 0.90 or more; Phone V3: 0.921 and 89 %); 39 object photos, 0.944; several sheets (67 photos with 159 sheets), measured with the scanner's logic, which accepts a sheet from a score of 0.9: looking at the photo once it finds 43 % of the sheets with 84 % accuracy; confirming doubtful ones up close, 62 % with 88 %; and with “High effort” (also nine crops of half the size), 65 % with 89 %. On 14 validation photos with several sheets: 38 %, 65 % and 68 %, with 96 % accuracy. On 250 images with no paper the scanner invents no sheet 93 % of the time with “High effort”.
- License: [Mini Cookies Source Code and Models License 1.3](LICENSE.md) (source-available).
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
