# Custos

**Custos** (latín: guardián) encuentra las cuatro esquinas de cada hoja, o de un objeto rectangular, en una foto, también cuando hay varias hojas. Es la IA del [escáner de documentos](https://www.minicookies.net/herramientas/escanear-documento) de [Mini Cookies](https://www.minicookies.net): con esas esquinas el escáner endereza y recorta la hoja. Corre en el navegador: la foto no sale de la computadora. Cómo funciona y qué hacer cuando falla: [guía de Custos](https://www.minicookies.net/guias/custos-esquinas-de-documentos).

Versión en el sitio: **Custos Phone V4** (unos 4,0 MB; desde el 2026-12-14, reemplaza a Phone V3, que había reemplazado a Phone V2). Cuando la foto trae varias hojas, el escáner las ofrece como «Hoja 1», «Hoja 2»… y se pueden guardar cada una por separado, todas juntas en una página o solo la elegida; el paso «Recortar documento» de Flujos tiene la misma opción. El modelo está en [`modelo/custos-phone-v4.onnx`](modelo/custos-phone-v4.onnx) (4,0 MB, SHA-256 `e42a533a3425ae9ef5b43273c1638d3405d3e1709bbb1ba80eccdb40bdcb051b`), con los datos de autor y la licencia dentro del archivo (`metadata_props`); solo se puede usar dentro de las herramientas de minicookies.net.

## Cómo es
- **Arquitectura:** red tipo MobileNetV3-Small con un decodificador pequeño y tres cabezas, algo más de un millón de parámetros, sin pesos de terceros (Phone V3 se entrenó desde cero; Phone V4 parte de sus pesos).
- **Entrada:** la foto con un margen gris del 25 % por lado (por si una esquina quedó fuera del cuadro), reducida a 224 × 224.
- **Salida:** un tensor de 14 canales de 56 × 56: un mapa de centros (hoja suelta y hoja pegada sobre otra), los desplazamientos del centro a sus cuatro esquinas y cuatro mapas de esquinas que las afinan. La puntuación del centro es la confianza con la que el escáner decide si usa a Custos o a su motor clásico.
- **Resultados** (fotos que nunca se usaron para entrenar): una hoja, 196 fotos de documentos, coincidencia media con el recorte correcto de 0,914 y 87 % con 0,90 o más (Phone V3: 0,921 y 89 %; Phone V2: 0,909 y 81 %); 39 fotos de objetos, 0,944; varias hojas, 67 fotos con 159 hojas, halla el 71 % con un 84 % de acierto (Phone V3: 57 % y 77 %).
- **Sin hoja:** en 255 imágenes sin papel (fotos de animales, paisajes, edificios y objetos), Custos reconoce que no hay hoja en el 94 % de los casos y pierde menos del 2 % de las fotos con documento.

## Datos de entrenamiento
- Fotos privadas de documentos y páginas escaneadas de documentos privados, marcadas a mano (no se publican).
- 1.543 fotos de objetos rectangulares (pizarras, pantallas, pósters, rótulos, proyecciones y cuadros) y 501 fotos sin documento, de Wikimedia Commons (CC0, dominio público y CC BY) y de Open Images (CC BY 2.0), marcadas a mano y sin las que su fuente marca con personas.
- Fotos sintéticas de un generador propio (`ia/generador/`): páginas y objetos pegados sobre texturas CC0 de [ambientCG](https://ambientcg.com) y pinturas de dominio público (CC0) del Art Institute of Chicago, con perspectiva, luz, sombras y defectos de cámara simulados. Las licencias de las texturas y las pinturas están en `ia/generador/fondos*/FONDOS-LICENCIA.txt` y `ia/generador/pinturas/LICENCIAS.csv`.
- Phone V3 y V4 no usan material con licencia CC BY-SA; las fuentes y sus licencias están en los [créditos del sitio](https://www.minicookies.net/creditos). Phone V2 (ya retirada) sí usó fotos CC BY-SA.

## Qué hay aquí
- `ia/entrenar/entrenar.py`: la red, los datos y aumentos, el entrenamiento y la medición de Phone V2. El código de la versión con varias hojas (V3 y V4) aún no está aquí; se agregará más adelante.
- `ia/generador/`: los generadores de fotos sintéticas y los descargadores de texturas y pinturas.
- `ia/velocidad/exportar-onnx.py`: la exportación a ONNX (con el soft-argmax incluido) y una imagen sintética de control.
- Las rutas de los datos se leen de variables de entorno (`CUSTOS_DATOS`, `CUSTOS_DATASET`, `CUSTOS_PAGINAS`, `FOTOS_OBJETOS`). Las fotos no se publican, así que el entrenamiento no se puede repetir tal cual con este repositorio.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.3](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Custos** finds the four corners of each sheet of paper, or of a rectangular object, in a photo, also when there are several sheets; it powers the Mini Cookies document scanner, fully inside the browser. Version on the site: **Custos Phone V4** (since 2026-12-14, replaces Phone V3, which replaced Phone V2; the model is in [`modelo/custos-phone-v4.onnx`](modelo/custos-phone-v4.onnx), 4.0 MB, SHA-256 `e42a533a3425ae9ef5b43273c1638d3405d3e1709bbb1ba80eccdb40bdcb051b`, with the author data and the license inside the file in `metadata_props`; it may only be used inside the tools of minicookies.net). When a photo has several sheets, the scanner offers them as “Sheet 1”, “Sheet 2”… and each one can be saved separately, all together on one page or only the chosen one; the “Crop document” step of Flows has the same option.

- MobileNetV3-Small-style network with a small decoder and three heads, a little over one million parameters (Phone V3 trained from scratch, Phone V4 starting from its weights). Input: the photo with a 25 % gray margin, at 224 × 224; output: a 14-channel 56 × 56 tensor (a centre map for loose sheets and sheets stuck on another, offsets from the centre to its four corners, and four corner maps that refine them). The centre score is the confidence the scanner uses.
- Trained on private document photos (not published; some hand-marked, others marked automatically by earlier versions of our own where they agreed) and pages of private documents, 1,543 hand-marked photos of rectangular objects and 501 photos with no document (Wikimedia Commons CC0, public domain and CC BY, and Open Images CC BY 2.0, excluding those their source tags as showing people), and synthetic scenes (CC0 textures, public-domain paintings).
- Phone V3 and V4 use no CC BY-SA material (sources and licenses in the [site credits](https://www.minicookies.net/en/creditos)); the retired Phone V2 did.
- On photos never used for training: one sheet, 196 document photos, average overlap with the correct crop 0.914 (87 % at 0.90 or more; Phone V3: 0.921 and 89 %; Phone V2: 0.909 and 81 %); 39 object photos, 0.944; several sheets, 67 photos with 159 sheets, it finds 71 % with 84 % accuracy (Phone V3: 57 % and 77 %). On 255 images with no paper it recognizes there is no sheet 94 % of the time.
- License: [Mini Cookies Source Code and Models License 1.3](LICENSE.md) (source-available).
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
