# Custos

**Custos** (latín: guardián) encuentra las cuatro esquinas de una hoja, o de un objeto rectangular, en una foto. Es la IA del [escáner de documentos](https://www.minicookies.net/herramientas/escanear-documento) de [Mini Cookies](https://www.minicookies.net): con esas esquinas el escáner endereza y recorta la hoja. Corre en el navegador: la foto no sale de la computadora. Cómo funciona y qué hacer cuando falla: [guía de Custos](https://www.minicookies.net/guias/custos-esquinas-de-documentos).

Versión en el sitio: **Custos Phone V2** (unos 3,9 MB). El archivo del modelo no está en este repositorio por ahora; se usa desde el escáner del sitio.

## Cómo es
- **Arquitectura:** red tipo MobileNetV3-Small con un decodificador pequeño, 980.148 parámetros, entrenada desde cero, sin pesos de terceros.
- **Entrada:** la foto con un margen gris del 25 % por lado (por si una esquina quedó fuera del cuadro), reducida a 224 × 224.
- **Salida:** 4 mapas de calor; cada esquina es el promedio de las posiciones pesadas por su calor (soft-argmax), y lo desparramado del calor es la «duda» del modelo, que el escáner usa para decidir si confía en él o en su motor clásico.
- **Sin hoja:** en fotos sin papel (una mesa, una pared), Custos reconoce que no hay hoja en el 96,8 % de los casos.

## Datos de entrenamiento
- Fotos y documentos privados, marcados a mano (no se publican).
- Fotos de objetos rectangulares (pizarras, pantallas, pósters, rótulos, proyecciones y cuadros) de Wikimedia Commons y Open Images, marcadas a mano.
- Fotos sintéticas de un generador propio (`ia/generador/`): páginas y objetos pegados sobre texturas CC0 de [ambientCG](https://ambientcg.com) y pinturas de dominio público (CC0) del Art Institute of Chicago, con perspectiva, luz, sombras y defectos de cámara simulados. Las licencias de las texturas y las pinturas están en `ia/generador/fondos*/FONDOS-LICENCIA.txt` y `ia/generador/pinturas/LICENCIAS.csv`.
- La versión publicada usó además material con licencia CC BY-SA, que figura en los [créditos del sitio](https://www.minicookies.net/creditos); la próxima se entrena sin él.

## Qué hay aquí
- `ia/entrenar/entrenar.py`: la red, los datos y aumentos, el entrenamiento y la medición.
- `ia/generador/`: los generadores de fotos sintéticas y los descargadores de texturas y pinturas.
- `ia/velocidad/exportar-onnx.py`: la exportación a ONNX (con el soft-argmax incluido) y una imagen sintética de control.
- Las rutas de los datos se leen de variables de entorno (`CUSTOS_DATOS`, `CUSTOS_DATASET`, `CUSTOS_PAGINAS`, `FOTOS_OBJETOS`). Las fotos no se publican, así que el entrenamiento no se puede repetir tal cual con este repositorio.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.2](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Custos** finds the four corners of a sheet of paper, or of a rectangular object, in a photo; it powers the Mini Cookies document scanner, fully inside the browser. Version on the site: **Custos Phone V2** (the model file is not in this repository for now).

- MobileNetV3-Small-style network with a small decoder, 980,148 parameters, trained from scratch. Input: the photo with a 25 % gray margin, at 224 × 224; output: 4 heatmaps (soft-argmax), whose spread is the model's uncertainty.
- Trained on private photos and documents, hand-marked (not published), hand-marked photos of rectangular objects and synthetic photos (CC0 textures, public-domain paintings).
- The published version also used CC BY-SA material, listed in the [site credits](https://www.minicookies.net/en/creditos); the next one is trained without it.
- In photos without paper it recognizes that there is no sheet 96.8 % of the time.
- License: [Mini Cookies Source Code and Models License 1.2](LICENSE.md) (source-available).
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
