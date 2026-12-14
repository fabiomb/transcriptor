# Cambios

## [Sin publicar]

### Arreglos
- Parakeet no detectaba la GPU RTX y caía a la CPU: el plugin TensorRT RTX se registraba con un nombre
  distinto del que después se buscaba. También se silencian las advertencias de TensorRT RTX en la consola.

### Detalles
- El proyecto pasa a ser software libre bajo la licencia GPL 3.0 (`LICENSE`, incluida también en el ejecutable).
- «Acerca de» muestra el autor (Fabio Baccaglioni, https://www.fabio.com.ar) y la licencia.

## [0.4.0] - 2026-12-14

### Nuevo
- **Parakeet en GPU** con NVIDIA RTX serie 30 o posterior, mediante el plugin TensorRT RTX de ONNX Runtime.
  Se descarga aparte desde «Modelos y GPU» (unos 105 MB), así que el instalador no crece.
  No necesita los componentes CUDA de Whisper. La primera vez prepara el modelo para la GPU y lo guarda
  en caché para las siguientes. Si la GPU no es compatible o falla, Parakeet sigue en CPU.
- `transcribir.exe --descargar-acelerador` descarga el plugin desde la línea de comandos, y
  `--diagnostico` muestra si Parakeet puede usar la GPU.

### Detalles
- Pruebas unitarias (pytest) para la división en frases de Parakeet, el agrupado de tramos del VAD
  y los formatos TXT, SRT, VTT y JSON. Ver «Pruebas» en el README.

## [0.3.0] - 2026-12-13

Primera versión distribuible: no hace falta tener Python instalado.

### Nuevo
- **Motor NVIDIA Parakeet v3** (2025), vía onnx-asr. Reconoce 25 idiomas europeos, incluidos español
  e inglés, detecta el idioma solo y es muy rápido incluso en CPU. Ahora es el modelo recomendado
  y el que viene por defecto.
- Selector de modelos agrupado por motor. Las opciones que no aplican a Parakeet se deshabilitan
  y la app avisa si el idioma elegido no está entre los que reconoce.
- Parakeet procesa el audio en ventanas de hasta 20 s armadas con el VAD, para no partir frases,
  y divide los subtítulos en frases a partir de las marcas de tiempo por token.
- Instalador para Windows y versión portable en zip.
- `transcribir.exe --diagnostico` para revisar librerías, GPU y lectura de audio.

### Detalles
- La versión instalada guarda los modelos y la configuración en `%LOCALAPPDATA%\Transcriptor`.
  Al desinstalar, la app pregunta si borrarlos. La versión portable guarda todo en su propia carpeta.

## [0.2.0] - 2026-12-13

### Nuevo
- Aplicación gráfica (PySide6):
  - arrastrar y soltar archivos y carpetas;
  - avance en vivo, con velocidad y tiempo restante;
  - cancelación instantánea;
  - opciones avanzadas;
  - preferencias que se recuerdan entre sesiones.
- Gestor de modelos con descargas reanudables y cancelables, y descarga de los componentes
  CUDA (cuBLAS y cuDNN) para usar la GPU sin pip.
- La transcripción corre en un proceso aparte: si la GPU falla, el motor pasa solo a CPU.
- Salidas en TXT, SRT, VTT y JSON.

### Corregido
- Compatibilidad con PyAV 19 (`metadata_errors`).

## [0.1.0] - 2026-12-13

- Primera versión: script de línea de comandos con faster-whisper, descarga del modelo
  en la carpeta del proyecto y salida en TXT y SRT.
