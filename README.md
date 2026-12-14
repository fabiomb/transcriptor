# Transcriptor 0.4

Transcribe audio y video **en su idioma original**, de forma local y sin traducir.
El idioma se detecta automáticamente y el audio nunca sale de la computadora.
Tiene dos motores:

- **NVIDIA Parakeet v3** (2025), vía [onnx-asr](https://github.com/istupakov/onnx-asr). Reconoce 25 idiomas europeos,
  incluidos español e inglés, detecta el idioma solo y es muy rápido incluso en CPU. Con una NVIDIA RTX
  serie 30 o posterior puede usar la GPU.
- **OpenAI Whisper**, vía [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Reconoce 99 idiomas
  y usa GPU NVIDIA si hay una.

## Descarga

Bajá la última versión desde [Releases](https://github.com/fabiomb/transcriptor/releases):

- **`Transcriptor-X.Y.Z-setup.exe`** (recomendado): instalador para Windows 10/11. No requiere administrador.
- **`Transcriptor-X.Y.Z-windows-x64-portable.zip`**: descomprimí el zip y abrí `Transcriptor.exe`.

No hace falta tener Python instalado. El ejecutable no está firmado, así que Windows SmartScreen puede advertirlo:
«Más información» → «Ejecutar de todas formas».

## Instalación (desarrollo)

1. Instalá Python 3.10–3.13 desde [python.org](https://www.python.org/downloads/). Se recomienda la 3.12.
2. Hacé doble clic en **`instalar.bat`**. Crea `.venv\` e instala las dependencias. Si detecta una GPU NVIDIA,
   también instala las librerías CUDA.
3. Abrí la app con **`iniciar.bat`**.

La primera vez, entrá en **Modelos…** y descargá un modelo:

| Modelo | Tamaño | Cuándo usarlo |
|---|---|---|
| **Parakeet v3** ★ | ~670 MB | Recomendado para español, inglés y otros idiomas europeos. Rápido en CPU. |
| Parakeet v3 (precisión completa) | ~2,4 GB | Un poco más preciso que el int8, más pesado y lento. |
| **Whisper large-v3** | 3,0 GB | Idiomas no europeos o cuando hace falta vocabulario (prompt). |
| Whisper large-v3-turbo | 1,6 GB | Casi tan preciso como large-v3 y más rápido. |

Con Parakeet no se aplican el vocabulario, el beam size, el contexto ni la precisión de cálculo:
la app los deshabilita. Si fijás un idioma que no está entre sus 25, la app te avisa antes de empezar.

## Uso de la app

- **Agregar archivos:** arrastrá audios, videos o carpetas a la lista, o usá «Agregar archivos…» o «Carpeta…».
  En las carpetas se buscan audios también en las subcarpetas.
- **Opciones:** modelo, idioma (automático o fijo), CPU o GPU, formatos de salida (TXT, SRT, VTT, JSON)
  y lugar donde se guardan (junto a cada audio o en una carpeta).
- **Opciones avanzadas:**
  - vocabulario esperado (nombres propios, siglas);
  - precisión de cálculo;
  - beam size;
  - filtro de silencios;
  - contexto;
  - marcas de tiempo por palabra.
- **Transcribir:** el texto aparece en vivo. La app muestra el avance de cada archivo y del total,
  la velocidad y el tiempo restante. «Cancelar» frena la transcripción en el momento.
- Al terminar, elegí un archivo de la lista para ver su texto, copiarlo o abrir la carpeta del resultado.
- **Herramientas → Modelos y GPU:**
  - descargar y eliminar modelos (las descargas se pueden cancelar y retomar);
  - cambiar la carpeta de modelos;
  - descargar los componentes CUDA de NVIDIA (cuBLAS y cuDNN, unos 1,2 GB) para usar la GPU con Whisper;
  - descargar el acelerador TensorRT RTX (unos 105 MB) para usar la GPU con Parakeet (NVIDIA RTX serie 30
    o posterior).

Las opciones elegidas se recuerdan entre sesiones.

## Línea de comandos

Sigue disponible y usa el mismo núcleo:

```bat
transcribir.bat "D:\audios\entrevista.mp3"
transcribir.bat D:\audios\*.mp3 -f txt,srt,json -m parakeet-v3
transcribir.bat entrevista.mp3 -m large-v3-turbo
transcribir.bat clase.m4a -i es --prompt "LearnDash, HestiaCP"
transcribir.bat -m medium --solo-descargar
transcribir.bat --descargar-acelerador
```

`transcribir.bat --help` muestra todas las opciones.

## Dónde se guarda cada cosa

- **Versión instalada:** todo queda en `%LOCALAPPDATA%\Transcriptor`. Así los modelos sobreviven a las actualizaciones,
  y al desinstalar la app pregunta si borrarlos.
- **Versión portable y código fuente:** todo queda en la carpeta del programa, si permite escritura.

| Qué | Dónde |
|---|---|
| Modelos | `modelos\<nombre>\` (se puede cambiar desde la app) |
| Componentes GPU (Whisper) | `cuda\` |
| Acelerador GPU (Parakeet) | `gpu-parakeet\` |
| Preferencias | `config.json` |
| Registro de errores | `transcriptor.log` |

## Estructura del código

```
transcriptor_gui.py      punto de entrada de la app gráfica
transcribir.py           punto de entrada de la línea de comandos
app\
  motor.py               motores Whisper y Parakeet (en la GUI corren en un proceso aparte)
  descargas.py           descarga de modelos (Hugging Face) y CUDA (PyPI), con reanudación
  catalogo.py            modelos disponibles e idiomas
  salidas.py             escritura de TXT / SRT / VTT / JSON
  entorno.py             GPU, DLL de CUDA y compatibilidad con PyAV
  config.py, rutas.py    preferencias y ubicaciones
  archivos.py            reconocimiento de archivos de audio y video
  gui\                   interfaz (PySide6)
tests\                   pruebas unitarias (pytest)
```

La transcripción corre en un **proceso separado**. Así, cancelar es instantáneo (incluso mientras carga
el modelo) y, si una librería de GPU falla, la app no se cierra: muestra el error y
se puede reintentar en CPU. Si la GPU falla a mitad de un archivo, el motor pasa solo a CPU.

### Detalles de Parakeet

- El VAD Silero de faster-whisper detecta los tramos de voz, y los tramos consecutivos se agrupan en ventanas
  de hasta 20 s, para no partir frases en pausas breves. Después, cada ventana se separa en frases con las marcas
  de tiempo por token. Así los subtítulos quedan
  en frases y no en bloques largos.
- En CPU suele ir varias veces más rápido que el tiempo real.
- En GPU usa el plugin [TensorRT RTX](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI) de ONNX Runtime, que solo
  funciona con NVIDIA RTX serie 30 o posterior. Se descarga aparte desde **Modelos y GPU** (unos 105 MB, se
  instala en `gpu-parakeet\`) y trae su propio runtime, así que no necesita cuBLAS ni cuDNN. El instalador
  no crece. La primera vez prepara el modelo para la GPU (puede tardar unos minutos) y lo guarda en caché.
  Con una GPU más vieja, o si algo falla, Parakeet sigue en CPU.
- En GPU conviene «Parakeet v3 (precisión completa)»: la versión int8 está pensada para CPU.
- Parakeet no informa qué idioma detectó, así que la app no lo muestra.

## Pruebas

Las pruebas unitarias (pytest) cubren la división en frases de Parakeet y los formatos de salida
(TXT, SRT, VTT y JSON). No necesitan modelos ni GPU:

```
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Compilar el ejecutable

Localmente, después de `instalar.bat`:

```bat
build.bat
```

Genera `dist\Transcriptor\` con `Transcriptor.exe` (la app) y `transcribir.exe` (la línea de comandos).
Si [Inno Setup 6](https://jrsoftware.org/isinfo.php) está instalado, también genera el instalador en `dist\`.

Archivos del empaquetado:

| Archivo | Qué hace |
|---|---|
| `transcriptor.spec` | Configuración de PyInstaller: dos ejecutables, datos de faster-whisper y onnx-asr, ícono e información de versión. |
| `installer\transcriptor.iss` | Instalador de Inno Setup. |
| `tools\generar_icono.py` | Genera `assets\transcriptor.ico`. |
| `tools\notas_release.py` | Arma las notas del release a partir de `CHANGELOG.md`. |

## Publicar un release

El workflow `.github/workflows/release.yml` corre en Windows (GitHub Actions). Compila, prueba el ejecutable
y, si se disparó con un tag, publica el release. Las pruebas son:

- el diagnóstico;
- Whisper tiny y Parakeet v3 desde la línea de comandos, con un audio real;
- la app gráfica en modo autoprueba.

Para publicar una versión:

1. Actualizá `VERSION` en `app/__init__.py` y agregá la sección correspondiente en `CHANGELOG.md`.
2. Hacé commit y creá el tag: `git tag v0.4.0 && git push origin main v0.4.0`.
3. El workflow publica el release con `Transcriptor-0.4.0-setup.exe` y el zip portable.

Para probar el build sin publicar nada, corré el workflow a mano (Actions → «Build y release» → *Run workflow*).
Los paquetes quedan como artefactos.

## Licencia

Creado por Fabio Baccaglioni ([fabio.com.ar](https://www.fabio.com.ar)).

Transcriptor es software libre: podés redistribuirlo y modificarlo bajo los términos de la
[Licencia Pública General de GNU, versión 3](LICENSE) (GPL-3.0), publicada por la Free Software Foundation.
Se distribuye sin ninguna garantía. Los modelos y las librerías de terceros (Parakeet, Whisper, ONNX Runtime,
el acelerador TensorRT RTX de NVIDIA, etc.) tienen sus propias licencias.
