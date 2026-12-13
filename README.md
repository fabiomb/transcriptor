# Transcriptor 0.1

Transcribe audio **en su idioma original** con Whisper, de forma local y sin traducir.
El idioma se detecta automáticamente. Usa [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
con GPU NVIDIA si está disponible y CPU si no.

## Requisitos

- Windows 10/11
- Python 3.10, 3.11, 3.12 o 3.13 ([python.org](https://www.python.org/downloads/), recomendado 3.12)
- Conexión a internet solo para la instalación y la primera descarga del modelo (desde huggingface.co)

## Instalación

Hacé doble clic en **`instalar.bat`**. Este archivo:

1. crea un entorno virtual en `.venv\`;
2. instala las dependencias;
3. si detecta una GPU NVIDIA, instala las librerías CUDA (cuBLAS y cuDNN, alrededor de 1 GB);
4. descarga el modelo por defecto (`large-v3`, unos 3 GB) en `modelos\large-v3\`.

Variantes: `instalar.bat gpu` fuerza la instalación de las librerías de GPU y `instalar.bat cpu` las omite.

Si un modelo no está en `modelos\`, se descarga solo la primera vez que lo uses.

## Uso

**La forma más simple:** arrastrá uno o varios audios (o una carpeta) sobre `transcribir.bat`.
También podés hacer doble clic en el `.bat` y arrastrar el archivo a la ventana.

Los resultados quedan **al lado del audio**, con el mismo nombre:

- `audio.txt`: texto plano, separado en párrafos según las pausas
- `audio.srt`: subtítulos con marcas de tiempo

Desde la consola:

```bat
transcribir.bat "D:\audios\entrevista.mp3"
transcribir.bat D:\audios\*.mp3 -f txt,srt,json
transcribir.bat clase.m4a -i es --prompt "LearnDash, HestiaCP, Cloudflare"
transcribir.bat podcast.mp3 -m large-v3-turbo -o D:\transcripciones
```

## Opciones

| Opción | Descripción |
|---|---|
| `-m, --modelo` | Modelo: `large-v3` (por defecto, el más preciso), `large-v3-turbo` (mucho más rápido y casi igual de preciso), `medium`, `small`, etc. También acepta un repositorio de Hugging Face o una carpeta local. |
| `-i, --idioma` | Fija el idioma (`es`, `en`, `pt`...). Por defecto se detecta automáticamente. |
| `-f, --formatos` | `txt`, `srt`, `vtt`, `json` separados por coma. Por defecto: `txt,srt`. |
| `-o, --salida` | Carpeta de salida. Por defecto, la misma del audio. |
| `-d, --dispositivo` | `auto`, `cuda` o `cpu`. |
| `--prompt` | Contexto para mejorar nombres propios, siglas o jerga. |
| `--palabras` | Agrega marcas de tiempo por palabra en el `.json`. |
| `--sin-vad` | No filtra los silencios (útil si se pierden partes con volumen muy bajo). |
| `--sin-contexto` | Ayuda si el modelo empieza a repetir frases en bucle. |
| `--pausa-parrafo` | Segundos de silencio que inician un párrafo nuevo en el `.txt` (por defecto 2). |
| `--solo-descargar` | Solo descarga el modelo indicado y termina. |

Para descargar otro modelo de antemano: `transcribir.bat -m large-v3-turbo --solo-descargar`

## Estructura

```
transcriptor\
├── transcribir.py         lógica principal
├── transcribir.bat        lanzador (acepta arrastrar archivos)
├── instalar.bat           instalación y descarga del modelo
├── requirements.txt
├── requirements-gpu.txt   librerías CUDA para GPU NVIDIA
├── .venv\                 entorno virtual (lo crea instalar.bat)
└── modelos\               modelos descargados
```

## Notas

- **Velocidad:** con una GPU NVIDIA, `large-v3` procesa varias veces más rápido que el tiempo real.
  En CPU puede tardar más que la duración del audio; ahí conviene `-m large-v3-turbo`.
- Si la GPU falla durante una transcripción, el programa reintenta automáticamente en CPU.
- Lee mp3, wav, m4a, flac, ogg, opus, aac, wma y también el audio de mp4, mkv, webm, mov y avi.
  No hace falta instalar ffmpeg.
- La ventana queda abierta al terminar si el programa se abrió con doble clic o arrastrando un archivo.
  Para evitarlo desde PowerShell, definí `TRANSCRIPTOR_SIN_PAUSA=1`
  o llamá directamente a `.venv\Scripts\python.exe transcribir.py ...`.
