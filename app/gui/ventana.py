"""Ventana principal."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QByteArray, QThread, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSpinBox, QSplitter, QStatusBar, QToolButton, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from .. import NOMBRE_APP, VERSION, catalogo, descargas, entorno, rutas, salidas
from ..config import Config
from ..motor import Trabajo
from .estilo import COLOR_ACENTO, COLOR_AVISO, COLOR_ERROR, COLOR_OK, icono_app
from .modelos_dialogo import DialogoModelos
from .trabajos import ProcesoTranscripcion
from ..archivos import expandir_rutas
from .widgets import ListaArchivos

PRECISIONES = [
    ("auto", "Automática (recomendada)"),
    ("float32", "Máxima (float32, más lenta)"),
    ("float16", "float16 (solo GPU)"),
    ("int8_float16", "int8_float16 (GPU, menos memoria)"),
    ("int8", "int8 (más rápida, menos memoria)"),
]
NOMBRES_DISPOSITIVO = {
    "cpu": "CPU", "cuda": "GPU (CUDA)", "tensorrt-rtx": "GPU (TensorRT RTX)", "directml": "GPU (DirectML)",
}

DISPOSITIVOS = [
    ("auto", "Automático (GPU si está disponible)"),
    ("cuda", "GPU NVIDIA"),
    ("cpu", "CPU"),
]
ROL_ESTADO = Qt.UserRole + 1


@dataclass
class Archivo:
    ruta: Path
    item: QTreeWidgetItem
    estado: str = "pendiente"           # pendiente | en_cola | procesando | listo | error | cancelado
    segmentos: list = field(default_factory=list)
    idioma: str = ""
    probabilidad: float = 0.0
    duracion: float = 0.0
    salidas: list = field(default_factory=list)
    error: str = ""
    progreso: float = 0.0


class HiloDeteccionGPU(QThread):
    listo = Signal(dict)

    def run(self):
        info = {"gpus": 0, "nombre": None, "libs": False, "libs_pip": False}
        try:
            info["libs"] = entorno.registrar_dlls_cuda(rutas.carpeta_cuda())
            info["libs_pip"] = any((d / entorno.DLL_CUDNN).exists() for d in entorno._carpetas_nvidia_pip())
            info["gpus"] = entorno.contar_gpus()
            if info["gpus"]:
                info["nombre"] = entorno.nombre_gpu()
        except Exception:
            pass
        self.listo.emit(info)


class VentanaPrincipal(QMainWindow):
    def __init__(self, config: Config, archivos_iniciales: list[str] | None = None):
        super().__init__()
        self.config = config
        self.archivos: list[Archivo] = []
        self.en_trabajo: list[Archivo] = []
        self.vista: Archivo | None = None
        self.info_gpu: dict = {"gpus": 0, "nombre": None, "libs": False, "libs_pip": False}
        self._t_archivo = 0.0
        self._indice_actual = -1
        self._fin_anterior_vista: float | None = None

        self.proceso = ProcesoTranscripcion(self)
        self.proceso.mensaje.connect(self._on_mensaje)
        self.proceso.terminado.connect(self._on_terminado)

        self.setWindowTitle(NOMBRE_APP)
        self.setWindowIcon(icono_app())
        self.setAcceptDrops(True)
        self._construir_menu()
        self._construir_ui()
        for w in (self.txt_prompt, self.spn_beam, self.chk_contexto, self.cmb_precision):
            w.setProperty("tip_original", w.toolTip())
        self._cargar_opciones()
        self._poblar_modelos()
        self._actualizar_botones()

        if config.geometria:
            self.restoreGeometry(QByteArray.fromBase64(config.geometria.encode()))
        else:
            self.resize(1180, 760)

        if archivos_iniciales:
            self._agregar_rutas(archivos_iniciales)

        self._hilo_gpu = HiloDeteccionGPU(self)
        self._hilo_gpu.listo.connect(self._on_gpu_detectada)
        QTimer.singleShot(150, self._hilo_gpu.start)

    # ================================================================== #
    # Construcción
    # ================================================================== #
    def _construir_menu(self) -> None:
        m_archivo = self.menuBar().addMenu("&Archivo")
        a = QAction("Agregar archivos…", self, shortcut=QKeySequence.Open, triggered=self._elegir_archivos)
        m_archivo.addAction(a)
        m_archivo.addAction(QAction("Agregar carpeta…", self, triggered=self._elegir_carpeta))
        m_archivo.addSeparator()
        m_archivo.addAction(QAction("Salir", self, shortcut=QKeySequence.Quit, triggered=self.close))

        m_herr = self.menuBar().addMenu("&Herramientas")
        m_herr.addAction(QAction("Modelos y GPU…", self, triggered=lambda: self._abrir_modelos()))
        m_herr.addAction(QAction("Abrir carpeta de datos", self, triggered=lambda: self._abrir_url(rutas.carpeta_datos())))

        m_ayuda = self.menuBar().addMenu("A&yuda")
        m_ayuda.addAction(QAction(f"Acerca de {NOMBRE_APP}", self, triggered=self._acerca_de))

    def _construir_ui(self) -> None:
        divisor = QSplitter(Qt.Horizontal)
        divisor.setChildrenCollapsible(False)
        divisor.addWidget(self._panel_izquierdo())
        divisor.addWidget(self._panel_derecho())
        divisor.setStretchFactor(0, 0)
        divisor.setStretchFactor(1, 1)
        divisor.setSizes([470, 710])
        self.setCentralWidget(divisor)

        barra = QStatusBar()
        self.lbl_gpu = QLabel("Detectando GPU…")
        self.lbl_motor = QLabel("")
        barra.addWidget(self.lbl_gpu, 1)
        barra.addPermanentWidget(self.lbl_motor)
        self.setStatusBar(barra)

    def _panel_izquierdo(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setContentsMargins(8, 8, 4, 8)

        # --- Archivos ---------------------------------------------------
        g_arch = QGroupBox("Archivos")
        va = QVBoxLayout(g_arch)
        self.lista = ListaArchivos()
        self.lista.rutasSoltadas.connect(self._agregar_rutas)
        self.lista.itemSelectionChanged.connect(self._on_seleccion)
        va.addWidget(self.lista, 1)
        fila = QHBoxLayout()
        self.btn_agregar = QPushButton("Agregar archivos…")
        self.btn_agregar.clicked.connect(self._elegir_archivos)
        self.btn_carpeta = QPushButton("Carpeta…")
        self.btn_carpeta.clicked.connect(self._elegir_carpeta)
        self.btn_quitar = QPushButton("Quitar")
        self.btn_quitar.clicked.connect(self._quitar_seleccionados)
        self.btn_limpiar = QPushButton("Limpiar")
        self.btn_limpiar.clicked.connect(self._limpiar)
        for b in (self.btn_agregar, self.btn_carpeta, self.btn_quitar, self.btn_limpiar):
            fila.addWidget(b)
        va.addLayout(fila)
        accion_quitar = QAction(self.lista, shortcut=QKeySequence.Delete, triggered=self._quitar_seleccionados)
        accion_quitar.setShortcutContext(Qt.WidgetShortcut)
        self.lista.addAction(accion_quitar)
        v.addWidget(g_arch, 1)

        # --- Opciones ---------------------------------------------------
        self.g_opciones = QGroupBox("Opciones")
        f = QFormLayout(self.g_opciones)
        f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        fila_m = QHBoxLayout()
        self.cmb_modelo = QComboBox()
        self.cmb_modelo.setMinimumContentsLength(14)
        self.btn_modelos = QPushButton("Modelos…")
        self.btn_modelos.clicked.connect(lambda: self._abrir_modelos())
        fila_m.addWidget(self.cmb_modelo, 1)
        fila_m.addWidget(self.btn_modelos)
        f.addRow("Modelo:", fila_m)
        self.lbl_modelo_info = QLabel("")
        self.lbl_modelo_info.setObjectName("tenue")
        self.lbl_modelo_info.setWordWrap(True)
        f.addRow("", self.lbl_modelo_info)
        self.cmb_modelo.currentIndexChanged.connect(self._on_modelo_cambiado)

        self.cmb_idioma = QComboBox()
        self.cmb_idioma.addItem("Detectar automáticamente", "")
        for codigo, nombre in catalogo.idiomas_ordenados():
            self.cmb_idioma.addItem(f"{nombre} ({codigo})", codigo)
        self.cmb_idioma.setMaxVisibleItems(20)
        f.addRow("Idioma:", self.cmb_idioma)

        self.cmb_dispositivo = QComboBox()
        for clave, texto in DISPOSITIVOS:
            self.cmb_dispositivo.addItem(texto, clave)
        f.addRow("Procesar con:", self.cmb_dispositivo)

        fila_f = QHBoxLayout()
        self.chk_formatos = {}
        for fmt, tip in (("txt", "Texto plano"), ("srt", "Subtítulos SRT"),
                         ("vtt", "Subtítulos WebVTT"), ("json", "Datos completos con tiempos")):
            chk = QCheckBox(fmt.upper())
            chk.setToolTip(tip)
            self.chk_formatos[fmt] = chk
            fila_f.addWidget(chk)
        fila_f.addStretch(1)
        f.addRow("Guardar como:", fila_f)

        fila_s = QHBoxLayout()
        self.cmb_salida = QComboBox()
        self.cmb_salida.addItem("Junto a cada audio", "junto")
        self.cmb_salida.addItem("En una carpeta…", "carpeta")
        self.cmb_salida.currentIndexChanged.connect(self._on_salida_cambiada)
        fila_s.addWidget(self.cmb_salida, 1)
        f.addRow("Guardar en:", fila_s)
        fila_c = QHBoxLayout()
        self.txt_salida = QLineEdit()
        self.txt_salida.setReadOnly(True)
        self.txt_salida.setPlaceholderText("Elegí una carpeta")
        self.btn_salida = QPushButton("Elegir…")
        self.btn_salida.clicked.connect(self._elegir_salida)
        fila_c.addWidget(self.txt_salida, 1)
        fila_c.addWidget(self.btn_salida)
        self.w_salida = QWidget()
        self.w_salida.setLayout(fila_c)
        fila_c.setContentsMargins(0, 0, 0, 0)
        f.addRow("", self.w_salida)

        # --- Avanzado ---------------------------------------------------
        self.btn_avanzado = QToolButton()
        self.btn_avanzado.setText("Opciones avanzadas")
        self.btn_avanzado.setCheckable(True)
        self.btn_avanzado.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn_avanzado.setArrowType(Qt.RightArrow)
        self.btn_avanzado.setAutoRaise(True)
        self.btn_avanzado.toggled.connect(self._toggle_avanzado)
        f.addRow(self.btn_avanzado)

        self.w_avanzado = QFrame()
        fa = QFormLayout(self.w_avanzado)
        fa.setContentsMargins(12, 0, 0, 0)
        self.txt_prompt = QLineEdit()
        self.txt_prompt.setPlaceholderText("Nombres propios, siglas o jerga (opcional)")
        self.txt_prompt.setToolTip("Ayuda al modelo a escribir bien términos poco comunes.\n"
                                   "Ej.: «Garchford, LearnDash, HestiaCP».")
        fa.addRow("Vocabulario:", self.txt_prompt)
        self.cmb_precision = QComboBox()
        for clave, texto in PRECISIONES:
            self.cmb_precision.addItem(texto, clave)
        fa.addRow("Precisión de cálculo:", self.cmb_precision)
        self.spn_beam = QSpinBox()
        self.spn_beam.setRange(1, 10)
        self.spn_beam.setToolTip("Hipótesis que evalúa el modelo en paralelo. Más = algo más preciso y lento.")
        fa.addRow("Beam size:", self.spn_beam)
        self.spn_pausa = QDoubleSpinBox()
        self.spn_pausa.setRange(0.5, 30)
        self.spn_pausa.setSingleStep(0.5)
        self.spn_pausa.setDecimals(1)
        self.spn_pausa.setSuffix(" s")
        self.spn_pausa.setToolTip("Silencio a partir del cual el .txt empieza un párrafo nuevo.")
        fa.addRow("Pausa para párrafo:", self.spn_pausa)
        self.chk_vad = QCheckBox("Saltear silencios (VAD)")
        self.chk_vad.setToolTip("Evita texto inventado en silencios. Desactivalo si se pierden partes con volumen muy bajo.")
        self.chk_contexto = QCheckBox("Usar el texto anterior como contexto")
        self.chk_contexto.setToolTip("Mejora la coherencia. Desactivalo si aparecen frases repetidas en bucle.")
        self.chk_palabras = QCheckBox("Marcas de tiempo por palabra (en el JSON)")
        fa.addRow(self.chk_vad)
        fa.addRow(self.chk_contexto)
        fa.addRow(self.chk_palabras)
        self.w_avanzado.setVisible(False)
        f.addRow(self.w_avanzado)

        v.addWidget(self.g_opciones)
        return panel

    def _panel_derecho(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setContentsMargins(4, 8, 8, 8)

        cab = QHBoxLayout()
        self.lbl_titulo = QLabel("Transcripción")
        self.lbl_titulo.setObjectName("titulo")
        self.lbl_info = QLabel("")
        self.lbl_info.setObjectName("tenue")
        self.chk_tiempos = QCheckBox("Mostrar tiempos")
        self.chk_tiempos.toggled.connect(lambda _: self._mostrar(self.vista))
        cab.addWidget(self.lbl_titulo)
        cab.addWidget(self.lbl_info, 1)
        cab.addWidget(self.chk_tiempos)
        v.addLayout(cab)

        self.texto = QPlainTextEdit()
        self.texto.setReadOnly(True)
        self.texto.setAcceptDrops(False)
        self.texto.setPlaceholderText("Acá vas a ver el texto a medida que se transcribe.")
        fuente = self.texto.font()
        fuente.setPointSizeF(fuente.pointSizeF() * 1.1)
        self.texto.setFont(fuente)
        v.addWidget(self.texto, 1)

        # --- progreso ---------------------------------------------------
        self.lbl_estado = QLabel("Listo para transcribir.")
        v.addWidget(self.lbl_estado)
        self.barra_archivo = QProgressBar()
        self.barra_archivo.setRange(0, 1000)
        self.barra_archivo.setFormat("%p%")
        self.barra_archivo.setValue(0)
        v.addWidget(self.barra_archivo)
        self.barra_total = QProgressBar()
        self.barra_total.setRange(0, 1000)
        self.barra_total.setFormat("Total: %p%")
        self.barra_total.setVisible(False)
        v.addWidget(self.barra_total)

        botones = QHBoxLayout()
        self.btn_transcribir = QPushButton("Transcribir")
        self.btn_transcribir.setObjectName("principal")
        self.btn_transcribir.setMinimumHeight(34)
        self.btn_transcribir.clicked.connect(self._iniciar)
        self.btn_cancelar = QPushButton("Cancelar")
        self.btn_cancelar.setMinimumHeight(34)
        self.btn_cancelar.clicked.connect(self._cancelar)
        self.btn_copiar = QPushButton("Copiar texto")
        self.btn_copiar.clicked.connect(self._copiar)
        self.btn_abrir = QPushButton("Abrir carpeta")
        self.btn_abrir.clicked.connect(self._abrir_carpeta_resultado)
        botones.addWidget(self.btn_transcribir)
        botones.addWidget(self.btn_cancelar)
        botones.addStretch(1)
        botones.addWidget(self.btn_copiar)
        botones.addWidget(self.btn_abrir)
        v.addLayout(botones)
        return panel

    # ================================================================== #
    # Opciones <-> config
    # ================================================================== #
    @staticmethod
    def _seleccionar(combo: QComboBox, dato) -> None:
        i = combo.findData(dato)
        combo.setCurrentIndex(i if i >= 0 else 0)

    def _cargar_opciones(self) -> None:
        c = self.config
        self._seleccionar(self.cmb_idioma, c.idioma)
        self._seleccionar(self.cmb_dispositivo, c.dispositivo)
        self._seleccionar(self.cmb_precision, c.precision)
        for fmt, chk in self.chk_formatos.items():
            chk.setChecked(fmt in c.formatos)
        self._seleccionar(self.cmb_salida, c.salida_modo)
        self.txt_salida.setText(c.salida_carpeta)
        self.txt_prompt.setText(c.prompt)
        self.spn_beam.setValue(c.beam)
        self.spn_pausa.setValue(c.pausa_parrafo)
        self.chk_vad.setChecked(c.vad)
        self.chk_contexto.setChecked(c.contexto)
        self.chk_palabras.setChecked(c.palabras)
        self.chk_tiempos.setChecked(c.mostrar_tiempos)
        self._on_salida_cambiada()

    def _leer_opciones(self) -> None:
        c = self.config
        if self.cmb_modelo.currentData():
            c.modelo = self.cmb_modelo.currentData()
        c.idioma = self.cmb_idioma.currentData() or ""
        c.dispositivo = self.cmb_dispositivo.currentData()
        c.precision = self.cmb_precision.currentData()
        c.formatos = [f for f, chk in self.chk_formatos.items() if chk.isChecked()]
        c.salida_modo = self.cmb_salida.currentData()
        c.salida_carpeta = self.txt_salida.text()
        c.prompt = self.txt_prompt.text().strip()
        c.beam = self.spn_beam.value()
        c.pausa_parrafo = self.spn_pausa.value()
        c.vad = self.chk_vad.isChecked()
        c.contexto = self.chk_contexto.isChecked()
        c.palabras = self.chk_palabras.isChecked()
        c.mostrar_tiempos = self.chk_tiempos.isChecked()

    def _poblar_modelos(self) -> None:
        raiz = self.config.carpeta_modelos_efectiva()
        actual = self.cmb_modelo.currentData() or self.config.modelo
        actual = catalogo.ALIAS.get(actual, actual)
        self.cmb_modelo.blockSignals(True)
        self.cmb_modelo.clear()
        primero_instalado = None
        grupos = [
            ("NVIDIA Parakeet", [m.clave for m in catalogo.CATALOGO if m.motor == catalogo.MOTOR_PARAKEET]),
            ("OpenAI Whisper", [m.clave for m in catalogo.CATALOGO if m.motor == catalogo.MOTOR_WHISPER]
             + catalogo.modelos_extra(raiz)),
        ]
        for titulo, claves in grupos:
            if self.cmb_modelo.count():
                self.cmb_modelo.insertSeparator(self.cmb_modelo.count())
            self.cmb_modelo.addItem(titulo, None)
            cab = self.cmb_modelo.model().item(self.cmb_modelo.count() - 1)
            cab.setEnabled(False)
            fuente = cab.font()
            fuente.setBold(True)
            cab.setFont(fuente)
            for clave in claves:
                info = catalogo.obtener(clave)
                instalado = catalogo.esta_instalado(clave, raiz)
                nombre = info.nombre_visible if info else clave
                texto = nombre if instalado else f"{nombre}  (sin descargar, {info.tamano_texto if info else '?'})"
                self.cmb_modelo.addItem("   " + texto, clave)
                i = self.cmb_modelo.count() - 1
                if not instalado:
                    self.cmb_modelo.setItemData(i, QColor("gray"), Qt.ForegroundRole)
                elif primero_instalado is None:
                    primero_instalado = clave
        destino = actual if self.cmb_modelo.findData(actual) >= 0 else (primero_instalado or "parakeet-v3")
        if not catalogo.esta_instalado(destino, raiz) and primero_instalado and \
                not catalogo.esta_instalado(self.config.modelo, raiz):
            destino = primero_instalado
        self._seleccionar(self.cmb_modelo, destino)
        self.cmb_modelo.blockSignals(False)
        self._on_modelo_cambiado()

    def _on_modelo_cambiado(self) -> None:
        clave = self.cmb_modelo.currentData()
        info = catalogo.obtener(clave) if clave else None
        es_parakeet = bool(info and info.motor == catalogo.MOTOR_PARAKEET)
        if es_parakeet:
            self.lbl_modelo_info.setText("25 idiomas europeos (español, inglés, portugués, francés…) · "
                                         "detecta el idioma solo · muy rápido en CPU")
        elif info:
            self.lbl_modelo_info.setText("99 idiomas · admite vocabulario y opciones de decodificación")
        else:
            self.lbl_modelo_info.setText("Modelo Whisper agregado manualmente")
        motivo = "No aplica a los modelos Parakeet." if es_parakeet else ""
        for w in (self.txt_prompt, self.spn_beam, self.chk_contexto, self.cmb_precision):
            w.setEnabled(not es_parakeet)
            w.setToolTip(motivo or w.property("tip_original") or "")

    # ================================================================== #
    # Archivos
    # ================================================================== #
    def _agregar_rutas(self, rutas_txt: list[str]) -> None:
        existentes = {str(a.ruta).lower() for a in self.archivos}
        nuevos = 0
        for ruta in expandir_rutas(rutas_txt):
            clave = str(ruta.resolve()).lower()
            if clave in existentes:
                continue
            existentes.add(clave)
            item = QTreeWidgetItem([ruta.name, ""])
            item.setToolTip(0, str(ruta))
            arch = Archivo(ruta=ruta.resolve(), item=item)
            self.lista.addTopLevelItem(item)
            self.archivos.append(arch)
            self._pintar_estado(arch)
            nuevos += 1
        if rutas_txt and not nuevos:
            self.statusBar().showMessage("No se agregaron archivos nuevos (ya estaban o no son audio/video).", 5000)
        elif nuevos:
            self.config.ultima_carpeta = str(Path(rutas_txt[-1]).parent if Path(rutas_txt[-1]).is_file()
                                             else rutas_txt[-1])
            if self.vista is None and self.archivos:
                self.lista.setCurrentItem(self.archivos[-nuevos].item)
        self._actualizar_botones()

    def _elegir_archivos(self) -> None:
        filtro = "Audio y video (*.mp3 *.wav *.m4a *.flac *.ogg *.opus *.aac *.wma *.mp4 *.mkv *.webm *.mov *.avi);;Todos los archivos (*)"
        rutas_sel, _ = QFileDialog.getOpenFileNames(self, "Agregar archivos", self.config.ultima_carpeta, filtro)
        if rutas_sel:
            self._agregar_rutas(rutas_sel)

    def _elegir_carpeta(self) -> None:
        carpeta = QFileDialog.getExistingDirectory(self, "Agregar carpeta", self.config.ultima_carpeta)
        if carpeta:
            self._agregar_rutas([carpeta])

    def _quitar_seleccionados(self) -> None:
        if self.proceso.activo:
            return
        for item in self.lista.selectedItems():
            arch = self._archivo_de_item(item)
            if arch:
                self.archivos.remove(arch)
                if self.vista is arch:
                    self.vista = None
            self.lista.takeTopLevelItem(self.lista.indexOfTopLevelItem(item))
        if self.vista is None:
            self._mostrar(None)
        self._actualizar_botones()

    def _limpiar(self) -> None:
        if self.proceso.activo:
            return
        self.archivos.clear()
        self.lista.clear()
        self.vista = None
        self._mostrar(None)
        self._actualizar_botones()

    def _archivo_de_item(self, item) -> Archivo | None:
        return next((a for a in self.archivos if a.item is item), None)

    def _pintar_estado(self, a: Archivo) -> None:
        textos = {
            "pendiente": ("Pendiente", None),
            "en_cola": ("En cola", None),
            "procesando": (f"Transcribiendo {a.progreso:.0%}", COLOR_ACENTO),
            "listo": ("Listo", COLOR_OK),
            "error": ("Error", COLOR_ERROR),
            "cancelado": ("Cancelado", COLOR_AVISO),
        }
        texto, color = textos[a.estado]
        a.item.setText(1, texto)
        a.item.setForeground(1, QColor(color) if color else self.lista.palette().text())
        if a.estado == "error":
            a.item.setToolTip(1, a.error)

    # ================================================================== #
    # Vista del resultado
    # ================================================================== #
    def _on_seleccion(self) -> None:
        items = self.lista.selectedItems()
        if len(items) == 1:
            self._mostrar(self._archivo_de_item(items[0]))
        self._actualizar_botones()

    def _mostrar(self, a: Archivo | None) -> None:
        self.vista = a
        if a is None:
            self.lbl_titulo.setText("Transcripción")
            self.lbl_info.setText("")
            self.texto.clear()
            return
        self.lbl_titulo.setText(a.ruta.name)
        self._actualizar_info(a)
        if a.estado == "error":
            self.texto.setPlainText(f"No se pudo transcribir este archivo:\n\n{a.error}")
            return
        if not a.segmentos:
            self.texto.clear()
            return
        if self.chk_tiempos.isChecked():
            self.texto.setPlainText(salidas.texto_con_tiempos(a.segmentos).rstrip("\n"))
        else:
            self.texto.setPlainText(salidas.texto_plano(a.segmentos, self.spn_pausa.value()).rstrip("\n"))
        self._fin_anterior_vista = a.segmentos[-1].fin
        self.texto.moveCursor(QTextCursor.End)

    def _actualizar_info(self, a: Archivo) -> None:
        partes = []
        if a.idioma:
            partes.append(f"{catalogo.nombre_idioma(a.idioma)} ({a.probabilidad:.0%})")
        if a.duracion:
            partes.append(salidas.marca_corta(a.duracion))
        self.lbl_info.setText("  ·  ".join(partes))

    def _agregar_a_vista(self, a: Archivo, seg: salidas.Segmento) -> None:
        if not seg.texto:
            return
        sb = self.texto.verticalScrollBar()
        al_final = sb.value() >= sb.maximum() - 4
        if self.chk_tiempos.isChecked():
            self.texto.appendPlainText(f"[{salidas.marca_corta(seg.inicio)}] {seg.texto}")
        else:
            nuevo_parrafo = (self._fin_anterior_vista is None or
                             seg.inicio - self._fin_anterior_vista >= self.spn_pausa.value())
            if self._fin_anterior_vista is None:
                self.texto.appendPlainText(seg.texto)
            elif nuevo_parrafo:
                self.texto.appendPlainText("")
                self.texto.appendPlainText(seg.texto)
            else:
                cursor = self.texto.textCursor()
                cursor.movePosition(QTextCursor.End)
                cursor.insertText(" " + seg.texto)
        self._fin_anterior_vista = seg.fin
        if al_final:
            sb.setValue(sb.maximum())

    # ================================================================== #
    # Transcripción
    # ================================================================== #
    def _iniciar(self) -> None:
        if self.proceso.activo:
            return
        self._leer_opciones()
        c = self.config
        if not self.archivos:
            QMessageBox.information(self, NOMBRE_APP, "Agregá al menos un archivo de audio o video.")
            return
        if not c.formatos:
            QMessageBox.information(self, NOMBRE_APP, "Elegí al menos un formato de salida.")
            return
        if c.salida_modo == "carpeta" and not c.salida_carpeta:
            self._elegir_salida()
            if not self.txt_salida.text():
                return
            c.salida_carpeta = self.txt_salida.text()

        raiz = c.carpeta_modelos_efectiva()
        info_modelo = catalogo.obtener(c.modelo)
        if info_modelo and not info_modelo.soporta_idioma(c.idioma):
            QMessageBox.warning(
                self, "Idioma no soportado",
                f"{info_modelo.nombre_visible} no reconoce {catalogo.nombre_idioma(c.idioma)}.\n\n"
                "Elegí un modelo Whisper o dejá el idioma en «Detectar automáticamente».")
            return
        if not catalogo.esta_instalado(c.modelo, raiz):
            info = catalogo.obtener(c.modelo)
            tam = f" ({info.tamano_texto})" if info else ""
            r = QMessageBox.question(self, "Modelo sin descargar",
                                     f"El modelo «{c.modelo}» todavía no está descargado{tam}.\n"
                                     "¿Querés descargarlo ahora?")
            if r == QMessageBox.Yes:
                self._abrir_modelos(descargar=c.modelo)
                if catalogo.esta_instalado(c.modelo, raiz):
                    self._iniciar()
            return

        pendientes = [a for a in self.archivos if a.estado != "listo"]
        if not pendientes:
            r = QMessageBox.question(self, NOMBRE_APP, "Todos los archivos ya están transcriptos. "
                                     "¿Volver a transcribirlos?")
            if r != QMessageBox.Yes:
                return
            pendientes = list(self.archivos)

        c.guardar()
        for a in pendientes:
            a.estado, a.segmentos, a.salidas, a.error, a.progreso = "en_cola", [], [], "", 0.0
            a.idioma, a.duracion = "", 0.0
            self._pintar_estado(a)
        self.en_trabajo = pendientes
        self._indice_actual = -1

        trabajo = Trabajo(
            archivos=[str(a.ruta) for a in pendientes],
            carpeta_modelo=str(catalogo.carpeta_de(c.modelo, raiz)),
            nombre_modelo=c.modelo,
            motor=info_modelo.motor if info_modelo else catalogo.MOTOR_WHISPER,
            cuantizacion=info_modelo.cuantizacion if info_modelo else "",
            dispositivo=c.dispositivo,
            precision=c.precision,
            idioma=c.idioma,
            formatos=list(c.formatos),
            carpeta_salida=c.salida_carpeta if c.salida_modo == "carpeta" else "",
            prompt=c.prompt,
            beam=c.beam,
            vad=c.vad,
            contexto=c.contexto,
            palabras=c.palabras,
            pausa_parrafo=c.pausa_parrafo,
            carpeta_cuda=str(rutas.carpeta_cuda()),
            carpeta_gpu_parakeet=str(rutas.carpeta_gpu_parakeet()),
        )
        self.barra_total.setVisible(len(pendientes) > 1)
        self.barra_total.setValue(0)
        self.barra_archivo.setRange(0, 0)   # indeterminada mientras carga el modelo
        self.lbl_estado.setText("Iniciando…")
        self.lbl_motor.setText("")
        self.proceso.iniciar(trabajo)
        self._actualizar_botones()

    def _cancelar(self) -> None:
        if self.proceso.activo:
            self.lbl_estado.setText("Cancelando…")
            self.proceso.cancelar()

    def _on_mensaje(self, tipo: str, d: dict) -> None:
        if tipo == "estado":
            self.lbl_estado.setText(d["texto"])
        elif tipo == "aviso":
            self.statusBar().showMessage(d["texto"], 15000)
        elif tipo == "modelo":
            info_m = catalogo.obtener(self.config.modelo)
            nombre = info_m.nombre_visible if info_m else self.config.modelo
            dispositivo = NOMBRES_DISPOSITIVO.get(d["dispositivo"], d["dispositivo"].upper())
            self.lbl_motor.setText(f"{nombre} · {dispositivo} · {d['precision']}")
        elif tipo == "archivo_inicio":
            a = self.en_trabajo[d["indice"]]
            self._indice_actual = d["indice"]
            a.estado, a.segmentos, a.progreso = "procesando", [], 0.0
            self._pintar_estado(a)
            self._t_archivo = time.time()
            self.barra_archivo.setRange(0, 0)
            self.lbl_estado.setText(f"Leyendo audio: {a.ruta.name}…")
            # Seguir al archivo en curso si el usuario estaba mirando el anterior o nada.
            if self.vista is None or self.vista in self.en_trabajo:
                self.lista.setCurrentItem(a.item)
                self._mostrar(a)
            if self.vista is a:
                self.texto.clear()
                self._fin_anterior_vista = None
        elif tipo == "info":
            a = self.en_trabajo[d["indice"]]
            a.idioma, a.probabilidad, a.duracion = d["idioma"], d["probabilidad"], d["duracion"]
            self.barra_archivo.setRange(0, 1000)
            self.barra_archivo.setValue(0)
            if self.vista is a:
                self._actualizar_info(a)
            self._actualizar_progreso(a, 0.0, 0.0)
        elif tipo == "segmento":
            a = self.en_trabajo[d["indice"]]
            seg = salidas.Segmento(d["inicio"], d["fin"], d["texto"])
            a.segmentos.append(seg)
            if self.vista is a:
                self._agregar_a_vista(a, seg)
            self._actualizar_progreso(a, d["fin"], d.get("transcurrido", 0.0))
        elif tipo == "archivo_fin":
            a = self.en_trabajo[d["indice"]]
            a.estado, a.salidas, a.progreso = "listo", d["salidas"], 1.0
            self._pintar_estado(a)
            a.item.setToolTip(1, "Guardado en:\n" + "\n".join(d["salidas"]))
            velocidad = d["duracion"] / d["segundos"] if d["segundos"] else 0
            self.statusBar().showMessage(
                f"{a.ruta.name}: listo en {salidas.marca_corta(d['segundos'])} ({velocidad:.1f}× tiempo real).", 10000)
            self._actualizar_total(d["indice"] + 1, 0.0)
        elif tipo == "archivo_error":
            a = self.en_trabajo[d["indice"]]
            a.estado, a.error = "error", d["mensaje"]
            self._pintar_estado(a)
            if self.vista is a:
                self._mostrar(a)
            self._actualizar_total(d["indice"] + 1, 0.0)
        elif tipo == "fatal":
            self._registrar_error(d.get("detalle") or d.get("mensaje", ""))

        if tipo in ("archivo_fin", "archivo_error"):
            self._actualizar_botones()

    def _actualizar_progreso(self, a: Archivo, fin: float, transcurrido: float) -> None:
        frac = min(fin / a.duracion, 1.0) if a.duracion else 0.0
        a.progreso = frac
        self.barra_archivo.setValue(int(frac * 1000))
        self._pintar_estado(a)
        texto = f"Transcribiendo {a.ruta.name}"
        if len(self.en_trabajo) > 1:
            texto += f" ({self._indice_actual + 1} de {len(self.en_trabajo)})"
        if fin > 0 and transcurrido > 0:
            velocidad = fin / transcurrido
            restante = (a.duracion - fin) / velocidad if velocidad > 0 else 0
            texto += f" · {salidas.marca_corta(fin)} de {salidas.marca_corta(a.duracion)}"
            texto += f" · {velocidad:.1f}× tiempo real · quedan ~{salidas.marca_corta(restante)}"
        self.lbl_estado.setText(texto)
        self._actualizar_total(self._indice_actual, frac)

    def _actualizar_total(self, completos: int, frac: float) -> None:
        n = len(self.en_trabajo) or 1
        self.barra_total.setValue(int((completos + frac) / n * 1000))

    def _on_terminado(self, ok: bool, motivo: str) -> None:
        self.barra_archivo.setRange(0, 1000)
        listos = sum(a.estado == "listo" for a in self.en_trabajo)
        errores = sum(a.estado == "error" for a in self.en_trabajo)
        for a in self.en_trabajo:
            if a.estado in ("en_cola", "procesando"):
                a.estado = "cancelado" if motivo == "cancelado" else "error"
                if a.estado == "error":
                    a.error = motivo
                self._pintar_estado(a)

        if ok:
            self.barra_archivo.setValue(1000)
            self.barra_total.setValue(1000)
            if errores:
                self.lbl_estado.setText(f"Terminado: {listos} listo(s), {errores} con error.")
            else:
                self.lbl_estado.setText("Transcripción terminada." if listos == 1
                                        else f"Terminado: {listos} archivos transcriptos.")
            QApplication.alert(self)
        elif motivo == "cancelado":
            self.barra_archivo.setValue(0)
            self.lbl_estado.setText("Transcripción cancelada.")
        else:
            self.barra_archivo.setValue(0)
            self.lbl_estado.setText("La transcripción se detuvo por un error.")
            QMessageBox.critical(self, "Error", motivo)
        if self.vista is not None:
            self._mostrar(self.vista)
        self._actualizar_botones()

    def _registrar_error(self, detalle: str) -> None:
        try:
            with open(rutas.archivo_log(), "a", encoding="utf-8") as f:
                f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{detalle}\n")
        except OSError:
            pass

    # ================================================================== #
    # Acciones varias
    # ================================================================== #
    def _actualizar_botones(self) -> None:
        ocupado = self.proceso.activo
        self.btn_transcribir.setEnabled(not ocupado and bool(self.archivos))
        self.btn_cancelar.setEnabled(ocupado)
        for w in (self.btn_quitar, self.btn_limpiar, self.g_opciones):
            w.setEnabled(not ocupado)
        self.btn_quitar.setEnabled(not ocupado and bool(self.lista.selectedItems()))
        self.btn_limpiar.setEnabled(not ocupado and bool(self.archivos))
        tiene_texto = self.vista is not None and bool(self.vista.segmentos)
        self.btn_copiar.setEnabled(tiene_texto)
        self.btn_abrir.setEnabled(self.vista is not None and bool(self.vista.salidas))
        if not ocupado:
            pendientes = sum(a.estado != "listo" for a in self.archivos)
            self.btn_transcribir.setText(f"Transcribir ({pendientes})" if pendientes > 1 else "Transcribir")

    def _toggle_avanzado(self, visible: bool) -> None:
        self.w_avanzado.setVisible(visible)
        self.btn_avanzado.setArrowType(Qt.DownArrow if visible else Qt.RightArrow)

    def _on_salida_cambiada(self) -> None:
        self.w_salida.setVisible(self.cmb_salida.currentData() == "carpeta")

    def _elegir_salida(self) -> None:
        carpeta = QFileDialog.getExistingDirectory(self, "Carpeta de salida",
                                                   self.txt_salida.text() or self.config.ultima_carpeta)
        if carpeta:
            self.txt_salida.setText(carpeta)

    def _copiar(self) -> None:
        if self.vista and self.vista.segmentos:
            QApplication.clipboard().setText(self.texto.toPlainText())
            self.statusBar().showMessage("Texto copiado al portapapeles.", 3000)

    def _abrir_carpeta_resultado(self) -> None:
        if self.vista and self.vista.salidas:
            self._abrir_url(Path(self.vista.salidas[0]).parent)

    @staticmethod
    def _abrir_url(carpeta: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(carpeta)))

    def _abrir_modelos(self, descargar: str | None = None) -> None:
        dlg = DialogoModelos(self.config, self.info_gpu, self, descargar_al_abrir=descargar)
        dlg.modelosCambiados.connect(self._poblar_modelos)
        dlg.exec()
        self._poblar_modelos()
        # Volver a detectar componentes GPU por si se descargaron.
        self.info_gpu["libs"] = entorno.registrar_dlls_cuda(rutas.carpeta_cuda())
        self._on_gpu_detectada(self.info_gpu)

    def _on_gpu_detectada(self, info: dict) -> None:
        self.info_gpu = info
        if info.get("gpus"):
            nombre = info.get("nombre") or "GPU NVIDIA"
            parakeet = descargas.gpu_parakeet_instalado(rutas.carpeta_gpu_parakeet())
            if info.get("libs") and parakeet:
                self.lbl_gpu.setText(f"GPU: {nombre} · lista para usar")
            elif info.get("libs"):
                self.lbl_gpu.setText(f"GPU: {nombre} · lista para Whisper; Parakeet en GPU: "
                                     "Herramientas → Modelos y GPU")
            elif parakeet:
                self.lbl_gpu.setText(f"GPU: {nombre} · lista para Parakeet; Whisper necesita los "
                                     "componentes CUDA (Herramientas → Modelos y GPU)")
            else:
                self.lbl_gpu.setText(f"GPU: {nombre} · faltan componentes (Herramientas → Modelos y GPU)")
        else:
            self.lbl_gpu.setText("Sin GPU NVIDIA: se usa la CPU")

    def _acerca_de(self) -> None:
        QMessageBox.about(
            self, f"Acerca de {NOMBRE_APP}",
            f"<b>{NOMBRE_APP}</b> {VERSION}<br><br>"
            "Transcripción local de audio con NVIDIA Parakeet y OpenAI Whisper.<br>"
            "El audio no sale de tu computadora.<br><br>"
            "Creado por Fabio Baccaglioni "
            "<a href='https://www.fabio.com.ar'>https://www.fabio.com.ar</a><br>"
            "Software libre bajo la licencia GPL 3.0.",
        )

    # ================================================================== #
    # Ventana
    # ================================================================== #
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        rutas_txt = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if rutas_txt:
            self._agregar_rutas(rutas_txt)

    def closeEvent(self, e):
        if self.proceso.activo:
            r = QMessageBox.question(self, NOMBRE_APP, "Hay una transcripción en curso. ¿Cancelarla y salir?")
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.proceso.cancelar()
        self._leer_opciones()
        self.config.geometria = bytes(self.saveGeometry().toBase64()).decode()
        self.config.guardar()
        if self._hilo_gpu.isRunning():
            self._hilo_gpu.wait(3000)
        super().closeEvent(e)
