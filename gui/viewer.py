# -*- coding: utf-8 -*-
"""Multi-channel waveform viewer for the quick-check GUI.

Shows **every detected `amp-A-00X.dat` channel** (one row each) before any
staging, in the notebook's panel order: REST state strip (top), EEG spectrogram,
then one envelope row per channel. The overview uses a 1 Hz min/max envelope;
zooming to <= ``RAW_SPAN_S`` seconds switches the visible channels to real
1 kHz samples read through a memmap, so memory does not grow with recording
length.

The spectrogram, colour map and state shading follow ``staging_plot.py`` (the
same code the notebook figures use): 2 s Welch window / 0.5 s hop, 0.5-20 Hz,
log10 power and the notebook's p2-p98 colour scale, and
NREM/REM shading on EEG rows / Wake shading on EMG rows.

The ``TimeAxis`` and the chunked spectrogram recipe are adapted from
``rest_ft/src/annotate_gui.py`` (TimeAxis lines 65-102,
``_attach_time_axis`` lines 603-617); keep them in sync if that tool's axis
convention changes.
"""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets
from scipy import signal

from staging_plot import SPEC_CMAP, SPEC_FMAX

STATE_RGB = {1: (220, 38, 127), 2: (100, 143, 255), 3: (255, 176, 0),
             4: (150, 150, 150), 0: (225, 225, 225)}
# Notebook panel shading: EEG rows get NREM + REM, EMG rows get Wake.
SHADE_RGBA = {
    "eeg": {2: (100, 143, 255, 31), 3: (255, 176, 0, 38)},
    "emg": {1: (220, 38, 127, 31)},
}
RAW_SPAN_S = 60.0
SCREEN_CHOICES = [60, 120, 240, 300, 600, 1200, 1800]
CHANNEL_COLORS = {"eeg": "#2E6FBF", "emg": "#C55A11"}
SPEC_POS = [0.0, 0.25, 0.5, 0.75, 1.0]


def spec_color_map():
    """pyqtgraph ColorMap built from the notebook's SPEC_CMAP control points."""
    rgb = [tuple(int(v * 255) for v in SPEC_CMAP(p)[:3]) for p in SPEC_POS]
    return pg.ColorMap(SPEC_POS, rgb)


class TimeAxis(pg.AxisItem):
    """Bottom axis in seconds, displayed as s / min / h (from annotate_gui)."""

    UNIT_SPACING = {
        "s": None,
        "min": [60, 120, 300, 600, 900, 1200, 1800, 3600],
        "h": [600, 900, 1200, 1800, 3600, 7200, 10800, 21600, 43200],
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unit = "s"

    def set_unit(self, unit):
        self.unit = unit
        self.picture = None
        self.update()

    def tickSpacing(self, minVal, maxVal, size):
        ladder = self.UNIT_SPACING.get(self.unit)
        if ladder is None:
            return super().tickSpacing(minVal, maxVal, size)
        span = abs(maxVal - minVal)
        target = span / max(size, 1) * 90
        spacing = next((c for c in ladder if c >= target), ladder[-1])
        return [(float(spacing), 0.0)]

    def tickStrings(self, values, scale, spacing):
        if self.unit == "min":
            return [f"{v / 60:g}" for v in values]
        if self.unit == "h":
            return [f"{int(v // 3600)}:{int((v % 3600) // 60):02d}" for v in values]
        return [f"{v:g}" for v in values]


def spectrogram(npy_path, fs=1000, chunk_s=600, fmin=0.5, fmax=SPEC_FMAX, log=None):
    """Notebook-identical spectrogram of one cache file: returns (arr, freqs, times).

    ``arr`` is [freq, time] log10 power over 0.5-20 Hz, using the same
    ``signal.welch`` frames as ``staging_plot.fig_data`` (2 s window, 0.5 s
    hop, Hann, constant detrend). Frames are computed in 600 s blocks; frames
    are independent, so this only bounds peak memory.
    """
    x = np.load(npy_path, mmap_mode="r")
    nwin, hop = 2 * fs, fs // 2
    n = len(x)
    nframes = (n - nwin) // hop + 1
    if nframes <= 0:
        return np.zeros((0, 0), np.float32), np.zeros(0), np.zeros(0)
    frames = np.arange(nframes) * hop
    per_chunk = max(1, int(chunk_s * fs) // hop)
    cols, freqs = [], None
    for f0 in range(0, nframes, per_chunk):
        f1 = min(f0 + per_chunk, nframes)
        idx = frames[f0:f1, None] + np.arange(nwin)[None, :]
        seg = np.asarray(x[idx], dtype=np.float32)
        f, pxx = signal.welch(seg, fs=fs, nperseg=nwin, axis=1)
        if freqs is None:
            band = (f >= fmin) & (f <= fmax)
            freqs = f[band]
        cols.append(np.log10(pxx[:, band].T))
    if not cols:
        return np.zeros((0, 0), np.float32), np.zeros(0), np.zeros(0)
    times = (frames + nwin / 2.0) / fs
    return np.concatenate(cols, axis=1), freqs, times


def envelopes(caches, fs=1000):
    """`{label: (lo, hi)}` 1 Hz min/max envelopes for all channels."""
    out = {}
    for label, path in caches.items():
        x = np.load(path)
        n = len(x) // fs
        blk = np.asarray(x[: n * fs], dtype=np.float32).reshape(n, fs)
        out[label] = (blk.min(1), blk.max(1))
    return out


class ChannelViewer(QtWidgets.QWidget):
    """State strip + spectrogram + stacked per-channel envelope plots."""

    all_spectra_toggled = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.channels = []
        self.caches = {}
        self.rows = {}
        self.env = {}
        self.duration = 0.0
        self.spec_items = {}
        self.spec_label = None
        self.time_axis = None
        self._axis_plot = None
        self._state_img = None
        self._state_vec = None
        self._state_t0 = 0.0
        self.cursor_lines = []

        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Screen"))
        self.screen_combo = QtWidgets.QComboBox()
        for s in SCREEN_CHOICES:
            self.screen_combo.addItem(f"{s} s ({s // 60} min)" if s >= 120 else f"{s} s", s)
        self.screen_combo.setCurrentIndex(SCREEN_CHOICES.index(600))
        self.screen_combo.currentIndexChanged.connect(self.apply_screen)
        bar.addWidget(self.screen_combo)
        bar.addWidget(QtWidgets.QLabel("Time axis"))
        self.unit_combo = QtWidgets.QComboBox()
        self.unit_combo.addItems(["s", "min", "h"])
        self.unit_combo.setCurrentText("min")
        self.unit_combo.currentTextChanged.connect(self.set_unit)
        bar.addWidget(self.unit_combo)
        self.all_spec_cb = QtWidgets.QCheckBox("All spectra")
        self.all_spec_cb.setToolTip("Compute spectra for every channel in the background (by default only the current EEG candidate)")
        self.all_spec_cb.toggled.connect(self.all_spectra_toggled.emit)
        bar.addWidget(self.all_spec_cb)
        self.hint = QtWidgets.QLabel("")
        self.hint.setStyleSheet("color:#666;")
        bar.addWidget(self.hint, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar)
        self.gl = pg.GraphicsLayoutWidget()
        lay.addWidget(self.gl, 1)

    # ------------------------------------------------------------- structure
    def set_channels(self, channels, caches, duration=None):
        """Build one row per detected channel (missing ones are simply absent).

        Row order mirrors the notebook figure: state strip, spectrogram, then
        the channel rows.
        """
        self.clear()
        self.channels = list(channels)
        self.caches = dict(caches)
        if duration is not None:
            self.duration = float(duration)
        elif channels:
            from gui import cache as C
            self.duration = C.duration_from_channels(channels)

        # state strip (top, hidden until set_state)
        self.state_plot = self.gl.addPlot(row=0, col=0)
        blank = self.state_plot.getAxis("left")   # keep the axis but blank it:
        blank.setTicks([])                        # every row must reserve the same
        blank.setStyle(tickLength=0)              # 70 px or the strip's viewbox
        blank.setPen(pg.mkPen(None))              # overhangs the aligned rows
        blank.setWidth(70)
        self.state_plot.hideAxis("bottom")
        self.state_plot.setMouseEnabled(x=False, y=False)
        self.state_plot.setYRange(-0.5, 0.5)
        self.state_plot.hide()

        # spectrogram
        self.spec_plot = self.gl.addPlot(row=1, col=0)
        self.spec_plot.setLabel("left", "Hz", **{"font-size": "8pt"})
        self.spec_plot.getAxis("left").setWidth(70)
        self.spec_plot.hideAxis("bottom")
        self.spec_plot.setMouseEnabled(x=True, y=False)
        self.spec_plot.setYRange(0.5, SPEC_FMAX)
        self.spec_img = pg.ImageItem()
        self.spec_img.setColorMap(spec_color_map())
        self.spec_plot.addItem(self.spec_img)
        self.spec_plot.hide()

        row = 2
        for ch in channels:
            p = self.gl.addPlot(row=row, col=0)
            p.setLabel("left", f"{ch.label}\n{ch.stem}", units="µV", **{"font-size": "8pt"})
            p.getAxis("left").setWidth(70)
            p.hideAxis("bottom")
            p.setMouseEnabled(x=True, y=False)
            shade = pg.ImageItem()
            shade.setZValue(-20)
            p.addItem(shade)
            # PlotCurveItem always populates its path (unlike PlotDataItem with
            # pen=None), so FillBetweenItem can read it.
            lo = pg.PlotCurveItem([], pen=None)
            hi = pg.PlotCurveItem([], pen=None)
            p.addItem(lo)
            p.addItem(hi)
            color = CHANNEL_COLORS[ch.kind]
            brush = pg.mkColor(color)
            brush.setAlpha(110)
            fill = pg.FillBetweenItem(lo, hi, brush=pg.mkBrush(brush))
            p.addItem(fill)
            raw = pg.PlotDataItem([], [], pen=pg.mkPen(color, width=1))
            raw.setDownsampling(auto=True, method="mean")
            raw.setClipToView(True)
            raw.setVisible(False)
            p.addItem(raw)
            self.rows[ch.label] = {"plot": p, "lo": lo, "hi": hi, "fill": fill,
                                   "raw": raw, "shade": shade, "color": color,
                                   "kind": ch.kind, "ylim": 1.0}
            row += 1

        plots = [self.state_plot, self.spec_plot] + [r["plot"] for r in self.rows.values()]
        self.master = self.rows[channels[0].label]["plot"] if channels else self.spec_plot
        for p in plots:
            if p is not self.master:
                p.setXLink(self.master)
            p.setLimits(xMin=0, xMax=max(self.duration, 1.0))
        self.master.setLimits(xMin=0, xMax=max(self.duration, 1.0))

        # Time axis on the last channel row (the state strip has no labels).
        self._attach_time_axis(self.rows[channels[-1].label]["plot"] if channels else self.spec_plot)

        for p in [self.spec_plot] + [r["plot"] for r in self.rows.values()]:
            line = pg.InfiniteLine(angle=90, movable=False,
                                   pen=pg.mkPen("#888", width=1, style=QtCore.Qt.DashLine))
            p.addItem(line, ignoreBounds=True)
            self.cursor_lines.append(line)
        self.master.scene().sigMouseMoved.connect(self._on_mouse)
        self.master.sigXRangeChanged.connect(self._on_range)
        self.apply_screen()

    def _attach_time_axis(self, plot):
        """Fresh TimeAxis on a plot (setAxisItems cannot reuse a live axis)."""
        if self._axis_plot is not None:
            self._axis_plot.hideAxis("bottom")
        unit = self.unit_combo.currentText() or "min"
        self.time_axis = TimeAxis(orientation="bottom")
        self.time_axis.set_unit(unit)
        plot.setAxisItems({"bottom": self.time_axis})
        plot.setLabel("bottom", f"time [{unit}]")
        self._axis_plot = plot

    def clear(self):
        self.gl.clear()
        self.rows = {}
        self.spec_items = {}
        self.cursor_lines = []
        self._axis_plot = None
        self._state_img = None
        self._state_vec = None

    def set_envelopes(self, env):
        self.env = env
        for label, row in self.rows.items():
            if label not in env:
                continue
            lo, hi = env[label]
            if len(lo) == 0:
                continue
            t = np.arange(len(lo), dtype=np.float64) + 0.5
            row["lo"].setData(t, lo)
            row["hi"].setData(t, hi)
            lim = float(np.percentile(np.abs(np.r_[lo, hi]), 95) * 1.4) or 1.0
            row["ylim"] = lim
            row["plot"].setYRange(-lim, lim)
        if self._state_vec is not None:
            self._apply_shading()
        self._on_range()

    # -------------------------------------------------------------- spectrogram
    def set_spectrogram(self, label, spec, freqs=None, times=None):
        if spec is None or np.size(spec) == 0:
            return
        self.spec_items[label] = (spec, freqs, times, None)
        self._show_spec(label)

    def _show_spec(self, label):
        item = self.spec_items.get(label)
        if item is None:
            return
        spec, freqs, times, levels = item
        if levels is None:
            sample = spec[:, ::max(len(times) // 2000, 1)]
            # Notebook colour scale: p2 lower, p98 upper (per figure).
            levels = (float(np.percentile(sample, 2)), float(np.percentile(sample, 98)))
            self.spec_items[label] = (spec, freqs, times, levels)
        self.spec_img.setImage(spec.T, autoLevels=False, levels=levels)
        self.spec_img.setRect(QtCore.QRectF(float(times[0]), float(freqs[0]),
                                            float(times[-1] - times[0]),
                                            float(freqs[-1] - freqs[0])))
        self.spec_plot.setLabel("left", f"Hz · {label}", **{"font-size": "8pt"})
        self.spec_plot.show()

    def show_spectrogram_for(self, label):
        if label in self.spec_items:
            self._show_spec(label)

    # ------------------------------------------------------------------- state
    def set_state(self, raw_score, epoch=4.0, t0_s=0.0):
        """Show a REST score in the top strip; ``t0_s`` places a clipped run's
        states at their true position inside the full-recording viewer."""
        score = np.asarray(raw_score, np.int64).ravel()
        self._state_vec = score
        self._state_epoch = float(epoch)
        self._state_t0 = float(t0_s)
        # pyqtgraph's default imageAxisOrder is 'col-major': a colour image is
        # indexed [x (time), y (height), RGB]. (1, N, 3) here would draw every
        # epoch as one horizontal band across the whole strip.
        rgb = np.zeros((len(score), 1, 3), np.uint8)
        for code, col in STATE_RGB.items():
            rgb[score == code, 0] = col
        if self._state_img is None:
            self._state_img = pg.ImageItem()
            self.state_plot.addItem(self._state_img)
        self._state_img.setImage(rgb)
        self._state_img.setRect(QtCore.QRectF(self._state_t0, -0.5,
                                              len(score) * epoch, 1.0))
        self.state_plot.show()
        self._apply_shading()

    def _apply_shading(self):
        """Notebook-style NREM/REM (EEG) and Wake (EMG) shading behind envelopes."""
        if self._state_vec is None or not self.rows:
            return
        score = self._state_vec
        for row in self.rows.values():
            mapping = SHADE_RGBA.get(row["kind"], {})
            rgba = np.zeros((len(score), 1, 4), np.uint8)
            for code, col in mapping.items():
                rgba[score == code, 0] = col
            if rgba[..., 0].any():
                row["shade"].setImage(rgba)
                lim = row["ylim"]
                row["shade"].setRect(QtCore.QRectF(self._state_t0, -lim,
                                                   len(score) * self._state_epoch,
                                                   2.0 * lim))
                row["shade"].show()
            else:
                row["shade"].hide()

    # ------------------------------------------------------------------ helpers
    def apply_screen(self):
        if not hasattr(self, "master") or self.master is None:
            return
        screen = float(self.screen_combo.currentData() or 600)
        x0 = max(0.0, float(self.master.viewRange()[0][0]))
        x1 = x0 + screen
        if self.duration > 0:
            x1 = min(x1, max(self.duration, x0 + 60.0))
        self.master.setXRange(x0, x1, padding=0)

    def set_unit(self, unit):
        if self.time_axis is not None:
            self.time_axis.set_unit(unit)
            if self._axis_plot is not None:
                self._axis_plot.setLabel("bottom", f"time [{unit}]")

    def _on_mouse(self, pos):
        if not hasattr(self, "master") or not self.cursor_lines:
            return
        if not self.master.sceneBoundingRect().contains(pos):
            return
        pt = self.master.vb.mapSceneToView(pos)
        for line in self.cursor_lines:
            line.setPos(pt.x())

    def _on_range(self):
        if not self.rows:
            return
        span = self.master.viewRange()[0]
        width = span[1] - span[0]
        raw_mode = width <= RAW_SPAN_S
        self.hint.setText("raw 1 kHz samples" if raw_mode else "1 s envelope")
        from gui import cache as C
        for label, row in self.rows.items():
            if label not in self.caches:
                continue
            if raw_mode:
                x = C.read_slice(self.caches[label], span[0], span[1])
                row["raw"].setData(np.arange(len(x), dtype=np.float64) / C.FS_OUT + span[0], x)
                row["raw"].setVisible(True)
                row["fill"].setVisible(False)
            else:
                row["raw"].setVisible(False)
                row["fill"].setVisible(True)
