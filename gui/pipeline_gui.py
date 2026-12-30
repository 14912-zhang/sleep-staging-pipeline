# -*- coding: utf-8 -*-
"""Quick-check GUI for the sleep-staging pipeline (PySide6).

Five tabs:

1. **四通道与选择** — pick an Intan folder, see *every* ``amp-A-00X.dat``
   channel (4 rows when present), the runbook section 2.1 metrics, a
   provisional channel recommendation, then choose the EEG/EMG pair.
2. **分析** — run REST only (fast path), live log, the notebook-identical
   four-panel staging figure, state strip over all channels, the label-aware
   metrics for **all** channels and a one-click "re-run with the recommended
   pair".
3. **神经递质 (iFLiP3)** — after a REST run, click "自动发现 iFLiP3/BG/gate":
   it scans every sibling folder containing `.iFLiP3`, pairs each main with its
   BG, and matches the Intan `board-ANALOG-IN-*.dat` by iFLiP3 startTime and
   gate-plateau span. Unknown folder names (NE/GABA/...) keep their name and
   need a manually entered apr. Then run the notebook section-9 analysis
   (`fig_pka_overlay_REST`, `fig_pka_qa_*`, `pka_mpet_*.csv`).
4. **入训练集** — preview + copy the run/EDF into ``dataset/``, append the
   ``rest_ft/configs/sessions.json`` record (with optional PKA/neurotransmitter
   CSVs), build features, then open the session in tab ⑤.
5. **标注** — the rest_ft annotation GUI (``rest_ft/src/annotate_gui.py``'s
   ``AnnotatePanel``) embedded in-process: human review/editing of the manual
   labels, export ``.hyp``, transition plot and raw plot dialogs.

Run with the ``eegemg`` environment, from ``D:/脑电分析/eeg-emg``:

    python -I gui/pipeline_gui.py
    QT_QPA_PLATFORM=offscreen python -I gui/pipeline_gui.py --self-test
"""
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT_EEG = Path(__file__).resolve().parents[1]
if str(ROOT_EEG) not in sys.path:
    sys.path.insert(0, str(ROOT_EEG))   # allow `python gui/pipeline_gui.py` (and -I)

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import matplotlib
matplotlib.use("Agg")                   # figures are written off-screen

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from gui import cache as C
from gui import channel_metrics as M
from gui import intake, workers
from gui.viewer import ChannelViewer, SCREEN_CHOICES
import pka_infer as P

pg.setConfigOptions(antialias=True, background="w", foreground="k")

REST_FT = Path("D:/脑电分析/rest_ft")
STATE_NAMES = workers.STATE_NAMES


def _fmt_hours(seconds):
    return f"{seconds / 3600:.2f} h"


def _fmt_hms(seconds):
    """Seconds -> 'HH:MM:SS' (for the analysis-window text boxes)."""
    s = max(int(round(seconds)), 0)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _short_name(path, width=46):
    text = Path(path).name if path else "选择…"
    return text if len(text) <= width else text[:width - 1] + "…"


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("EEG/EMG 睡眠分期 · REST 快检 GUI")
        self.resize(1440, 940)
        self.rec_dir = None
        self.channels = []
        self.caches = {}
        self.summary = {}
        self.bands = {}
        self.corr = {}
        self.duration = 0.0
        self.prepared = None
        self.last_run = None
        self.last_pka = None
        self._pka_csv = None
        self._nt_csv = None
        self._workers = []
        self._spec_items = {}
        self._spec_queue = []
        self._spec_busy = False
        # multi-session state: one entry per recording added to the left panel
        self.sessions = {}          # str(rec_dir) -> per-recording state dict
        self._cur_key = None        # key of the session currently shown
        self._pending = {}          # key -> [(on_done, res)] results for background sessions
        self._spec_owner = None     # key of the session a spectrogram worker was launched for
        self._batch_running = False

        self.tabs = QtWidgets.QTabWidget()
        central = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.central_splitter = central
        self.session_panel = self._build_session_panel()
        central.addWidget(self.session_panel)
        central.addWidget(self.tabs)
        central.setStretchFactor(0, 0)
        central.setStretchFactor(1, 1)
        central.setSizes([260, 1180])
        self.setCentralWidget(central)
        self.tabs.addTab(self._build_tab_channels(), "① 四通道与选择")
        self.tabs.addTab(self._build_tab_analysis(), "② 分析")
        self.tabs.addTab(self._build_tab_pka(), "③ 神经递质 (iFLiP3)")
        self.tabs.addTab(self._build_tab_intake(), "④ 入训练集")
        self._annotate_host = QtWidgets.QWidget()
        self._annotate_lay = QtWidgets.QVBoxLayout(self._annotate_host)
        self._annotate_lay.setContentsMargins(0, 0, 0, 0)
        self._annotate_hint = QtWidgets.QLabel("标注台按需加载中…")
        self._annotate_hint.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._annotate_hint.setStyleSheet("color:#666;")
        self._annotate_lay.addWidget(self._annotate_hint)
        self.tabs.addTab(self._annotate_host, "⑤ 标注")
        self.annotate_panel = None
        self.tabs.setTabEnabled(2, False)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.statusBar().showMessage("左侧添加录音目录开始（可添加多条批量分析）")

    # ---------------------------------------------------------- annotate tab
    def _on_tab_changed(self, idx):
        """Tab ⑤ hosts the annotation panel and hides the pipeline run list
        (the panel has its own rest_ft session list and needs the width)."""
        if idx == 4:
            try:
                self._ensure_annotate_panel()
            except Exception as exc:  # noqa: BLE001 - surface load failures in the tab
                self._annotate_hint.setText(f"无法加载标注台: {exc}")
                self.log(f"[错误] 标注台加载失败: {exc}")
                return
            self.session_panel.hide()
        else:
            was_hidden = self.session_panel.isHidden()
            self.session_panel.show()
            if was_hidden:
                self.central_splitter.setSizes([260, 1180])

    def _ensure_annotate_panel(self):
        """Lazily import rest_ft/src/annotate_gui.py and host its AnnotatePanel."""
        if self.annotate_panel is not None:
            return self.annotate_panel
        src = str(REST_FT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        import annotate_gui as AG
        panel = AG.AnnotatePanel(scorer=os.environ.get("USERNAME", ""),
                                 parent=self._annotate_host)
        panel.sessionChanged.connect(self._on_annotate_session_changed)
        panel.closeRequested.connect(self._on_annotate_close_requested)
        self._annotate_lay.removeWidget(self._annotate_hint)
        self._annotate_hint.deleteLater()
        self._annotate_lay.addWidget(panel)
        self.annotate_panel = panel
        return panel

    def _on_annotate_session_changed(self, sid):
        self.tabs.setTabText(4, f"⑤ 标注 · {sid}" if sid else "⑤ 标注")

    def _on_annotate_close_requested(self):
        if self.annotate_panel is not None:
            self.annotate_panel.save_current()
            self.statusBar().showMessage("标注已保存", 4000)

    # ------------------------------------------------------------ tab builders
    def _build_tab_channels(self):
        w = QtWidgets.QWidget()
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QWidget()
        left.setMinimumWidth(340)
        form = QtWidgets.QVBoxLayout(left)
        form.setSpacing(8)

        form.addWidget(QtWidgets.QLabel("<b>录音目录（Intan one-file-per-channel）</b>"))
        row = QtWidgets.QHBoxLayout()
        self.dir_edit = QtWidgets.QLineEdit()
        self.dir_edit.setReadOnly(True)
        btn_browse = QtWidgets.QPushButton("选择…")
        btn_browse.clicked.connect(self.pick_dir)
        row.addWidget(self.dir_edit, 1)
        row.addWidget(btn_browse)
        form.addLayout(row)
        self.chan_label = QtWidgets.QLabel("尚未选择")
        self.chan_label.setWordWrap(True)
        form.addWidget(self.chan_label)

        grid = QtWidgets.QFormLayout()
        self.start_edit = QtWidgets.QLineEdit()
        self.start_edit.setToolTip("录音开始（wall clock）。文件夹名可能记录的是 RHX GUI 会话开始，"
                                   "请对照下面的 mtime 估算值")
        grid.addRow("START:", self.start_edit)
        self.start_hint = QtWidgets.QLabel("")
        self.start_hint.setStyleSheet("color:#666;")
        self.start_hint.setWordWrap(True)
        grid.addRow("", self.start_hint)
        self.clip_cb = QtWidgets.QCheckBox("只分析时段")
        self.clip_cb.toggled.connect(self._on_clip_toggled)
        # ONE line edit for the whole range. Adding a second QLineEdit to this
        # fixed-width form makes Qt's width/height-for-width negotiation loop
        # forever on hosts without fonts (offscreen self-test: window never
        # opens); a single field parses just as well.
        self.clip_edit = QtWidgets.QLineEdit()
        self.clip_edit.setPlaceholderText("HH:MM:SS-HH:MM:SS")
        self.clip_edit.setEnabled(False)
        self.clip_edit.textChanged.connect(self._update_clip_hint)
        crow = QtWidgets.QHBoxLayout()
        crow.addWidget(self.clip_cb)
        crow.addWidget(self.clip_edit, 1)
        grid.addRow("时间窗:", crow)
        self.start_edit.textChanged.connect(self._update_clip_hint)
        self.recname_edit = QtWidgets.QLineEdit()
        self.recname_edit.setToolTip("输出名前缀；默认按通道组合加后缀（如 7034emg2）")
        grid.addRow("REC_NAME:", self.recname_edit)
        self.eeg_combo = QtWidgets.QComboBox()
        self.emg_combo = QtWidgets.QComboBox()
        grid.addRow("EEG 通道:", self.eeg_combo)
        grid.addRow("EMG 通道:", self.emg_combo)
        form.addLayout(grid)
        self.eeg_combo.currentIndexChanged.connect(self._on_pair_changed)
        self.emg_combo.currentIndexChanged.connect(self._on_pair_changed)

        self.reco_label = QtWidgets.QLabel("")
        self.reco_label.setWordWrap(True)
        self.reco_label.setStyleSheet("background:#F5F7FA; padding:6px; border:1px solid #D6DCE5;")
        form.addWidget(self.reco_label)

        btns = QtWidgets.QHBoxLayout()
        self.btn_prepare = QtWidgets.QPushButton("重新准备（建缓存+指标）")
        self.btn_prepare.clicked.connect(lambda: self.prepare(force_dialogs=False))
        self.btn_run = QtWidgets.QPushButton("跑 REST 快检")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.run_rest)
        self.btn_cancel = QtWidgets.QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setToolTip("在阶段之间取消（单通道 30 kHz 抽取与 REST 前向不可中断）")
        self.btn_cancel.clicked.connect(self.cancel_all)
        btns.addWidget(self.btn_prepare)
        btns.addWidget(self.btn_run)
        btns.addWidget(self.btn_cancel)
        form.addLayout(btns)
        self.prep_bar = QtWidgets.QProgressBar()
        self.prep_bar.setValue(0)
        self.prep_bar.setFormat("%v/%m")
        form.addWidget(self.prep_bar)
        form.addStretch(1)

        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        self.viewer = ChannelViewer()
        self.viewer.all_spectra_toggled.connect(self._on_all_spectra)
        rlay.addWidget(self.viewer, 1)
        self.metrics_table = QtWidgets.QTableWidget(0, 8)
        self.metrics_table.setHorizontalHeaderLabels(
            ["通道", "类型", "HF%", "50Hz%", "伪迹%", "δ占比%", "RMS µV", "时长 h"])
        self.metrics_table.setMaximumHeight(170)
        self.metrics_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        rlay.addWidget(self.metrics_table)
        self.corr_label = QtWidgets.QLabel("")
        self.corr_label.setStyleSheet("color:#666;")
        rlay.addWidget(self.corr_label)

        split.addWidget(self._left_panel_scroll(left))
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(split)
        return w

    @staticmethod
    def _left_panel_scroll(inner):
        """Wrap the ① form in a QScrollArea.

        A fixed-width form with several QLineEdits makes Qt's width negotiation
        unsatisfiable on hosts without fonts (offscreen/CI: every QLineEdit asks
        for a huge minimum width) and the whole window then never finishes
        laying out. A scroll area absorbs the difference (a horizontal scrollbar
        appears) instead of looping, and looks identical when fonts are present.
        """
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setMinimumWidth(360)
        scroll.setMaximumWidth(420)
        return scroll

    def _build_tab_analysis(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        bar = QtWidgets.QHBoxLayout()
        self.run_label = QtWidgets.QLabel("尚无分析结果")
        self.run_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        bar.addWidget(self.run_label, 1)
        self.btn_open_run = QtWidgets.QPushButton("打开 run 目录")
        self.btn_open_run.clicked.connect(self.open_run_dir)
        bar.addWidget(self.btn_open_run)
        self.btn_rerun = QtWidgets.QPushButton("按推荐通道重跑")
        self.btn_rerun.setEnabled(False)
        self.btn_rerun.clicked.connect(self.rerun_with_recommendation)
        bar.addWidget(self.btn_rerun)
        self.btn_goto_pka = QtWidgets.QPushButton("下一步：神经递质 →")
        self.btn_goto_pka.setEnabled(False)
        self.btn_goto_pka.clicked.connect(lambda: self.tabs.setCurrentIndex(2))
        bar.addWidget(self.btn_goto_pka)
        self.btn_goto_intake = QtWidgets.QPushButton("直接去入训练集 →")
        self.btn_goto_intake.setEnabled(False)
        self.btn_goto_intake.clicked.connect(lambda: self.tabs.setCurrentIndex(3))
        bar.addWidget(self.btn_goto_intake)
        lay.addLayout(bar)

        body = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(20000)
        self.log_view.setStyleSheet("font-family:Consolas,monospace; font-size:11px;")
        body.addWidget(self.log_view)

        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        self.hypno_label = QtWidgets.QLabel("REST 分期图会显示在这里")
        self.hypno_label.setAlignment(QtCore.Qt.AlignCenter)
        self.hypno_label.setMinimumHeight(260)
        self.hypno_label.setStyleSheet("background:#FAFAFA; border:1px solid #EEE;")
        rlay.addWidget(self.hypno_label, 0)
        rlay.addWidget(QtWidgets.QLabel("<b>四通道状态可分性（runbook §2.1）</b>"))
        self.state_table = QtWidgets.QTableWidget(0, 6)
        self.state_table.setHorizontalHeaderLabels(
            ["通道", "δN/δW", "W/N RMS", "AUC", "Wake%", "NREM%"])
        self.state_table.setMaximumHeight(180)
        self.state_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.state_table.horizontalHeader().setStretchLastSection(True)
        rlay.addWidget(self.state_table)
        self.conclusion_label = QtWidgets.QLabel("")
        self.conclusion_label.setWordWrap(True)
        self.conclusion_label.setStyleSheet("background:#F5F7FA; padding:6px; border:1px solid #D6DCE5;")
        rlay.addWidget(self.conclusion_label)
        rlay.addStretch(1)
        body.addWidget(right)
        body.setStretchFactor(0, 1)
        body.setStretchFactor(1, 1)
        lay.addWidget(body, 1)
        return w

    def _build_tab_pka(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        info = QtWidgets.QLabel(
            "点 <b>“自动发现”</b> 扫描本会话父目录下所有含 <code>.iFLiP3</code> 的子文件夹："
            "主文件/BG 自动配对，gate 用 iFLiP3 的 startTime 与门控平台时长自动匹配。"
            "文件夹名可以是任意神经递质（PKA/5HT/ACh/DA/NE/…）；<b>未知名字的 apr 必须手填</b>。"
            "发现后仍可逐行修改或手动选择 gate。")
        info.setWordWrap(True)
        lay.addWidget(info)

        bar = QtWidgets.QHBoxLayout()
        self.btn_pka_discover = QtWidgets.QPushButton("自动发现 iFLiP3/BG/gate")
        self.btn_pka_discover.clicked.connect(self.discover_pka)
        bar.addWidget(self.btn_pka_discover)
        for text, slot in [("＋ 添加一组", self._pka_add_row),
                           ("− 删除选中", self._pka_delete_row),
                           ("选择 iFLiP3", lambda: self._pka_pick(4)),
                           ("选择 BG", lambda: self._pka_pick(5)),
                           ("选择对齐 dat", lambda: self._pka_pick(6))]:
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _=False, s=slot: s())
            bar.addWidget(btn)
        bar.addStretch(1)
        lay.addLayout(bar)

        self.pka_table = QtWidgets.QTableWidget(0, 7)
        self.pka_table.setHorizontalHeaderLabels(
            ["标签", "颜色", "对齐", "apr", "iFLiP3 主文件", "BG 文件", "对齐 dat"])
        self.pka_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.pka_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.pka_table.verticalHeader().setDefaultSectionSize(34)
        self.pka_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.pka_table, 2)

        bar2 = QtWidgets.QHBoxLayout()
        self.btn_pka_run = QtWidgets.QPushButton("跑 iFLiP3 分析")
        self.btn_pka_run.clicked.connect(self.run_pka)
        bar2.addWidget(self.btn_pka_run)
        self.btn_pka_goto_intake = QtWidgets.QPushButton("下一步：入训练集 →")
        self.btn_pka_goto_intake.setEnabled(False)
        self.btn_pka_goto_intake.clicked.connect(lambda: self.tabs.setCurrentIndex(3))
        bar2.addWidget(self.btn_pka_goto_intake)
        bar2.addStretch(1)
        self.pka_hint = QtWidgets.QLabel("")
        self.pka_hint.setStyleSheet("color:#666;")
        bar2.addWidget(self.pka_hint, 1)
        lay.addLayout(bar2)

        body = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.pka_log = QtWidgets.QPlainTextEdit()
        self.pka_log.setReadOnly(True)
        self.pka_log.setMaximumBlockCount(20000)
        self.pka_log.setStyleSheet("font-family:Consolas,monospace; font-size:11px;")
        body.addWidget(self.pka_log)

        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        self.pka_preview = QtWidgets.QLabel("fig_pka_overlay_REST 会显示在这里")
        self.pka_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.pka_preview.setMinimumHeight(300)
        self.pka_preview.setStyleSheet("background:#FAFAFA; border:1px solid #EEE;")
        rlay.addWidget(self.pka_preview, 2)
        self.qa_preview = QtWidgets.QLabel("fig_pka_qa_<label> 会显示在这里")
        self.qa_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.qa_preview.setMinimumHeight(220)
        self.qa_preview.setStyleSheet("background:#FAFAFA; border:1px solid #EEE;")
        rlay.addWidget(self.qa_preview, 2)
        self.pka_stats_table = QtWidgets.QTableWidget(0, 5)
        self.pka_stats_table.setHorizontalHeaderLabels(
            ["标签", "状态", "n", "median MPET (ns)", "mean MPET (ns)"])
        self.pka_stats_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.pka_stats_table.horizontalHeader().setStretchLastSection(True)
        rlay.addWidget(self.pka_stats_table, 1)
        body.addWidget(right)
        body.setStretchFactor(0, 1)
        body.setStretchFactor(1, 1)
        lay.addWidget(body, 3)
        return w

    def _build_tab_intake(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        form = QtWidgets.QFormLayout()
        self.id_edit = QtWidgets.QLineEdit()
        self.animal_edit = QtWidgets.QLineEdit()
        self.hours_edit = QtWidgets.QLineEdit()
        self.hours_edit.setReadOnly(True)
        self.note_edit = QtWidgets.QLineEdit()
        self.category_combo = QtWidgets.QComboBox()
        self.category_combo.addItems(intake.CATEGORIES)
        self.category_combo.setToolTip("实验类型；默认按原始录音目录推断，可手动修改")
        self.train_cb = QtWidgets.QCheckBox("加入 LOSO 训练折（取消勾选 = 只标注、不参与训练）")
        self.train_cb.setChecked(True)
        self.attach_label = QtWidgets.QLabel("PKA/递质 CSV: 未附加")
        self.attach_label.setWordWrap(True)
        self.attach_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        form.addRow("session id:", self.id_edit)
        form.addRow("animal:", self.animal_edit)
        form.addRow("时长:", self.hours_edit)
        form.addRow("实验类型:", self.category_combo)
        form.addRow("备注:", self.note_edit)
        form.addRow("", self.train_cb)
        form.addRow("附件:", self.attach_label)
        lay.addLayout(form)
        btns = QtWidgets.QHBoxLayout()
        self.btn_plan = QtWidgets.QPushButton("预览动作（dry-run）")
        self.btn_plan.clicked.connect(lambda: self.intake(dry_run=True))
        self.btn_intake = QtWidgets.QPushButton("登记并建特征")
        self.btn_intake.clicked.connect(lambda: self.intake(dry_run=False))
        self.btn_annotate = QtWidgets.QPushButton("打开标注台标注")
        self.btn_annotate.setEnabled(False)
        self.btn_annotate.clicked.connect(self.open_annotation)
        btns.addWidget(self.btn_plan)
        btns.addWidget(self.btn_intake)
        btns.addWidget(self.btn_annotate)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.intake_log = QtWidgets.QPlainTextEdit()
        self.intake_log.setReadOnly(True)
        self.intake_log.setStyleSheet("font-family:Consolas,monospace; font-size:11px;")
        lay.addWidget(self.intake_log, 1)
        info = QtWidgets.QLabel("登记会：拷贝 run 目录与 EDF → 备份并追加 sessions.json → "
                                "build_data --build/--check。已存在的 id/路径一律拒绝，先预览确认。")
        info.setWordWrap(True)
        info.setStyleSheet("color:#666;")
        lay.addWidget(info)
        return w

    # ------------------------------------------------------------------ helpers
    def log(self, text):
        self.log_view.appendPlainText(text)
        self.statusBar().showMessage(text.splitlines()[-1][:120], 5000)

    def intake_log_line(self, text):
        self.intake_log.appendPlainText(text)

    def pka_log_line(self, text):
        self.pka_log.appendPlainText(text)
        self.statusBar().showMessage(text.splitlines()[-1][:120], 5000)

    def _start_worker(self, fn, on_done, on_error=None, log_to=None, owner=None, **kwargs):
        w = workers.Worker(fn, **kwargs)
        w.sig_log.connect(log_to or self.log)
        w.sig_error.connect(on_error or self._on_error)
        w.sig_done.connect(lambda res, od=on_done, ow=owner: self._dispatch(ow, od, res))

        def _cleanup(w=w):
            if w in self._workers:
                self._workers.remove(w)
            if not self._workers:
                self.btn_cancel.setEnabled(False)

        w.finished.connect(_cleanup)
        self._workers.append(w)
        self.btn_cancel.setEnabled(True)
        w.start()
        return w

    def _dispatch(self, owner, on_done, res):
        """Route a finished worker: the current session's handler runs now; a
        background session's result is parked and replayed on switch-back."""
        if owner is None or owner == self._cur_key:
            on_done(res)
        else:
            self._pending.setdefault(owner, []).append((on_done, res))

    def cancel_all(self):
        for w in list(self._workers):
            w.cancel()
        self.log("[cancel] 已请求取消（在阶段边界生效）")

    def _on_error(self, msg):
        self.log("[错误] " + msg)
        QtWidgets.QMessageBox.critical(self, "出错了", msg.splitlines()[0])

    # ------------------------------------------------- left panel + sessions
    def _build_session_panel(self):
        panel = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(6, 6, 4, 6)
        v.addWidget(QtWidgets.QLabel("录音会话"))
        self.session_list = QtWidgets.QListWidget()
        self.session_list.setFont(QtGui.QFont("Consolas", 9))
        self.session_list.itemClicked.connect(self._on_session_clicked)
        self.session_list.itemDoubleClicked.connect(self._on_session_clicked)
        v.addWidget(self.session_list, 1)
        row = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("添加录音…")
        b_scan = QtWidgets.QPushButton("扫描父目录…")
        b_add.clicked.connect(self.pick_dir)
        b_scan.clicked.connect(self._scan_parent)
        row.addWidget(b_add)
        row.addWidget(b_scan)
        v.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        b_del = QtWidgets.QPushButton("移除选中")
        b_batch = QtWidgets.QPushButton("批量 REST")
        b_del.clicked.connect(self._remove_session)
        b_batch.clicked.connect(self.batch_rest)
        row2.addWidget(b_del)
        row2.addWidget(b_batch)
        v.addLayout(row2)
        hint = QtWidgets.QLabel("单击切换整套可视化；批量只跑还没有 REST 结果的会话")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666; font-size:11px;")
        v.addWidget(hint)
        return panel

    def pick_dir(self):
        start = str(self.rec_dir) if self.rec_dir else r"E:\睡眠课题\睡眠结构"
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 Intan 录音目录", start)
        if path:
            self._add_session(Path(path))

    def _add_session(self, rec_dir, prepare_now=True):
        rec_dir = Path(rec_dir)
        if not C.is_intan_dir(rec_dir):
            QtWidgets.QMessageBox.warning(self, "不是 Intan 目录", f"{rec_dir}\n缺少 time.dat")
            return None
        key = str(rec_dir)
        if key in self.sessions:
            self.statusBar().showMessage(f"已在列表中: {rec_dir.name}", 4000)
            self._switch_to(key)
            return key
        self._stash()
        self._cur_key = key
        self.sessions[key] = {}
        # A new recording invalidates everything derived from the previous one.
        self.rec_dir = rec_dir
        self.channels = C.detect_channels(self.rec_dir)
        self.caches, self.summary, self.bands, self.corr = {}, {}, {}, {}
        self.prepared = None
        self.last_run = None
        self.last_pka = None
        self._pka_csv = self._nt_csv = None
        self._spec_items = {}
        self._reset_ui()
        self._populate_form()
        self._stash()                       # snapshot the fresh defaults + form values
        self._refresh_session_list()
        if prepare_now:
            self.prepare()
        else:
            self.statusBar().showMessage(f"已加入列表: {rec_dir.name}（单击时自动准备）", 6000)
        return key

    def _scan_parent(self):
        start = str(Path(self.rec_dir).parent) if self.rec_dir else r"E:\睡眠课题\睡眠结构"
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择父目录（向下最多 3 层找 Intan 会话）", start)
        if not path:
            return
        root = Path(path)
        found = []
        for dirpath, dirnames, _files in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            if depth >= 3:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            if dirpath != str(root) and C.is_intan_dir(dirpath):
                found.append(Path(dirpath))
                dirnames[:] = []            # a session folder is never nested in another
        found.sort()
        new = [p for p in found if str(p) not in self.sessions]
        if not found:
            self.statusBar().showMessage(f"{root}: 未发现 Intan 会话目录", 6000)
            return
        names = "\n".join(f"· {p.name}" for p in found[:12]) + ("\n…" if len(found) > 12 else "")
        ok = QtWidgets.QMessageBox.question(
            self, "发现会话",
            f"发现 {len(found)} 个 Intan 会话目录（新 {len(new)} 个）：\n\n{names}\n\n"
            f"添加新的 {len(new)} 个？\n加入后先不准备——单击时自动准备，或直接批量 REST。")
        if ok != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        prev = self._cur_key
        for p in new:
            self._add_session(p, prepare_now=False)
        if prev and prev in self.sessions:
            self._switch_to(prev)           # keep the user's current view
        self._refresh_session_list()

    def _remove_session(self):
        item = self.session_list.currentItem()
        key = item.data(QtCore.Qt.ItemDataRole.UserRole) if item else self._cur_key
        if key is None:
            self.statusBar().showMessage("没有可移除的会话", 4000)
            return
        self.sessions.pop(key, None)
        self._pending.pop(key, None)
        if self._cur_key == key:
            self._cur_key = None
            self.rec_dir = None
            self.channels = []
            self.caches, self.summary, self.bands, self.corr = {}, {}, {}, {}
            self.prepared = self.last_run = self.last_pka = None
            self._pka_csv = self._nt_csv = None
            self._spec_items = {}
            self._reset_ui()
            self.dir_edit.clear()
            self.chan_label.setText("—")
            self.start_edit.clear()
            self.start_hint.setText("—")
            self.recname_edit.clear()
            self.statusBar().showMessage("已移除当前会话", 4000)
        else:
            self.statusBar().showMessage(f"已移除 {Path(key).name}", 4000)
        self._refresh_session_list()

    # per-recording data fields stashed into self.sessions on every switch
    _DATA_FIELDS = ("rec_dir", "channels", "caches", "summary", "bands", "corr",
                    "duration", "prepared", "last_run", "last_pka",
                    "_pka_csv", "_nt_csv", "_spec_items")

    def _stash(self):
        """Snapshot the current recording's data + form state into self.sessions."""
        if self._cur_key is None or self._cur_key not in self.sessions:
            return
        self.sessions[self._cur_key].update(
            rec_dir=self.rec_dir, channels=self.channels, caches=self.caches,
            summary=self.summary, bands=self.bands, corr=self.corr,
            duration=self.duration, prepared=self.prepared, last_run=self.last_run,
            last_pka=self.last_pka, _pka_csv=self._pka_csv, _nt_csv=self._nt_csv,
            _spec_items=self._spec_items,
            start_text=self.start_edit.text(), recname_text=self.recname_edit.text(),
            eeg_ch=self.eeg_combo.currentText(), emg_ch=self.emg_combo.currentText(),
            intake_category=self.category_combo.currentText().strip(),
            clip_on=self.clip_cb.isChecked(),
            clip_t0_s=self._safe_clip()[0], clip_t1_s=self._safe_clip()[1])

    def _restore_fields(self, key):
        """Load one session's stashed data fields back into the flat attributes."""
        st = self.sessions[key]
        for f in self._DATA_FIELDS:
            setattr(self, f, st[f])

    def _switch_to(self, key):
        if key == self._cur_key:
            return
        self._stash()
        st = self.sessions.get(key)
        if st is None:
            return
        self._cur_key = key
        self._restore_fields(key)
        self._reset_ui()
        self._populate_form()
        if st.get("prepared"):
            self.on_prepared(st["prepared"])    # pure UI refill from the stored result
        # the replay selects the recommended pair; put back what the user chose
        self.eeg_combo.blockSignals(True)
        self.emg_combo.blockSignals(True)
        if st.get("eeg_ch"):
            self.eeg_combo.setCurrentText(st["eeg_ch"])
        if st.get("emg_ch"):
            self.emg_combo.setCurrentText(st["emg_ch"])
        self.eeg_combo.blockSignals(False)
        self.emg_combo.blockSignals(False)
        self.recname_edit.setText(st.get("recname_text", ""))
        self.clip_cb.setChecked(st.get("clip_on", False))
        self.clip_edit.setText(f"{_fmt_hms(st.get('clip_t0_s', 0.0))}-"
                              f"{_fmt_hms(st.get('clip_t1_s', 0.0))}")
        self._update_clip_hint()
        self._set_attachments(self._pka_csv, self._nt_csv)
        if st.get("last_run"):
            self.on_rest_done(st["last_run"])
        self.category_combo.setCurrentText(
            st.get("intake_category") or self._default_category())
        for on_done, res in self._pending.pop(key, []):
            on_done(res)                        # results that arrived while away
        self._refresh_session_list()
        self.statusBar().showMessage(f"已切换: {Path(key).name}", 4000)
        if not st.get("prepared") and not st.get("_preparing") and not st.get("_error"):
            self.prepare()                      # click-to-view: prepare on first visit

    def _on_session_clicked(self, item):
        key = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if key:
            self._switch_to(key)

    def _session_label(self, key, st):
        dur = st.get("duration") or 0.0
        if st.get("_error"):
            state = "错误"
        elif st.get("_preparing"):
            state = "准备中…"
        elif st.get("last_pka"):
            state = "REST+递质✓"
        elif st.get("last_run"):
            state = "REST✓"
        elif st.get("prepared"):
            state = "已准备"
        else:
            state = "未准备"
        return f"{Path(key).name}  {dur / 3600:.2f}h  {state}"

    def _refresh_session_list(self):
        self.session_list.clear()
        for key, st in self.sessions.items():
            item = QtWidgets.QListWidgetItem(self._session_label(key, st))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, key)
            if key == self._cur_key:
                item.setBackground(QtGui.QBrush(QtGui.QColor("#E8F1FF")))
            self.session_list.addItem(item)

    def _default_category(self):
        return intake.category_from_path(self.rec_dir) or intake.CATEGORIES[0]

    def _reset_ui(self):
        """Clear every widget that shows per-recording content (fields are
        restored separately by _restore/_add_session)."""
        self.btn_run.setEnabled(False)
        self.btn_rerun.setEnabled(False)
        self.btn_goto_pka.setEnabled(False)
        self.btn_goto_intake.setEnabled(False)
        self.tabs.setTabEnabled(2, False)
        self.viewer.clear()
        self.eeg_combo.clear()
        self.emg_combo.clear()
        self.metrics_table.setRowCount(0)
        self.state_table.setRowCount(0)
        self.pka_table.setRowCount(0)
        self.pka_stats_table.setRowCount(0)
        self.pka_log.clear()
        self.pka_preview.setText("fig_pka_overlay_REST 会显示在这里")
        self.qa_preview.setText("fig_pka_qa_<label> 会显示在这里")
        self.btn_pka_goto_intake.setEnabled(False)
        self._set_attachments(None, None)
        self.category_combo.setCurrentText(self._default_category())
        self.run_label.setText("尚无分析结果")
        self.hypno_label.setText("REST 分期图会显示在这里")

    def _populate_form(self):
        self.dir_edit.setText(str(self.rec_dir))
        chans = self.channels
        self.chan_label.setText(
            "检测到: " + ", ".join(c.short for c in chans) +
            ("<br><span style='color:#B00'>缺失: " + ", ".join(C.missing_roles(chans)) + "</span>"
             if C.missing_roles(chans) else ""))
        start_folder = C.guess_start(self.rec_dir)
        start_mtime = C.start_from_mtime(self.rec_dir, chans)
        self.start_edit.setText((start_folder or start_mtime).isoformat(timespec="seconds")
                                if (start_folder or start_mtime) else "")
        self._start_hint_base = (
            f"文件夹名: {start_folder.isoformat(timespec='seconds') if start_folder else '无'}  |  "
            f"mtime 估算: {start_mtime.isoformat(timespec='seconds') if start_mtime else '无'}  |  "
            f"时长 {_fmt_hours(C.duration_from_channels(chans))}")
        dur = C.duration_from_channels(chans)
        self.clip_edit.setText(f"00:00:00-{_fmt_hms(dur)}")
        self._update_clip_hint()
        self._default_recname()

    @staticmethod
    def _parse_hms(text):
        """'HH:MM:SS' / 'MM:SS' / 'SS' -> seconds (ValueError when malformed)."""
        parts = [p.strip() for p in str(text).strip().split(":")]
        if not parts or len(parts) > 3 or any(p == "" for p in parts):
            raise ValueError(f"时间格式应为 HH:MM:SS：{text!r}")
        secs = 0.0
        for p in parts:
            secs = secs * 60.0 + float(p)          # float() raises on junk
        if secs < 0:
            raise ValueError(f"时间不能为负：{text!r}")
        return secs

    def _clip_times(self):
        """(t0, t1) seconds parsed from the one range field; ValueError if bad."""
        text = self.clip_edit.text().strip()
        for sep in ("-", "–", "~", ",", " "):
            if sep in text:
                a, _, b = text.partition(sep)
                return self._parse_hms(a), self._parse_hms(b)
        raise ValueError(f"时段请写成 起-止（HH:MM:SS-HH:MM:SS）：{text!r}")

    def _safe_clip(self):
        """(t0, t1) for stashing; unparseable text falls back to full length."""
        try:
            return self._clip_times()
        except ValueError:
            return (0.0, self.duration or 0.0)

    def _on_clip_toggled(self, on):
        self.clip_edit.setEnabled(on)
        self._update_clip_hint()

    def _update_clip_hint(self):
        """Append the analysis-window line to the START hint label.

        Deliberately reuses the one wrapped QLabel instead of adding a second
        word-wrapped label (the panel's height-for-width pass must stay simple).
        """
        base = getattr(self, "_start_hint_base", "")
        dur = self.duration or 0.0
        if dur <= 0:
            self.start_hint.setText(base)
            return
        if not self.clip_cb.isChecked():
            self.start_hint.setText(f"{base}\n录音 {_fmt_hours(dur)}（分析全长）")
            return
        try:
            t0, t1 = self._clip_times()
        except ValueError:
            self.start_hint.setText(f"{base}\n录音 {_fmt_hours(dur)}；时段格式 HH:MM:SS")
            return
        t1 = min(t1, dur)
        wall = ""
        text = self.start_edit.text().strip()
        if text:
            try:
                sd = datetime.fromisoformat(text)
                wall = (f"，墙钟 {(sd + timedelta(seconds=t0)):%m-%d %H:%M} → "
                        f"{(sd + timedelta(seconds=t1)):%m-%d %H:%M}")
            except ValueError:
                pass
        self.start_hint.setText(
            f"{base}\n录音 {_fmt_hours(dur)}；时段 {t0:.0f}–{t1:.0f} s{wall}")

    # ------------------------------------------------------------------ history
    def _recent_run_for(self, rec_dir):
        """Latest on-disk REST quick run for this recording, from its run.json
        files; lets a re-added old recording show its figure without re-running."""
        best = None
        for rj in C.RESULTS.glob("*/run.json"):
            try:
                rec = json.loads(rj.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if rec.get("mode") != "rest_quick" or rec.get("rec_dir") != str(rec_dir):
                continue
            created = rec.get("created_at", "")
            if best is None or created > best[0]:
                best = (created, rj.parent, rec)
        if best is None:
            return None
        run_dir, rec = best[1], best[2]
        mat = Path(rec["mat"]) if rec.get("mat") else None
        fig = run_dir / "fig_staging_REST.png"
        if mat is None or not mat.exists() or not fig.exists():
            return None
        try:
            score = M._load_raw_score(mat)
        except Exception:  # noqa: BLE001 - a broken mat should not break adding
            return None
        return {"run_dir": str(run_dir), "edf": rec.get("edf"), "mat": str(mat),
                "fig": str(fig),
                "raw_score": score, "state_vec": workers._mapped(score),
                "duration": float(rec.get("seconds") or 0.0), "start": rec.get("start"),
                "time_clip": rec.get("time_clip"), "eeg_ch": rec.get("eeg_ch"),
                "emg_ch": rec.get("emg_ch"), "rec_name": rec.get("rec_name"),
                "frac": {}, "mode": "rest_quick", "history": True}

    # -------------------------------------------------------------------- batch
    @staticmethod
    def _batch_name_conflicts(sessions):
        """REC_NAMEs shared by several sessions — outputs would overwrite each
        other (the 7007 cache-collision lesson), so batch refuses to start."""
        seen = {}
        for key, st in sessions.items():
            name = (st.get("recname_text") or "").strip() or Path(key).name.split("_")[0]
            seen.setdefault(name, []).append(Path(key).name)
        return {n: v for n, v in seen.items() if len(v) > 1}

    def batch_rest(self):
        if self._batch_running:
            QtWidgets.QMessageBox.warning(self, "批处理中", "上一批还在跑，等待完成或点取消")
            return
        if self._workers:
            QtWidgets.QMessageBox.warning(self, "后台任务", "有后台任务在跑（准备/频谱），等待完成或点取消")
            return
        items = []
        for key, st in self.sessions.items():
            if st.get("last_run"):
                continue                        # already analysed -> view only
            clip = None
            if st.get("clip_on"):
                try:
                    t0, t1 = float(st.get("clip_t0_s", 0.0)), float(st.get("clip_t1_s", 0.0))
                except (TypeError, ValueError):
                    t0, t1 = 0.0, 0.0
                if 0.0 <= t0 < t1:
                    clip = (t0, t1)
            items.append({"rec_dir": key,
                          "rec_name": (st.get("recname_text") or "").strip() or Path(key).name.split("_")[0],
                          "start": st.get("start_text") or "", "time_clip": clip,
                          "eeg": st.get("eeg_ch") or "", "emg": st.get("emg_ch") or ""})
        if not items:
            self.statusBar().showMessage("没有待分析的会话（列表中的都已有 REST 结果）", 6000)
            return
        dupes = self._batch_name_conflicts(self.sessions)
        if dupes:
            listing = "\n".join(f"· {n}: {', '.join(v)}" for n, v in dupes.items())
            QtWidgets.QMessageBox.warning(
                self, "REC_NAME 冲突",
                "以下 REC_NAME 会被多条会话共用，输出会互相覆盖（7007 撞名教训）：\n\n"
                f"{listing}\n\n请在页签①逐个修改 REC_NAME 后再批量。")
            return
        lines = []
        for it in items:
            st = self.sessions[it["rec_dir"]]
            pair = f"{it['eeg']}+{it['emg']}" if it["eeg"] and it["emg"] else "自动推荐"
            span = (f"时段 {it['time_clip'][0]:.0f}–{it['time_clip'][1]:.0f} s"
                    if it["time_clip"] else "全长")
            lines.append(f"· {it['rec_name']}  {pair}  START={it['start'] or '无'}  {span}  "
                         f"时长 {_fmt_hours(st.get('duration') or 0)}")
        ok = QtWidgets.QMessageBox.question(
            self, "批量 REST",
            f"将顺序分析 {len(items)} 条会话（每条一个 results/<REC_NAME>_<时间戳>/）：\n\n"
            + "\n".join(lines) + "\n\n开始？")
        if ok != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self._batch_running = True
        self.log(f"=== 批量 REST: {len(items)} 条 ===")
        self._start_worker(workers.task_batch_rest, self._on_batch_done, owner=None, items=items)

    def _on_batch_done(self, results):
        self._batch_running = False
        ok = fail = 0
        for r in results:
            key = str(r["rec_dir"])
            st = self.sessions.get(key)
            if st is None:
                continue                        # removed while the batch was running
            if r["ok"]:
                st.update(prepared=r["prep"], last_run=r["run"], _preparing=False, _error=None)
                ok += 1
                if key == self._cur_key:
                    self.on_prepared(r["prep"])
                    self.on_rest_done(r["run"])
            else:
                st["_error"] = (r.get("error") or "失败").splitlines()[0]
                st["_preparing"] = False
                fail += 1
                if key == self._cur_key:
                    self.log("[批处理错误] " + r.get("error", ""))
            self._refresh_session_list()
        self.statusBar().showMessage(f"批量 REST 完成: 成功 {ok} / 失败 {fail}", 15000)

    def _default_recname(self):
        name = Path(self.rec_dir).name if self.rec_dir else ""
        animal = name.split("_")[0]
        labels = {c.label for c in self.channels}
        eeg = self.eeg_combo.currentText()
        emg = self.emg_combo.currentText()
        suffix = ""
        # Only mark a variant when the alternative channel actually exists —
        # 7036 has no EMG1, so its EMG2 is just "EMG".
        if eeg == "EEG2" and "EEG1" in labels:
            suffix += "eeg2"
        if emg == "EMG2" and "EMG1" in labels:
            suffix += "emg2"
        self.recname_edit.setText(animal + suffix)

    # ------------------------------------------------------------------ prepare
    def prepare(self, force_dialogs=True):
        if self.rec_dir is None:
            return
        self.btn_run.setEnabled(False)
        self.prep_bar.setMaximum(1)
        self.prep_bar.setValue(0)
        self.log(f"=== 准备 {self.rec_dir} ===")
        st = self.sessions.get(self._cur_key)
        if st is not None:
            st["_preparing"] = True
        self._refresh_session_list()
        w = self._start_worker(workers.task_prepare, self.on_prepared,
                               owner=self._cur_key, rec_dir=str(self.rec_dir))
        w.sig_progress.connect(self._on_progress)

    def _on_progress(self, i, total, text):
        self.prep_bar.setMaximum(max(total, 1))
        self.prep_bar.setValue(i)
        if text:
            self.statusBar().showMessage(f"{i}/{total} {text}", 4000)

    def on_prepared(self, res):
        self.prepared = res
        self.channels = res["channels"]
        self.caches = res["caches"]
        self.summary = res["summary"]
        self.bands = res["bands"]
        self.corr = res["corr"]
        self.duration = res["duration"]
        self.viewer.set_channels(self.channels, self.caches, self.duration)
        self.viewer.set_envelopes(res["env"])
        rec = M.recommend(self.summary, self.channels)
        self._fill_metrics_table()
        eegs = [c.label for c in self.channels if c.kind == "eeg"]
        emgs = [c.label for c in self.channels if c.kind == "emg"]
        self.eeg_combo.blockSignals(True)
        self.emg_combo.blockSignals(True)
        self.eeg_combo.clear()
        self.emg_combo.clear()
        self.eeg_combo.addItems(eegs)
        self.emg_combo.addItems(emgs)
        if rec.get("eeg"):
            self.eeg_combo.setCurrentText(rec["eeg"])
        if rec.get("emg"):
            self.emg_combo.setCurrentText(rec["emg"])
        self.eeg_combo.blockSignals(False)
        self.emg_combo.blockSignals(False)
        self._default_recname()
        self._update_reco_label(rec)
        self.btn_run.setEnabled(True)
        self.prep_bar.setMaximum(1)
        self.prep_bar.setValue(1)
        self._compute_spec(eegs[0] if eegs else None)
        if self.viewer.all_spec_cb.isChecked():
            for c in self.channels:
                if c.label != (eegs[0] if eegs else None):
                    self._spec_queue.append(c.label)
            self._drain_spec_queue()
        self.tabs.setCurrentIndex(0)
        st = self.sessions.get(self._cur_key)
        if st is not None:
            st["_preparing"] = False
        if self.last_run is None:
            hr = self._recent_run_for(self.rec_dir)   # re-added old recording
            if hr:
                self.last_run = hr
                self.log(f"已回载历史 run: {hr['run_dir']}")
                self.on_rest_done(hr)
        self._refresh_session_list()

    def _fill_metrics_table(self):
        rows = []
        for c in self.channels:
            s = self.summary[c.label]
            rows.append([c.label, "EEG" if c.kind == "eeg" else "EMG",
                         f"{s['hf_pct']:.2f}", f"{s['line_pct']:.1f}",
                         f"{100 * s['art_frac']:.2f}", f"{s['delta_frac']:.1f}",
                         f"{s['rms_median']:.1f}", f"{self.duration / 3600:.2f}"])
        self.metrics_table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for col, v in enumerate(vals):
                self.metrics_table.setItem(r, col, QtWidgets.QTableWidgetItem(v))
        self.metrics_table.resizeColumnsToContents()
        corr = ", ".join(f"{k} r={v:+.2f}" for k, v in self.corr.items()) or "—"
        self.corr_label.setText(f"同类通道互相关（原始全带 Pearson）: {corr}")

    def _update_reco_label(self, rec):
        text = ("<b>临时推荐（仅信号质量指标）</b><br>"
                f"EEG → <b>{rec.get('eeg') or '—'}</b>，EMG → <b>{rec.get('emg') or '—'}</b><br>"
                f"<span style='color:#666'>{rec['detail'].get('eeg_reason', '')}</span><br>"
                f"<span style='color:#666'>{rec['detail'].get('emg_reason', '')}</span><br>"
                "跑完 REST 后会补算 δN/δW、W/N RMS 与 AUC，结论可能变化。")
        self.reco_label.setText(text)

    # ------------------------------------------------------------- spectrograms
    def _on_pair_changed(self, *_):
        eeg = self.eeg_combo.currentText()
        if eeg and self.caches:
            self.viewer.show_spectrogram_for(eeg)
            if eeg not in self._spec_items:
                self._compute_spec(eeg)
        self._default_recname()

    def _compute_spec(self, label):
        if label is None or label not in self.caches or label in self._spec_items:
            return
        if label not in self._spec_queue:
            self._spec_queue.append(label)
        self._drain_spec_queue()

    def _on_all_spectra(self, on):
        if not on:
            return
        for c in self.channels:
            if c.label not in self._spec_items and c.label not in self._spec_queue:
                self._spec_queue.append(c.label)
        self._drain_spec_queue()

    def _drain_spec_queue(self):
        if self._spec_busy:
            return
        while self._spec_queue:
            label = self._spec_queue.pop(0)
            if label in self._spec_items or label not in self.caches:
                continue
            self._spec_busy = True
            self._spec_owner = self._cur_key
            self.log(f"计算 {label} 频谱 ...")
            w = self._start_worker(workers.task_spectrogram, self._on_spec_done,
                                   owner=self._spec_owner,
                                   cache_path=self.caches[label], label=label)
            w.finished.connect(self._after_spec)
            return

    def _after_spec(self):
        self._spec_busy = False
        if self._spec_queue:
            QtCore.QTimer.singleShot(0, self._drain_spec_queue)

    def _on_spec_done(self, res):
        if self._spec_owner != self._cur_key:
            st = self.sessions.get(self._spec_owner)
            if st is not None:
                st["_spec_items"][res["label"]] = res
            return
        self._spec_items[res["label"]] = res
        self.viewer.set_spectrogram(res["label"], res["spec"], res["freqs"], res["times"])
        self.log(f"频谱就绪: {res['label']}")

    # -------------------------------------------------------------------- REST
    def run_rest(self):
        if not self.caches:
            QtWidgets.QMessageBox.warning(self, "先准备", "请先完成通道准备")
            return
        eeg, emg = self.eeg_combo.currentText(), self.emg_combo.currentText()
        if not eeg or not emg:
            QtWidgets.QMessageBox.warning(self, "通道不全", "请选择一个 EEG 和一个 EMG 通道")
            return
        start = None
        text = self.start_edit.text().strip()
        if text:
            try:
                start = datetime.fromisoformat(text)
            except ValueError:
                QtWidgets.QMessageBox.warning(self, "START 格式", "请用 ISO 格式，例如 2026-11-11T09:59:34")
                return
        time_clip = None
        if self.clip_cb.isChecked():
            try:
                t0, t1 = self._clip_times()
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "时段格式", f"{exc}\n例：01:00:00")
                return
            dur = self.duration or 0.0
            if t0 >= t1:
                QtWidgets.QMessageBox.warning(self, "时段无效", "结束时间必须晚于开始时间")
                return
            if t0 >= dur:
                QtWidgets.QMessageBox.warning(
                    self, "时段无效", f"开始时间超出录音时长（{_fmt_hours(dur)}）")
                return
            if t1 > dur:
                self.log(f"[clip] 结束 {t1:.0f} s 超出录音 {_fmt_hours(dur)}，自动取到录音末尾")
                t1 = dur
            time_clip = (t0, t1)
        recname = self.recname_edit.text().strip() or Path(self.rec_dir).name.split("_")[0]
        self.log(f"=== REST 快检 {recname}: EEG={eeg}, EMG={emg}, START={start}, clip={time_clip} ===")
        self.btn_run.setEnabled(False)
        self.btn_goto_pka.setEnabled(False)
        self.btn_goto_intake.setEnabled(False)
        self.tabs.setTabEnabled(2, False)
        self.last_pka, self._pka_csv, self._nt_csv = None, None, None
        self._set_attachments(None, None)
        self.tabs.setCurrentIndex(1)
        w = self._start_worker(workers.task_rest, self.on_rest_done,
                               owner=self._cur_key,
                               rec_dir=str(self.rec_dir), channels=self.channels, caches=self.caches,
                               eeg_label=eeg, emg_label=emg, start=start, time_clip=time_clip,
                               rec_name=recname)
        w.sig_progress.connect(self._on_progress)

    def on_rest_done(self, res):
        self.last_run = res
        self.btn_run.setEnabled(True)
        score = res["raw_score"]
        t0_s = float(res["time_clip"][0]) if res.get("time_clip") else 0.0
        self.viewer.set_state(score, t0_s=t0_s)   # clip results sit at their true position
        self.run_label.setText(f"run: {res['run_dir']}   ({_fmt_hours(res['duration'])}，"
                               f"EEG {res['eeg_ch']} / EMG {res['emg_ch']})")
        pix = QtGui.QPixmap(res["fig"])
        if not pix.isNull():
            self.hypno_label.setPixmap(pix.scaled(820, 620, QtCore.Qt.KeepAspectRatio,
                                                  QtCore.Qt.SmoothTransformation))
        state = M.state_metrics(self.bands, score, log=self.log)
        self._fill_state_table(state)
        rec = M.recommend(self.summary, self.channels, state)
        self._update_final_label(rec, state)
        self.btn_rerun.setEnabled(True)
        self.btn_goto_intake.setEnabled(True)
        self.btn_goto_pka.setEnabled(True)
        self.tabs.setTabEnabled(2, True)
        self.pka_hint.setText("已就绪：点“自动发现 iFLiP3/BG/gate”，核对后跑分析")
        self._prefill_intake(res)
        self.log(f"完成: {res['mat']}")
        st = self.sessions.get(self._cur_key)
        if st is not None:
            st["_preparing"] = False
        self._refresh_session_list()

    def _fill_state_table(self, state):
        self.state_table.setRowCount(len(state))
        for r, (label, st) in enumerate(state.items()):
            frac = st["state_frac"]
            vals = [label, f"{st['dn_dw']:.2f}x", f"{st['rms_ratio']:.2f}x", f"{st['auc']:.3f}",
                    f"{100 * frac['wake']:.1f}", f"{100 * frac['nrem']:.1f}"]
            kind = next((c.kind for c in self.channels if c.label == label), "")
            for col, v in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(v)
                if col == 1 and kind == "eeg":
                    try:
                        good = float(v.rstrip("x")) >= 2.0
                    except ValueError:
                        good = False
                    item.setForeground(QtGui.QColor("#1E7B34" if good else "#444"))
                elif col == 2 and kind == "emg":
                    try:
                        good = float(v.rstrip("x")) >= 2.0
                    except ValueError:
                        good = False
                    item.setForeground(QtGui.QColor("#1E7B34" if good else "#444"))
                self.state_table.setItem(r, col, item)
        self.state_table.resizeColumnsToContents()

    def _update_final_label(self, rec, state):
        eeg_f, emg_f = rec.get("eeg_final"), rec.get("emg_final")
        chosen = f"{self.eeg_combo.currentText()}+{self.emg_combo.currentText()}"
        text = (f"<b>结论（REST 标签参与）</b><br>推荐 EEG → <b>{eeg_f or '—'}</b>，"
                f"EMG → <b>{emg_f or '—'}</b>；当前选择 {chosen}"
                + ("" if (eeg_f == self.eeg_combo.currentText()
                          and emg_f == self.emg_combo.currentText())
                   else "（不一致，可点“按推荐通道重跑”）") + "<br>")
        for label, st in state.items():
            kind = next((c.kind for c in self.channels if c.label == label), "")
            if kind == "eeg":
                text += f"{label}: δN/δW {st['dn_dw']:.2f}×（目标 ≥2×）<br>"
            elif kind == "emg":
                text += f"{label}: W/N RMS {st['rms_ratio']:.2f}×，AUC {st['auc']:.3f}（目标 ≥2×）<br>"
        self.conclusion_label.setText(text)

    def rerun_with_recommendation(self):
        if self.last_run is None:
            return
        rec = M.recommend(self.summary, self.channels,
                          M.state_metrics(self.bands, self.last_run["raw_score"], log=None))
        if rec.get("eeg_final"):
            self.eeg_combo.setCurrentText(rec["eeg_final"])
        if rec.get("emg_final"):
            self.emg_combo.setCurrentText(rec["emg_final"])
        self._default_recname()
        self.tabs.setCurrentIndex(0)
        self.run_rest()

    def open_run_dir(self):
        if self.last_run:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.last_run["run_dir"]))

    # ------------------------------------------------------------------ iFLiP3
    def _pka_add_row(self, spec=None):
        spec = dict(spec or {})
        row = self.pka_table.rowCount()
        self.pka_table.insertRow(row)

        label = QtWidgets.QLineEdit(spec.get("label", ""))
        label.setPlaceholderText("PKA / 5HT / ACh / DA")
        self.pka_table.setCellWidget(row, 0, label)

        btn_color = QtWidgets.QPushButton()
        btn_color.setProperty("color", spec.get("color", "#B02163"))
        self._paint_color_button(btn_color)
        btn_color.clicked.connect(self._pka_on_color_click)
        self.pka_table.setCellWidget(row, 1, btn_color)

        align = QtWidgets.QComboBox()
        align.addItems(["gate_window", "start_time"])
        align.setCurrentText(spec.get("align", "gate_window"))
        self.pka_table.setCellWidget(row, 2, align)

        apr = QtWidgets.QLineEdit()
        apr.setValidator(QtGui.QDoubleValidator(0.0, 0.2, 4, apr))
        if spec.get("apr") is not None:
            apr.setText(f"{float(spec['apr']):g}")
            apr.setPlaceholderText("如 0.07")
        else:
            apr.setPlaceholderText("必填")
            hint = spec.get("apr_hint")
            apr.setToolTip("未知神经递质名：请填 apr"
                           + (f"（文件头 state.afterpulseRatio = {hint}）" if hint is not None else ""))
        self.pka_table.setCellWidget(row, 3, apr)

        for col, key in ((4, "file"), (5, "bgfile"), (6, "gate")):
            path = str(spec.get(key) or "")
            auto = bool(spec.get("gate_auto")) if col == 6 else False
            text = _short_name(path)
            if col == 6 and auto and path:
                text = Path(path).name + "（自动）"
            btn = QtWidgets.QPushButton(text)
            tip = path
            if col == 6 and auto:
                match = spec.get("gate_match") or {}
                if match:
                    ds = match.get("delta_start_signed")
                    tip = (f"{path}\n自动匹配：Δstart "
                           f"{ds:+.1f} s, Δspan {match.get('delta_span', 0):+.3f} s, "
                           f"score {match.get('score', 0):.1f}"
                           if ds is not None else
                           f"{path}\n自动匹配：Δspan {match.get('delta_span', 0):+.3f} s, "
                           f"score {match.get('score', 0):.1f}")
                else:
                    tip = f"{path}\n自动匹配（运行阶段解析）"
            btn.setToolTip(tip)
            btn.setProperty("path", path)
            btn.setProperty("col", col)
            btn.setProperty("auto", auto)
            btn.setProperty("match", spec.get("gate_match"))
            btn.clicked.connect(self._pka_on_file_click)
            self.pka_table.setCellWidget(row, col, btn)
        self.pka_table.resizeColumnsToContents()
        self.pka_table.selectRow(row)

    def _fill_pka_table(self, series):
        """Replace the table with auto-discovered (or manually built) specs."""
        self.pka_table.setRowCount(0)
        for spec in series:
            self._pka_add_row(spec)

    def _row_of_button(self, btn, col):
        for r in range(self.pka_table.rowCount()):
            if self.pka_table.cellWidget(r, col) is btn:
                return r
        return -1

    def _pka_on_file_click(self):
        btn = self.sender()
        col = int(btn.property("col"))
        row = self._row_of_button(btn, col)
        if row >= 0:
            self.pka_table.selectRow(row)
            self._pka_pick(col, row)

    def _pka_on_color_click(self):
        btn = self.sender()
        row = self._row_of_button(btn, 1)
        if row >= 0:
            self.pka_table.selectRow(row)
            self._pka_pick_color(row)

    def _paint_color_button(self, btn):
        color = btn.property("color") or "#B02163"
        btn.setText(color)
        btn.setStyleSheet(f"background:{color}; color:white; font-family:Consolas;")

    def _pka_delete_row(self):
        row = self.pka_table.currentRow()
        if row < 0:
            QtWidgets.QMessageBox.warning(self, "先选一行", "请先在表格里选中一组")
            return
        self.pka_table.removeRow(row)

    def _pka_pick_color(self, row):
        btn = self.pka_table.cellWidget(row, 1)
        if btn is None:
            return
        color = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(btn.property("color") or "#B02163"), self, "选择颜色")
        if color.isValid():
            btn.setProperty("color", color.name())
            self._paint_color_button(btn)

    def _pka_pick(self, col, row=None):
        row = self.pka_table.currentRow() if row is None else row
        if row < 0:
            QtWidgets.QMessageBox.warning(self, "先选一行", "请先添加并选中一组")
            return
        start = str(self.rec_dir) if self.rec_dir else "E:/睡眠课题/神经递质/EEG EMG+PKA"
        if col in (4, 5):
            filt = "iFLiP3 (*.iFLiP3 *.iflip3);;All files (*)"
            title = "选择 iFLiP3 主文件" if col == 4 else "选择 BG 文件（可取消=零背景）"
        else:
            filt = "Intan analog (*.dat);;All files (*)"
            title = "选择对齐 dat（board-ANALOG-IN-*.dat）"
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, start, filt)
        if not path:
            return
        btn = self.pka_table.cellWidget(row, col)
        btn.setProperty("path", path)
        btn.setProperty("auto", False)
        btn.setProperty("match", None)
        btn.setText(_short_name(path))
        btn.setToolTip(path)
        if col == 4:
            lab = self.pka_table.cellWidget(row, 0)
            if lab is not None and not lab.text().strip():
                name = Path(path).name.upper()
                for token in ("PKA", "5HT", "ACH", "DA"):
                    if token in name:
                        lab.setText("ACh" if token == "ACH" else token)
                        break
                else:
                    lab.setText("PKA")

    def _pka_specs(self):
        specs = []
        labels = set()
        for r in range(self.pka_table.rowCount()):
            label = self.pka_table.cellWidget(r, 0).text().strip()
            color = self.pka_table.cellWidget(r, 1).property("color") or "#B02163"
            align = self.pka_table.cellWidget(r, 2).currentText()
            apr_txt = self.pka_table.cellWidget(r, 3).text().strip()
            paths = {}
            gate_auto = False
            gate_match = None
            for col, key in ((4, "file"), (5, "bgfile"), (6, "gate")):
                w = self.pka_table.cellWidget(r, col)
                val = (w.property("path") or "").strip()
                paths[key] = Path(val) if val else None
                if col == 6:
                    gate_auto = bool(w.property("auto"))
                    gate_match = w.property("match")
            if not label:
                raise ValueError(f"第 {r + 1} 组缺少标签")
            if label in labels:
                raise ValueError(f"标签重复: {label}")
            labels.add(label)
            if not apr_txt:
                raise ValueError(f"{label}: apr 必填（未知神经递质不会自动填）")
            try:
                apr = float(apr_txt)
            except ValueError:
                raise ValueError(f"{label}: apr 不是数字: {apr_txt}")
            if not (0.0 <= apr <= 0.2):
                raise ValueError(f"{label}: apr 应在 0–0.2（当前 {apr}）")
            if paths["file"] is None:
                raise ValueError(f"{label}: 未选择 iFLiP3 主文件")
            if not paths["file"].exists():
                raise ValueError(f"{label}: iFLiP3 主文件不存在: {paths['file']}")
            if paths["bgfile"] is not None and not paths["bgfile"].exists():
                raise ValueError(f"{label}: BG 文件不存在: {paths['bgfile']}")
            if align == "gate_window" and paths["gate"] is None and not gate_auto:
                raise ValueError(f"{label}: align=gate_window 时必须选择对齐 dat")
            if paths["gate"] is not None and not paths["gate"].exists():
                raise ValueError(f"{label}: 对齐 dat 不存在: {paths['gate']}")
            specs.append({"label": label, "color": color, "align": align, "apr": apr,
                          "file": str(paths["file"]),
                          "bgfile": str(paths["bgfile"]) if paths["bgfile"] else None,
                          "gate": str(paths["gate"]) if paths["gate"] else None,
                          "gate_auto": gate_auto, "gate_match": gate_match})
        return specs

    def discover_pka(self):
        if self.last_run is None:
            QtWidgets.QMessageBox.warning(self, "先跑 REST", "请先在页签②完成一次 REST 快检")
            return
        if self.rec_dir is None:
            return
        start = None
        if self.last_run.get("start"):
            try:
                start = datetime.fromisoformat(self.last_run["start"])
            except ValueError:
                start = None
        self.pka_log.clear()
        self.pka_log_line(f"=== 自动发现 {self.rec_dir} ===")
        self.btn_pka_discover.setEnabled(False)
        self.btn_pka_run.setEnabled(False)
        w = self._start_worker(workers.task_discover_pka, self.on_discover_done,
                               on_error=self._on_discover_error, log_to=self.pka_log_line,
                               owner=self._cur_key,
                               rec_dir=str(self.rec_dir), start=start)
        w.sig_progress.connect(self._on_progress)

    def _on_discover_error(self, msg):
        self.btn_pka_discover.setEnabled(True)
        self.btn_pka_run.setEnabled(True)
        self.pka_log_line("[错误] " + msg)
        QtWidgets.QMessageBox.critical(self, "自动发现失败", msg.splitlines()[0])

    def on_discover_done(self, res):
        self.btn_pka_discover.setEnabled(True)
        self.btn_pka_run.setEnabled(True)
        series = res.get("series") or []
        self._fill_pka_table(series)
        if series:
            labels = ", ".join(s["label"] for s in series)
            self.pka_hint.setText(f"发现 {len(series)} 组：{labels}；核对 gate 后点“跑 iFLiP3 分析”")
        else:
            self.pka_hint.setText("未发现 .iFLiP3；可跳过页签③直接登记，或手动添加一组")

    def run_pka(self):
        if self.last_run is None:
            QtWidgets.QMessageBox.warning(self, "先跑 REST", "请先在页签②完成一次 REST 快检")
            return
        if self.pka_table.rowCount() == 0:
            QtWidgets.QMessageBox.warning(self, "没有系列", "先“＋ 添加一组”并选择三个文件")
            return
        try:
            specs = self._pka_specs()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "配置不完整", str(exc))
            return
        start = None
        if self.last_run.get("start"):
            try:
                start = datetime.fromisoformat(self.last_run["start"])
            except ValueError:
                start = None
        self.pka_log.clear()
        self.pka_log_line(f"=== iFLiP3: {len(specs)} 组；run={self.last_run['run_dir']} ===")
        self.btn_pka_run.setEnabled(False)
        self.btn_pka_goto_intake.setEnabled(False)
        self.tabs.setCurrentIndex(2)
        w = self._start_worker(workers.task_pka, self.on_pka_done, on_error=self._on_pka_error,
                               log_to=self.pka_log_line, owner=self._cur_key,
                               run_dir=self.last_run["run_dir"], mat=self.last_run["mat"],
                               caches=self.caches, series=specs, start=start,
                               eeg_label=self.last_run["eeg_ch"], emg_label=self.last_run["emg_ch"],
                               rec_dir=str(self.rec_dir),
                               time_clip=self.last_run.get("time_clip"))
        w.sig_progress.connect(self._on_progress)

    def _on_pka_error(self, msg):
        self.btn_pka_run.setEnabled(True)
        self.pka_log_line("[错误] " + msg)
        QtWidgets.QMessageBox.critical(self, "iFLiP3 分析失败", msg.splitlines()[0])

    def on_pka_done(self, res):
        self.last_pka = res
        self.btn_pka_run.setEnabled(True)
        self.btn_pka_goto_intake.setEnabled(True)
        self.pka_hint.setText(f"完成：{len(res['series'])} 组；run 目录见页签④")
        for widget, path in ((self.pka_preview, res["overlay"]),
                             (self.qa_preview, res["qa"][0] if res["qa"] else None)):
            pix = QtGui.QPixmap(path) if path else QtGui.QPixmap()
            if not pix.isNull():
                widget.setPixmap(pix.scaled(760, 620, QtCore.Qt.KeepAspectRatio,
                                            QtCore.Qt.SmoothTransformation))
        rows = []
        for label, states in res["stats"].items():
            for name in ("Wake", "NREM", "REM"):
                st = states.get(name)
                if not st or not st.get("n"):
                    continue
                rows.append([label, name, str(st["n"]), f"{st['median']:.3f}", f"{st['mean']:.3f}"])
        self.pka_stats_table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for col, v in enumerate(vals):
                self.pka_stats_table.setItem(r, col, QtWidgets.QTableWidgetItem(v))
        self.pka_stats_table.resizeColumnsToContents()

        csvs = list(res.get("csv") or [])
        pka = next((c for c in csvs if "pka" in Path(c).stem.lower()), csvs[0] if csvs else None)
        nt = next((c for c in csvs if c != pka), None)
        self._set_attachments(pka, nt)

    def _set_attachments(self, pka_csv, nt_csv):
        self._pka_csv, self._nt_csv = pka_csv, nt_csv
        if pka_csv or nt_csv:
            text = []
            if pka_csv:
                text.append(f"pka_csv: {pka_csv}")
            if nt_csv:
                text.append(f"nt_csv: {nt_csv}")
            self.attach_label.setText("<br>".join(text))
        else:
            self.attach_label.setText("PKA/递质 CSV: 未附加")

    # ------------------------------------------------------------------ intake
    def closeEvent(self, ev):
        if self.annotate_panel is not None:
            try:
                self.annotate_panel.shutdown()
            except Exception as exc:  # noqa: BLE001 - close must not be blocked
                self.log(f"[warn] 标注台关闭时出错: {exc}")
        for w in list(self._workers):
            w.cancel()
        for w in list(self._workers):
            if not w.wait(3000):
                self.log("[warn] background task still running at close")
        super().closeEvent(ev)

    def _prefill_intake(self, res):
        sid, animal = intake.suggest_id(self.rec_dir)
        self.id_edit.setText(sid)
        self.animal_edit.setText(animal)
        self.hours_edit.setText(f"{res['duration'] / 3600:.2f} h")
        self.note_edit.setText(f"GUI REST 快检 run={Path(res['run_dir']).name}；"
                               f"EEG {res['eeg_ch']} / EMG {res['emg_ch']}")

    def _intake_request(self):
        if self.last_run is None:
            QtWidgets.QMessageBox.warning(self, "先分析", "请先在页签②跑一次 REST 快检")
            return None
        sid = self.id_edit.text().strip()
        animal = self.animal_edit.text().strip()
        try:
            hours = float(self.hours_edit.text().replace("h", "").strip())
        except ValueError:
            hours = self.last_run["duration"] / 3600.0
        edf = self.last_run.get("edf")
        if not edf:
            QtWidgets.QMessageBox.warning(
                self, "缺少 EDF",
                "这条历史 run 的 run.json 里没有 edf 路径，无法登记；请重跑一次 REST 快检")
            return None
        return intake.IntakeRequest(
            id=sid, animal=animal, hours=hours,
            run_dir=Path(self.last_run["run_dir"]),
            edf_src=Path(edf),
            mat_src=Path(self.last_run["mat"]),
            note=self.note_edit.text().strip(),
            train=self.train_cb.isChecked(),
            pka_csv=Path(self._pka_csv) if self._pka_csv else None,
            nt_csv=Path(self._nt_csv) if self._nt_csv else None,
            category=self.category_combo.currentText().strip())

    def intake(self, dry_run):
        req = self._intake_request()
        if req is None:
            return
        if not dry_run:
            ok = QtWidgets.QMessageBox.question(
                self, "确认登记",
                f"将写入 dataset/ 并修改 rest_ft/configs/sessions.json：\n\n"
                f"id = {req.id}\nanimal = {req.animal}\nhours = {req.hours:.2f}\n"
                f"实验类型 = {req.category or '—'}\n\n继续？")
            if ok != QtWidgets.QMessageBox.Yes:
                return
        self.intake_log_line(f"=== {'dry-run' if dry_run else '登记'} {req.id} ===")
        self._start_worker(workers.task_intake, self._on_intake_done,
                           log_to=self.intake_log_line,
                           req=req, dataset_root=intake.DATASET, rest_ft_root=intake.REST_FT,
                           dry_run=dry_run)

    def _on_intake_done(self, rep):
        for line in (rep.get("problems") or []):
            self.intake_log_line(f"[refuse] {line}")
        if rep.get("ok"):
            if rep.get("dry_run"):
                self.intake_log_line("[dry-run] 未写入任何文件；确认后点“登记并建特征”")
            else:
                self.intake_log_line(f"[done] dataset run: {rep.get('run_dst')}")
                self.intake_log_line(f"[done] edf: {rep.get('edf_dst')}")
                self.btn_annotate.setEnabled(True)
                if self.annotate_panel is not None:
                    self.annotate_panel.refresh_sessions()
                QtWidgets.QMessageBox.information(self, "已登记",
                                                  f"{rep['record']['id']} 已加入训练数据集并建好特征。\n"
                                                  "下一步点“打开标注台标注”。")
        else:
            QtWidgets.QMessageBox.warning(self, "未登记", "存在冲突或缺失文件，详见日志")

    def open_annotation(self):
        sid = self.id_edit.text().strip()
        if not sid:
            return
        try:
            panel = self._ensure_annotate_panel()
        except Exception as exc:  # noqa: BLE001
            self.intake_log_line(f"标注台加载失败: {exc}")
            return
        self.tabs.setCurrentIndex(4)
        panel.refresh_sessions()
        panel.open_session(sid)
        self.intake_log_line(f"已在页签⑤ 打开: {sid}")


# ------------------------------------------------------------------- self test
def run_self_test(rec=None):
    rec = Path(rec or r"E:\睡眠课题\睡眠结构\7034_261111_095934")
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    channels = C.detect_channels(rec)
    caches = {}
    for c in channels:
        hit = C.find_cache(c.path, c.size)
        if hit is not None:
            caches[c.label] = hit
    mat = ROOT_EEG / "results" / "7034emg2_20261117_104622" / "7034emg2_REST_V2.0.mat"
    if caches:
        win.channels, win.caches = channels, caches
        win.duration = C.duration_from_channels(channels)
        win.viewer.set_channels(channels, caches, win.duration)
        win.viewer.set_envelopes({l: C.envelope(p) for l, p in caches.items()})

        # 120 s and 600 s must draw the envelope fill (the >60 s regression).
        for screen in (600, 120):
            idx = SCREEN_CHOICES.index(screen)
            win.viewer.screen_combo.setCurrentIndex(idx)
            app.processEvents()
            for row in win.viewer.rows.values():
                assert row["fill"].isVisible(), screen
                assert row["fill"].path().elementCount() > 0, screen

        # Exercise the state strip / shading / spectrogram row / raw zoom with
        # synthetic or already-on-disk data (no files are written).
        if mat.exists():
            win.viewer.set_state(M._load_raw_score(mat))
            app.processEvents()
            # a clipped run's states must sit at their true position, not at 0
            win.viewer.set_state(M._load_raw_score(mat), t0_s=3600.0)
            app.processEvents()
            pt = win.viewer._state_img.mapToView(QtCore.QPointF(0.0, 0.0))
            assert abs(pt.x() - 3600.0) <= 1.0, ("state strip offset lost", pt.x())
            # the state strip uses a blank 70 px axis so its viewbox lines up
            # with every other row (a hidden axis made the strip overhang)
            sr = win.viewer.state_plot.getViewBox().sceneBoundingRect()
            mr = win.viewer.master.getViewBox().sceneBoundingRect()
            assert abs(sr.left() - mr.left()) <= 1.0 and abs(sr.right() - mr.right()) <= 1.0, \
                ("state strip misaligned", sr, mr)
            assert any(row["shade"].isVisible() for row in win.viewer.rows.values())
        spec = np.random.default_rng(0).normal(size=(60, 400)).astype(np.float32)
        win.viewer.set_spectrogram("EEG1", spec, np.linspace(0.5, 30, 60), np.arange(400) * 50.0)
        win.viewer.master.setXRange(0, 30)          # triggers the 1 kHz sample path
        app.processEvents()
        assert any(row["raw"].isVisible() for row in win.viewer.rows.values())
    assert win.tabs.count() == 5
    # tab ⑤ hosts the rest_ft annotation panel (lazy import, no session opened
    # -> no annotation file written) and hides the pipeline run list.
    assert win.tabs.tabText(4).startswith("⑤")
    win.tabs.setCurrentIndex(4)
    app.processEvents()
    panel = win.annotate_panel
    assert panel is not None and panel.view is None
    assert panel.session_list.count() > 0
    assert win.session_panel.isHidden()
    assert pg.getConfigOption("imageAxisOrder") == "col-major", \
        pg.getConfigOption("imageAxisOrder")
    assert panel.img_rest.axisOrder == "row-major" and panel.img_spec.axisOrder == "row-major"
    win.tabs.setCurrentIndex(0)
    app.processEvents()
    assert not win.session_panel.isHidden()
    win._pka_add_row()
    assert win.pka_table.rowCount() == 1
    assert (win.pka_table.cellWidget(0, 6).property("path") or "") == ""
    win.pka_table.selectRow(0)
    win._pka_delete_row()
    assert win.pka_table.rowCount() == 0

    # Auto-discovery (header-only, no gate scan) on the real 7004 layout.
    rec7004 = Path(r"E:/睡眠课题/神经递质/EEG EMG+PKA/5HT+PKA/Animal7004"
                   r"/7004_261030_180632")
    if rec7004.exists():
        series = P.discover_series(rec7004, resolve_gates=False, log=lambda s: None)
        assert len(series) == 2, series
        win._fill_pka_table(series)
        labels = {win.pka_table.cellWidget(r, 0).text() for r in range(win.pka_table.rowCount())}
        assert labels == {"PKA", "5HT"}, labels
        aprs = {win.pka_table.cellWidget(r, 0).text(): win.pka_table.cellWidget(r, 3).text()
                for r in range(win.pka_table.rowCount())}
        assert aprs["PKA"] == "0.03" and aprs["5HT"] == "0.078", aprs
        for r in range(win.pka_table.rowCount()):
            gate = win.pka_table.cellWidget(r, 6)
            assert gate.property("auto") is True and (gate.property("path") or "") == "", r
            assert win.pka_table.cellWidget(r, 4).property("path"), r

        # Unknown neurotransmitter: apr stays empty and running must refuse.
        ne = dict(series[0])
        ne.update(label="NE", apr=None, apr_hint=0.078)
        win._fill_pka_table([ne])
        try:
            win._pka_specs()
            raise AssertionError("unknown label with blank apr should be refused")
        except ValueError as exc:
            assert "apr" in str(exc), exc

    n_rows = len(win.viewer.rows)   # captured before the multi-session block (it clears the viewer)
    # multi-session panel: add, dedupe, stash/restore round trip, name-conflict
    # detection (all synchronous — no dialogs, no waiting on workers)
    caches_before = dict(win.caches)
    key = win._add_session(Path(rec), prepare_now=False)
    assert key is not None and Path(win.sessions[key]["rec_dir"]) == Path(rec)
    assert win.session_list.count() == 1, win.session_list.count()
    assert win.caches == {}, "a fresh session must start with empty state"
    assert win._add_session(Path(rec), prepare_now=False) == key   # duplicate -> switch
    assert win.session_list.count() == 1
    win.sessions[key].update(caches=dict(caches_before), duration=win.duration)
    win._restore_fields(key)
    assert win.caches == caches_before, "stash/restore round trip failed"
    fake = {"a": {"recname_text": "7007"}, "b": {"recname_text": "7007"},
            "c": {"recname_text": "7008"}}
    assert win._batch_name_conflicts(fake) == {"7007": ["a", "b"]}
    assert "准备" in win._session_label(key, win.sessions[key]) or "已" in win._session_label(key, win.sessions[key])

    # intake category: default from the raw path, manual choice survives stash,
    # and _intake_request forwards it (no files are written).
    assert win.category_combo.count() == len(intake.CATEGORIES)
    assert win.category_combo.currentText() == "EEG/EMG only", win.category_combo.currentText()
    win.category_combo.setCurrentText("5HT+PKA")
    win._stash()
    assert win.sessions[key]["intake_category"] == "5HT+PKA"
    win.last_run = {"run_dir": str(Path(rec)), "edf": str(Path(rec) / "fake.edf"),
                    "mat": str(Path(rec) / "fake_REST_V2.0.mat"),
                    "duration": win.duration or 3600.0}
    win.id_edit.setText("7040_261114")
    win.animal_edit.setText("7040")
    win.hours_edit.setText("1.00 h")
    req = win._intake_request()
    assert req is not None and req.category == "5HT+PKA", req

    QtCore.QTimer.singleShot(700, app.quit)
    app.exec()
    assert n_rows == len(channels), (n_rows, len(channels))
    assert win.viewer.time_axis is not None
    print(f"PASS gui self-test: 5 tabs, {n_rows} channel rows, {len(caches)} cached signals, "
          f"state strip={'yes' if mat.exists() else 'skipped'}, 120/600 s envelope fill, "
          f"raw zoom, PKA auto-discovery + unknown-apr refusal")
    return 0


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    ap_args = [a for a in argv[1:] if not a.startswith("--")]
    if "--self-test" in argv:
        rec = ap_args[0] if ap_args else None
        return run_self_test(rec)
    app = QtWidgets.QApplication(argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
