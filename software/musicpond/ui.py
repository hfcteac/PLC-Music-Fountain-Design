"""PyQt6 控制台：参数调节、实时曲线、频段/灯光条、PLC 状态。"""
from __future__ import annotations

import functools
import inspect
import os
import threading
import time
import traceback
from collections import deque
from typing import Callable, List

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from .audio import list_input_devices
from .config import AppConfig
from .dsp import BAND_LABELS
from .engine import Engine, FileEngine
from .media import MediaPlayer, analyze_media
from .network import check_bind_ip, list_interfaces, test_tcp
from .outputs import PlcOutput, VirtualOutput, status_bits_of, status_summary
from .preview import MediaPreview

MEDIA_FILTER = ("媒体文件 (*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.mp4 "
                "*.mkv *.avi *.mov *.wmv);;所有文件 (*.*)")


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return "%02d:%02d" % (seconds // 60, seconds % 60)


_UI_LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "error.log")


def _report_ui_error(who: str) -> None:
    text = traceback.format_exc()
    try:
        with open(_UI_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write("\n[%s] %s\n%s\n"
                     % (time.strftime("%Y-%m-%d %H:%M:%S"), who, text))
    except Exception:
        pass
    try:
        print("[界面异常] %s\n%s" % (who, text))
    except Exception:
        pass


def guarded(fn):
    """槽函数兜底。

    PyQt6 里任何未被捕获的异常都会走到 qFatal()，进程直接 abort，
    用户看到的就是“卡一下然后闪退”。所以所有接到信号上的方法都要裹一层。

    信号常常带参数（例如 currentIndexChanged 带 int），而槽只要 self，
    PyQt 原本会自动丢掉多余参数；包了一层之后必须由我们照做。
    """
    try:
        params = list(inspect.signature(fn).parameters.values())
        limit = sum(1 for p in params
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))
        varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
    except (TypeError, ValueError):
        limit, varargs = None, True

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            if limit is not None and not varargs and len(args) > limit:
                args = args[:limit]
            return fn(*args, **kwargs)
        except Exception:
            _report_ui_error(fn.__name__)
            return None

    return wrapper


class _LoadWorker(QThread):
    loaded = pyqtSignal(object, object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(float)

    def __init__(self, path: str, parent=None) -> None:
        super().__init__(parent)
        self.path = path
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            track, signal = analyze_media(self.path,
                                          progress=self.progress.emit,
                                          cancel=self._cancel.is_set)
            if self._cancel.is_set():
                return
            self.loaded.emit(track, signal)
        except Exception as exc:
            if not self._cancel.is_set():
                self.failed.emit(str(exc))

STYLE = """
QWidget { background-color: #0b0f14; color: #d8e0e8;
          font-family: "Microsoft YaHei", "Segoe UI"; font-size: 12px; }
QGroupBox { border: 1px solid #1e2733; border-radius: 6px; margin-top: 12px;
            padding: 10px 8px 6px 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; color: #7e8b99;
                   padding: 0 4px; }
QPushButton { background: #18212c; border: 1px solid #24303d;
              border-radius: 4px; padding: 6px 14px; }
QPushButton:hover { background: #1f2b38; }
QPushButton:disabled { color: #4a5561; }
QComboBox, QLineEdit, QSpinBox { background: #0f151d;
              border: 1px solid #24303d; border-radius: 4px; padding: 3px 6px; }
QComboBox QAbstractItemView { background: #0f151d; selection-background-color: #1c3a4a; }
QSlider::groove:horizontal { height: 4px; background: #1c2632; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #2b6f88; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; border-radius: 6px;
                             background: #4cc9f0; }
QScrollArea { border: none; }
QPlainTextEdit { background: #080c11; border: 1px solid #1e2733;
                 border-radius: 4px; }
QTabWidget::pane { border: 1px solid #1e2733; }
"""


class ParamRow(QWidget):
    changed = pyqtSignal(float)

    def __init__(self, title: str, lo: float, hi: float, value: float,
                 decimals: int = 2, suffix: str = "", parent=None) -> None:
        super().__init__(parent)
        self._lo = float(lo)
        self._hi = float(hi)
        self._dec = int(decimals)
        self._suffix = suffix

        self.title = QLabel(title)
        self.title.setFixedWidth(78)
        self.title.setStyleSheet("color:#8b98a5;")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.value_label = QLabel()
        self.value_label.setFixedWidth(58)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight
                                      | Qt.AlignmentFlag.AlignVCenter)
        self.value_label.setStyleSheet("color:#4cc9f0;")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.title)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.value_label)

        self.slider.valueChanged.connect(self._on_slide)
        self.set_value(value)

    def _to_value(self, ival: int) -> float:
        return self._lo + (self._hi - self._lo) * ival / 1000.0

    def _to_ival(self, value: float) -> int:
        if self._hi <= self._lo:
            return 0
        ratio = (float(value) - self._lo) / (self._hi - self._lo)
        return int(round(max(0.0, min(1.0, ratio)) * 1000.0))

    def _fmt(self, value: float) -> str:
        return ("%.*f%s" % (self._dec, value, self._suffix))

    def _on_slide(self, ival: int) -> None:
        value = self._to_value(ival)
        self.value_label.setText(self._fmt(value))
        self.changed.emit(value)

    def set_value(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self._to_ival(value))
        self.slider.blockSignals(False)
        self.value_label.setText(self._fmt(float(value)))


class BarStrip(QWidget):
    def __init__(self, labels: List[str], color: str = "#4cc9f0",
                 parent=None) -> None:
        super().__init__(parent)
        self.labels = list(labels)
        self.color = QColor(color)
        self.values = [0.0] * len(self.labels)
        self.setMinimumHeight(118)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)

    def set_values(self, values) -> None:
        n = len(self.labels)
        vals = [float(v) for v in list(values)[:n]]
        while len(vals) < n:
            vals.append(0.0)
        self.values = vals
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        n = max(1, len(self.labels))
        label_h = 16.0
        top = 2.0
        area = max(10.0, h - label_h - top)
        slot = w / n

        for i, value in enumerate(self.values):
            x = slot * i + slot * 0.16
            bw = slot * 0.68
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 16))
            painter.drawRoundedRect(QRectF(x, top, bw, area), 3.0, 3.0)

            v = max(0.0, min(1.0, value))
            bh = area * v
            if bh > 1.0:
                painter.setBrush(self.color)
                painter.drawRoundedRect(
                    QRectF(x, top + area - bh, bw, bh), 3.0, 3.0)

            painter.setPen(QColor("#6f7d8b"))
            painter.drawText(
                QRectF(slot * i, h - label_h, slot, label_h),
                int(Qt.AlignmentFlag.AlignCenter),
                self.labels[i])


class PlcDialog(QDialog):
    def __init__(self, cfg: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg.plc
        self.map_cfg = cfg.mapping
        self.setWindowTitle("PLC / Modbus TCP 设置")
        self.setMinimumWidth(420)

        form = QFormLayout()
        self.host = QLineEdit(self.cfg.host)
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(self.cfg.port)
        self.unit = QSpinBox()
        self.unit.setRange(0, 247)
        self.unit.setValue(self.cfg.unit)

        self.nic = QComboBox()
        self.nic.addItem("自动（按系统路由）", "")
        for iface in list_interfaces():
            self.nic.addItem("%s  %s" % (iface["name"], iface["ip"]),
                             iface["ip"])
        idx_nic = self.nic.findData(self.cfg.bind_ip)
        self.nic.setCurrentIndex(max(0, idx_nic))

        self.base = QSpinBox()
        self.base.setRange(0, 65000)
        self.base.setValue(self.cfg.base)
        self.speed_off = QSpinBox()
        self.speed_off.setRange(0, 200)
        self.speed_off.setValue(self.cfg.speed_offset)
        self.fbspeed_off = QSpinBox()
        self.fbspeed_off.setRange(0, 200)
        self.fbspeed_off.setValue(self.cfg.fb_speed_offset)
        self.fbenc_off = QSpinBox()
        self.fbenc_off.setRange(0, 200)
        self.fbenc_off.setValue(self.cfg.fb_encoder_offset)
        self.cmd_off = QSpinBox()
        self.cmd_off.setRange(0, 200)
        self.cmd_off.setValue(self.cfg.cmd_offset)
        self.cmdrd_off = QSpinBox()
        self.cmdrd_off.setRange(0, 200)
        self.cmdrd_off.setValue(self.cfg.status_offset)
        self.hb_off = QSpinBox()
        self.hb_off.setRange(0, 200)
        self.hb_off.setValue(self.cfg.hb_offset)
        self.light_off = QSpinBox()
        self.light_off.setRange(0, 200)
        self.light_off.setValue(self.cfg.light_offset)

        self.rpm_max = QSpinBox()
        self.rpm_max.setRange(100, 1500)
        self.rpm_max.setSingleStep(50)
        self.rpm_max.setValue(int(round(self.map_cfg.rpm_max)))
        self.light_scale = QSpinBox()
        self.light_scale.setRange(10, 32767)
        self.light_scale.setValue(self.cfg.light_scale)
        self.run_cmd = QSpinBox()
        self.run_cmd.setRange(0, 65535)
        self.run_cmd.setDisplayIntegerBase(16)
        self.run_cmd.setPrefix("0x")
        self.run_cmd.setValue(self.cfg.run_command)
        self.stop_cmd = QSpinBox()
        self.stop_cmd.setRange(0, 65535)
        self.stop_cmd.setDisplayIntegerBase(16)
        self.stop_cmd.setPrefix("0x")
        self.stop_cmd.setValue(self.cfg.stop_command)

        form.addRow("IP 地址", self.host)
        form.addRow("端口", self.port)
        form.addRow("从站号", self.unit)
        form.addRow("绑定网卡", self.nic)
        form.addRow("起始寄存器", self.base)
        form.addRow("给定转速偏移（写）", self.speed_off)
        form.addRow("变频器转速偏移（读）", self.fbspeed_off)
        form.addRow("编码器转速偏移（读）", self.fbenc_off)
        form.addRow("控制字偏移（写）", self.cmd_off)
        form.addRow("状态字偏移（读）", self.cmdrd_off)
        form.addRow("心跳偏移（写）", self.hb_off)
        form.addRow("灯光偏移（写）", self.light_off)
        form.addRow("最高转速 rpm", self.rpm_max)
        form.addRow("灯光满量程", self.light_scale)
        form.addRow("运行命令字", self.run_cmd)
        form.addRow("停止命令字", self.stop_cmd)

        note = QLabel(
            "寄存器表（地址 = 起始寄存器 + 偏移，默认起始 0 即 40001）：\n"
            "  40001  给定转速        写  0–1500 rpm\n"
            "  40002  变频器转速      读  变频器内部实际转速\n"
            "  40003  编码器转速      读  编码器反馈转速\n"
            "  40004  控制字          写  047F=运行 / 047E=停止\n"
            "  40005  状态字          读  G120 状态字 ZSW1\n"
            "  40006  心跳            写  每 50 ms +1\n"
            "  40007–40014  灯光 1–8  写  0–1000\n"
            "电脑做 Modbus TCP 客户端，PLC 做服务端；\n"
            "只写可写地址，40002/40003/40005 只读不写；断线 2 s 自动重连。\n"
            "启动时会先发一次 047E，保持片刻再发 047F。")
        note.setStyleSheet("color:#8b98a5; font-size:11px; font-family:Consolas;")

        self.btn_test = QPushButton("测试 TCP 连接（按当前绑定网卡）")
        self.btn_test.clicked.connect(self._test_connection)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(note)
        lay.addWidget(self.btn_test)
        lay.addWidget(buttons)

    def _test_connection(self) -> None:
        host = self.host.text().strip()
        port = self.port.value()
        bind_ip = self.nic.currentData() or ""
        if not host:
            QMessageBox.warning(self, "连接测试", "请先填写 PLC 的 IP 地址")
            return
        if bind_ip and not check_bind_ip(bind_ip):
            QMessageBox.warning(
                self, "连接测试",
                "本机没有 %s 这个地址。\r\n\r\n"
                "这一项要选“本机网卡的 IP”，不是 PLC 的 IP。\r\n"
                "如果不确定，就选“自动（按系统路由）”。" % bind_ip)
            return

        # 放到后台线程，别让界面卡住（连不通时要等超时）
        self.btn_test.setEnabled(False)
        self.btn_test.setText("测试中…")
        box = {}

        def work() -> None:
            box["r"] = test_tcp(host, port, bind_ip, timeout=1.2)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def poll() -> None:
            if thread.is_alive():
                QTimer.singleShot(60, poll)
                return
            self.btn_test.setEnabled(True)
            self.btn_test.setText("测试 TCP 连接（按当前绑定网卡）")
            ok, message = box.get("r", (False, "超时"))
            if ok:
                QMessageBox.information(self, "连接测试", message)
            else:
                QMessageBox.warning(self, "连接测试", "失败: %s" % message)

        QTimer.singleShot(60, poll)

    def _accept(self) -> None:
        self.cfg.host = self.host.text().strip() or "127.0.0.1"
        self.cfg.port = self.port.value()
        self.cfg.unit = self.unit.value()
        self.cfg.bind_ip = self.nic.currentData() or ""
        self.cfg.base = self.base.value()
        self.cfg.speed_offset = self.speed_off.value()
        self.cfg.fb_speed_offset = self.fbspeed_off.value()
        self.cfg.fb_encoder_offset = self.fbenc_off.value()
        self.cfg.cmd_offset = self.cmd_off.value()
        self.cfg.status_offset = self.cmdrd_off.value()
        self.cfg.hb_offset = self.hb_off.value()
        self.cfg.light_offset = self.light_off.value()
        self.map_cfg.rpm_max = float(self.rpm_max.value())
        self.cfg.speed_limit = int(self.rpm_max.value())
        self.cfg.light_scale = self.light_scale.value()
        self.cfg.run_command = self.run_cmd.value()
        self.cfg.stop_command = self.stop_cmd.value()
        self.accept()


class MainWindow(QMainWindow):
    HISTORY = 900
    # 状态字里挑出来常看的几位：接通就绪/运行就绪/运行使能/故障/禁止合闸/报警/控制请求
    STATUS_SHOW_BITS = [0, 1, 2, 3, 6, 7, 9]
    # PLC 写线程是普通线程，不能直接碰界面控件；统一用信号排队回主线程
    logMessage = pyqtSignal(str)

    def __init__(self, cfg: AppConfig, cfg_path: str,
                 base_dir: str = "") -> None:
        super().__init__()
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.base_dir = base_dir or os.path.dirname(os.path.abspath(cfg_path))
        self.engine = None
        self.output = None
        self.rows = {}
        self._retired = []   # 停止超时还没退出的引擎，保留引用避免线程被析构

        self.track = None
        self.player = None
        self.loader = None
        self._seeking = False
        self._loading = False
        self._pending_autoplay = False

        # 换电脑后旧路径不存在，直接剔除，避免一堆“载入失败”
        existing = [p for p in cfg.media.playlist
                    if os.path.exists(self._resolve_path(p))]
        if len(existing) != len(cfg.media.playlist):
            cfg.media.playlist = existing
            if cfg.media.index >= len(existing):
                cfg.media.index = 0

        self.hist_h = deque(maxlen=self.HISTORY)
        self.hist_target = deque(maxlen=self.HISTORY)
        self.hist_fb = deque(maxlen=self.HISTORY)

        self.setWindowTitle("MusicPond · 单电机音乐喷泉控制台")
        self.resize(1320, 840)
        self.setMinimumSize(1120, 720)
        pg.setConfigOptions(antialias=True, background="#0b0f14",
                            foreground="#8b98a5")
        self._build()
        self._refresh_devices()
        self._sync_from_cfg()
        self._log("就绪。默认虚拟输出，调好曲线后再切 PLC。")

    # ---------------- 界面 ----------------

    def _build(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        root.addLayout(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._build_left(), 0)
        body.addLayout(self._build_right(), 1)
        root.addLayout(body, 1)

        root.addLayout(self._build_player())

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        self.log_view.setFixedHeight(96)
        root.addWidget(self.log_view)
        # 队列连接：PLC 线程 emit 后由主线程真正写控件
        self.logMessage.connect(self._log)

    def _build_header(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(8)

        bar.addWidget(QLabel("模式"))
        self.combo_mode = QComboBox()
        self.combo_mode.setMaximumWidth(150)
        self.combo_mode.addItem("媒体文件", "file")
        self.combo_mode.addItem("实时回环", "live")
        self.combo_mode.setToolTip(
            "媒体文件：程序自己解码并播放，可拖动进度、可看视频\n"
            "实时回环：抓电脑正在播放的声音（QQ音乐/浏览器等）")
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        bar.addWidget(self.combo_mode)
        bar.addSpacing(8)

        self.btn_start = QPushButton("启动控制")
        self.btn_start.setStyleSheet(
            "QPushButton{background:#10566b;border-color:#2b8aa8;}")
        self.btn_start.setToolTip("启动引擎：分析音乐并按节拍控制 PLC")
        self.btn_start.clicked.connect(lambda: self._start())
        self.btn_stop = QPushButton("停止控制")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("停止引擎：PLC 转速清零并写停止命令 0x047E")
        self.btn_stop.clicked.connect(self._stop)

        bar.addWidget(self.btn_start)
        bar.addWidget(self.btn_stop)

        bar.addSpacing(12)
        bar.addWidget(QLabel("输入"))
        self.combo_dev = QComboBox()
        self.combo_dev.setMinimumWidth(300)
        self.combo_dev.setMaximumWidth(440)
        self.combo_dev.setSizePolicy(QSizePolicy.Policy.Preferred,
                                     QSizePolicy.Policy.Fixed)
        self.combo_dev.currentIndexChanged.connect(self._on_device_changed)
        bar.addWidget(self.combo_dev)
        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self._refresh_devices)
        bar.addWidget(btn_refresh)

        bar.addSpacing(12)
        bar.addWidget(QLabel("输出"))
        self.combo_out = QComboBox()
        self.combo_out.setMaximumWidth(190)
        self.combo_out.addItem("虚拟（不接硬件）", "virtual")
        self.combo_out.addItem("PLC · Modbus TCP", "plc")
        self.combo_out.setToolTip(
            "虚拟：只显示曲线，不写硬件，用于先调参数\n"
            "PLC：按 20Hz 把转速/控制字/心跳/灯光写到 PLC")
        self.combo_out.currentIndexChanged.connect(self._on_output_changed)
        bar.addWidget(self.combo_out)
        btn_plc = QPushButton("PLC 设置")
        btn_plc.clicked.connect(self._open_plc)
        bar.addWidget(btn_plc)

        bar.addStretch(1)
        self.lbl_state = QLabel("已停止")
        self.lbl_state.setStyleSheet("color:#6f7d8b; font-size:15px;")
        bar.addWidget(self.lbl_state)
        return bar

    def _build_left(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(330)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        g_media = QGroupBox("播放列表")
        g_media.setLayout(QVBoxLayout())
        g_media.layout().setSpacing(4)
        self.list_media = QListWidget()
        self.list_media.setFixedHeight(118)
        self.list_media.itemDoubleClicked.connect(self._on_playlist_double)
        g_media.layout().addWidget(self.list_media)
        media_btns = QHBoxLayout()
        media_btns.setSpacing(4)
        btn_add = QPushButton("添加")
        btn_add.clicked.connect(self._on_add_files)
        btn_del = QPushButton("移除")
        btn_del.clicked.connect(self._on_remove_file)
        btn_clear = QPushButton("清空")
        btn_clear.clicked.connect(self._on_clear_files)
        media_btns.addWidget(btn_add)
        media_btns.addWidget(btn_del)
        media_btns.addWidget(btn_clear)
        g_media.layout().addLayout(media_btns)
        lay.addWidget(g_media)

        g_audio = QGroupBox("音频与动态")
        g_audio.setLayout(QVBoxLayout())
        g_audio.layout().setSpacing(2)
        self._param(g_audio, "输入增益", 0.1, 4.0, "input_gain", 2,
                    tip="整体灵敏度：越大越容易冲高，太小水柱起不来")
        self._param(g_audio, "起音 ms", 5, 200, "attack_ms", 0,
                    tip="频段能量上升多快；越小越灵敏，太小吃鼓点会抖")
        self._param(g_audio, "释放 ms", 50, 800, "release_ms", 0,
                    tip="频段能量回落多快；越大越平滑")
        lay.addWidget(g_audio)

        g_band = QGroupBox("频段权重")
        g_band.setLayout(QVBoxLayout())
        g_band.layout().setSpacing(2)
        self._param(g_band, "低频", 0.0, 1.5, "w_low", 2,
                    tip="底鼓/贝斯，水柱起跳的主要来源")
        self._param(g_band, "中频", 0.0, 1.5, "w_mid", 2,
                    tip="人声/主旋律，增加细节起伏")
        self._param(g_band, "高频", 0.0, 1.5, "w_high", 2,
                    tip="镲片/齿音，少量即可，太多会抖")
        lay.addWidget(g_band)

        g_shape = QGroupBox("水型 / 单电机")
        g_shape.setLayout(QVBoxLayout())
        g_shape.layout().setSpacing(2)
        self._param(g_shape, "提前量", 0, 3000, "lead_ms", 0, " ms",
                    tip="补偿变频器斜坡：指令提前多少毫秒发出。\n"
                        "G120 从 0 加到 1500 转约 5 秒，一般 1000–2500 ms 最合适。")
        self._param(g_shape, "变频器斜坡", 1.0, 20.0, "vfd_ramp_s", 1, " s",
                    tip="变频器从 0 加到最高转速需要多少秒（G120 实测约 5 秒）。\n"
                        "这个值决定程序允许的加速度，设对了水柱才跟得上节奏。")
        self._param(g_shape, "能力余量", 0.30, 1.0, "accel_scale", 2,
                    tip="只使用电机能力的多少比例。0.85 比较稳，1.0 更猛但容易过冲。")
        self._param(g_shape, "轨迹平滑", 100, 2000, "smooth_ms", 0, " ms",
                    tip="目标转速的低通时间常数；越大越柔，越小越活。")
        self._param(g_shape, "起伏周期", 1, 8, "swell_beats", 0, " 拍",
                    tip="每几拍抬一次起伏：2≈每秒一次，4≈每小节一次。\n"
                        "太短电机跟不上，建议 2–4。")
        self._param(g_shape, "起伏幅度", 0.0, 0.50, "swell_gain", 2,
                    tip="节拍起伏占满量程的比例；想更猛就加大，但会被斜坡限速。")
        self._param(g_shape, "起伏回落", 0.3, 4.0, "swell_decay_s", 1, " s",
                    tip="一次起伏回落需要多久；和变频器减速时间接近最自然。")
        self._param(g_shape, "最低转速", 0, 800, "rpm_min", 0, " rpm",
                    tip="起伏的谷底；设 0 可以让水柱完全落下来。")
        self._param(g_shape, "最高转速", 300, 1500, "rpm_max", 0, " rpm",
                    tip="起伏的峰顶，硬上限 1500。")
        self._param(g_shape, "转速曲线", 0.50, 2.50, "curve", 2,
                    tip="1=线性；>1 中低段更细腻；<1 更容易冲高。")
        self._param(g_shape, "静音停泵", 0, 10.0, "silence_stop_s", 1, " s",
                    tip="连续静音多久后停泵；0=从不停。")

        self.lbl_ramp = QLabel("")
        self.lbl_ramp.setStyleSheet("color:#6f7d8b; font-size:11px;")
        self.lbl_ramp.setWordWrap(True)
        g_shape.layout().addWidget(self.lbl_ramp)

        row_rhythm = QHBoxLayout()
        lbl_rhythm = QLabel("风格")
        lbl_rhythm.setFixedWidth(78)
        lbl_rhythm.setStyleSheet("color:#8b98a5;")
        self.combo_rhythm = QComboBox()
        self.combo_rhythm.addItem("动态跟随（推荐）", "follow")
        self.combo_rhythm.addItem("节拍起伏", "beat")
        self.combo_rhythm.addItem("平缓渐变", "smooth")
        self.combo_rhythm.setToolTip(
            "动态跟随：跟着音乐强弱大范围起伏，幅度最大\n"
            "节拍起伏：在跟随的基础上每几拍额外抬一下\n"
            "平缓渐变：变化最慢，适合抒情歌")
        self.combo_rhythm.currentIndexChanged.connect(self._on_rhythm_mode)
        row_rhythm.addWidget(lbl_rhythm)
        row_rhythm.addWidget(self.combo_rhythm, 1)
        g_shape.layout().addLayout(row_rhythm)

        lay.addWidget(g_shape)

        g_manual = QGroupBox("手动调试（直接给转速）")
        g_manual.setLayout(QVBoxLayout())
        g_manual.layout().setSpacing(4)
        self.chk_manual = QCheckBox("手动模式（忽略音乐）")
        self.chk_manual.setToolTip("勾上后直接按下面的转速下发，不看音乐")
        self.chk_manual.toggled.connect(self._on_manual)
        g_manual.layout().addWidget(self.chk_manual)

        self.manual_row = ParamRow("转速", 0.0, 1500.0, float(self.cfg.mapping.manual_rpm), 0, " rpm")
        self.manual_row.changed.connect(self._on_manual_rpm)
        g_manual.layout().addWidget(self.manual_row)

        self.lbl_manual = QLabel("当前下发：0 rpm")
        self.lbl_manual.setStyleSheet("color:#6f7d8b; font-size:11px;")
        g_manual.layout().addWidget(self.lbl_manual)

        manual_tip = QLabel("提示：勾选手动模式后点“启动控制”，\n"
                            "转速会原样写到 40001，用来单独试变频器。")
        manual_tip.setStyleSheet("color:#6f7d8b; font-size:11px;")
        manual_tip.setWordWrap(True)
        g_manual.layout().addWidget(manual_tip)
        lay.addWidget(g_manual)

        g_light = QGroupBox("灯光（8 路预留）")
        g_light.setLayout(QVBoxLayout())
        g_light.layout().setSpacing(4)
        row = QHBoxLayout()
        lbl = QLabel("模式")
        lbl.setFixedWidth(78)
        lbl.setStyleSheet("color:#8b98a5;")
        self.combo_light = QComboBox()
        self.combo_light.addItem("频段直出", "band")
        self.combo_light.addItem("节拍脉冲", "pulse")
        self.combo_light.addItem("流水追逐", "chase")
        self.combo_light.addItem("关闭", "off")
        self.combo_light.currentIndexChanged.connect(self._on_light_mode)
        row.addWidget(lbl)
        row.addWidget(self.combo_light, 1)
        g_light.layout().addLayout(row)
        self._param(g_light, "亮度", 0.0, 1.0, "brightness", 2, owner="lights")
        lay.addWidget(g_light)

        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(348)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        return scroll

    def _build_player(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.btn_prev = QPushButton("上一曲")
        self.btn_prev.clicked.connect(self._play_prev)
        self.btn_prev.setToolTip("上一首（自动播放）")
        self.btn_rew = QPushButton("« 10s")
        self.btn_rew.clicked.connect(lambda: self._seek_relative(-10.0))
        self.btn_rew.setToolTip("快退 10 秒")
        self.btn_play = QPushButton("播放")
        self.btn_play.setMinimumWidth(64)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setToolTip("播放 / 暂停音乐（引擎需要先启动）")
        self.btn_pstop = QPushButton("回到开头")
        self.btn_pstop.clicked.connect(self._player_stop)
        self.btn_pstop.setToolTip("停止播放并回到开头（不会停引擎）")
        self.btn_ff = QPushButton("10s »")
        self.btn_ff.clicked.connect(lambda: self._seek_relative(10.0))
        self.btn_ff.setToolTip("快进 10 秒")
        self.btn_next = QPushButton("下一曲")
        self.btn_next.clicked.connect(self._play_next)
        self.btn_next.setToolTip("下一首（自动播放）")
        for btn in (self.btn_prev, self.btn_rew, self.btn_play,
                    self.btn_pstop, self.btn_ff, self.btn_next):
            bar.addWidget(btn)

        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setFixedWidth(104)
        self.lbl_time.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_time.setStyleSheet("color:#8b98a5;")
        bar.addWidget(self.lbl_time)

        self.slider_seek = QSlider(Qt.Orientation.Horizontal)
        self.slider_seek.setRange(0, 10000)
        self.slider_seek.setToolTip("拖动跳转播放位置")
        self.slider_seek.sliderPressed.connect(self._on_seek_pressed)
        self.slider_seek.sliderReleased.connect(self._on_seek_released)
        self.slider_seek.sliderMoved.connect(self._on_seek_moved)
        bar.addWidget(self.slider_seek, 1)

        vol_label = QLabel("音量")
        vol_label.setStyleSheet("color:#6f7d8b;")
        bar.addWidget(vol_label)
        self.slider_vol = QSlider(Qt.Orientation.Horizontal)
        self.slider_vol.setRange(0, 100)
        self.slider_vol.setFixedWidth(110)
        self.slider_vol.valueChanged.connect(self._on_volume)
        bar.addWidget(self.slider_vol)
        return bar

    def _build_right(self) -> QVBoxLayout:
        lay = QVBoxLayout()
        lay.setSpacing(8)

        self.plot = pg.PlotWidget()
        self.plot.setYRange(0.0, float(self.cfg.mapping.rpm_max), padding=0.02)
        self.plot.showGrid(x=True, y=True, alpha=0.12)
        self.plot.setLabel("bottom", "时间 (s)")
        self.plot.setLabel("left", "转速 (rpm)")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.addLegend(offset=(8, 6))
        # 深色：音乐希望达到的转速；黄色：真正写到 40001 的转速
        self.curve_target = self.plot.plot(
            pen=pg.mkPen("#5d7484", width=1.4), name="音乐希望转速")
        self.curve_h = self.plot.plot(
            pen=pg.mkPen("#ffb703", width=2.0), name="实际下发转速(40001)")
        # 绿色：PLC 读回来的变频器转速（40002），虚拟输出时不动
        self.curve_fb = self.plot.plot(
            pen=pg.mkPen("#2ec4b6", width=1.4), name="变频器反馈(40002)")

        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self.plot, 1)
        self.preview = MediaPreview()
        top.addWidget(self.preview, 0)
        lay.addLayout(top, 5)

        spec_box = QGroupBox("频谱跳动条")
        spec_lay = QVBoxLayout(spec_box)
        spec_lay.setContentsMargins(6, 14, 6, 6)
        self.bars_spec = BarStrip(list(BAND_LABELS), "#4cc9f0")
        spec_lay.addWidget(self.bars_spec)
        lay.addWidget(spec_box, 3)

        light_box = QGroupBox("灯光通道")
        light_lay = QVBoxLayout(light_box)
        light_lay.setContentsMargins(6, 14, 6, 6)
        self.bars_light = BarStrip([str(i + 1) for i in range(8)], "#ffb703")
        light_lay.addWidget(self.bars_light)
        lay.addWidget(light_box, 2)

        status = QHBoxLayout()
        status.setSpacing(16)
        self.lbl_bpm = self._stat(status, "BPM", "--")
        self.lbl_speed = self._stat(status, "给定转速", "0 rpm")
        self.lbl_fb = self._stat(status, "变频器反馈", "--")
        self.lbl_enc = self._stat(status, "编码器转速", "--")
        self.lbl_dev = self._stat(status, "输入设备", "--")
        self.lbl_out = self._stat(status, "PLC", "虚拟")
        status.addStretch(1)
        lay.addLayout(status)

        self.lbl_regs = QLabel("虚拟输出：不写 PLC")
        self.lbl_regs.setStyleSheet(
            "color:#6f7d8b; font-size:11px; font-family:Consolas;")
        lay.addWidget(self.lbl_regs)

        self.lbl_status = QLabel("状态字：--")
        self.lbl_status.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_status.setStyleSheet(
            "color:#8b98a5; font-size:12px; font-family:Consolas;")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)
        return lay

    def _stat(self, parent: QHBoxLayout, title: str, value: str) -> QLabel:
        box = QVBoxLayout()
        box.setSpacing(1)
        t = QLabel(title)
        t.setStyleSheet("color:#6f7d8b; font-size:11px;")
        v = QLabel(value)
        v.setStyleSheet("color:#d8e0e8; font-size:13px;")
        box.addWidget(t)
        box.addWidget(v)
        parent.addLayout(box)
        return v

    def _param(self, group: QGroupBox, title: str, lo: float, hi: float,
               key: str, decimals: int = 2, suffix: str = "",
               owner: str = "mapping", tip: str = "") -> ParamRow:
        target = getattr(self.cfg, owner)
        current = getattr(target, key)
        row = ParamRow(title, lo, hi, current, decimals, suffix)
        if tip:
            row.setToolTip(tip)
            row.slider.setToolTip(tip)
            row.title.setToolTip(tip)
            row.value_label.setToolTip(tip)
        row.changed.connect(
            lambda v, k=key, o=target: self._on_param(k, o, v))
        group.layout().addWidget(row)
        self.rows[(owner, key)] = (row, target)
        return row

    def _on_param(self, key: str, target, value: float) -> None:
        setattr(target, key, value)
        if key in ("vfd_ramp_s", "accel_scale", "rpm_max", "lead_ms"):
            self._refresh_ramp_label()

    # ---------------- 配置同步 ----------------

    def _sync_from_cfg(self) -> None:
        for (owner, key), (row, target) in self.rows.items():
            row.set_value(getattr(target, key))
        idx = self.combo_light.findData(self.cfg.lights.mode)
        self.combo_light.blockSignals(True)
        self.combo_light.setCurrentIndex(max(0, idx))
        self.combo_light.blockSignals(False)

        self.chk_manual.blockSignals(True)
        self.chk_manual.setChecked(bool(self.cfg.mapping.manual))
        self.chk_manual.blockSignals(False)

        idx_rhythm = self.combo_rhythm.findData(self.cfg.mapping.mode)
        self.combo_rhythm.blockSignals(True)
        self.combo_rhythm.setCurrentIndex(max(0, idx_rhythm))
        self.combo_rhythm.blockSignals(False)

        idx_out = self.combo_out.findData(
            "plc" if self.cfg.plc.enabled else "virtual")
        self.combo_out.blockSignals(True)
        self.combo_out.setCurrentIndex(max(0, idx_out))
        self.combo_out.blockSignals(False)

        mode_idx = self.combo_mode.findData(self.cfg.media.mode)
        self.combo_mode.blockSignals(True)
        self.combo_mode.setCurrentIndex(max(0, mode_idx))
        self.combo_mode.blockSignals(False)

        self.slider_vol.blockSignals(True)
        self.slider_vol.setValue(int(round(self.cfg.media.volume * 100)))
        self.slider_vol.blockSignals(False)

        self._refresh_playlist()
        self._apply_mode_ui()
        self.manual_row.set_value(float(self.cfg.mapping.manual_rpm))
        self._refresh_ramp_label()

    def _refresh_ramp_label(self) -> None:
        if not hasattr(self, "lbl_ramp"):
            return
        m = self.cfg.mapping
        ramp = max(0.5, float(m.vfd_ramp_s))
        accel = max(1.0, float(m.rpm_max) / ramp
                    * max(0.05, min(1.0, float(m.accel_scale))))
        travel = max(1.0, float(m.rpm_max)) / accel
        self.lbl_ramp.setText(
            "指令加速度上限 %.0f rpm/s（0→%d 需 %.1f s）\n"
            "提前量 %.0f ms —— 两者要搭得上，水柱才会跟着拍点走。"
            % (accel, int(m.rpm_max), travel, float(m.lead_ms)))

    def _on_light_mode(self) -> None:
        self.cfg.lights.mode = self.combo_light.currentData()

    def _on_rhythm_mode(self) -> None:
        self.cfg.mapping.mode = self.combo_rhythm.currentData() or "follow"

    def _on_manual(self, checked: bool) -> None:
        self.cfg.mapping.manual = bool(checked)
        if checked:
            self._log("手动模式：直接下发 %.0f rpm，忽略音乐"
                      % float(self.cfg.mapping.manual_rpm))
            # 手动调试不需要音乐，引擎没起来就顺手起来
            if self.engine is None:
                self._start(autoplay=False)
        else:
            self._log("手动模式关闭，回到音乐控制")

    def _on_manual_rpm(self, value: float) -> None:
        self.cfg.mapping.manual_rpm = max(0.0, min(1500.0, float(value)))
        self.lbl_manual.setText("当前下发：%.0f rpm" % self.cfg.mapping.manual_rpm)

    # ---------------- 模式 / 播放列表 ----------------

    def _resolve_path(self, path: str) -> str:
        if os.path.isabs(path):
            return os.path.normpath(path)
        return os.path.normpath(os.path.join(self.base_dir, path))

    def _store_path(self, path: str) -> str:
        """文件夹内的文件存相对路径，整个目录搬走也能用。"""
        full = os.path.normpath(os.path.abspath(path))
        try:
            rel = os.path.relpath(full, self.base_dir)
        except ValueError:
            return full
        return full if rel.startswith("..") else rel

    def _mode(self) -> str:
        return self.combo_mode.currentData() or "file"

    def _on_mode_changed(self) -> None:
        mode = self._mode()
        self.cfg.media.mode = mode
        self._stop()
        if self.player is not None:
            self.player.pause()
            self.btn_play.setText("播放")
        self._apply_mode_ui()
        self._log("切换到%s" % ("媒体文件模式" if mode == "file" else "实时回环模式"))

    def _apply_mode_ui(self) -> None:
        file_mode = self._mode() == "file"
        for widget in (self.btn_prev, self.btn_rew, self.btn_play,
                       self.btn_pstop, self.btn_ff, self.btn_next,
                       self.slider_seek, self.slider_vol, self.list_media):
            widget.setEnabled(file_mode)
        self.combo_dev.setEnabled(not file_mode)
        if file_mode and self.player is None:
            self.btn_play.setText("播放")

    def _refresh_playlist(self) -> None:
        self.list_media.clear()
        for path in self.cfg.media.playlist:
            full = self._resolve_path(path)
            item = QListWidgetItem(os.path.basename(full))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(full)
            self.list_media.addItem(item)
        if self.cfg.media.playlist:
            idx = max(0, min(len(self.cfg.media.playlist) - 1,
                             int(self.cfg.media.index)))
            self.list_media.setCurrentRow(idx)

    def _on_add_files(self) -> None:
        start = ""
        if self.cfg.media.playlist:
            start = os.path.dirname(self._resolve_path(self.cfg.media.playlist[0]))
        paths, _ = QFileDialog.getOpenFileNames(self, "添加音乐或视频",
                                                start, MEDIA_FILTER)
        if not paths:
            return
        existing = {self._resolve_path(p) for p in self.cfg.media.playlist}
        added = 0
        for path in paths:
            full = os.path.normpath(os.path.abspath(path))
            if full in existing:
                continue
            self.cfg.media.playlist.append(self._store_path(full))
            existing.add(full)
            added += 1
        self._refresh_playlist()
        self._log("已添加 %d 个文件" % added)

    def _on_remove_file(self) -> None:
        row = self.list_media.currentRow()
        if row < 0 or row >= len(self.cfg.media.playlist):
            return
        self._stop()
        if self.player is not None:
            self.player.close()
            self.player = None
            self.track = None
            self.preview.close_source()
        self.cfg.media.playlist.pop(row)
        self.cfg.media.index = min(row, max(0, len(self.cfg.media.playlist) - 1))
        self._refresh_playlist()
        self._clear_history()

    def _on_clear_files(self) -> None:
        self._stop()
        if self.player is not None:
            self.player.close()
            self.player = None
        self.track = None
        self.preview.close_source()
        self.cfg.media.playlist = []
        self.cfg.media.index = 0
        self._refresh_playlist()
        self._clear_history()

    def _on_playlist_double(self, item) -> None:
        self._play_index(self.list_media.row(item), autoplay=True)

    def load_external(self, path: str, autoplay: bool = False) -> None:
        """供命令行/文件关联调用：把文件加入列表并载入。"""
        path = os.path.normpath(os.path.abspath(path))
        if not os.path.exists(path):
            return
        fulls = [self._resolve_path(p) for p in self.cfg.media.playlist]
        if path not in fulls:
            self.cfg.media.playlist.append(self._store_path(path))
            fulls.append(path)
            self._refresh_playlist()
        idx = fulls.index(path)
        self.cfg.media.index = idx
        self.list_media.setCurrentRow(idx)
        self._load_index(idx, autoplay=autoplay)

    def _current_index(self) -> int:
        row = self.list_media.currentRow()
        if row < 0:
            row = int(self.cfg.media.index)
        return row

    def _play_prev(self) -> None:
        if not self.cfg.media.playlist:
            return
        self._play_index(self._current_index() - 1, autoplay=True)

    def _play_next(self) -> None:
        if not self.cfg.media.playlist:
            return
        self._play_index(self._current_index() + 1, autoplay=True)

    def _play_index(self, idx: int, autoplay: bool = True) -> None:
        if not self.cfg.media.playlist:
            return
        idx %= len(self.cfg.media.playlist)
        self.cfg.media.index = idx
        self.list_media.setCurrentRow(idx)
        self._load_index(idx, autoplay)

    # ---------------- 载入 ----------------

    def _load_index(self, idx: int, autoplay: bool = False) -> None:
        if self._loading or not self.cfg.media.playlist:
            return
        idx %= len(self.cfg.media.playlist)
        path = self._resolve_path(self.cfg.media.playlist[idx])
        if (self.track is not None and self.track.path == path
                and self.player is not None):
            if autoplay:
                self._start()
                self.player.seek(0.0)
                self.player.play()
                self.btn_play.setText("暂停")
            return

        self._stop()
        if self.player is not None:
            self.player.pause()

        self._pending_autoplay = autoplay
        self._loading = True
        self.lbl_state.setText("分析中 0%")
        self.lbl_state.setStyleSheet("color:#ffb703; font-size:15px;")
        self._log("正在解码分析: %s" % os.path.basename(path))

        self.loader = _LoadWorker(path, self)
        self.loader.loaded.connect(self._on_loaded)
        self.loader.failed.connect(self._on_load_failed)
        self.loader.progress.connect(self._on_load_progress)
        self.loader.start()

    def _on_load_progress(self, value: float) -> None:
        if self._loading:
            self.lbl_state.setText("分析中 %d%%" % int(value * 100))

    def _on_loaded(self, track, signal) -> None:
        self._loading = False
        if self.player is not None:
            self.player.close()
        self.track = track
        self.player = MediaPlayer(signal, volume=self.cfg.media.volume)
        self.player.start()
        if getattr(self.player, "_fallback", False):
            self._log("没有可用的音频输出设备，正在静音播放（曲线仍会动）")
        self.preview.set_source(track.path)
        self.slider_seek.setValue(0)
        self.lbl_time.setText("00:00 / " + _fmt_time(track.duration))
        self._clear_history()
        self._log("已载入 %s  %.1fs  %.0f BPM"
                  % (os.path.basename(track.path), track.duration, track.bpm))
        self.lbl_state.setText("已停止")
        self.lbl_state.setStyleSheet("color:#6f7d8b; font-size:15px;")
        if self.loader is not None:
            self.loader.deleteLater()
            self.loader = None
        if self._pending_autoplay:
            self._start()
            if self.player is not None:
                self.player.play()
                self.btn_play.setText("暂停")
        self._pending_autoplay = False

    def _on_load_failed(self, message: str) -> None:
        self._loading = False
        self._pending_autoplay = False
        self.preview.close_source()
        if self.loader is not None:
            self.loader.deleteLater()
            self.loader = None
        self.lbl_state.setText("载入失败")
        self.lbl_state.setStyleSheet("color:#ef476f; font-size:15px;")
        self._log("载入失败: %s" % message)

    def _on_track_finished(self) -> None:
        self._play_next()

    # ---------------- 传输控制 ----------------

    def _toggle_play(self) -> None:
        if self._loading:
            return
        if self.player is None:
            self._load_index(self._current_index(), autoplay=True)
            return
        if self.player.playing:
            self.player.pause()
            self.btn_play.setText("播放")
        else:
            if self.engine is None:
                self._start()
            self.player.play()
            self.btn_play.setText("暂停")

    def _player_stop(self) -> None:
        if self.player is not None:
            self.player.stop()
        self.btn_play.setText("播放")
        self._clear_history()

    def _seek_relative(self, delta: float) -> None:
        if self.player is None or self.track is None:
            return
        target = self.player.position() + delta
        target = max(0.0, min(self.track.duration - 0.05, target))
        self.player.seek(target)
        self._clear_history()

    def _on_seek_pressed(self) -> None:
        self._seeking = True

    def _on_seek_released(self) -> None:
        self._seeking = False
        if self.player is None or self.track is None:
            return
        seconds = self.slider_seek.value() / 10000.0 * self.track.duration
        self.player.seek(seconds)
        self._clear_history()

    def _on_seek_moved(self, value: int) -> None:
        if self.track is not None:
            self.lbl_time.setText("%s / %s"
                                  % (_fmt_time(value / 10000.0 * self.track.duration),
                                     _fmt_time(self.track.duration)))

    def _on_volume(self, value: int) -> None:
        self.cfg.media.volume = max(0.0, min(1.0, value / 100.0))
        if self.player is not None:
            self.player.set_volume(self.cfg.media.volume)

    def _clear_history(self) -> None:
        self.hist_h.clear()
        self.hist_target.clear()
        self.hist_fb.clear()
        self.curve_h.setData([], [])
        self.curve_target.setData([], [])
        self.curve_fb.setData([], [])

    def _on_device_changed(self) -> None:
        data = self.combo_dev.currentData()
        self.cfg.audio.device = data or ""
        if self.engine is not None:
            self._stop()
            self._start()

    def _make_output(self):
        if self.combo_out.currentData() == "plc":
            return PlcOutput(self.cfg.plc, self.logMessage.emit)
        return VirtualOutput(self.cfg.plc)

    def _on_output_changed(self) -> None:
        is_plc = self.combo_out.currentData() == "plc"
        self.cfg.plc.enabled = is_plc
        self._show_regs({})
        self.lbl_out.setText("%s · 切换中" % (
            "%s:%d" % (self.cfg.plc.host, self.cfg.plc.port)
            if is_plc else "虚拟"))

        engine = self.engine
        if engine is None:
            if is_plc and not self.cfg.plc.host:
                self._log("已选择 PLC 输出，但还没填 IP，请点“PLC 设置”")
            return

        # 运行中只换输出端，不重启引擎：重启会重开声卡/音频采集，
        # 中途切换极易卡住，也是之前“切 PLC 就闪退”的来源。
        new_output = self._make_output()
        self.output = new_output
        try:
            engine.swap_output(new_output)
        except Exception as exc:
            self._log("切换输出失败: %s" % exc)
        self._log("输出已切换到 %s（引擎未重启）"
                  % ("PLC " + self.cfg.plc.host if is_plc else "虚拟"))

    def _refresh_devices(self) -> None:
        current = self.cfg.audio.device or ""
        self.combo_dev.blockSignals(True)
        self.combo_dev.clear()
        self.combo_dev.addItem("自动（默认扬声器的回环）", "")
        for dev in list_input_devices():
            mark = "[回环] " if dev["loopback"] else ""
            text = "%s%s" % (mark, dev["name"])
            self.combo_dev.addItem(text, dev["name"])
            if current and current.lower() in dev["name"].lower():
                self.combo_dev.setCurrentIndex(self.combo_dev.count() - 1)
        self.combo_dev.blockSignals(False)

    def _open_plc(self) -> None:
        dlg = PlcDialog(self.cfg, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._log("PLC 设置: %s:%d 从站 %d 网卡 %s 起始 %d 最高 %d rpm"
                      % (self.cfg.plc.host, self.cfg.plc.port,
                         self.cfg.plc.unit,
                         self.cfg.plc.bind_ip or "自动",
                         self.cfg.plc.base,
                         int(self.cfg.mapping.rpm_max)))

    # ---------------- 启停 ----------------

    def _start(self, autoplay: bool = True) -> None:
        if self.engine is not None:
            return

        mode = self._mode()
        manual = bool(self.cfg.mapping.manual)
        if (not manual and mode == "file"
                and (self.track is None or self.player is None)):
            self._load_index(self._current_index(), autoplay=True)
            return

        if self.combo_out.currentData() == "plc":
            self.output = PlcOutput(self.cfg.plc, self.logMessage.emit)
        else:
            self.output = VirtualOutput(self.cfg.plc)

        if mode == "file" and self.track is not None and self.player is not None:
            self.engine = FileEngine(self.cfg, self.output,
                                     self.player, self.track)
            self.engine.trackFinished.connect(self._on_track_finished)
            # 启动=开始放音乐，否则只起引擎不出声，看起来像没反应
            if autoplay:
                self.player.play()
                self.btn_play.setText("暂停")
        else:
            # 手动调试没有媒体文件时也走实时引擎（无声卡时自动退化为纯手动输出）
            self.engine = Engine(self.cfg, self.output)

        self.engine.tick.connect(self._on_tick)
        self.engine.log.connect(self._log)
        self.engine.finished.connect(self._on_engine_finished)
        self.engine.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.lbl_state.setText("运行中")
        self.lbl_state.setStyleSheet("color:#2ec4b6; font-size:15px;")
        self._log("启动：%s / %s"
                  % ("媒体文件" if mode == "file" else "实时回环",
                     "PLC 输出" if self.combo_out.currentData() == "plc"
                     else "虚拟输出"))

    def _stop(self) -> None:
        engine = self.engine
        if engine is None:
            return
        # 先摘掉引用：旧引擎迟到的 finished 信号不能再影响新引擎
        self.engine = None
        self._retired.append(engine)
        engine.stop_engine()
        # 只等很短时间，绝不在界面线程里长时间阻塞（曾经卡 2.5 秒）
        if not engine.wait(600):
            self._log("引擎正在退出，界面已恢复响应")
            engine.finished.connect(lambda e=engine: self._forget_engine(e))
        else:
            self._forget_engine(engine)
        if self._mode() == "file" and self.player is not None:
            self.player.pause()
            self.btn_play.setText("播放")
        # 停机后各输出端会清零，稍等一拍再把寄存器行刷新成真实状态
        output = self.output
        if output is not None:
            QTimer.singleShot(400, lambda o=output: self._show_regs_safe(o))
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_state.setText("已停止")
        self.lbl_state.setStyleSheet("color:#6f7d8b; font-size:15px;")

    def _on_engine_finished(self) -> None:
        # 只有当前引擎发出的信号才更新界面，避免旧引擎把新引擎清掉
        if self.sender() is not self.engine:
            return
        self.engine = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_state.setText("已停止")
        self.lbl_state.setStyleSheet("color:#6f7d8b; font-size:15px;")
        if self._mode() == "file":
            self.btn_play.setText("播放")

    def _forget_engine(self, engine) -> None:
        if engine in self._retired:
            self._retired.remove(engine)

    # ---------------- 实时刷新 ----------------

    def _on_tick(self, payload: dict) -> None:
        # 已退役的旧引擎迟到的一帧不要再动界面
        if self.sender() is not None and self.sender() in self._retired:
            return
        try:
            self._apply_tick(payload)
        except Exception as exc:
            self._log("界面刷新异常（已忽略）: %s" % exc)

    def _apply_tick(self, payload: dict) -> None:
        rpm_max = max(1.0, float(self.cfg.mapping.rpm_max))
        rpm = float(payload.get("rpm") or 0.0)
        target_rpm = float(payload.get("target_rpm",
                                      float(payload["target"]) * rpm_max))

        self.hist_h.append(rpm)
        self.hist_target.append(target_rpm)

        if abs(self.plot.viewRange()[1][1] - rpm_max) > 1.0:
            self.plot.setYRange(0.0, rpm_max, padding=0.02)

        n = len(self.hist_h)
        x = np.arange(-n + 1, 1, dtype=np.float32) / 30.0
        self.curve_h.setData(x, np.fromiter(self.hist_h, np.float32, n))
        self.curve_target.setData(x, np.fromiter(self.hist_target, np.float32, n))

        self.bars_spec.set_values(payload["bands"])
        self.bars_light.set_values(payload["lights"])

        bpm = payload["bpm"]
        self.lbl_bpm.setText("%.0f" % bpm if bpm > 0 else "--")
        self.lbl_speed.setText("%.0f rpm" % rpm)
        self.lbl_dev.setText(payload["device"][:26])
        if self.cfg.mapping.manual:
            self.lbl_manual.setText("当前下发：%.0f rpm（手动）" % rpm)

        position = payload.get("position")
        if position is not None and self.track is not None:
            duration = max(0.001, self.track.duration)
            if not self._seeking:
                self.slider_seek.setValue(
                    int(max(0.0, min(1.0, position / duration)) * 10000))
            self.lbl_time.setText("%s / %s"
                                  % (_fmt_time(position), _fmt_time(duration)))
            self.btn_play.setText("暂停" if payload.get("playing") else "播放")

        self.preview.update_state(
            float(position) if position is not None else 0.0,
            bool(payload.get("playing", False)),
            float(payload.get("level", 0.0)),
            payload.get("bands", []))

        out = payload["output"]
        self._show_regs(out)
        if out.get("mode") == "PLC":
            ok = out.get("ok")
            nic = out.get("bind_ip") or "自动网卡"
            text = "%s · %s · %s" % (out.get("host", ""),
                                     "已连接" if ok else out.get("detail", "断开"),
                                     nic)
            self.lbl_out.setText(text)
            self.lbl_out.setStyleSheet(
                "color:%s; font-size:13px;" % ("#2ec4b6" if ok else "#ef476f"))
        else:
            self.lbl_out.setText("虚拟")
            self.lbl_out.setStyleSheet("color:#ffb703; font-size:13px;")

        fb = (out.get("read") or {}).get("speed")
        enc = (out.get("read") or {}).get("encoder")
        self.lbl_fb.setText("--" if fb is None else "%d rpm" % fb)
        self.lbl_enc.setText("--" if enc is None else "%d rpm" % enc)

        if fb is not None:
            self.hist_fb.append(float(fb))
        else:
            self.hist_fb.append(np.nan)
        m = len(self.hist_fb)
        xf = np.arange(-m + 1, 1, dtype=np.float32) / 30.0
        self.curve_fb.setData(xf, np.fromiter(self.hist_fb, np.float32, m))

    def _show_regs(self, out: dict) -> None:
        plc = self.cfg.plc
        written = out.get("written") or {}
        read = out.get("read") or {}
        virtual = (out.get("mode") or "虚拟") != "PLC"

        def addr(offset: int) -> int:
            return 40001 + int(plc.base) + int(offset)

        def num(value, fmt: str) -> str:
            return "--" if value is None else fmt % int(value)

        parts = ["%d=%d" % (addr(plc.speed_offset),
                            int(written.get("speed", 0)))]
        parts.append("%d=%s" % (addr(plc.fb_speed_offset),
                                num(read.get("speed"), "%d")))
        parts.append("%d=%s" % (addr(plc.fb_encoder_offset),
                                num(read.get("encoder"), "%d")))
        parts.append("%d=%s" % (addr(plc.cmd_offset),
                                num(written.get("cmd"), "0x%04X")))
        parts.append("%d=%s" % (addr(plc.status_offset),
                                num(read.get("status"), "0x%04X")))
        parts.append("%d=%s" % (addr(plc.hb_offset),
                                num(written.get("heartbeat"), "%d")))
        lights = written.get("lights") or []
        if lights:
            parts.append("灯光 " + "/".join(str(int(v)) for v in lights))
        if virtual:
            parts.append("（虚拟：以上为将要下发的值，未真正发出）")
        self.lbl_regs.setText("   ".join(parts))
        self._show_status_word(read.get("status"))

    def _show_regs_safe(self, output) -> None:
        try:
            self._show_regs(output.status())
        except Exception:
            pass

    def _show_status_word(self, word) -> None:
        if word is None:
            self.lbl_status.setText("状态字：--（未读到）")
            return
        summary = status_summary(word)
        color = "#ef476f" if summary in ("故障", "报警") else "#2ec4b6"
        chips = []
        for name, is_set, good_when_set in status_bits_of(
                word, only=self.STATUS_SHOW_BITS):
            if is_set:
                tone = "#2ec4b6" if good_when_set else "#ef476f"
                chips.append("<span style='color:%s'>● %s</span>"
                             % (tone, name))
            else:
                chips.append("<span style='color:#4a5560'>○ %s</span>" % name)
        self.lbl_status.setText(
            "状态字 0x%04X  <span style='color:%s'>%s</span>   %s"
            % (int(word), color, summary, "  ".join(chips)))
        self.lbl_status.setToolTip(
            "全部状态位：\n" + "\n".join(
                "%s %s" % ("●" if s else "○", n)
                for n, s, _g in status_bits_of(word)))

    # ---------------- 日志 ----------------

    def _log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_view.appendPlainText("[%s] %s" % (stamp, message))

    # ---------------- 关闭 ----------------

    def closeEvent(self, event) -> None:
        if self.loader is not None:
            loader = self.loader
            self.loader = None
            loader.cancel()
            loader.disconnect()
            if not loader.wait(5000):
                self._log("分析线程未能在 5 秒内退出")
        self._stop()
        for engine in list(self._retired):
            if engine.wait(3000):
                self._retired.remove(engine)
        if self.player is not None:
            self.player.close()
            self.player = None
        try:
            self.cfg.save(self.cfg_path)
        except Exception as exc:
            self._log("配置保存失败: %s" % exc)
        event.accept()


# ---------------------------------------------------------------- 槽函数兜底
# 在实例化之前就把方法换成带保护的版本，信号连接到的就是这个包装。
_SLOT_METHODS = (
    "_on_slide", "_on_slide",
    "_test_connection", "_accept",
    "_on_mode_changed", "_start", "_stop", "_on_device_changed",
    "_refresh_devices", "_on_output_changed", "_open_plc",
    "_on_playlist_double", "_on_add_files", "_on_remove_file",
    "_on_clear_files", "_on_rhythm_mode", "_on_manual", "_on_manual_rpm",
    "_on_light_mode", "_play_prev", "_seek_relative", "_toggle_play",
    "_player_stop", "_play_next", "_on_seek_pressed", "_on_seek_released",
    "_on_seek_moved", "_on_volume", "_on_param", "_on_tick",
    "_on_loaded", "_on_load_failed", "_on_load_progress",
    "_on_track_finished", "_on_engine_finished", "_close_source",
)

for _cls in (ParamRow, PlcDialog, MainWindow):
    for _name in _SLOT_METHODS:
        _fn = getattr(_cls, _name, None)
        if _fn is None or getattr(_fn, "__wrapped_guard__", False):
            continue
        _wrapped = guarded(_fn)
        _wrapped.__wrapped_guard__ = True
        setattr(_cls, _name, _wrapped)
