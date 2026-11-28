"""采集 -> 分析 -> 映射 -> 输出 的主循环。

整个循环在一个 QThread 里跑，UI 只通过信号拿快照，不参与实时路径。
分析帧率约 sr/hop（默认 94Hz），控制节拍 60Hz，写 PLC 由输出线程 20Hz 完成。
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from .audio import create_capture
from .dsp import BeatTracker, EnvelopeFollower, Features, SpectrumAnalyzer
from .mapper import Mapper


class _NullCapture:
    """手动模式下即使没有声卡也能启动引擎。"""

    name = "无音频（手动模式）"
    samplerate = 48000
    errors = 0
    total = 0

    @staticmethod
    def latest(_n):
        return None

    @staticmethod
    def stop():
        return None


def manual_control(mapping_cfg) -> dict:
    """手动调试：直接给转速（0..1500），完全不看音乐。

    手动调试必须"按多少给多少"，所以这里不做斜坡限制，
    斜坡由变频器自己完成；软件只负责把值写下去。
    """
    rpm_max = max(1.0, float(mapping_cfg.rpm_max))
    rpm = max(0.0, min(rpm_max, float(mapping_cfg.manual_rpm)))
    height = rpm / rpm_max
    return {
        "height": height,
        "target": height,
        "target_rpm": rpm,
        "freq": height * float(mapping_cfg.f_max),
        "rpm": rpm,
        "speed_pct": height * 100.0,
        "accent": 0.0,
        "energy": 0.0,
        "lights": [0.0] * 8,
        "run": rpm > 0.5,
    }


class Engine(QThread):
    tick = pyqtSignal(object)
    log = pyqtSignal(str)

    def __init__(self, cfg, output, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.output = output
        self._output_lock = threading.Lock()
        self._running = False
        self._stop_requested = threading.Event()
        self.capture = None

    def stop_engine(self) -> None:
        self._running = False
        self._stop_requested.set()

    def swap_output(self, output) -> None:
        """运行中换输出：不重启引擎、不重开声卡，只换写硬件的那一端。

        切换输出曾经会 stop+start 整个引擎，在采集中途触发很多原生资源
        释放/重建，是卡死和闪退的高风险路径。这里改成原子替换。
        """
        with self._output_lock:
            old = self.output
            self.output = output
        try:
            output.start()
        except Exception as exc:
            self.log.emit("输出启动失败: %s" % exc)
        if old is not None and old is not output:
            try:
                old.stop()
            except Exception:
                pass

    def _current_output(self):
        with self._output_lock:
            return self.output

    def run(self) -> None:  # noqa: C901 - 实时循环，保持直白
        cfg = self.cfg
        if cfg.mapping.manual:
            # 手动调试完全不看音乐，别去抢声卡
            cap = _NullCapture()
            self.log.emit("手动模式：不打开音频，只下发转速")
            return self._run_manual(cfg, cap)
        try:
            cap = create_capture(cfg.audio, self.log.emit)
        except Exception as exc:
            if not cfg.mapping.manual:
                self.log.emit("音频启动失败: %s" % exc)
                return
            self.log.emit("音频不可用（%s），仅手动输出" % exc)
            cap = _NullCapture()
        self.capture = cap
        sr = int(cap.samplerate)

        # 采集设备可能打开得很慢，这期间用户可能已经点了“停止”
        if self._stop_requested.is_set():
            try:
                cap.stop()
            except Exception:
                pass
            self.log.emit("启动过程中被停止，未开始输出")
            return

        spec = SpectrumAnalyzer(sr, cfg.audio.n_fft)
        tracker = BeatTracker(fps=float(sr) / max(1, cfg.audio.hop))
        mapper = Mapper(cfg.mapping, cfg.lights)

        try:
            self._current_output().start()
        except Exception as exc:
            self.log.emit("输出启动失败: %s" % exc)

        hop = max(64, int(cfg.audio.hop))
        consumed = 0
        last_t = time.monotonic()
        last_ctrl = 0.0
        last_ui = 0.0
        last_frame_t = 0.0

        feats = None
        beats = []
        bpm = 0.0
        conf = 0.0
        silent_since = None
        silent_warned = False
        ctrl = {"height": 0.0, "target": 0.0, "freq": 0.0, "speed_pct": 0.0,
                "accent": 0.0, "lights": [0.0] * 8, "run": False}

        self._running = True
        self.log.emit("引擎启动: %s @ %d Hz" % (cap.name, sr))

        try:
            while self._running and not self._stop_requested.is_set():
                now = time.monotonic()
                total = cap.total

                if total - consumed >= hop:
                    frame = cap.latest(cfg.audio.n_fft)
                    consumed = total
                    if frame is not None:
                        dt = min(0.05, max(0.001, now - last_t))
                        last_t = now
                        spec.set_smoothing(cfg.mapping.attack_ms,
                                           cfg.mapping.release_ms)
                        feats = spec.process(frame, now, dt,
                                             cfg.mapping.input_gain)
                        bpm, conf, beats = tracker.update(feats, now)
                        last_frame_t = now

                if (not cfg.mapping.manual and feats is not None
                        and feats.level < 0.003):
                    if silent_since is None:
                        silent_since = now
                    elif (now - silent_since) > 5.0 and not silent_warned:
                        self.log.emit("输入已静音 5 秒：检查播放器是否出声、"
                                      "系统音量、以及是否选对回环设备")
                        silent_warned = True
                else:
                    silent_since = None
                    silent_warned = False

                # 音频断流（切歌、设备拔出）时按静音处理
                if feats is not None and (now - last_frame_t) > 0.35:
                    if (now - last_frame_t) > 0.9:
                        feats = Features(np.zeros(9, dtype=np.float32),
                                         0.0, 0.0, 0.0, False, 0.0, 0.0)
                        beats = []
                        bpm = 0.0
                        conf = 0.0

                if (now - last_ctrl) >= 0.015:
                    fresh = None
                    if cfg.mapping.manual:
                        fresh = manual_control(cfg.mapping)
                    elif feats is not None:
                        fresh = mapper.update(feats, beats, now)

                    if fresh is not None:
                        ctrl = fresh
                        try:
                            self._current_output().update(ctrl)
                        except Exception as exc:
                            self.log.emit("输出异常: %s" % exc)
                    last_ctrl = now

                if (now - last_ui) >= 0.033:
                    last_ui = now
                    self.tick.emit({
                        "height": ctrl["height"],
                        "target": ctrl["target"],
                        "target_rpm": ctrl.get("target_rpm",
                                               ctrl["target"] * cfg.mapping.rpm_max),
                        "freq": ctrl["freq"],
                        "rpm": ctrl.get("rpm", 0.0),
                        "speed": ctrl["speed_pct"],
                        "accent": ctrl["accent"],
                        "lights": list(ctrl["lights"]),
                        "bands": (feats.bands.tolist() if feats is not None
                                  else [0.0] * 9),
                        "level": (feats.level if feats is not None else 0.0),
                        "bpm": bpm,
                        "conf": conf,
                        "device": cap.name,
                        "samplerate": sr,
                        "errors": cap.errors,
                        "output": self._current_output().status(),
                    })

                time.sleep(0.002)
        except Exception as exc:
            self.log.emit("引擎异常: %s" % exc)
        finally:
            self._running = False
            try:
                cap.stop()
            except Exception:
                pass
            try:
                self._current_output().stop()
            except Exception:
                pass
            self.log.emit("引擎已停止")

    def _run_manual(self, cfg, cap) -> None:
        """手动调试循环：把 manual_rpm 原样写到输出层。"""
        try:
            self._current_output().start()
        except Exception as exc:
            self.log.emit("输出启动失败: %s" % exc)

        self._running = True
        ctrl = manual_control(cfg.mapping)
        last_out = 0.0
        last_ui = 0.0
        try:
            while self._running and not self._stop_requested.is_set():
                now = time.monotonic()
                if (now - last_out) >= 0.02:
                    last_out = now
                    ctrl = manual_control(cfg.mapping)
                    try:
                        self._current_output().update(ctrl)
                    except Exception as exc:
                        self.log.emit("输出异常: %s" % exc)
                if (now - last_ui) >= 0.033:
                    last_ui = now
                    self.tick.emit({
                        "height": ctrl["height"],
                        "target": ctrl["target"],
                        "freq": ctrl["freq"],
                        "rpm": ctrl["rpm"],
                        "speed": ctrl["speed_pct"],
                        "accent": 0.0,
                        "lights": list(ctrl["lights"]),
                        "bands": [0.0] * 9,
                        "level": 0.0,
                        "bpm": 0.0,
                        "conf": 0.0,
                        "device": "手动模式",
                        "samplerate": 0,
                        "errors": 0,
                        "output": self._current_output().status(),
                    })
                time.sleep(0.005)
        except Exception as exc:
            self.log.emit("手动循环异常: %s" % exc)
        finally:
            self._running = False
            try:
                self._current_output().stop()
            except Exception:
                pass
            self.log.emit("引擎已停止")


class _Smoother:
    """文件模式下按控制频率对原始特征做包络，参数实时可调。"""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.envs = [EnvelopeFollower(cfg.attack_ms, cfg.release_ms)
                     for _ in range(9)]
        self.level = EnvelopeFollower(30.0, 300.0)

    def update(self, bands, level, dt):
        m = self.cfg
        for env in self.envs:
            env.set_times(m.attack_ms, m.release_ms)
        out = np.empty(9, dtype=np.float32)
        for i in range(9):
            out[i] = self.envs[i].process(float(bands[i]), dt)
        lvl = self.level.process(float(level), dt)

        # 离线特征已经归一化，输入增益等价于把 dB 整体平移
        gain = float(getattr(m, "input_gain", 1.0))
        if abs(gain - 1.0) > 1e-3:
            offset = 20.0 * math.log10(max(1e-3, gain))
            out = np.clip(out + offset / 55.0, 0.0, 1.0)
            lvl = min(1.0, max(0.0, lvl + offset / 50.0))
        return out, lvl

    def reset(self) -> None:
        for env in self.envs:
            env.reset()
        self.level.reset()


class FileEngine(QThread):
    """文件播放模式：从预分析好的特征轨里取 pos+lead 的数据。"""

    tick = pyqtSignal(object)
    log = pyqtSignal(str)
    trackFinished = pyqtSignal()

    def __init__(self, cfg, output, player, track, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.output = output
        self._output_lock = threading.Lock()
        self.player = player
        self.track = track
        self._running = False
        self._stop_requested = threading.Event()

    def stop_engine(self) -> None:
        self._running = False
        self._stop_requested.set()

    def swap_output(self, output) -> None:
        """运行中换输出：不重启引擎、不暂停音乐。"""
        with self._output_lock:
            old = self.output
            self.output = output
        try:
            output.start()
        except Exception as exc:
            self.log.emit("输出启动失败: %s" % exc)
        if old is not None and old is not output:
            try:
                old.stop()
            except Exception:
                pass

    def _current_output(self):
        with self._output_lock:
            return self.output

    def run(self) -> None:
        from .mapper import Mapper  # 延迟导入，保持模块依赖清晰

        cfg = self.cfg
        mapper = Mapper(cfg.mapping, cfg.lights)
        smoother = _Smoother(cfg.mapping)
        if self._stop_requested.is_set():
            self.log.emit("启动过程中被停止，未开始输出")
            return
        try:
            self._current_output().start()
        except Exception as exc:
            self.log.emit("输出启动失败: %s" % exc)

        self._running = True
        last_ctrl = 0.0
        last_ui = 0.0
        last_pos = None
        last_smooth = time.monotonic()
        finished_sent = False
        paused = False
        ctrl = {"height": 0.0, "target": 0.0, "freq": 0.0, "speed_pct": 0.0,
                "accent": 0.0, "lights": [0.0] * 8, "run": False}

        self.log.emit("文件引擎启动: %s (%.1fs, %.0f BPM)"
                      % (self.track.path.split("\\")[-1],
                         self.track.duration, self.track.bpm))

        try:
            while self._running and not self._stop_requested.is_set():
                now = time.monotonic()
                pos = self.player.position()
                playing = self.player.playing
                manual = bool(cfg.mapping.manual)

                if self.player.finished and not finished_sent:
                    finished_sent = True
                    self.trackFinished.emit()

                if playing:
                    if last_pos is not None and abs(pos - last_pos) > 0.30:
                        mapper.reset()
                        smoother.reset()
                        last_smooth = now
                        finished_sent = False
                    last_pos = pos
                    paused = False

                    if (now - last_ctrl) >= 0.015:
                        dt = min(0.05, max(0.001, now - last_smooth))
                        last_smooth = now
                        lead = max(0.0, cfg.mapping.lead_ms) / 1000.0
                        t_eval = pos + lead
                        idx = self.track.index(t_eval)
                        bands, level = smoother.update(
                            self.track.bands[idx], self.track.level[idx], dt)
                        if manual:
                            ctrl = manual_control(cfg.mapping)
                        else:
                            feats = Features(bands, level, 0.0, 0.0,
                                             False, 0.0, 0.0)
                            beats = self.track.beats_near(t_eval)
                            ctrl = mapper.update(feats, beats, now,
                                                 accent_ref=t_eval,
                                                 lead_override=0.0)
                        try:
                            self._current_output().update(ctrl)
                        except Exception as exc:
                            self.log.emit("输出异常: %s" % exc)
                        last_ctrl = now
                else:
                    last_pos = None
                    if not paused:
                        # 暂停/停止时把映射器归零，恢复播放时不会突然跳高
                        mapper.reset()
                        smoother.reset()
                        paused = True
                    if (now - last_ctrl) >= 0.02:
                        if manual:
                            ctrl = manual_control(cfg.mapping)
                        else:
                            ctrl = {"height": 0.0, "target": 0.0,
                                    "freq": 0.0, "speed_pct": 0.0,
                                    "accent": 0.0,
                                    "lights": [0.0] * 8, "run": False}
                        try:
                            self._current_output().update(ctrl)
                        except Exception as exc:
                            self.log.emit("输出异常: %s" % exc)
                        last_ctrl = now

                if (now - last_ui) >= 0.033:
                    last_ui = now
                    idx = self.track.index(pos + 0.0)
                    self.tick.emit({
                        "height": ctrl["height"],
                        "target": ctrl["target"],
                        "target_rpm": ctrl.get("target_rpm",
                                               ctrl["target"] * cfg.mapping.rpm_max),
                        "freq": ctrl["freq"],
                        "rpm": ctrl.get("rpm", 0.0),
                        "speed": ctrl["speed_pct"],
                        "accent": ctrl["accent"],
                        "lights": list(ctrl["lights"]),
                        "bands": self.track.bands[idx].tolist(),
                        "level": float(self.track.level[idx]),
                        "bpm": self.track.bpm,
                        "conf": 1.0,
                        "device": self.track.path.split("\\")[-1],
                        "samplerate": 48000,
                        "errors": 0,
                        "position": pos,
                        "duration": self.track.duration,
                        "playing": playing,
                        "output": self._current_output().status(),
                    })

                time.sleep(0.002)
        except Exception as exc:
            self.log.emit("文件引擎异常: %s" % exc)
        finally:
            self._running = False
            try:
                self._current_output().stop()
            except Exception:
                pass
            self.log.emit("文件引擎已停止")
