"""MusicPond 入口。

用法:
    python main.py                  启动界面
    python main.py --selftest       离线自检（合成 120BPM，验证节拍/映射）
    python main.py --list-devices   列出所有音频输入设备
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import traceback

if getattr(sys, "frozen", False):
    # 打包后配置和日志放在 exe 旁边，整个文件夹一起拷走即可
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
if getattr(sys, "frozen", False) and not os.path.exists(CONFIG_PATH):
    bundled_config = os.path.join(BASE_DIR, "_internal", "config.json")
    if os.path.isfile(bundled_config):
        try:
            shutil.copyfile(bundled_config, CONFIG_PATH)
        except OSError:
            pass

# 无控制台的 exe 里 stdout/stderr 是 None，argparse 报错时都会崩。
# 必须在任何解析/打印之前挂到日志文件上。
if sys.stdout is None or sys.stderr is None:
    try:
        _stream = open(os.path.join(BASE_DIR, "output.log"), "a",
                       encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = _stream
        if sys.stderr is None:
            sys.stderr = _stream
    except Exception:
        pass


def list_devices() -> None:
    from musicpond.audio import list_input_devices

    devices = list_input_devices()
    if not devices:
        print("没有找到录音设备（确认扬声器可用）")
        return
    print("%-5s %-6s %-10s %s" % ("索引", "回环", "采样率", "名称"))
    for dev in devices:
        print("%-5d %-6s %-10d %s"
              % (dev["index"], "是" if dev["loopback"] else "",
                 dev["samplerate"], dev["name"]))


def selftest() -> int:
    import numpy as np

    from musicpond.config import AppConfig
    from musicpond.dsp import BeatTracker, SpectrumAnalyzer
    from musicpond.mapper import Mapper

    sr = 48000
    hop = 512
    n_fft = 2048
    duration = 14.0
    bpm_ref = 120.0
    period = 60.0 / bpm_ref

    rng = np.random.default_rng(7)
    total = int(sr * duration)
    sig = (rng.standard_normal(total) * 0.002).astype(np.float32)

    idx = 0
    while idx * period < duration:
        t0 = idx * period
        i0 = int(t0 * sr)
        length = min(int(0.22 * sr), total - i0)
        tt = np.arange(length) / sr
        sig[i0:i0 + length] += (0.9 * np.exp(-tt / 0.09)
                                * np.sin(2 * np.pi * 55.0 * tt)).astype(np.float32)
        sig[i0:i0 + length] += (0.25 * np.exp(-tt / 0.18)
                                * np.sin(2 * np.pi * 82.4 * tt)).astype(np.float32)

        j0 = int((t0 + 0.25) * sr)
        hlen = min(int(0.04 * sr), total - j0)
        if hlen > 0:
            tt2 = np.arange(hlen) / sr
            sig[j0:j0 + hlen] += (0.12 * np.exp(-tt2 / 0.01)
                                  * rng.standard_normal(hlen)).astype(np.float32)
        idx += 1

    tt_all = np.arange(total) / sr
    sig += (0.03 * (np.sin(2 * np.pi * 220.0 * tt_all)
                    + np.sin(2 * np.pi * 330.0 * tt_all))).astype(np.float32)

    cfg = AppConfig()
    spec = SpectrumAnalyzer(sr, n_fft)
    tracker = BeatTracker(fps=float(sr) / hop)
    mapper = Mapper(cfg.mapping, cfg.lights)

    bpms = []
    rpms = []
    onsets = 0

    for i in range(0, total - n_fft, hop):
        now = i / sr
        feats = spec.process(sig[i:i + n_fft], now, hop / sr)
        if feats.onset:
            onsets += 1
        bpm, _conf, beats = tracker.update(feats, now)
        ctrl = mapper.update(feats, beats, now)
        bpms.append(bpm)
        rpms.append(ctrl["rpm"])

    tail = [b for b in bpms[-len(bpms) // 2:] if b > 0]
    median_bpm = float(np.median(tail)) if tail else 0.0
    rpms_arr = np.asarray(rpms, dtype=np.float64)
    min_rpm = float(rpms_arr.min())
    max_rpm = float(rpms_arr.max())
    accel = mapper.accel
    measured = float(np.max(np.abs(np.diff(rpms_arr)))) * float(sr) / hop
    finite = bool(np.all(np.isfinite(rpms_arr)))

    print("帧数: %d  起音: %d" % (len(bpms), onsets))
    print("BPM 估计: %.1f (参考 %.0f)" % (median_bpm, bpm_ref))
    print("转速范围: %.0f .. %.0f rpm（上限 %.0f）"
          % (min_rpm, max_rpm, cfg.mapping.rpm_max))
    print("指令加速度: 峰值 %.0f rpm/s  允许 %.0f rpm/s"
          % (measured, accel))

    ok = (abs(median_bpm - bpm_ref) <= 4.0 and onsets >= 15 and finite
          and min_rpm >= 0.0 and max_rpm <= cfg.mapping.rpm_max + 0.5
          and measured <= accel * 1.10
          and (max_rpm - min_rpm) > 0.15 * cfg.mapping.rpm_max)
    print("SELFTEST %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def run_gui(initial_media: str = "") -> int:
    from PyQt6.QtGui import QFont
    from PyQt6.QtWidgets import QApplication

    from musicpond.config import AppConfig
    from musicpond.ui import STYLE, MainWindow

    class SafeApplication(QApplication):
        """额外一层兜底：事件处理里抛出的异常不往上冒。

        注意：真正防“闪退”的是 ui.py 里给每个槽函数加的 guarded 包装，
        因为 PyQt6 在槽函数抛异常时会直接 qFatal()。这里只是补一层日志。
        """

        def notify(self, receiver, event) -> bool:  # noqa: N802
            try:
                return super().notify(receiver, event)
            except Exception:
                try:
                    with open(os.path.join(BASE_DIR, "error.log"), "a",
                              encoding="utf-8") as fh:
                        fh.write("\n[%s] notify\n%s\n"
                                 % (time.strftime("%Y-%m-%d %H:%M:%S"),
                                    traceback.format_exc()))
                except Exception:
                    pass
                return False

    app = SafeApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei", 9))
    app.setStyleSheet(STYLE)

    cfg = AppConfig.load(CONFIG_PATH)
    window = MainWindow(cfg, CONFIG_PATH, BASE_DIR)
    window.show()
    if initial_media and os.path.exists(initial_media):
        window.load_external(initial_media, autoplay=False)
    return app.exec()


def _install_excepthook() -> None:
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(os.path.join(BASE_DIR, "error.log"), "a",
                      encoding="utf-8") as fh:
                fh.write("\n[%s]\n%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"),
                                           text))
        except Exception:
            pass
        try:
            if sys.__stderr__ is not None:
                sys.__stderr__.write(text)
        except Exception:
            pass

    sys.excepthook = hook


def smoke_test(path: str) -> int:
    """打包后的无控制台 exe 也能验证解码/分析/播放链路。"""
    lines = []
    ok = False
    try:
        from musicpond.media import MediaPlayer, analyze_media, is_video_path

        track, signal = analyze_media(path)
        lines.append("track: %s" % os.path.basename(path))
        lines.append("duration: %.1fs  bpm: %.1f  beats: %d"
                     % (track.duration, track.bpm, len(track.beats)))
        player = MediaPlayer(signal, volume=0.0)
        player.start()
        player.play()
        time.sleep(1.2)
        pos1 = player.position()
        player.seek(min(30.0, track.duration * 0.5))
        time.sleep(0.4)
        pos2 = player.position()
        player.close()
        lines.append("play pos: %.2f  seek pos: %.2f  fallback: %s"
                     % (pos1, pos2, getattr(player, "_fallback", None)))
        ok = pos1 > 0.5 and pos2 > 5.0
        if is_video_path(path):
            # 视频预览走 OpenCV，打包时必须打进去，否则界面只剩音频卡片
            import cv2

            from musicpond.preview import _to_qimage

            cap = cv2.VideoCapture(path)
            try:
                read_ok, frame = cap.isOpened() and cap.read()
            finally:
                cap.release()
            image = _to_qimage(frame) if read_ok else None
            lines.append("video: cv2 %s frame=%s image=%s"
                         % (cv2.__version__,
                            "PASS" if read_ok else "FAIL",
                            "%dx%d" % (image.width(), image.height())
                            if image is not None else "FAIL"))
            ok = ok and bool(read_ok) and image is not None \
                and image.width() > 0
    except Exception:
        lines.append(traceback.format_exc())

    lines.append("SMOKE %s" % ("PASS" if ok else "FAIL"))
    text = "\n".join(lines)
    try:
        with open(os.path.join(BASE_DIR, "smoke.log"), "w",
                  encoding="utf-8") as fh:
            fh.write(text + "\n")
    except Exception:
        pass
    try:
        print(text)
    except Exception:
        pass
    return 0 if ok else 1


def main() -> int:
    _install_excepthook()
    if sys.stdout is None:
        try:
            sys.stdout = open(os.path.join(BASE_DIR, "output.log"), "w",
                              encoding="utf-8")
        except Exception:
            pass
    if sys.stderr is None:
        sys.stderr = sys.stdout

    # Windows 控制台默认 GBK，设备名里的 ® 之类字符会直接抛异常
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="单电机音乐喷泉控制台")
    parser.add_argument("--selftest", action="store_true", help="离线自检")
    parser.add_argument("--list-devices", action="store_true", help="列出音频设备")
    parser.add_argument("--smoke", default="", help="解码/播放冒烟测试")
    parser.add_argument("media", nargs="?", default="",
                        help="可选：启动时载入的音频/视频文件")
    args, _unknown = parser.parse_known_args()

    if args.list_devices:
        list_devices()
        return 0
    if args.selftest:
        return selftest()
    if args.smoke:
        return smoke_test(args.smoke)
    return run_gui(args.media)


if __name__ == "__main__":
    sys.exit(main())
