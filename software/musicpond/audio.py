"""音频输入：优先 WASAPI Loopback，抓任意播放器的输出；失败再退到麦克风。

两种实现：
- SoundDeviceCapture : PortAudio，延迟低，设备列表里带 [Loopback] 的就是回环
- SoundCardCapture   : Windows WASAPI 专用，用扬声器回环录制
两者对外接口一致，引擎不关心具体实现。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np


def list_input_devices(include_soundcard: bool = True) -> List[Dict]:
    """列出所有可录音设备，标记回环设备。"""
    result: List[Dict] = []
    try:
        import sounddevice as sd

        hostapis = sd.query_hostapis()
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) <= 0:
                continue
            api = hostapis[dev["hostapi"]]["name"] if dev["hostapi"] < len(hostapis) else ""
            name = dev["name"]
            result.append({
                "index": idx,
                "name": name,
                "api": api,
                "channels": dev["max_input_channels"],
                "samplerate": int(round(dev.get("default_samplerate", 48000))),
                "loopback": "loopback" in name.lower(),
                "source": "portaudio",
            })
    except Exception:
        pass

    if include_soundcard:
        known = set(dev["name"] for dev in result)
        for name in list_soundcard_loopbacks():
            if name in known:
                continue
            result.append({
                "index": -1,
                "name": name,
                "api": "WASAPI Loopback (SoundCard)",
                "channels": 2,
                "samplerate": 48000,
                "loopback": True,
                "source": "soundcard",
            })
    return result


def list_soundcard_loopbacks() -> List[str]:
    """soundcard 能看到的扬声器回环设备名。"""
    try:
        import soundcard as sc

        mics = sc.all_microphones(include_loopback=True)
        return [m.name for m in mics if getattr(m, "isloopback", False)]
    except Exception:
        return []


def default_speaker_name() -> str:
    """当前默认播放设备名，用来优先抓对应的回环。"""
    try:
        import soundcard as sc

        speaker = sc.default_speaker()
        return str(speaker.name) if speaker is not None else ""
    except Exception:
        return ""


def _pick_device(cfg) -> Optional[Dict]:
    devices = list_input_devices()
    if not devices:
        return None

    want = (cfg.device or "").strip()
    if want:
        if want.isdigit():
            for dev in devices:
                if dev["index"] == int(want):
                    return dev
        low = want.lower()
        for dev in devices:
            if low in dev["name"].lower():
                return dev

    # 自动：必须优先抓当前默认扬声器的回环，否则多声卡机器会抓到一条
    # 没有声音的虚拟设备，实时模式就一直是静音
    default_name = default_speaker_name().strip().lower()
    if default_name:
        for dev in devices:
            if dev["loopback"] and dev["name"].strip().lower() == default_name:
                return dev

    # 其次 WASAPI 回环
    for dev in devices:
        if dev["loopback"] and "wasapi" in dev["api"].lower():
            return dev
    for dev in devices:
        if dev["loopback"]:
            return dev
    return None


class _BaseCapture:
    name = "none"
    samplerate = 48000
    channels = 1

    def __init__(self) -> None:
        # 只需要最近 ~0.34s（32 × 512），避免每帧拼接过长的历史
        self._buf = deque(maxlen=32)
        self.total = 0
        self.errors = 0

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def latest(self, n: int) -> Optional[np.ndarray]:
        blocks = list(self._buf)
        if not blocks:
            return None
        data = np.concatenate(blocks)
        if data.shape[0] < n:
            return None
        return data[-n:]

    def new_samples(self, consumed: int) -> int:
        return self.total - consumed


class SoundDeviceCapture(_BaseCapture):
    def __init__(self, device: Dict, blocksize: int, log=None) -> None:
        super().__init__()
        self.device = device
        self.blocksize = int(blocksize)
        self._log = log or (lambda _msg: None)
        self._stream = None
        self.name = device["name"]
        self.channels = max(1, min(2, int(device.get("channels", 1))))

    def start(self) -> None:
        import sounddevice as sd

        attempts = []
        default_sr = int(self.device.get("samplerate") or 48000)
        for sr in (default_sr, 48000, 44100):
            if sr not in attempts:
                attempts.append(sr)

        last_err = None
        for sr in attempts:
            try:
                stream = sd.InputStream(
                    device=self.device["index"],
                    channels=self.channels,
                    samplerate=sr,
                    blocksize=self.blocksize,
                    dtype="float32",
                    latency="low",
                    callback=self._callback,
                )
                stream.start()
                self._stream = stream
                self.samplerate = sr
                return
            except Exception as exc:  # 设备被占用或采样率不支持
                last_err = exc
        raise RuntimeError("无法打开音频设备: %s" % last_err)

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            self.errors += 1
        data = np.asarray(indata, dtype=np.float32)
        if data.ndim > 1:
            mono = data.mean(axis=1)
        else:
            mono = data
        self._buf.append(mono.astype(np.float32, copy=True))
        self.total += int(frames)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


class SoundCardCapture(_BaseCapture):
    """备用方案：soundcard 的扬声器回环。"""

    def __init__(self, blocksize: int = 512, log=None,
                 device_name: str = "") -> None:
        super().__init__()
        self.blocksize = int(blocksize)
        self._log = log or (lambda _msg: None)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None
        self._error = ""
        self.device_name = device_name
        self.name = "SoundCard Loopback"
        self.channels = 2

    def start(self) -> None:
        self._error = ""
        self._ready.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(4.0):
            raise RuntimeError("SoundCard 启动超时")
        if self._error:
            raise RuntimeError(self._error)

    def _run(self) -> None:
        comtypes = None
        recorder = None
        try:
            # COM 必须在使用它的线程里初始化
            import comtypes  # type: ignore

            comtypes.CoInitialize()
        except Exception:
            comtypes = None

        try:
            import soundcard as sc

            name = self.device_name
            if not name:
                speaker = sc.default_speaker()
                name = str(speaker.name) if speaker else ""
            mic = sc.get_microphone(id=name, include_loopback=True)
            if mic is None:
                raise RuntimeError("找不到扬声器回环设备: %s" % name)
            recorder = mic.recorder(
                samplerate=self.samplerate,
                channels=self.channels,
                blocksize=self.blocksize,
            )
            recorder.__enter__()
            self.name = "%s (Loopback)" % name
            self._ready.set()

            while not self._stop.is_set():
                try:
                    data = recorder.record(numframes=self.blocksize)
                except Exception as exc:
                    self.errors += 1
                    self._log("回环读取失败: %s" % exc)
                    time.sleep(0.05)
                    continue
                if data is None or len(data) == 0:
                    continue
                if data.ndim > 1:
                    mono = data.mean(axis=1)
                else:
                    mono = data
                self._buf.append(np.asarray(mono, dtype=np.float32).copy())
                self.total += int(mono.shape[0])
        except Exception as exc:
            self._error = str(exc)
            self._ready.set()
        finally:
            if recorder is not None:
                try:
                    recorder.__exit__(None, None, None)
                except Exception:
                    pass
            if comtypes is not None:
                try:
                    comtypes.CoUninitialize()
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


def create_capture(cfg, log=None) -> _BaseCapture:
    """按配置创建采集器，自动回退。"""
    log = log or (lambda _msg: None)
    dev = _pick_device(cfg)
    if dev is not None and dev.get("source") == "soundcard":
        cap = SoundCardCapture(cfg.blocksize, log, dev["name"])
        try:
            cap.start()
            log("音频设备: %s (%d Hz, 回环)" % (cap.name, cap.samplerate))
            return cap
        except Exception as exc:
            log("SoundCard 打开失败: %s" % exc)

    if dev is not None and dev.get("source") != "soundcard":
        cap = SoundDeviceCapture(dev, cfg.blocksize, log)
        try:
            cap.start()
            kind = "回环" if dev.get("loopback") else "输入"
            log("音频设备: %s (%s, %d Hz, %s)" % (cap.name, dev["api"], cap.samplerate, kind))
            return cap
        except Exception as exc:
            log("PortAudio 打开失败: %s" % exc)

    try:
        cap = SoundCardCapture(cfg.blocksize, log)
        cap.start()
        log("音频设备: %s (%d Hz)" % (cap.name, cap.samplerate))
        return cap
    except Exception as exc:
        log("SoundCard 回环失败: %s" % exc)

    # 最后兜底：默认麦克风（只能跟环境声，效果会差）
    try:
        import sounddevice as sd

        idx = sd.default.device[0]
        info = sd.query_devices(idx)
        dev = {
            "index": idx,
            "name": info["name"],
            "api": "默认输入",
            "channels": info["max_input_channels"],
            "samplerate": int(round(info.get("default_samplerate", 48000))),
            "loopback": False,
        }
        cap = SoundDeviceCapture(dev, cfg.blocksize, log)
        cap.start()
        log("未找到回环设备，改用默认输入: %s（只能跟环境声）" % cap.name)
        return cap
    except Exception as exc:
        log("默认输入也打不开: %s" % exc)

    raise RuntimeError("没有可用的音频输入，请检查默认播放设备")
