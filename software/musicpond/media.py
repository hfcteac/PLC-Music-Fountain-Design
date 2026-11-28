"""媒体文件：解码、离线特征、播放器。

文件模式下不需要回环：音频样本在我们手里，可以直接做"真正的提前量"
（分析 pos + lead 处的未来数据），拖动进度条也能立刻跳转。
"""
from __future__ import annotations

import bisect
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

SR = 48000
N_FFT = 2048
HOP = 512

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".m4v"}


def is_video_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXTS

BANDS = (
    (20, 60), (60, 120), (120, 250), (250, 500), (500, 1000),
    (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000),
)


# ---------------------------------------------------------------- 解码

def ffmpeg_path() -> str:
    # 便携版允许直接在本目录放一个 ffmpeg.exe，优先使用
    import sys

    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("ffmpeg.exe", "ffmpeg"):
        candidate = os.path.join(base, name)
        if os.path.isfile(candidate):
            return candidate
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except Exception:
        return ""


def _decode_ffmpeg(path: str, sr: int) -> np.ndarray:
    exe = ffmpeg_path()
    if not exe:
        raise RuntimeError("找不到 ffmpeg")
    cmd = [exe, "-v", "error", "-i", path, "-vn", "-ac", "1",
           "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode("utf-8", "replace")[:300]
        raise RuntimeError("ffmpeg 解码失败: %s" % msg)
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)


def _decode_soundfile(path: str, sr: int) -> np.ndarray:
    import soundfile as sf

    data, file_sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32)
    if file_sr != sr and len(data) > 1:
        # 仅作 ffmpeg 不可用时的退路，最近邻重采样
        n_out = max(1, int(round(len(data) * sr / float(file_sr))))
        idx = (np.arange(n_out) * (len(data) / float(n_out))).astype(np.int64)
        data = data[np.clip(idx, 0, len(data) - 1)]
    return data


def decode_media(path: str, sr: int = SR) -> np.ndarray:
    """统一解码成 48k 单声道 float32，并做峰值保护。"""
    errors = []
    for decoder in (_decode_ffmpeg, _decode_soundfile):
        try:
            sig = decoder(path, sr)
            if sig is None or len(sig) < 1024:
                raise RuntimeError("音频太短")
            peak = float(np.max(np.abs(sig)))
            if peak > 0.98:
                sig = sig * (0.98 / peak)
            return np.ascontiguousarray(sig, dtype=np.float32)
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError("无法解码 %s: %s" % (os.path.basename(path),
                                            " | ".join(errors)))


# ---------------------------------------------------------------- 特征

@dataclass
class FeatureTrack:
    path: str
    bands: np.ndarray        # (N, 9) 未平滑的归一化频段
    level: np.ndarray        # (N,)
    novelty: np.ndarray      # (N,)
    fps: float
    duration: float
    bpm: float
    beats: List[float]

    def index(self, t: float) -> int:
        idx = int(t * self.fps)
        if idx < 0:
            return 0
        last = len(self.level) - 1
        return last if idx > last else idx

    def beats_near(self, t: float, window: float = 2.0) -> List[float]:
        lo = bisect.bisect_left(self.beats, t - window)
        hi = bisect.bisect_right(self.beats, t + window)
        return self.beats[lo:hi]


def _band_slices(sr: int, n_fft: int):
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    slices = []
    for lo, hi in BANDS:
        idx = np.where((freqs >= lo) & (freqs < hi))[0]
        if idx.size == 0:
            idx = np.array([int(np.argmin(np.abs(freqs - lo)))])
        slices.append(idx)
    low = np.where((freqs >= 20) & (freqs < 200))[0]
    return slices, low


def _estimate_bpm(nov: np.ndarray, fps: float,
                  bpm_min: float = 60.0, bpm_max: float = 180.0):
    n = len(nov)
    if n < 64:
        return 0.0, 0.0
    x = nov - float(np.mean(nov))
    size = 1 << int(math.ceil(math.log2(max(2, 2 * n - 1))))
    fx = np.fft.rfft(x, size)
    ac = np.fft.irfft(fx * np.conj(fx), size)[:n]
    ac /= (ac[0] + 1e-12)

    lag_min = max(2, int(round(fps * 60.0 / bpm_max)))
    lag_max = min(int(round(fps * 60.0 / bpm_min)), n - 2)
    if lag_max <= lag_min:
        return 0.0, 0.0

    best_bpm = 0.0
    best_score = -1.0
    for bpm in np.arange(bpm_min, bpm_max + 1e-6, 0.5):
        lag = int(round(fps * 60.0 / bpm))
        if lag < lag_min or lag >= n - 1:
            continue
        score = ac[lag]
        if 2 * lag < n:
            score += 0.5 * ac[2 * lag]
        if 3 * lag < n:
            score += 0.33 * ac[3 * lag]
        if 80.0 <= bpm <= 165.0:
            score *= 1.03
        if score > best_score:
            best_score = score
            best_bpm = float(bpm)
    return best_bpm, max(0.0, float(best_score) / 1.83)


def _beat_grid(nov: np.ndarray, fps: float, bpm: float) -> List[float]:
    if bpm <= 0.0:
        return []
    n = len(nov)
    period = fps * 60.0 / bpm
    best_phase = 0.0
    best_score = -1.0
    for phase in np.arange(0.0, period, 0.5):
        idx = np.arange(phase, n, period).astype(np.int64)
        if idx.size == 0:
            continue
        score = float(np.sum(nov[idx]))
        if score > best_score:
            best_score = score
            best_phase = phase
    count = int((n - best_phase) / period) + 1
    return [float((best_phase + k * period) / fps) for k in range(count)]


def analyze_media(path: str, sr: int = SR, n_fft: int = N_FFT,
                  hop: int = HOP,
                  progress: Optional[Callable[[float], None]] = None,
                  cancel: Optional[Callable[[], bool]] = None
                  ) -> Tuple[FeatureTrack, np.ndarray]:
    def report(v: float) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, v)))

    report(0.02)
    sig = decode_media(path, sr)
    report(0.12)

    n_frames = max(1, 1 + (len(sig) - n_fft) // hop)
    win = np.hanning(n_fft).astype(np.float32)
    bins = n_fft // 2 + 1
    mags = np.empty((n_frames, bins), dtype=np.float32)
    rms = np.empty(n_frames, dtype=np.float32)

    step = 512
    for start in range(0, n_frames, step):
        if cancel is not None and cancel():
            raise RuntimeError("已取消")
        end = min(start + step, n_frames)
        offsets = np.arange(start, end)[:, None] * hop + np.arange(n_fft)[None, :]
        frames = sig[offsets] * win
        mags[start:end] = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32) * (2.0 / n_fft)
        rms[start:end] = np.sqrt(np.mean(frames ** 2, axis=1))
        report(0.12 + 0.65 * end / n_frames)

    slices, low_slice = _band_slices(sr, n_fft)

    raw = np.empty((n_frames, len(BANDS)), dtype=np.float32)
    for i, idx in enumerate(slices):
        raw[:, i] = np.sqrt(np.mean(mags[:, idx] ** 2, axis=1))
    db = 20.0 * np.log10(raw + 1e-7)

    # 每条音轨按自身动态范围归一化：不同录音的电平差异很大，
    # 固定 (db+55)/55 会把整首歌压在 0.3–0.6，频谱条和水柱幅度都很小。
    bands = np.empty_like(db)
    for i in range(db.shape[1]):
        column = db[:, i]
        lo = float(np.percentile(column, 20.0))
        hi = float(np.percentile(column, 97.0))
        if hi - lo < 8.0:          # 频段几乎没能量，不要放大噪声
            hi = lo + 8.0
        bands[:, i] = np.clip((column - lo) / (hi - lo), 0.0, 1.0)

    ldb = 20.0 * np.log10(rms + 1e-7)
    llo = float(np.percentile(ldb, 20.0))
    lhi = float(np.percentile(ldb, 98.0))
    if lhi - llo < 8.0:
        lhi = llo + 8.0
    level = np.clip((ldb - llo) / (lhi - llo), 0.0, 1.0).astype(np.float32)

    diff = mags[1:] - mags[:-1]
    np.maximum(diff, 0.0, out=diff)
    flux = np.sqrt(np.mean(diff ** 2, axis=1))
    novelty = np.log1p(flux * 25.0).astype(np.float32)
    novelty = np.concatenate(([0.0], novelty)).astype(np.float32)

    flux_low = np.sqrt(np.mean(diff[:, low_slice] ** 2, axis=1))
    novelty_low = np.log1p(flux_low * 40.0).astype(np.float32)
    novelty_low = np.concatenate(([0.0], novelty_low)).astype(np.float32)

    report(0.85)
    fps = float(sr) / float(hop)
    bpm, _conf = _estimate_bpm(novelty_low, fps)
    beats = _beat_grid(novelty_low, fps, bpm)

    report(1.0)
    return FeatureTrack(
        path=path,
        bands=bands,
        level=level,
        novelty=novelty,
        fps=fps,
        duration=len(sig) / float(sr),
        bpm=bpm,
        beats=beats,
    ), sig


# ---------------------------------------------------------------- 播放器

class MediaPlayer:
    """把解码好的单声道信号送到声卡，并维护精确播放位置。

    没有可用输出设备时退化为静音时钟，界面/曲线仍然能动。
    """

    def __init__(self, signal: np.ndarray, sr: int = SR,
                 volume: float = 0.8) -> None:
        self.signal = signal
        self.sr = int(sr)
        self._pos = 0
        self._lock = threading.Lock()
        self._playing = False
        self._volume = float(volume)
        self.finished = False
        self._stream = None
        self._fallback = False
        self._fallback_stop = threading.Event()
        self._fallback_thread = None

    # ---------- 生命周期 ----------

    def start(self) -> None:
        try:
            import sounddevice as sd

            self._stream = sd.OutputStream(
                samplerate=self.sr, channels=2, blocksize=1024,
                dtype="float32", callback=self._callback, latency="low")
            self._stream.start()
        except Exception:
            self._stream = None
            self._fallback = True
            self._fallback_stop.clear()
            self._fallback_thread = threading.Thread(
                target=self._fallback_loop, daemon=True)
            self._fallback_thread.start()

    def close(self) -> None:
        self._playing = False
        self._fallback_stop.set()
        if self._fallback_thread is not None:
            self._fallback_thread.join(timeout=1.0)
            self._fallback_thread = None
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    # ---------- 传输控制 ----------

    def play(self) -> None:
        with self._lock:
            if self._pos >= len(self.signal) - 1:
                self._pos = 0
            self.finished = False
        self._playing = True

    def pause(self) -> None:
        self._playing = False

    def stop(self) -> None:
        self._playing = False
        with self._lock:
            self._pos = 0
        self.finished = False

    def seek(self, seconds: float) -> None:
        with self._lock:
            self._pos = max(0, min(len(self.signal) - 1,
                                   int(seconds * self.sr)))
        self.finished = False

    @property
    def playing(self) -> bool:
        return self._playing

    def position(self) -> float:
        with self._lock:
            return self._pos / float(self.sr)

    def duration(self) -> float:
        return len(self.signal) / float(self.sr)

    def set_volume(self, value: float) -> None:
        self._volume = max(0.0, min(1.0, float(value)))

    # ---------- 内部 ----------

    def _callback(self, outdata, frames, _time_info, _status) -> None:
        if not self._playing:
            outdata.fill(0.0)
            return
        with self._lock:
            pos = self._pos
            volume = self._volume
        end = min(pos + frames, len(self.signal))
        chunk = self.signal[pos:end]
        n = chunk.shape[0]
        if n > 0:
            outdata[:n, 0] = chunk * volume
            outdata[:n, 1] = chunk * volume
        if n < frames:
            outdata[n:].fill(0.0)
        with self._lock:
            self._pos = end
        if end >= len(self.signal):
            self._playing = False
            self.finished = True

    def _fallback_loop(self) -> None:
        last = time.monotonic()
        while not self._fallback_stop.is_set():
            time.sleep(0.02)
            now = time.monotonic()
            dt = now - last
            last = now
            if not self._playing:
                continue
            with self._lock:
                self._pos = min(len(self.signal) - 1,
                                self._pos + int(dt * self.sr))
                if self._pos >= len(self.signal) - 1:
                    self._playing = False
                    self.finished = True
