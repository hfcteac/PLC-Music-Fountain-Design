"""实时音频特征：分频段能量、谱通量、起音、节拍预测。

设计要点：
- 只用 numpy，单帧 2048 点 rfft，10ms 一帧在普通 PC 上占用可以忽略。
- 节拍用的是低频段（20-200Hz）的谱通量，比全谱更贴近底鼓。
- 节拍器输出的是"未来拍点时间"，映射层据此提前触发，这是实时模式下的
  look-ahead 替代方案（外部播放器的声音无法被我们延迟）。
"""
from __future__ import annotations

import math
from collections import deque
from typing import List, Sequence, Tuple

import numpy as np

# 9 个频段，覆盖 20Hz - 16kHz
BANDS = (
    (20, 60),
    (60, 120),
    (120, 250),
    (250, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 4000),
    (4000, 8000),
    (8000, 16000),
)

BAND_LABELS = ("32", "80", "160", "375", "750", "1.5k", "3k", "6k", "12k")


class Features:
    """一帧分析结果。bands / level / novelty 都已归一化到 0..1。"""

    __slots__ = ("bands", "level", "novelty", "novelty_low", "onset",
                 "onset_strength", "onset_low", "rms")

    def __init__(self, bands, level, novelty, novelty_low, onset,
                 onset_strength, rms, onset_low=False):
        self.bands = bands
        self.level = level
        self.novelty = novelty
        self.novelty_low = novelty_low
        self.onset = onset
        self.onset_strength = onset_strength
        self.onset_low = onset_low
        self.rms = rms


class EnvelopeFollower:
    """一阶包络跟随，起音和释放使用不同时间常数。"""

    def __init__(self, attack_ms: float, release_ms: float) -> None:
        self.y = 0.0
        self.set_times(attack_ms, release_ms)

    def set_times(self, attack_ms: float, release_ms: float) -> None:
        self.tau_a = max(1.0, float(attack_ms)) / 1000.0
        self.tau_r = max(1.0, float(release_ms)) / 1000.0

    def process(self, x: float, dt: float) -> float:
        tau = self.tau_a if x > self.y else self.tau_r
        k = math.exp(-dt / tau)
        self.y = k * self.y + (1.0 - k) * x
        return self.y

    def reset(self) -> None:
        self.y = 0.0


class SpectrumAnalyzer:
    """STFT 单帧分析器。"""

    def __init__(self, samplerate: int, n_fft: int = 2048) -> None:
        self.sr = int(samplerate)
        self.n_fft = int(n_fft)
        self.window = np.hanning(self.n_fft).astype(np.float32)
        freqs = np.fft.rfftfreq(self.n_fft, 1.0 / self.sr)

        self.slices = []
        for lo, hi in BANDS:
            idx = np.where((freqs >= lo) & (freqs < hi))[0]
            if idx.size == 0:
                idx = np.array([int(np.argmin(np.abs(freqs - lo)))])
            self.slices.append(idx)
        self.low_slice = np.where((freqs >= 20) & (freqs < 200))[0]

        self.envs = [EnvelopeFollower(25.0, 220.0) for _ in BANDS]
        self.level_env = EnvelopeFollower(30.0, 300.0)
        self.prev_mag = None
        self.flux_hist = deque(maxlen=256)
        self.flux_hist_low = deque(maxlen=256)
        self.last_onset_t = -1.0
        self.last_onset_low_t = -1.0

    def set_smoothing(self, attack_ms: float, release_ms: float) -> None:
        for env in self.envs:
            env.set_times(attack_ms, release_ms)

    def process(self, frame: np.ndarray, now: float, dt: float,
                gain: float = 1.0) -> Features:
        n = self.n_fft
        if frame.shape[0] < n:
            frame = np.pad(frame, (n - frame.shape[0], 0))
        else:
            frame = frame[-n:]
        x = frame.astype(np.float32, copy=False) * self.window
        if gain != 1.0:
            x = x * float(gain)

        mag = np.abs(np.fft.rfft(x)) * (2.0 / n)

        bands = np.empty(len(BANDS), dtype=np.float32)
        for i, idx in enumerate(self.slices):
            e = float(np.sqrt(np.mean(mag[idx] ** 2)))
            db = 20.0 * math.log10(e + 1e-7)
            norm = min(1.0, max(0.0, (db + 55.0) / 55.0))
            bands[i] = self.envs[i].process(norm, dt)

        rms = float(np.sqrt(np.mean(x ** 2)))
        ldb = 20.0 * math.log10(rms + 1e-7)
        level = min(1.0, max(0.0, (ldb + 50.0) / 50.0))
        level = self.level_env.process(level, dt)

        if self.prev_mag is None:
            novelty = 0.0
            novelty_low = 0.0
        else:
            diff = mag - self.prev_mag
            np.maximum(diff, 0.0, out=diff)
            flux = float(np.sqrt(np.mean(diff ** 2)))
            flux_low = float(np.sqrt(np.mean(diff[self.low_slice] ** 2)))
            novelty = math.log1p(flux * 25.0)
            novelty_low = math.log1p(flux_low * 40.0)
        self.prev_mag = mag

        onset = False
        strength = 0.0
        self.flux_hist.append(novelty)
        if len(self.flux_hist) >= 48:
            arr = np.fromiter(self.flux_hist, dtype=np.float32)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med))) + 1e-4
            thr = med + 2.2 * mad
            if novelty > thr and (now - self.last_onset_t) > 0.085:
                onset = True
                strength = min(1.5, (novelty - thr) / (3.0 * mad))
                self.last_onset_t = now

        # 低频起音单独检测，节拍相位只跟底鼓，避免被军鼓/镲带偏
        onset_low = False
        self.flux_hist_low.append(novelty_low)
        if len(self.flux_hist_low) >= 48:
            arr_low = np.fromiter(self.flux_hist_low, dtype=np.float32)
            med_low = float(np.median(arr_low))
            mad_low = float(np.median(np.abs(arr_low - med_low))) + 1e-4
            if (novelty_low > med_low + 2.2 * mad_low
                    and (now - self.last_onset_low_t) > 0.11):
                onset_low = True
                self.last_onset_low_t = now

        return Features(bands, level, novelty, novelty_low, onset,
                        strength, rms, onset_low)


class BeatTracker:
    """自相关 + 梳状打分估计 BPM，乘性 PLL 跟踪相位。"""

    def __init__(self, fps: float, bpm_min: float = 60.0,
                 bpm_max: float = 180.0) -> None:
        self.fps = float(fps)
        self.bpm_min = bpm_min
        self.bpm_max = bpm_max
        self.nov = deque(maxlen=384)
        self.bpm = 0.0
        self.confidence = 0.0
        self.phase = 0.0
        self._prev_t = None
        self._last_est = -1e9

    @property
    def period(self) -> float:
        return 60.0 / self.bpm if self.bpm > 0 else 0.0

    def update(self, feats: Features, now: float
               ) -> Tuple[float, float, List[float]]:
        self.nov.append(feats.novelty_low)

        if self._prev_t is None:
            dt = 0.0
        else:
            dt = min(0.1, max(0.0, now - self._prev_t))
        self._prev_t = now

        if len(self.nov) >= 96 and (now - self._last_est) > 0.45:
            bpm, conf = self._estimate()
            self._last_est = now
            if conf > 0.18:
                if self.bpm <= 0.0:
                    self.bpm = bpm
                elif abs(bpm - self.bpm) < 8.0:
                    self.bpm = 0.75 * self.bpm + 0.25 * bpm
                elif conf > 0.45:
                    self.bpm = bpm
                self.confidence = conf

        beats: List[float] = []
        if self.bpm <= 0.0:
            return 0.0, self.confidence, beats

        self.phase += dt * self.bpm / 60.0
        if feats.onset_low:
            frac = self.phase - math.floor(self.phase)
            err = frac if frac < 0.5 else frac - 1.0
            self.phase -= 0.25 * err

        period = 60.0 / self.bpm
        frac = self.phase - math.floor(self.phase)
        last_beat = now - frac * period
        # 返回最近一拍及其后三拍，映射层用未来拍点做提前触发
        for k in range(0, 4):
            t = last_beat + k * period
            if t > now - 0.75:
                beats.append(t)
        return self.bpm, self.confidence, beats

    def _estimate(self) -> Tuple[float, float]:
        x = np.fromiter(self.nov, dtype=np.float32)
        x = x - float(np.mean(x))
        if float(np.max(np.abs(x))) < 1e-6:
            return 0.0, 0.0
        n = x.shape[0]
        ac = np.correlate(x, x, "full")[n - 1:]
        ac /= (ac[0] + 1e-9)

        lag_min = int(round(self.fps * 60.0 / self.bpm_max))
        lag_max = min(int(round(self.fps * 60.0 / self.bpm_min)), n - 2)
        if lag_max <= lag_min:
            return 0.0, 0.0

        best_bpm = 0.0
        best_score = -1.0
        for bpm in np.arange(self.bpm_min, self.bpm_max + 1e-6, 0.5):
            lag = int(round(self.fps * 60.0 / bpm))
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

        conf = max(0.0, best_score / 1.83)
        return best_bpm, conf


def rms_db(x: Sequence[float]) -> float:
    arr = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    return 20.0 * math.log10(rms + 1e-9)
