"""音乐 → 单电机转速。

设计前提（实测）：G120 从 0 加到 1500 rpm 约 5 秒，即约 300 rpm/s。
任何"每拍冲一下"的指令它都执行不了，所以这里不做脉冲式重音，
而是生成一条电机真能跟着走的连续轨迹：

    音乐强度 ──▶ 平滑包络 ──▶ 滚动归一化 ──▶ 目标转速
                                              │
                                  变频器斜坡限速（rpm/s）
                                              │
                                          实际下发转速

关键约束：
- 指令加速度 ≤ rpm_max / vfd_ramp_s × accel_scale，永远不会超过电机能力
- 起伏时间常数都在 0.5–3 s 量级，和 G120 的斜坡同数量级
- 节拍只用来"抬一下"起伏相位，不追求拍点精确到毫秒
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, Optional, Sequence

import numpy as np

from .config import LightConfig, MappingConfig
from .dsp import Features


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class Mapper:
    def __init__(self, mcfg: MappingConfig, lcfg: LightConfig) -> None:
        self.m = mcfg
        self.l = lcfg

        self.rpm = 0.0            # 已限速、真正下发的转速
        self.target_rpm = 0.0     # 限速前的目标（界面曲线用）
        self._tgt = 0.0           # 平滑后的目标
        self._last_t = None
        self._last_sound = 0.0
        self._last_beat = -1e9
        self._beat_count = 0
        self._swell = 0.0
        self._hist = deque()
        self._lights = [0.0] * 8
        self._energy = 0.0
        self._stopped = True

    # ---------- 物理约束 ----------

    @property
    def accel(self) -> float:
        """指令允许的最大加速度（rpm/s），由变频器斜坡换算。"""
        m = self.m
        ramp = max(0.5, float(m.vfd_ramp_s))
        span = max(1.0, float(m.rpm_max))
        return max(1.0, span / ramp * _clamp(float(m.accel_scale), 0.05, 1.0))

    @property
    def full_travel_s(self) -> float:
        """0 → 最高转速在限速下的实际耗时，界面给用户看。"""
        return float(self.m.rpm_max) / self.accel

    # ---------- 内部 ----------

    def _adapt(self, energy: float, now: float) -> float:
        """滚动分位数归一化：让不同录音都能用满 0..1。

        归一化在"强度域"做，不在转速域，所以不会突破加速度限制。
        """
        win = max(2.0, float(self.m.adapt_window_s))
        self._hist.append((now, energy))
        while self._hist and (now - self._hist[0][0]) > win:
            self._hist.popleft()
        if len(self._hist) < 32:
            return _clamp((energy - 0.30) / 0.50, 0.0, 1.0)
        vals = sorted(v for _, v in self._hist)
        n = len(vals)
        lo = vals[int(n * 0.10)]
        hi = vals[min(n - 1, int(n * 0.92))]
        if hi - lo < 0.06:
            hi = lo + 0.06
        return _clamp((energy - lo) / (hi - lo), 0.0, 1.0)

    def _count_beats(self, beats: Sequence[float], ref: float,
                     lead: float) -> None:
        """统计进入触发窗口的拍点，每 swell_beats 拍抬一次起伏。"""
        group = max(1, int(self.m.swell_beats))
        for tb in beats:
            t0 = tb - lead
            if not (self._last_beat < t0 <= ref + 1e-6):
                continue
            self._last_beat = t0
            self._beat_count += 1
            if self._beat_count % group == 0:
                self._swell = 1.0

    # ---------- 主更新 ----------

    def update(self, feats: Features, beats: Sequence[float], now: float,
               accent_ref: Optional[float] = None,
               lead_override: Optional[float] = None) -> Dict:
        m = self.m
        if self._last_t is None:
            dt = 1.0 / 60.0
        else:
            dt = _clamp(now - self._last_t, 0.001, 0.10)
        self._last_t = now

        bands = feats.bands
        low = float(np.mean(bands[0:3]))
        mid = float(np.mean(bands[3:6]))
        high = float(np.mean(bands[6:9]))
        wsum = m.w_low + m.w_mid + m.w_high + 1e-6
        drive = (m.w_low * low + m.w_mid * mid + m.w_high * high) / wsum
        blend = 0.65 * drive + 0.35 * float(feats.level)
        self._energy = blend

        ref = now if accent_ref is None else accent_ref
        lead = (m.lead_ms / 1000.0
                if lead_override is None else lead_override)

        self._count_beats(beats, ref, lead)

        # 起伏回落：指数衰减，时间常数 1–2 s，电机跟得住
        decay = max(0.2, float(m.swell_decay_s))
        self._swell *= math.exp(-dt / decay)

        e = self._adapt(blend, now)

        rpm_max = max(1.0, float(m.rpm_max))
        rpm_min = _clamp(float(m.rpm_min), 0.0, rpm_max)
        span = max(1.0, rpm_max - rpm_min)
        shaped = math.pow(_clamp(e, 0.0, 1.0), max(0.2, float(m.curve)))

        mode = (m.mode or "follow").lower()
        swell_gain = float(m.swell_gain)
        if mode == "beat":
            # 起伏更明显：能量权重降低，节拍抬升加强
            shaped *= 0.75
            swell_gain *= 1.8
        elif mode == "smooth":
            shaped *= 0.85
            swell_gain *= 0.35

        target = rpm_min + span * shaped + span * swell_gain * self._swell

        # 静音判定
        if blend > max(0.005, float(m.gate)):
            self._last_sound = now
        quiet = (m.silence_stop_s > 0
                 and (now - self._last_sound) > float(m.silence_stop_s))
        if quiet:
            target = 0.0
        self._stopped = quiet

        target = _clamp(target, 0.0, rpm_max)
        self.target_rpm = target

        # 二阶平滑：目标本身就不许抖
        smooth = max(0.05, float(m.smooth_ms) / 1000.0)
        if mode == "smooth":
            smooth *= 1.8
        k = 1.0 - math.exp(-dt / smooth)
        self._tgt += (target - self._tgt) * k

        # 硬约束：指令加速度不超过变频器能力
        step = self.accel * dt
        delta = _clamp(self._tgt - self.rpm, -step, step)
        self.rpm = _clamp(self.rpm + delta, 0.0, rpm_max)

        f_max = max(1.0, float(m.f_max))
        height = self.rpm / rpm_max
        freq = height * f_max

        self._update_lights(bands, self._swell, now, dt)
        return {
            "height": height,
            "target": _clamp(self._tgt / rpm_max, 0.0, 1.0),
            "target_rpm": self._tgt,
            "freq": freq,
            "rpm": self.rpm,
            "speed_pct": height * 100.0,
            "accent": self._swell,
            "energy": e,
            "lights": list(self._lights),
            "run": not quiet,
        }

    # ---------- 灯光 ----------

    def _update_lights(self, bands, accent: float, now: float, dt: float) -> None:
        l = self.l
        mode = (l.mode or "band").lower()
        count = 8

        if mode == "off":
            raw = [0.0] * count
        elif mode == "pulse":
            raw = [0.0] * count
            for i in range(count):
                raw[i] = accent if i % 2 == 0 else accent * 0.45
            raw[0] = max(raw[0], float(np.mean(bands[0:2])))
        elif mode == "chase":
            pos = int(now * 3.0) % count
            raw = [1.0 if i == pos else 0.06 for i in range(count)]
        else:  # band
            raw = [
                float(bands[0]),
                float(bands[1]),
                float(bands[2]),
                float(bands[3]),
                float(bands[4]),
                float(bands[5]),
                float(max(bands[6], bands[7])),
                float(max(bands[8], accent * 0.8)),
            ]

        k = min(1.0, dt * 14.0)
        bright = _clamp(l.brightness, 0.0, 1.0)
        for i in range(count):
            v = _clamp(raw[i], 0.0, 1.0) * bright
            self._lights[i] += (v - self._lights[i]) * k

    def reset(self) -> None:
        self.rpm = 0.0
        self.target_rpm = 0.0
        self._tgt = 0.0
        self._swell = 0.0
        self._last_beat = -1e9
        self._beat_count = 0
        self._hist.clear()
        self._lights = [0.0] * 8
        self._energy = 0.0
        self._last_t = None
