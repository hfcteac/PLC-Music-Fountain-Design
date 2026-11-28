"""配置模型与持久化。

所有可调参数集中在四个 dataclass 里，运行期直接改对象属性即可生效，
UI 关闭时整体写回 config.json。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class AudioConfig:
    # 设备名（包含匹配），留空表示自动寻找 WASAPI Loopback
    device: str = ""
    samplerate: int = 48000
    blocksize: int = 512
    n_fft: int = 2048
    hop: int = 512


@dataclass
class MappingConfig:
    """音乐 → 转速。所有时间/速率都按 G120 的真实能力设计。

    G120 实测：0 → 1500 rpm 约 5 s，即约 300 rpm/s。
    所以指令轨迹必须用"秒"级时间常数，不能出现拍点级的冲刺。
    """

    input_gain: float = 1.0          # 输入增益

    attack_ms: float = 60.0          # 频段包络起音
    release_ms: float = 220.0        # 频段包络释放

    w_low: float = 1.0               # 低频权重（20-250Hz，底鼓/贝斯）
    w_mid: float = 0.55              # 中频权重（250-2000Hz，人声/旋律）
    w_high: float = 0.15             # 高频权重（2k-16kHz，镲片）

    mode: str = "follow"             # follow / beat / smooth
    lead_ms: float = 1500.0          # 提前量：0..3000 ms，补偿变频器斜坡

    rpm_min: float = 80.0            # 起伏的谷底转速
    rpm_max: float = 1500.0          # 起伏的峰顶转速
    curve: float = 1.0               # 能量→转速曲线指数
    f_max: float = 50.0              # 变频器最高频率（仅用于界面显示）

    vfd_ramp_s: float = 5.0          # 变频器 0→满速所需秒数（决定加速度上限）
    accel_scale: float = 0.85        # 用多少比例的电机能力（留余量防过冲）

    smooth_ms: float = 450.0         # 轨迹二阶平滑，防止指令抖动
    swell_beats: int = 2             # 每几拍抬一次"起伏"，1=每拍，4=每小节
    swell_gain: float = 0.18         # 起伏占满量程的比例（受加速度限制）
    swell_decay_s: float = 1.4       # 起伏回落时间

    adapt_window_s: float = 8.0      # 动态归一化窗口（实时模式用）
    gate: float = 0.05               # 能量低于此值按静音处理
    silence_stop_s: float = 2.5      # 静音多久后停泵，0 表示不停

    manual: bool = False             # 手动模式：直接给转速，忽略音乐
    manual_rpm: float = 0.0          # 手动转速 0..1500


@dataclass
class LightConfig:
    mode: str = "band"               # band / pulse / chase / off
    brightness: float = 0.8
    count: int = 8


@dataclass
class PlcConfig:
    enabled: bool = False
    host: str = "192.168.0.10"
    port: int = 502
    unit: int = 1
    bind_ip: str = ""                # 绑定本机网卡 IP，空=系统默认路由
    base: int = 0                    # 起始保持寄存器地址（0 = 40001）
    # 各量相对 base 的偏移，方便直接套用你已有的 PLC 地址表
    #   40001 写给定转速 / 40002 读变频器转速 / 40003 读编码器转速
    #   40004 写控制字 / 40005 读状态字     / 40006 写心跳
    #   40007..40014 写灯光 1..8
    speed_offset: int = 0            # 写：给定转速
    fb_speed_offset: int = 1         # 读：变频器内部转速
    fb_encoder_offset: int = 2       # 读：编码器转速
    cmd_offset: int = 3              # 写：控制字
    status_offset: int = 4           # 读：变频器状态字（ZSW1）
    hb_offset: int = 5               # 写：心跳
    light_offset: int = 6            # 写：灯光 1..8
    speed_limit: int = 1500          # 转速寄存器硬上限，超过一律截断
    light_scale: int = 1000          # 100% 灯亮度对应的寄存器值
    run_command: int = 0x047F        # 变频器运行命令字
    stop_command: int = 0x047E       # 变频器停止命令字
    start_arm_delay_s: float = 0.25  # 启动前先发停止命令，保持多久再发运行命令
    heartbeat: bool = True


@dataclass
class MediaConfig:
    playlist: List[str] = field(default_factory=list)
    index: int = 0
    volume: float = 0.8
    mode: str = "file"               # file / live


@dataclass
class AppConfig:
    # 配置文件版本：2 = 新寄存器布局（40001 给定 / 40002 变频器 / 40003 编码器 /
    # 40004 控制字写 / 40005 控制字读 / 40006 心跳 / 40007-40014 灯光）。
    # 读到的文件没有版本号（旧格式）会自动升级，避免把控制字写到转速寄存器上。
    schema: int = 2
    audio: AudioConfig = None
    mapping: MappingConfig = None
    lights: LightConfig = None
    plc: PlcConfig = None
    media: MediaConfig = None

    def __post_init__(self) -> None:
        if self.audio is None:
            self.audio = AudioConfig()
        if self.mapping is None:
            self.mapping = MappingConfig()
        if self.lights is None:
            self.lights = LightConfig()
        if self.plc is None:
            self.plc = PlcConfig()
        if self.media is None:
            self.media = MediaConfig()

    # ---------- 序列化 ----------

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        cfg = cls()
        try:
            schema = int(data.get("schema", 1))
        except (TypeError, ValueError):
            schema = 1
        cfg.schema = max(schema, 2)
        cfg.audio = _build(AudioConfig, data.get("audio"))
        cfg.mapping = _build(MappingConfig, data.get("mapping"))
        cfg.lights = _build(LightConfig, data.get("lights"))
        cfg.plc = _build(PlcConfig, data.get("plc"))
        cfg.media = _build(MediaConfig, data.get("media"))
        # 旧布局的判据：plc 段里没有新加的只读寄存器偏移。
        # 这样即使某个旧实例把 schema 写成了 2，也不会把控制字写到转速寄存器上。
        plc_raw = data.get("plc")
        legacy = not isinstance(plc_raw, dict) or (
            "fb_speed_offset" not in plc_raw)
        if schema < 2 or legacy:
            _upgrade_plc_layout(cfg.plc)
        elif ("status_offset" not in plc_raw
                and "cmd_read_offset" in plc_raw):
            # 40005 以前叫“控制字回读”，实际是变频器状态字；沿用用户设的地址
            try:
                cfg.plc.status_offset = int(plc_raw["cmd_read_offset"])
            except (TypeError, ValueError):
                pass
        return cfg

    @classmethod
    def load(cls, path: str) -> "AppConfig":
        if not os.path.exists(path):
            return cls()
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return cls()
        return cls.from_dict(data)

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)


def _build(cls, data):
    if not isinstance(data, dict):
        return cls()
    names = set(cls.__dataclass_fields__.keys())
    return cls(**{k: v for k, v in data.items() if k in names})


def _upgrade_plc_layout(plc: PlcConfig) -> None:
    """把旧版（40002=控制字、40003=心跳、40004=灯光）升级到新布局。

    连接参数（IP/端口/从站/网卡/量程/命令字）全部保留，只重排寄存器偏移。
    """
    fresh = PlcConfig()
    plc.speed_offset = fresh.speed_offset
    plc.fb_speed_offset = fresh.fb_speed_offset
    plc.fb_encoder_offset = fresh.fb_encoder_offset
    plc.cmd_offset = fresh.cmd_offset
    plc.status_offset = fresh.status_offset
    plc.hb_offset = fresh.hb_offset
    plc.light_offset = fresh.light_offset
