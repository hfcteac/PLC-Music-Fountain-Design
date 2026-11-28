"""输出层：虚拟输出（调试）/ Modbus TCP 读写 PLC。

寄存器表（地址 = 起始寄存器 + 偏移，默认起始 0 即 40001）：

    40001  +0   给定转速      写   0..1500 rpm
    40002  +1   变频器转速    读   变频器内部实际转速
    40003  +2   编码器转速    读   编码器反馈转速
    40004  +3   控制字        写   0x047F=运行 / 0x047E=停止
    40005  +4   状态字        读   变频器状态字 ZSW1（逐位含义见 STATUS_BITS）
    40006  +5   心跳          写   每周期 +1
    40007  +6   灯光 1
    ...
    40014  +13  灯光 8

只写可写寄存器（40001/40004/40006/40007-40014），读 40002/40003/40005，
不会去写只读地址。写周期 20 Hz，读回 10 Hz，断线自动重连。

G120 常见现象：从停止直接给 0x047F 不一定能启动，必须先给一次 0x047E
（OFF1）让它回到“接通就绪”，再给 0x047F。这里在启动时自动补这一下。
"""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional

from .config import PlcConfig

# 状态字 ZSW1 逐位含义（相当于 r0899 / r2139 / r2197 等）
#   bit, 名称, 为 1 时是好还是坏（True=正常, False=异常）
STATUS_BITS = (
    (0, "接通就绪", True),
    (1, "运行就绪", True),
    (2, "运行使能", True),
    (3, "故障", False),
    (4, "无惯性停车", True),
    (5, "无快速停车", True),
    (6, "禁止合闸", False),
    (7, "报警", False),
    (8, "转速在公差内", True),
    (9, "控制请求", True),
)

FAULT_BIT = 3
ALARM_BIT = 7


def status_summary(word: Optional[int]) -> str:
    """给出一句话的运行状态描述。"""
    if word is None:
        return "未读到"
    if word & (1 << FAULT_BIT):
        return "故障"
    if word & (1 << 2):
        return "运行中"
    if word & (1 << ALARM_BIT):
        return "报警"
    if word & (1 << 1):
        return "运行就绪"
    if word & (1 << 0):
        return "接通就绪"
    return "未就绪"


def status_bits_of(word: Optional[int], only: Optional[List[int]] = None):
    """返回 [(名称, 是否置位, 置位是否正常), ...]，word 为 None 时全部未知。"""
    if word is None:
        return []
    out = []
    for bit, name, good_when_set in STATUS_BITS:
        if only is not None and bit not in only:
            continue
        out.append((name, bool(word & (1 << bit)), good_when_set))
    return out


class OutputBase:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def update(self, ctrl: Dict) -> None:
        pass

    def status(self) -> Dict:
        return {"mode": "none", "ok": False, "detail": ""}


class VirtualOutput(OutputBase):
    """调试用：只记录，不下发硬件。

    这里仍然按“将要下发”的样子报告控制字，避免用户看到 40004=0x0000
    误以为没有输出；心跳没有真实发送，显示为 None。
    """

    def __init__(self, cfg: Optional[PlcConfig] = None) -> None:
        self.cfg = cfg or PlcConfig()
        self._lock = threading.Lock()
        self._speed = 0
        self._cmd = int(self.cfg.stop_command)
        self._lights = [0] * 8

    def update(self, ctrl: Dict) -> None:
        speed = int(round(max(0.0, float(ctrl.get("rpm", 0.0)))))
        cmd = int(self.cfg.run_command if ctrl.get("run")
                  else self.cfg.stop_command)
        lights = [int(round(max(0.0, min(1.0, float(v)))
                            * self.cfg.light_scale))
                  for v in list(ctrl.get("lights", []))[:8]]
        while len(lights) < 8:
            lights.append(0)
        with self._lock:
            self._speed = speed
            self._cmd = cmd
            self._lights = lights

    def status(self) -> Dict:
        with self._lock:
            written = {"speed": self._speed, "cmd": self._cmd,
                       "heartbeat": None, "lights": list(self._lights)}
        return {
            "mode": "虚拟",
            "ok": True,
            "detail": "不下发硬件",
            "written": written,
            "read": {"speed": None, "encoder": None, "status": None},
        }

    def stop(self) -> None:
        # 和真实 PLC 输出一样，停机后回到“转速 0 / 停止命令 / 灯全灭”
        with self._lock:
            self._speed = 0
            self._cmd = int(self.cfg.stop_command)
            self._lights = [0] * 8


class PlcOutput(OutputBase):
    def __init__(self, cfg: PlcConfig, log=None) -> None:
        self.cfg = cfg
        self._log = log or (lambda _msg: None)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

        self._connected = False
        self._detail = "未连接"
        self._last_error = ""

        self._speed = 0
        self._cmd = cfg.stop_command      # 上电先给停止命令
        self._heartbeat = 0
        self._lights = [0] * 8

        self._fb_speed: Optional[int] = None
        self._fb_encoder: Optional[int] = None
        self._fb_status: Optional[int] = None

        self._sent_cmd: Optional[int] = None     # 最近一次真正写下去的控制字
        self._arm_at: Optional[float] = None     # 补发停止命令后，等这么久再发运行
        self._lights_dirty = True

    # ---------- 对外 ----------

    def start(self) -> None:
        host = (self.cfg.host or "").strip()
        if not host:
            self._detail = "未填写 PLC IP"
            self._last_error = "IP 为空"
            self._log("PLC 未配置 IP，输出暂不下发（把输出切回虚拟或填好 IP）")
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="plc-io",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            # 不在界面线程里长时间等待：连接超时可能还要 1 秒左右
            self._thread.join(timeout=0.4)
            self._thread = None

    def update(self, ctrl: Dict) -> None:
        cfg = self.cfg
        run = bool(ctrl.get("run"))
        rpm = ctrl.get("rpm")
        if rpm is None:
            rpm = float(ctrl.get("speed_pct", 0.0)) * float(cfg.speed_limit) / 100.0
        limit = max(0, min(65535, int(cfg.speed_limit)))
        speed = int(round(max(0.0, min(float(limit), float(rpm)))))
        cmd = int(cfg.run_command if run else cfg.stop_command)

        lights = []
        for v in list(ctrl.get("lights", []))[:8]:
            lights.append(int(round(max(0.0, min(1.0, float(v)))
                                    * cfg.light_scale)))
        while len(lights) < 8:
            lights.append(0)

        with self._lock:
            self._speed = speed
            self._cmd = cmd
            if lights != self._lights:
                self._lights = lights
                self._lights_dirty = True

    def status(self) -> Dict:
        with self._lock:
            written = {
                "speed": self._speed,
                "cmd": self._cmd,
                "heartbeat": self._heartbeat,
                "lights": list(self._lights),
            }
            read = {
                "speed": self._fb_speed,
                "encoder": self._fb_encoder,
                "status": self._fb_status,
            }
        return {
            "mode": "PLC",
            "ok": self._connected,
            "detail": self._detail,
            "error": self._last_error,
            "host": "%s:%d" % (self.cfg.host, self.cfg.port),
            "bind_ip": self.cfg.bind_ip,
            "base": self.cfg.base,
            "written": written,
            "read": read,
        }

    # ---------- 线程 ----------

    def _run(self) -> None:
        client = None
        tick = 0
        while not self._stop.is_set():
            if client is None:
                client = self._connect()
                if client is None:
                    if self._stop.wait(2.0):
                        break
                    continue
                tick = 0
                # 重连后全部重写一遍，避免 PLC 侧状态陈旧
                self._sent_cmd = None
                self._arm_at = None
                with self._lock:
                    self._lights_dirty = True

            try:
                self._write_all(client)
                if tick % 2 == 0:
                    self._read_all(client)
                tick += 1
            except Exception as exc:
                self._last_error = str(exc)
                self._detail = "通讯失败，重连中"
                self._log("PLC 通讯失败: %s" % exc)
                self._connected = False
                self._fb_speed = self._fb_encoder = self._fb_status = None
                try:
                    client.close()
                except Exception:
                    pass
                client = None
                if self._stop.wait(1.0):
                    break
                continue

            self._last_error = ""
            self._detail = "已连接 50 ms 周期"
            self._stop.wait(0.05)

        if client is not None:
            self._shutdown(client)
            try:
                client.close()
            except Exception:
                pass
        self._connected = False

    def _write_all(self, client) -> None:
        cfg = self.cfg
        hb = None
        with self._lock:
            speed = self._speed
            desired = self._cmd
            lights = list(self._lights)
            lights_dirty = self._lights_dirty
            self._lights_dirty = False
            if cfg.heartbeat:
                hb = self._heartbeat
                self._heartbeat = (self._heartbeat + 1) & 0xFFFF

        self._check(self._write(client, cfg.base + cfg.speed_offset, [speed]))

        cmd = self._next_command(desired, time.monotonic())
        if cmd is not None:
            self._check(self._write(client, cfg.base + cfg.cmd_offset, [cmd]))

        if hb is not None:
            self._check(self._write(client, cfg.base + cfg.hb_offset, [hb]))
        if lights_dirty:
            self._check(self._write(client, cfg.base + cfg.light_offset,
                                    lights))

    def _next_command(self, desired: int, now: float) -> Optional[int]:
        """算出这一拍该写哪个控制字（None = 不用写）。

        G120 常见现象：从停止直接给 0x047F 有时不启动，需要先给一次 0x047E
        让它回到“接通就绪”，停一小会儿再给 0x047F。
        """
        cfg = self.cfg
        run_cmd = int(cfg.run_command)
        stop_cmd = int(cfg.stop_command)

        if desired != run_cmd:
            # 停止方向：立刻生效，不用补时序
            self._arm_at = None
            if self._sent_cmd == desired:
                return None
            self._sent_cmd = desired
            return desired

        if self._sent_cmd == run_cmd:
            return None

        if self._arm_at is None:
            # 第一步：先发一次停止命令（OFF1），并开始计时
            self._arm_at = now + max(0.0, float(cfg.start_arm_delay_s))
            self._sent_cmd = stop_cmd
            self._log("控制字准备启动：先发 0x%04X，%.0f ms 后发 0x%04X"
                      % (stop_cmd, max(0.0, float(cfg.start_arm_delay_s))
                         * 1000.0, run_cmd))
            return stop_cmd

        if now < self._arm_at:
            return None

        # 第二步：停止命令已保持够久，发运行命令
        self._arm_at = None
        self._sent_cmd = run_cmd
        return run_cmd

    def _read_all(self, client) -> None:
        """读 40002/40003/40005：变频器转速 / 编码器转速 / 状态字。"""
        cfg = self.cfg
        start = cfg.base + min(cfg.fb_speed_offset, cfg.fb_encoder_offset,
                               cfg.status_offset)
        end = cfg.base + max(cfg.fb_speed_offset, cfg.fb_encoder_offset,
                             cfg.status_offset)
        rr = self._read(client, start, end - start + 1)
        self._check(rr)
        regs = list(rr.registers)

        def pick(offset: int) -> Optional[int]:
            idx = cfg.base + offset - start
            return int(regs[idx]) if 0 <= idx < len(regs) else None

        self._fb_speed = pick(cfg.fb_speed_offset)
        self._fb_encoder = pick(cfg.fb_encoder_offset)
        status = pick(cfg.status_offset)
        if (status is not None and self._fb_status is not None
                and (status & (1 << FAULT_BIT))
                and not (self._fb_status & (1 << FAULT_BIT))):
            self._log("变频器报故障：状态字 0x%04X（检查 G120 故障码 r0947）"
                      % status)
        self._fb_status = status

    def _shutdown(self, client) -> None:
        """停机：给定转速清零、灯光熄灭、控制字发停止命令。"""
        cfg = self.cfg
        try:
            self._write(client, cfg.base + cfg.speed_offset, [0])
            self._write(client, cfg.base + cfg.cmd_offset, [cfg.stop_command])
            self._write(client, cfg.base + cfg.light_offset, [0] * 8)
            self._sent_cmd = int(cfg.stop_command)
            self._arm_at = None
            with self._lock:
                # 同步内存值，界面停机后显示的就是真正发出去的内容
                self._speed = 0
                self._cmd = int(cfg.stop_command)
                self._lights = [0] * 8
        except Exception:
            pass

    @staticmethod
    def _check(result) -> None:
        if result is not None and getattr(result, "isError", lambda: False)():
            raise IOError(str(result))

    def _write(self, client, address: int, values: List[int]):
        """兼容 pymodbus 3.x（slave）与 4.x（device_id）的从站参数写法。"""
        try:
            return client.write_registers(address, values, slave=self.cfg.unit)
        except TypeError:
            return client.write_registers(address, values,
                                          device_id=self.cfg.unit)

    def _read(self, client, address: int, count: int):
        try:
            return client.read_holding_registers(address, count,
                                                 slave=self.cfg.unit)
        except TypeError:
            return client.read_holding_registers(address, count,
                                                 device_id=self.cfg.unit)

    def _connect(self):
        import logging
        import socket

        from pymodbus.client import ModbusTcpClient

        # pymodbus 默认把每次连接失败都往 stderr 打一行，控制台会被刷屏
        logging.getLogger("pymodbus").setLevel(logging.CRITICAL)

        host = (self.cfg.host or "").strip()
        if not host:
            self._connected = False
            self._detail = "未填写 PLC IP"
            self._last_error = "IP 为空"
            return None

        bind_ip = (self.cfg.bind_ip or "").strip()
        if bind_ip and not self._check_bind(bind_ip):
            self._connected = False
            self._detail = "绑定网卡不可用"
            self._last_error = "本机没有 %s 这个地址" % bind_ip
            self._log("绑定网卡 %s 不在本机，已停止尝试；请重新选择网卡"
                      % bind_ip)
            return None

        self._detail = "连接中 %s:%d" % (host, self.cfg.port)
        try:
            kwargs = {"retries": 0}
            if bind_ip:
                kwargs["source_address"] = (bind_ip, 0)
            client = ModbusTcpClient(host, port=int(self.cfg.port),
                                     timeout=0.5, **kwargs)
            if client.connect():
                self._connected = True
                self._detail = "已连接"
                self._log("PLC 已连接 %s:%d" % (host, self.cfg.port))
                return client
            try:
                client.close()
            except Exception:
                pass
            raise IOError("连接失败（检查 IP / 网卡 / PLC 是否在运行）")
        except Exception as exc:
            self._connected = False
            self._last_error = str(exc)
            self._detail = "连接失败"
            self._log("PLC 连接失败: %s" % exc)
            return None

    @staticmethod
    def _check_bind(bind_ip: str) -> bool:
        """绑定前先确认这个地址真的在本机上，否则直接给明确提示。"""
        import socket

        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((bind_ip, 0))
            return True
        except Exception:
            return False
        finally:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
