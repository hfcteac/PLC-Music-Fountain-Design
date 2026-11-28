"""本机网卡枚举与 PLC 连通性测试。

多网卡机器必须显式绑定源地址，否则 Windows 会按路由表随便选一张卡，
常见现象就是"能 ping 通但 502 连不上"。
"""
from __future__ import annotations

import socket
from typing import Dict, List, Tuple

import psutil


def list_interfaces() -> List[Dict]:
    """返回有 IPv4 地址的网卡，启用的排前面。"""
    result: List[Dict] = []
    try:
        stats = psutil.net_if_stats()
        for name, addrs in psutil.net_if_addrs().items():
            ipv4 = [a.address for a in addrs if a.family == socket.AF_INET]
            if not ipv4:
                continue
            up = bool(stats[name].isup) if name in stats else False
            result.append({"name": name, "ip": ipv4[0], "up": up})
    except Exception:
        pass
    result.sort(key=lambda item: (not item["up"], item["name"]))
    return result


def check_bind_ip(bind_ip: str) -> bool:
    """确认这个地址真的在本机上。选错网卡时给出明确提示，不要去撞系统错误。"""
    if not bind_ip:
        return True
    sock = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind((str(bind_ip), 0))
        return True
    except Exception:
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def test_tcp(host: str, port: int, bind_ip: str = "",
             timeout: float = 1.5) -> Tuple[bool, str]:
    """按指定源网卡发起一次 TCP 连接，用于连接前的自检。"""
    if bind_ip and not check_bind_ip(bind_ip):
        return False, "本机没有 %s 这个地址，请重新选择网卡" % bind_ip
    sock = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        if bind_ip:
            sock.bind((bind_ip, 0))
        sock.connect((host, int(port)))
        local = sock.getsockname()[0]
        return True, "TCP 连接成功，本端地址 %s" % local
    except Exception as exc:
        return False, str(exc)
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
