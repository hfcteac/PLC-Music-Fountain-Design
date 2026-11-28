"""播放器小窗：视频显示画面，音频显示脉动卡片 + 迷你频谱。"""
from __future__ import annotations

import os
from typing import List

import numpy as np
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from .media import is_video_path


def _to_qimage(frame) -> QImage:
    import cv2

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w,
                  QImage.Format.Format_RGB888).copy()


class MediaPreview(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 190)
        self.setMaximumWidth(430)
        self.setSizePolicy(QSizePolicy.Policy.Preferred,
                           QSizePolicy.Policy.Preferred)

        self._cap = None
        self._is_video = False
        self._image = None
        self._frame = None
        self._fps = 25.0
        self._next_t = 0.0
        self._title = ""
        self._level = 0.0
        self._bars = [0.0] * 16

    def set_source(self, path: str) -> None:
        self.close_source()
        self._title = os.path.basename(path)
        self._is_video = is_video_path(path)
        if self._is_video:
            try:
                import cv2

                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    raise RuntimeError("无法打开视频")
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                self._cap = cap
                self._fps = max(1.0, min(120.0, fps))
                self._next_t = -1.0 / self._fps
            except Exception:
                self._cap = None
        self.update()

    def close_source(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._image = None
        self._frame = None

    def update_state(self, position: float, playing: bool,
                     level: float, bands: List[float]) -> None:
        self._level = float(level)
        self._bars = self._resample(bands, 16)
        if self._cap is not None and playing:
            self._sync_video(position)
        self.update()

    @staticmethod
    def _resample(values: List[float], count: int) -> List[float]:
        if not values:
            return [0.0] * count
        src = np.asarray(values, dtype=np.float32)
        idx = np.linspace(0, len(src) - 1, count)
        return [float(v) for v in np.interp(idx, np.arange(len(src)), src)]

    def _sync_video(self, position: float) -> None:
        import cv2

        if abs(position - self._next_t) > 0.7:
            self._cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, position) * 1000.0)
            # 回退一帧，保证下一轮至少读出一帧
            self._next_t = max(-1.0 / self._fps,
                               position - 1.0 / self._fps)

        read = 0
        while self._next_t < position - 0.005 and read < 2:
            ok, frame = self._cap.read()
            if not ok:
                break
            self._next_t += 1.0 / self._fps
            read += 1
            h, w = frame.shape[:2]
            if w > 480:
                frame = cv2.resize(frame, (480, max(1, int(h * 480 / w))))
            self._image = _to_qimage(frame)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)

        painter.setPen(QPen(QColor("#1e2733"), 1))
        painter.setBrush(QColor("#0d131a"))
        painter.drawRoundedRect(rect, 6, 6)

        if self._image is not None:
            self._paint_video(painter, rect)
        else:
            self._paint_audio(painter, rect)

    def _paint_video(self, painter: QPainter, rect: QRectF) -> None:
        img = self._image
        if img is None:
            return
        scaled = img.scaled(int(rect.width()), int(rect.height()),
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation)
        x = rect.x() + (rect.width() - scaled.width()) / 2.0
        y = rect.y() + (rect.height() - scaled.height()) / 2.0
        painter.drawImage(QRectF(x, y, scaled.width(), scaled.height()), scaled)

        if self._title:
            painter.setPen(QColor(0, 0, 0, 150))
            painter.setBrush(QColor(0, 0, 0, 90))
            painter.drawRoundedRect(
                QRectF(rect.x() + 8, rect.bottom() - 30,
                       rect.width() - 16, 22), 4, 4)
            painter.setPen(QColor("#d8e0e8"))
            font = QFont("Microsoft YaHei", 8)
            painter.setFont(font)
            painter.drawText(
                QRectF(rect.x() + 12, rect.bottom() - 30,
                       rect.width() - 24, 22),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                self._title)

    def _paint_audio(self, painter: QPainter, rect: QRectF) -> None:
        level = max(0.0, min(1.0, self._level))
        cx = rect.center().x()
        cy = rect.center().y() - 18
        radius = 26 + 34 * level

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(76, 201, 240, 28))
        painter.drawEllipse(QRectF(cx - radius - 14, cy - radius - 14,
                                   (radius + 14) * 2, (radius + 14) * 2))
        painter.setBrush(QColor(76, 201, 240, 60 + int(120 * level)))
        painter.drawEllipse(QRectF(cx - radius, cy - radius,
                                   radius * 2, radius * 2))

        painter.setPen(QColor("#0b0f14"))
        painter.setFont(QFont("Microsoft YaHei", 26, QFont.Weight.Bold))
        painter.drawText(QRectF(cx - 24, cy - 26, 48, 52),
                         int(Qt.AlignmentFlag.AlignCenter), "♪")

        painter.setPen(QColor("#d8e0e8"))
        painter.setFont(QFont("Microsoft YaHei", 10, QFont.Weight.Bold))
        painter.drawText(
            QRectF(rect.x() + 12, rect.bottom() - 44, rect.width() - 24, 20),
            int(Qt.AlignmentFlag.AlignCenter),
            self._title[:28])

        painter.setPen(QColor("#6f7d8b"))
        painter.setFont(QFont("Microsoft YaHei", 8))
        painter.drawText(
            QRectF(rect.x() + 12, rect.bottom() - 24, rect.width() - 24, 16),
            int(Qt.AlignmentFlag.AlignCenter), "AUDIO")

        # 底部迷你频谱
        n = len(self._bars)
        if n:
            slot = (rect.width() - 24) / n
            base_y = rect.bottom() - 4
            for i, value in enumerate(self._bars):
                h = 2 + 26 * max(0.0, min(1.0, value))
                painter.setBrush(QColor(76, 201, 240, 120))
                painter.drawRoundedRect(
                    QRectF(rect.x() + 12 + i * slot + 1, base_y - h,
                           max(2.0, slot - 3), h), 1, 1)
