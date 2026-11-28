"""Live viewer: face mesh points + blendshape bars + stream stats. R = record."""
from __future__ import annotations

import sys
import threading
from typing import Optional

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .client import FMPClient
from .protocol import FaceFrame
from .recorder import Recorder

BG = QtGui.QColor(18, 20, 24)
FG = QtGui.QColor(225, 228, 232)
DIM = QtGui.QColor(125, 132, 142)
ACCENT = QtGui.QColor(86, 156, 255)
TRACK = QtGui.QColor(44, 48, 56)
WARN = QtGui.QColor(240, 96, 96)


class Viewer(QtWidgets.QWidget):
    def __init__(self, host: str, port: int) -> None:
        super().__init__()
        self.setWindowTitle(f"Facial More — {host}:{port}")
        self.resize(1280, 760)
        self._lock = threading.Lock()
        self._face: Optional[FaceFrame] = None
        self._log: list[str] = []
        self.recorder = Recorder()
        self.client = FMPClient(host, port)
        self.client.on_face = self._on_face
        self.client.on_frame = self.recorder.write
        self.client.on_log = self._on_log
        self.client.start()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(16)

    # receive thread
    def _on_face(self, f: FaceFrame) -> None:
        with self._lock:
            self._face = f

    def _on_log(self, s: str) -> None:
        with self._lock:
            self._log = (self._log + [s])[-4:]

    def closeEvent(self, e) -> None:
        self.recorder.stop()
        self.client.stop()
        super().closeEvent(e)

    def keyPressEvent(self, e) -> None:
        if e.key() == QtCore.Qt.Key_R:
            if self.recorder.recording:
                self.recorder.stop()
            else:
                from .cli import default_recording_path
                self.recorder.start(default_recording_path())
        elif e.key() == QtCore.Qt.Key_Escape:
            self.close()

    def paintEvent(self, _e) -> None:
        with self._lock:
            face, log = self._face, list(self._log)
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), BG)
        w, h = self.width(), self.height()
        font = QtGui.QFont("Consolas", 9)
        p.setFont(font)
        c = self.client
        lat = c.stats.latency_ms
        status = (f"{'● connected' if c.connected else '○ waiting for phone…'}   "
                  f"{c.hello.get('device', '')}   {c.stats.fps:5.1f} fps   "
                  f"latency {'--' if lat is None else f'{lat:.1f} ms'}   dropped {c.stats.dropped}")
        p.setPen(FG if c.connected else DIM)
        p.drawText(12, 20, status)
        if self.recorder.recording:
            p.setPen(WARN)
            p.drawText(w - 230, 20, f"● REC {self.recorder.frames} frames  (R to stop)")
        else:
            p.setPen(DIM)
            p.drawText(w - 230, 20, "R: record   Esc: quit")

        mesh_w = int(w * 0.48)
        if face is not None:
            self._paint_mesh(p, face, QtCore.QRect(0, 30, mesh_w, h - 30 - 70))
            self._paint_bars(p, face, QtCore.QRect(mesh_w, 34, w - mesh_w - 10, h - 44))
        p.setPen(DIM)
        for i, line in enumerate(log):
            p.drawText(12, h - 56 + i * 14, line[:120])
        p.end()

    def _paint_mesh(self, p: QtGui.QPainter, f: FaceFrame, r: QtCore.QRect) -> None:
        if not f.tracked:
            p.setPen(WARN)
            p.drawText(r, QtCore.Qt.AlignCenter, "face not tracked")
            return
        if len(f.vertices) == 0:
            p.setPen(DIM)
            p.drawText(r, QtCore.Qt.AlignCenter, "mesh channel off")
            return
        v = f.vertices @ f.head[:3, :3].T  # apply head rotation only; keep it centred
        scale = min(r.width(), r.height()) / 0.26
        cx, cy = r.center().x(), r.center().y()
        xs = cx + v[:, 0] * scale
        ys = cy - v[:, 1] * scale
        depth = np.clip((v[:, 2] + 0.08) / 0.16, 0.15, 1.0)
        order = np.argsort(v[:, 2])
        pen = QtGui.QPen()
        pen.setWidthF(2.6)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        for lo in range(0, len(order), 122):  # ~10 depth bands, far to near
            sel = order[lo:lo + 122]
            a = float(depth[sel].mean())
            pen.setColor(QtGui.QColor(int(86 * a + 30), int(156 * a + 30), int(255 * a)))
            p.setPen(pen)
            p.drawPoints(QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in zip(xs[sel], ys[sel])]))

    def _paint_bars(self, p: QtGui.QPainter, f: FaceFrame, r: QtCore.QRect) -> None:
        names = self.client.blendshape_names or [f"bs{i}" for i in range(len(f.blend))]
        n = len(f.blend)
        if n == 0:
            return
        cols = 2
        rows = (n + cols - 1) // cols
        row_h = max(10.0, min(24.0, r.height() / rows))
        col_w = r.width() / cols
        label_w = 132
        for i in range(n):
            col, row = divmod(i, rows)
            x = r.x() + col * col_w
            y = r.y() + row * row_h
            p.setPen(DIM)
            p.drawText(QtCore.QRectF(x, y, label_w, row_h), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight,
                       names[i] if i < len(names) else str(i))
            bx, bw, bh = x + label_w + 8, col_w - label_w - 60, row_h * 0.5
            by = y + (row_h - bh) / 2
            p.fillRect(QtCore.QRectF(bx, by, bw, bh), TRACK)
            val = float(np.clip(f.blend[i], 0, 1))
            p.fillRect(QtCore.QRectF(bx, by, bw * val, bh), ACCENT)
            p.setPen(FG)
            p.drawText(QtCore.QRectF(bx + bw + 6, y, 40, row_h), QtCore.Qt.AlignVCenter, f"{val:.2f}")


def run(host: str, port: int, screenshot: Optional[str] = None) -> None:
    app = QtWidgets.QApplication(sys.argv[:1])
    v = Viewer(host, port)
    v.show()
    if screenshot:
        def snap() -> None:
            v.grab().save(screenshot)
            v.close()
        QtCore.QTimer.singleShot(2000, snap)
    app.exec_()
