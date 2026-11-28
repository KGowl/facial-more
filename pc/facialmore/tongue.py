"""Tongue tracking from the mouth crop: guided capture, training and live inference.

MediaPipe has no tongue output, so a small CNN is trained on the user's own face:

    python -m facialmore --host <phone> tongue-capture     # follow the prompts (about 1.5 min)
    python -m facialmore tongue-train
    python -m facialmore --host <phone> hub                # adds tongueOut/Left/Right/Up/Down
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PKG_ROOT / "data" / "tongue"
MODEL_PATH = PKG_ROOT / "models" / "tongue.pt"
INPUT = 64
CHANNELS = ["tongueOut", "tongueLeft", "tongueRight", "tongueUp", "tongueDown"]


@dataclass(frozen=True)
class Pose:
    key: str
    prompt: str
    target: tuple[float, float, float]   # out (0..1), x (-1 left .. +1 right), y (-1 down .. +1 up)
    seconds: float


POSES = [
    Pose("neutral", "입을 다물고 편하게 있기", (0, 0, 0), 4),
    Pose("talk", "혀는 내밀지 말고: 입 벌리기, 웃기, 말하기", (0, 0, 0), 8),
    Pose("out", "혀를 정면으로 내밀기", (1, 0, 0), 5),
    Pose("left", "혀를 내밀어 내 왼쪽으로", (1, -1, 0), 5),
    Pose("right", "혀를 내밀어 내 오른쪽으로", (1, 1, 0), 5),
    Pose("up", "혀를 내밀어 위로 (코 쪽)", (1, 0, 1), 5),
    Pose("down", "혀를 내밀어 아래로 (턱 쪽)", (1, 0, -1), 5),
]
SETTLE = 1.0   # seconds at the start of each pose that are not recorded (the face is still moving)


class CaptureSession:
    """Walks through POSES for a number of rounds and collects labelled mouth crops."""

    def __init__(self, rounds: int = 2, poses: list[Pose] = POSES, settle: float = SETTLE) -> None:
        self.schedule = [p for _ in range(rounds) for p in poses]
        self.settle = settle
        self.index = -1
        self.pose_start = 0.0
        self.images: list[np.ndarray] = []
        self.targets: list[tuple[float, float, float]] = []
        self.segments: list[int] = []

    @property
    def done(self) -> bool:
        return self.index >= len(self.schedule)

    @property
    def pose(self) -> Optional[Pose]:
        return self.schedule[self.index] if 0 <= self.index < len(self.schedule) else None

    def start(self, now: float) -> None:
        self.index, self.pose_start = 0, now

    def advance(self, now: float) -> None:
        """Move to the next pose when the current one has run its time."""
        while not self.done and self.index >= 0 and now - self.pose_start >= self.schedule[self.index].seconds:
            self.pose_start += self.schedule[self.index].seconds
            self.index += 1

    def remaining(self, now: float) -> float:
        p = self.pose
        return max(0.0, p.seconds - (now - self.pose_start)) if p else 0.0

    def recording(self, now: float) -> bool:
        return self.pose is not None and now - self.pose_start >= self.settle

    def feed(self, bgr: np.ndarray, now: float) -> None:
        self.advance(now)
        if self.recording(now):
            self.images.append(bgr)
            self.targets.append(self.pose.target)
            self.segments.append(self.index)

    def save(self, directory: Path = DATA_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / time.strftime("%Y%m%d_%H%M%S.npz")
        np.savez_compressed(path, images=np.stack(self.images).astype(np.uint8),
                            targets=np.array(self.targets, np.float32), segments=np.array(self.segments, np.int32))
        return path


def load_dataset(directory: Path = DATA_DIR):
    """All sessions joined. The last 20 % of every pose segment is held out for validation."""
    images, targets, is_val = [], [], []
    for path in sorted(Path(directory).glob("*.npz")):
        d = np.load(path)
        seg = d["segments"]
        val = np.zeros(len(seg), bool)
        for s in np.unique(seg):
            idx = np.flatnonzero(seg == s)
            val[idx[int(len(idx) * 0.8):]] = True
        images.append(d["images"]); targets.append(d["targets"]); is_val.append(val)
    if not images:
        raise FileNotFoundError(f"no capture sessions in {directory}; run tongue-capture first")
    return np.concatenate(images), np.concatenate(targets), np.concatenate(is_val)


def _net():
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

    return nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 96),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(96, 3))


def _to_tensor(images: np.ndarray):
    """(N,H,W,3) uint8 BGR -> (N,3,INPUT,INPUT) float in -1..1."""
    import cv2
    import torch
    out = np.empty((len(images), INPUT, INPUT, 3), np.float32)
    for i, img in enumerate(images):
        out[i] = cv2.resize(img, (INPUT, INPUT), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(out).permute(0, 3, 1, 2) / 127.5 - 1.0


def _activate(raw):
    import torch
    return torch.cat([torch.sigmoid(raw[:, :1]), torch.tanh(raw[:, 1:])], dim=1)


def train(directory: Path = DATA_DIR, model_path: Path = MODEL_PATH, epochs: int = 30, seed: int = 0, log=print) -> dict:
    import torch
    images, targets, is_val = load_dataset(directory)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = _to_tensor(images).to(device)
    y = torch.from_numpy(targets).to(device)
    val = torch.from_numpy(is_val).to(device)
    xt, yt, xv, yv = x[~val], y[~val], x[val], y[val]
    net = _net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=epochs * max(1, (len(xt) + 63) // 64))
    log(f"training on {len(xt)} frames, validating on {len(xv)} ({device})")
    metrics = {}
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), device=device)
        for i in range(0, len(xt), 64):
            idx = perm[i:i + 64]
            xb, yb = xt[idx], yt[idx]
            # lighting and framing differ from session to session: jitter both
            gain = 1 + 0.25 * (torch.rand(len(xb), 1, 1, 1, device=device) - 0.5) * 2
            bias = 0.15 * (torch.rand(len(xb), 3, 1, 1, device=device) - 0.5) * 2
            xb = (xb * gain + bias).clamp(-1, 1)
            dx, dy = (int(v) for v in torch.randint(-4, 5, (2,)))
            xb = torch.roll(xb, (dy, dx), (2, 3))
            pred = _activate(net(xb))
            # direction only matters while the tongue is out
            w = torch.stack([torch.ones_like(yb[:, 0]), yb[:, 0], yb[:, 0]], dim=1)
            loss = (((pred - yb) ** 2) * w).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            pv = _activate(net(xv)) if len(xv) else yv
        out_acc = ((pv[:, 0] > 0.5) == (yv[:, 0] > 0.5)).float().mean().item() if len(xv) else float("nan")
        shown = yv[:, 0] > 0.5
        dir_err = (pv[shown, 1:] - yv[shown, 1:]).abs().mean().item() if shown.any() else float("nan")
        metrics = {"out_accuracy": out_acc, "direction_mae": dir_err, "train_frames": len(xt), "val_frames": len(xv)}
        if epoch % 5 == 4 or epoch == epochs - 1:
            log(f"epoch {epoch + 1:3d}  loss {loss.item():.4f}  val: out accuracy {out_acc:.3f}, direction error {dir_err:.3f}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "input": INPUT, "metrics": metrics}, model_path)
    log(f"saved {model_path}")
    return metrics


class TongueEstimator:
    """Live inference with light smoothing. update() is cheap enough for the receive thread."""

    def __init__(self, model_path: Path = MODEL_PATH, smoothing: float = 0.5, device: Optional[str] = None) -> None:
        import torch
        self._torch = torch
        ckpt = torch.load(model_path, map_location="cpu")
        self.net = _net()
        self.net.load_state_dict(ckpt["state"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device).eval()
        self.metrics = ckpt.get("metrics", {})
        self.smoothing = smoothing
        self.state = np.zeros(3, np.float32)
        self.timestamp = 0.0
        self.update(np.zeros((96, 96, 3), np.uint8))   # warm up (first CUDA call is slow)
        self.state[:] = 0

    @staticmethod
    def available(model_path: Path = MODEL_PATH) -> bool:
        return Path(model_path).exists()

    def update(self, bgr: np.ndarray, timestamp: float = 0.0) -> np.ndarray:
        with self._torch.no_grad():
            raw = self.net(_to_tensor(bgr[None]).to(self.device))
            p = _activate(raw)[0].cpu().numpy()
        self.state = self.smoothing * self.state + (1 - self.smoothing) * p
        self.timestamp = timestamp
        return self.state

    def channels(self) -> dict[str, float]:
        out, x, y = (float(v) for v in self.state)
        out = min(max(out, 0.0), 1.0)
        return {"tongueOut": out, "tongueLeft": out * max(0.0, -x), "tongueRight": out * max(0.0, x),
                "tongueUp": out * max(0.0, y), "tongueDown": out * max(0.0, -y)}


# ---------------------------------------------------------------- capture window

def run_capture(host: str, port: int, rounds: int = 2) -> None:
    import sys
    import threading

    from PyQt5 import QtCore, QtGui, QtWidgets

    from .client import FMPClient
    from .protocol import IMAGE_KIND_MOUTH

    class Window(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Facial More — 혀 학습 데이터 촬영")
            self.resize(900, 620)
            self.session = CaptureSession(rounds)
            self.lock = threading.Lock()
            self.latest = None
            self.count = 0
            self.saved = None
            self.client = FMPClient(host, port)
            self.client.on_image = self.on_image
            self.client.start()
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.update)
            self.timer.start(33)

        def on_image(self, im) -> None:
            if im.kind != IMAGE_KIND_MOUTH:
                return
            bgr = im.decode_bgr()
            now = time.perf_counter()
            with self.lock:
                self.latest = bgr
                self.count += 1
                if self.session.index >= 0 and not self.session.done:
                    self.session.feed(bgr, now)

        def keyPressEvent(self, e) -> None:
            if e.key() == QtCore.Qt.Key_Space and self.session.index < 0 and self.latest is not None:
                with self.lock:
                    self.session.start(time.perf_counter())
            elif e.key() == QtCore.Qt.Key_Escape:
                self.close()

        def closeEvent(self, e) -> None:
            self.client.stop()
            super().closeEvent(e)

        def paintEvent(self, _e) -> None:
            now = time.perf_counter()
            with self.lock:
                self.session.advance(now)
                img, s = self.latest, self.session
                if s.done and self.saved is None and s.images:
                    self.saved = s.save()
            p = QtGui.QPainter(self)
            p.fillRect(self.rect(), QtGui.QColor(18, 20, 24))
            if img is not None:
                rgb = np.ascontiguousarray(img[:, :, ::-1])
                q = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QtGui.QImage.Format_RGB888)
                p.drawImage(QtCore.QRect(40, 120, 384, 384), q)
            p.setPen(QtGui.QColor(225, 228, 232))
            big = QtGui.QFont("Malgun Gothic", 20, QtGui.QFont.Bold)
            small = QtGui.QFont("Malgun Gothic", 11)
            right = QtCore.QRect(460, 120, self.width() - 500, 384)
            if img is None:
                lines, sub = "폰에서 입 영상을 기다리는 중…", "앱이 최신 버전인지, 얼굴이 카메라에 보이는지 확인하세요."
            elif s.index < 0:
                lines = "준비되면 스페이스바"
                sub = ("화면 안내에 따라 약 %d초간 표정을 유지합니다.\n왼쪽 영상에 입과 턱이 잘 보이도록 폰을 고정하세요.\n"
                       "'왼쪽/오른쪽'은 내 기준입니다." % sum(x.seconds for x in s.schedule))
            elif s.done:
                lines = "촬영 완료"
                sub = "%d프레임 저장: %s\n이제 tongue-train을 실행하세요. (Esc로 닫기)" % (len(s.images), self.saved)
            else:
                lines = s.pose.prompt
                state = "기록 중" if s.recording(now) else "자세 잡는 중…"
                sub = "%s   남은 시간 %.1f초\n%d / %d 단계" % (state, s.remaining(now), s.index + 1, len(s.schedule))
                p.setPen(QtGui.QColor(110, 220, 130) if s.recording(now) else QtGui.QColor(240, 170, 80))
            p.setFont(big)
            p.drawText(right, QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap, lines)
            p.setPen(QtGui.QColor(160, 166, 176))
            p.setFont(small)
            p.drawText(right.adjusted(0, 110, 0, 0), QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop | QtCore.Qt.TextWordWrap, sub)
            p.drawText(40, 60, "%s   입 영상 %d프레임 수신" % ("연결됨" if self.client.connected else "연결 대기 중", self.count))
            p.end()

    app = QtWidgets.QApplication(sys.argv[:1])
    w = Window()
    w.show()
    app.exec_()
