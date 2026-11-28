"""Stand-in for the iPhone app: serves a synthetic (or recorded) FMP stream.

    python -m facialmore.fake_phone                # synthetic face, 60 fps
    python -m facialmore.fake_phone --replay x.fmrec
"""
from __future__ import annotations

import argparse
import socket
import threading
import time

import numpy as np

from . import protocol as P
from .arkit import BLENDSHAPE_NAMES, VERTEX_COUNT
from .protocol import FaceFrame, MsgType, Topology
from .recorder import read_recording

COLS, ROWS = 61, 20
assert COLS * ROWS == VERTEX_COUNT
CLOCK_SKEW = 1234.5  # the phone clock is unrelated to the PC clock; exercise the sync path


def phone_clock() -> float:
    return time.perf_counter() + CLOCK_SKEW


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


class SyntheticFace:
    def __init__(self) -> None:
        th = np.linspace(-1.35, 1.35, COLS)
        ph = np.linspace(-1.2, 1.2, ROWS)
        T, Ph = np.meshgrid(th, ph)
        self.base = np.stack([
            0.075 * np.sin(T) * np.cos(Ph * 0.8),
            0.105 * np.sin(Ph),
            0.065 * np.cos(T) * np.cos(Ph) - 0.02,
        ], axis=-1).reshape(-1, 3).astype(np.float32)
        u = (T - th[0]) / (th[-1] - th[0])
        v = (Ph - ph[0]) / (ph[-1] - ph[0])
        self.uv = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)
        tris = []
        for r in range(ROWS - 1):
            for c in range(COLS - 1):
                a = r * COLS + c
                tris += [(a, a + 1, a + COLS), (a + 1, a + COLS + 1, a + COLS)]
        self.indices = np.array(tris, dtype=np.uint16)
        y, x = self.base[:, 1], self.base[:, 0]
        self.w_jaw = np.clip((-y - 0.01) / 0.06, 0, 1) * np.clip(1 - np.abs(x) / 0.07, 0, 1)
        self.w_mouth = np.exp(-(((y + 0.04) / 0.02) ** 2)) * np.clip(1 - np.abs(x) / 0.06, 0, 1)
        n = len(BLENDSHAPE_NAMES)
        rng = np.random.default_rng(7)
        self.freq = rng.uniform(0.15, 0.6, n)
        self.phase = rng.uniform(0, 2 * np.pi, n)
        self.idx = {name: i for i, name in enumerate(BLENDSHAPE_NAMES)}

    def topology(self) -> Topology:
        return Topology(self.uv, self.indices)

    def frame(self, t: float, mesh: bool = True) -> FaceFrame:
        blend = (np.clip(np.sin(t * self.freq * 2 * np.pi + self.phase), 0, 1) ** 2 * 0.85).astype(np.float32)
        if mesh:
            v = self.base.copy()
            v[:, 1] -= self.w_jaw * blend[self.idx["jawOpen"]] * 0.03
            smile = (blend[self.idx["mouthSmileLeft"]] + blend[self.idx["mouthSmileRight"]]) * 0.5
            v[:, 0] *= 1 + self.w_mouth * smile * 0.25
            v[:, 2] += self.w_mouth * blend[self.idx["mouthPucker"]] * 0.01
        else:
            v = np.zeros((0, 3), np.float32)
        head = _rot_y(0.3 * np.sin(t * 0.7)) @ _rot_x(0.15 * np.sin(t * 0.45))
        head[:3, 3] = (0.0, 0.0, -0.4)
        le, re = np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)
        gaze = _rot_y(0.25 * np.sin(t * 1.3))
        le[:3, :3] = re[:3, :3] = gaze[:3, :3]
        le[:3, 3], re[:3, 3] = (0.032, 0.03, 0.025), (-0.032, 0.03, 0.025)
        return FaceFrame(True, head, le, re, np.array([0.3 * np.sin(t * 1.3), 0, 1], np.float32),
                         np.eye(4, dtype=np.float32), blend, v)


TONGUE_CYCLE = [(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, -1, 0), (1, 1, 0), (1, 0, 1), (1, 0, -1)]


def tongue_state(t: float) -> tuple[float, float, float]:
    """Synthetic ground truth: (out, x, y), one state per second."""
    return TONGUE_CYCLE[int(t) % len(TONGUE_CYCLE)]


def synthetic_mouth(state, jaw: float = 0.3, rng=None) -> np.ndarray:
    """96x96 BGR cartoon of a mouth with an optional tongue; enough to exercise the tongue pipeline."""
    import cv2
    rng = rng or np.random.default_rng()
    out, x, y = state
    img = np.full((96, 96, 3), (150, 170, 215), np.uint8)
    img = np.clip(img.astype(np.int16) + rng.integers(-18, 19), 0, 255).astype(np.uint8)
    cx, cy = 48 + int(rng.integers(-3, 4)), 40 + int(rng.integers(-3, 4))
    cv2.ellipse(img, (cx, cy), (26, 9 + int(10 * jaw)), 0, 0, 360, (90, 90, 190), -1)
    cv2.ellipse(img, (cx, cy), (20, 3 + int(9 * jaw)), 0, 0, 360, (30, 20, 40), -1)
    if out > 0.5:
        cv2.ellipse(img, (cx + int(16 * x), cy + 12 - int(14 * y)), (10, 13), 0, 0, 360, (120, 110, 235), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


class _Conn:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.lock = threading.Lock()
        self.alive = True
        self.config = {"face": True, "mesh": True}

    def send(self, data: bytes) -> None:
        if not self.alive:
            return
        try:
            with self.lock:
                self.sock.sendall(data)
        except OSError:
            self.close()

    def close(self) -> None:
        self.alive = False
        try:
            self.sock.close()
        except OSError:
            pass

    def read_loop(self) -> None:
        parser = P.FrameParser()
        try:
            while self.alive:
                data = self.sock.recv(4096)
                if not data:
                    break
                for fr in parser.feed(data):
                    if fr.type == MsgType.PING:
                        self.send(P.encode_frame(MsgType.PONG, fr.payload, fr.seq, phone_clock()))
                    elif fr.type == MsgType.CONFIG:
                        self.config.update(P.decode_json(fr.payload))
        except (OSError, P.ProtocolError):
            pass
        self.close()


class FakePhone:
    def __init__(self, host: str = "127.0.0.1", port: int = P.DEFAULT_PORT, fps: float = 60.0,
                 replay: str | None = None, images: bool = False) -> None:
        self.fps = fps
        self.images = images
        self._rng = np.random.default_rng(3)
        self.face = SyntheticFace()
        self.replay = list(read_recording(replay)) if replay else None
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((host, port))
        self._srv.listen(4)
        self.port = self._srv.getsockname()[1]
        self._conns: list[_Conn] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> "FakePhone":
        for fn in (self._accept_loop, self._replay_loop if self.replay else self._synth_loop):
            th = threading.Thread(target=fn, daemon=True)
            th.start()
            self._threads.append(th)
        return self

    def stop(self) -> None:
        self._stop.set()
        self._srv.close()
        with self._lock:
            for c in self._conns:
                c.close()
        for th in self._threads:
            th.join(timeout=2)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _preamble(self) -> list[bytes]:
        if self.replay:
            return [fr.encode() for _, fr in self.replay if fr.type in (MsgType.HELLO, MsgType.TOPOLOGY, MsgType.CAMERA)]
        hello = {"device": "FakePhone", "app_version": "sim", "blendshape_names": BLENDSHAPE_NAMES,
                 "vertex_count": VERTEX_COUNT, "fps": self.fps}
        return [
            P.encode_frame(MsgType.HELLO, P.encode_json(hello), 0, phone_clock()),
            P.encode_frame(MsgType.TOPOLOGY, P.encode_topology(self.face.topology()), 0, phone_clock()),
            P.encode_frame(MsgType.LOG, "fake phone ready".encode(), 0, phone_clock()),
        ]

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                sock, _ = self._srv.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn = _Conn(sock)
            for data in self._preamble():
                conn.send(data)
            threading.Thread(target=conn.read_loop, daemon=True).start()
            with self._lock:
                self._conns.append(conn)

    def _broadcast(self, make) -> None:
        with self._lock:
            self._conns = [c for c in self._conns if c.alive]
            conns = list(self._conns)
        for c in conns:
            c.send(make(c))

    def _synth_loop(self) -> None:
        seq = 0
        start = time.perf_counter()
        period = 1.0 / self.fps
        while not self._stop.is_set():
            target = start + seq * period
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            t = time.perf_counter() - start
            ts = phone_clock()
            cache: dict[bool, bytes] = {}

            def make(c: _Conn) -> bytes:
                mesh = bool(c.config.get("mesh", True))
                if mesh not in cache:
                    cache[mesh] = P.encode_frame(MsgType.FACE, P.encode_face(self.face.frame(t, mesh)), seq, ts)
                return cache[mesh]

            if self.images:
                import cv2
                frame = self.face.frame(t, False)
                img = synthetic_mouth(tongue_state(t), float(frame.blend[self.face.idx["jawOpen"]]), self._rng)
                jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                im = P.ImageFrame(P.IMAGE_KIND_MOUTH, 96, 96, np.array([0.5, 0.6, 0.3, 0.0]), np.zeros((0, 2)), jpeg)
                data = P.encode_frame(MsgType.IMAGE, P.encode_image(im), seq, ts)
                self._broadcast(lambda c: data)
            self._broadcast(make)
            seq += 1

    def _replay_loop(self) -> None:
        body = [(t, fr) for t, fr in self.replay if fr.type not in (MsgType.HELLO, MsgType.TOPOLOGY, MsgType.CAMERA)]
        if not body:
            return
        while not self._stop.is_set():
            wall0 = time.perf_counter()
            rec0, ts0, clock0 = body[0][0], body[0][1].timestamp, phone_clock()
            for t, fr in body:
                if self._stop.is_set():
                    return
                delay = wall0 + (t - rec0) - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                data = P.encode_frame(fr.type, fr.payload, fr.seq, clock0 + (fr.timestamp - ts0), fr.flags)
                self._broadcast(lambda c: data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--replay", help=".fmrec file to loop instead of the synthetic face")
    ap.add_argument("--images", action="store_true", help="also send synthetic mouth crops (tongue pipeline)")
    a = ap.parse_args()
    phone = FakePhone(a.host, a.port, a.fps, a.replay, a.images).start()
    print(f"fake phone listening on {a.host}:{phone.port} ({'replay' if a.replay else 'synthetic'})", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        phone.stop()


if __name__ == "__main__":
    main()
