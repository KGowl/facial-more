"""TCP client that connects to the phone (or fake_phone) and decodes FMP."""
from __future__ import annotations

import socket
import struct
import threading
import time
from collections import deque
from typing import Callable, Optional

from . import protocol as P
from .protocol import Frame, FaceFrame, ImageFrame, MsgType, Topology


class Stats:
    def __init__(self, window: float = 2.0) -> None:
        self._times: deque[float] = deque()
        self._lat: deque[float] = deque(maxlen=240)
        self.window = window
        self.received = 0
        self.dropped = 0
        self._last_seq: Optional[int] = None
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._times.clear(); self._lat.clear()
            self._last_seq = None

    def add(self, seq: int, now: float, latency: Optional[float]) -> None:
        with self._lock:
            self.received += 1
            if self._last_seq is not None:
                gap = (seq - self._last_seq) & 0xFFFFFFFF
                if 1 < gap < 1_000_000:
                    self.dropped += gap - 1
            self._last_seq = seq
            self._times.append(now)
            while self._times and now - self._times[0] > self.window:
                self._times.popleft()
            if latency is not None:
                self._lat.append(latency)

    @property
    def fps(self) -> float:
        with self._lock:
            if len(self._times) < 2:
                return 0.0
            span = self._times[-1] - self._times[0]
            return (len(self._times) - 1) / span if span > 0 else 0.0

    @property
    def latency_ms(self) -> Optional[float]:
        with self._lock:
            if not self._lat:
                return None
            s = sorted(self._lat)
            return s[len(s) // 2] * 1000.0


class FMPClient:
    """Connects, auto-reconnects, dispatches decoded messages to callbacks.

    Callbacks run on the receive thread; keep them short.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = P.DEFAULT_PORT, reconnect: bool = True) -> None:
        self.host, self.port, self.reconnect = host, port, reconnect
        self.on_face: Optional[Callable[[FaceFrame], None]] = None
        self.on_image: Optional[Callable[[ImageFrame], None]] = None
        self.on_frame: Optional[Callable[[Frame, float], None]] = None  # raw, every message (for recording)
        self.on_log: Optional[Callable[[str], None]] = None
        self.on_connect: Optional[Callable[[bool], None]] = None
        self.hello: dict = {}
        self.topology: Optional[Topology] = None
        self.camera: Optional[dict] = None
        self.stats = Stats()
        self.connected = False
        self.clock_offset: Optional[float] = None  # phone_clock - pc_clock
        self.rtt: Optional[float] = None
        self._best_rtt = float("inf")
        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ping_seq = 0

    # ---- lifecycle
    def start(self) -> "FMPClient":
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="fmp-client", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        s = self._sock
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # ---- sending
    def send(self, type_: int, payload: bytes = b"", seq: int = 0) -> bool:
        s = self._sock
        if s is None:
            return False
        data = P.encode_frame(type_, payload, seq, time.perf_counter())
        try:
            with self._send_lock:
                s.sendall(data)
            return True
        except OSError:
            return False

    def send_config(self, **cfg) -> bool:
        return self.send(MsgType.CONFIG, P.encode_json(cfg))

    def _ping(self) -> None:
        self._ping_seq += 1
        self.send(MsgType.PING, P.PING.pack(time.perf_counter()), self._ping_seq)

    # ---- receive loop
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock = socket.create_connection((self.host, self.port), timeout=2.0)
            except OSError:
                if not self.reconnect:
                    return
                self._stop.wait(0.5)
                continue
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(0.25)
            self._sock = sock
            self.connected = True
            self._best_rtt = float("inf")
            self.clock_offset = None
            self.stats.reset()
            if self.on_connect:
                self.on_connect(True)
            try:
                self._session(sock)
            except (OSError, P.ProtocolError) as e:
                if self.on_log and not self._stop.is_set():
                    self.on_log(f"[client] disconnected: {e}")
            finally:
                self.connected = False
                self._sock = None
                try:
                    sock.close()
                except OSError:
                    pass
                if self.on_connect:
                    self.on_connect(False)
            if not self.reconnect:
                return

    def _session(self, sock: socket.socket) -> None:
        parser = P.FrameParser()
        next_ping = 0.0
        pings_sent = 0
        while not self._stop.is_set():
            now = time.perf_counter()
            if now >= next_ping:
                self._ping()
                pings_sent += 1
                next_ping = now + (0.1 if pings_sent < 10 else 1.0)
            try:
                data = sock.recv(1 << 16)
            except socket.timeout:
                continue
            if not data:
                raise OSError("closed by peer")
            now = time.perf_counter()
            for fr in parser.feed(data):
                self._dispatch(fr, now)

    def _dispatch(self, fr: Frame, now: float) -> None:
        if self.on_frame:
            self.on_frame(fr, now)
        t = fr.type
        if t == MsgType.FACE:
            face = P.decode_face(fr.payload, fr.seq, fr.timestamp)
            lat = None
            if self.clock_offset is not None:
                lat = now - (fr.timestamp - self.clock_offset)
            self.stats.add(fr.seq, now, lat)
            if self.on_face:
                self.on_face(face)
        elif t == MsgType.IMAGE:
            if self.on_image:
                self.on_image(P.decode_image(fr.payload, fr.seq, fr.timestamp))
        elif t == MsgType.PONG:
            (t0,) = P.PING.unpack(fr.payload[:8])
            rtt = now - t0
            self.rtt = rtt
            if rtt <= self._best_rtt * 1.2 or self.clock_offset is None:
                self._best_rtt = min(rtt, self._best_rtt)
                self.clock_offset = fr.timestamp - (t0 + now) / 2.0
        elif t == MsgType.HELLO:
            self.hello = P.decode_json(fr.payload)
        elif t == MsgType.TOPOLOGY:
            self.topology = P.decode_topology(fr.payload)
        elif t == MsgType.CAMERA and len(fr.payload) >= 40:
            import numpy as np
            w, h = struct.unpack_from("<HH", fr.payload, 0)
            k = np.frombuffer(fr.payload, "<f4", 9, 4).reshape(3, 3).T.copy()
            self.camera = {"width": w, "height": h, "intrinsics": k}
        elif t == MsgType.LOG:
            if self.on_log:
                self.on_log(fr.payload.decode("utf-8", "replace"))

    @property
    def blendshape_names(self) -> list[str]:
        return list(self.hello.get("blendshape_names", []))
