"""Hub outputs: FMO (Blender/Unity) and Live Link Face compatible UDP (Unreal)."""
from __future__ import annotations

import socket
import struct
import time
import uuid
import zlib
from typing import Sequence

import numpy as np

FMO_MAGIC = b"FMO1"
FMO_DEFAULT_PORT = 39550
FMO_HEADER = struct.Struct("<4sBBHIId")
KIND_SCHEMA, KIND_DATA = 1, 2
POSE_FLOATS = 15


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """3x3 rotation -> (x, y, z, w)."""
    m = np.asarray(m, dtype=np.float64)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    q = np.array(q, dtype=np.float32)
    return q / np.linalg.norm(q)


def schema_id(names: Sequence[str]) -> int:
    return zlib.crc32("\n".join(names).encode("utf-8")) & 0xFFFFFFFF


def encode_schema(names: Sequence[str], seq: int = 0, timestamp: float = 0.0) -> bytes:
    body = b"".join(bytes([len(b)]) + b for b in (n.encode("utf-8")[:255] for n in names))
    return FMO_HEADER.pack(FMO_MAGIC, KIND_SCHEMA, 0, len(names), schema_id(names), seq, timestamp) + body


def encode_data(sid: int, seq: int, timestamp: float, tracked: bool, head_pos, head_quat, left_eye_quat,
                right_eye_quat, values) -> bytes:
    values = np.asarray(values, dtype="<f4").ravel()
    pose = np.concatenate([head_pos, head_quat, left_eye_quat, right_eye_quat]).astype("<f4")
    assert pose.size == POSE_FLOATS
    return FMO_HEADER.pack(FMO_MAGIC, KIND_DATA, int(tracked), len(values), sid, seq, timestamp) + pose.tobytes() + values.tobytes()


def decode(packet: bytes) -> dict:
    magic, kind, tracked, count, sid, seq, ts = FMO_HEADER.unpack_from(packet, 0)
    if magic != FMO_MAGIC:
        raise ValueError("not an FMO packet")
    off = FMO_HEADER.size
    if kind == KIND_SCHEMA:
        names = []
        for _ in range(count):
            n = packet[off]
            names.append(packet[off + 1:off + 1 + n].decode("utf-8"))
            off += 1 + n
        return {"kind": "schema", "schema_id": sid, "names": names}
    a = np.frombuffer(packet, "<f4", POSE_FLOATS + count, off)
    return {"kind": "data", "schema_id": sid, "seq": seq, "timestamp": ts, "tracked": bool(tracked),
            "head_pos": a[0:3], "head_quat": a[3:7], "left_eye_quat": a[7:11], "right_eye_quat": a[11:15],
            "values": a[15:]}


def _addr(s: str, default_port: int) -> tuple[str, int]:
    host, _, port = s.partition(":")
    return host or "127.0.0.1", int(port) if port else default_port


class FMOSender:
    def __init__(self, target: str = "127.0.0.1") -> None:
        self.addr = _addr(target, FMO_DEFAULT_PORT)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._names: list[str] = []
        self._sid = 0
        self._schema_at = 0.0
        self._seq = 0

    def send(self, out: "HubFrame") -> None:
        now = time.perf_counter()
        try:
            if out.names != self._names or now - self._schema_at > 1.0:
                self._names, self._sid, self._schema_at = list(out.names), schema_id(out.names), now
                self.sock.sendto(encode_schema(self._names, self._seq, now), self.addr)
            self.sock.sendto(encode_data(self._sid, self._seq, now, out.tracked, out.head_pos, out.head_quat,
                                         out.left_eye_quat, out.right_eye_quat, out.values), self.addr)
        except OSError:
            pass  # nobody listening yet
        self._seq += 1


# ---------------------------------------------------------------- Unreal

LIVELINK_DEFAULT_PORT = 11111
LIVELINK_EXTRA = ["headYaw", "headPitch", "headRoll", "leftEyeYaw", "leftEyePitch", "leftEyeRoll",
                  "rightEyeYaw", "rightEyePitch", "rightEyeRoll"]


def _yaw_pitch_roll(q: np.ndarray) -> tuple[float, float, float]:
    """(x,y,z,w) in ARKit axes -> yaw about Y, pitch about X, roll about Z, radians."""
    x, y, z, w = (float(v) for v in q)
    yaw = np.arctan2(2 * (w * y + x * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * x - y * z), -1, 1))
    roll = np.arctan2(2 * (w * z + x * y), 1 - 2 * (x * x + z * z))
    return float(yaw), float(pitch), float(roll)


def encode_livelink(device_id: str, subject: str, frame: int, fps: int, values61: np.ndarray) -> bytes:
    """Packet of the Live Link Face app (version 6): 52 ARKit curves + 9 head/eye angles, big-endian."""
    d, s = device_id.encode("utf-8"), subject.encode("utf-8")
    return b"".join((
        struct.pack("<B", 6),
        struct.pack("!i", len(d)), d,
        struct.pack("!i", len(s)), s,
        struct.pack("!if2i", frame, 0.0, fps, 1),
        struct.pack("!B", 61),
        np.asarray(values61, dtype=">f4").tobytes(),
    ))


class LiveLinkSender:
    """Sends the 52 standard curves to Unreal's built-in Live Link Face (ARKit) source.

    Needs the 52 ARKit names to be present in the hub frame; extra channels are not sent here.
    """

    def __init__(self, target: str = "127.0.0.1", subject: str = "FacialMore", fps: int = 60) -> None:
        from .arkit import BLENDSHAPE_NAMES
        self.addr = _addr(target, LIVELINK_DEFAULT_PORT)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.subject, self.fps = subject, fps
        self.device_id = "$" + str(uuid.uuid4()).upper()
        self._order = BLENDSHAPE_NAMES
        self._index: dict[str, int] = {}
        self._names: list[str] = []
        self._frame = 0

    def values61(self, out: "HubFrame") -> np.ndarray:
        if out.names != self._names:
            self._names = list(out.names)
            self._index = {n: i for i, n in enumerate(self._names)}
        v = np.zeros(61, dtype=np.float32)
        for i, n in enumerate(self._order):
            j = self._index.get(n)
            if j is not None:
                v[i] = out.values[j]
        v[52:55] = _yaw_pitch_roll(out.head_quat)
        v[55:58] = _yaw_pitch_roll(out.left_eye_quat)
        v[58:61] = _yaw_pitch_roll(out.right_eye_quat)
        return v

    def send(self, out: "HubFrame") -> None:
        if not out.tracked:
            return
        try:
            self.sock.sendto(encode_livelink(self.device_id, self.subject, self._frame, self.fps, self.values61(out)), self.addr)
        except OSError:
            pass
        self._frame += 1
