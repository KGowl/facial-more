"""FMP v1 encode/decode. See protocol/FMP.md."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

MAGIC = b"FMP1"
DEFAULT_PORT = 39540
HEADER = struct.Struct("<4sBBHIdI")
HEADER_SIZE = HEADER.size  # 24
MAX_PAYLOAD = 16 * 1024 * 1024


class MsgType(IntEnum):
    HELLO = 1
    TOPOLOGY = 2
    FACE = 3
    CAMERA = 4
    VIDEO = 5
    DEPTH = 6
    LOG = 7
    IMAGE = 8
    CONFIG = 16
    PING = 17
    PONG = 18


class ProtocolError(Exception):
    pass


@dataclass
class Frame:
    type: int
    flags: int
    seq: int
    timestamp: float
    payload: bytes

    def encode(self) -> bytes:
        return encode_frame(self.type, self.payload, self.seq, self.timestamp, self.flags)


def encode_frame(type_: int, payload: bytes = b"", seq: int = 0, timestamp: float = 0.0, flags: int = 0) -> bytes:
    return HEADER.pack(MAGIC, int(type_), flags, 0, seq & 0xFFFFFFFF, timestamp, len(payload)) + payload


def decode_header(buf: bytes) -> tuple[int, int, int, float, int]:
    magic, type_, flags, _res, seq, ts, length = HEADER.unpack(buf)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if length > MAX_PAYLOAD:
        raise ProtocolError(f"payload too large: {length}")
    return type_, flags, seq, ts, length


class FrameParser:
    """Incremental parser: feed() arbitrary byte chunks, get complete frames."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[Frame]:
        self._buf += data
        out: list[Frame] = []
        while len(self._buf) >= HEADER_SIZE:
            type_, flags, seq, ts, length = decode_header(bytes(self._buf[:HEADER_SIZE]))
            end = HEADER_SIZE + length
            if len(self._buf) < end:
                break
            out.append(Frame(type_, flags, seq, ts, bytes(self._buf[HEADER_SIZE:end])))
            del self._buf[:end]
        return out


# ---------------------------------------------------------------- FACE

FACE_HEAD = struct.Struct("<BBH")
_FACE_FIXED_FLOATS = 16 + 16 + 16 + 3 + 16
FACE_TRACKED = 0x01


@dataclass
class FaceFrame:
    tracked: bool
    head: np.ndarray       # (4,4) world transform of the face anchor
    left_eye: np.ndarray   # (4,4) face-local
    right_eye: np.ndarray  # (4,4) face-local
    look_at: np.ndarray    # (3,) face-local
    camera: np.ndarray     # (4,4) world transform of the camera
    blend: np.ndarray      # (N,) float32
    vertices: np.ndarray   # (V,3) float32, face-local; V may be 0
    seq: int = 0
    timestamp: float = 0.0


def _mat_out(m: np.ndarray) -> bytes:
    # column-major on the wire
    return np.asarray(m, dtype="<f4").reshape(4, 4).T.tobytes()


def _mat_in(a: np.ndarray) -> np.ndarray:
    return a.reshape(4, 4).T.copy()


def encode_face(f: FaceFrame) -> bytes:
    blend = np.asarray(f.blend, dtype="<f4").ravel()
    verts = np.asarray(f.vertices, dtype="<f4").reshape(-1, 3)
    if len(blend) > 255 or len(verts) > 65535:
        raise ProtocolError("too many blendshapes/vertices")
    return b"".join((
        FACE_HEAD.pack(FACE_TRACKED if f.tracked else 0, len(blend), len(verts)),
        _mat_out(f.head), _mat_out(f.left_eye), _mat_out(f.right_eye),
        np.asarray(f.look_at, dtype="<f4").tobytes(),
        _mat_out(f.camera),
        blend.tobytes(), verts.tobytes(),
    ))


def decode_face(payload: bytes, seq: int = 0, timestamp: float = 0.0) -> FaceFrame:
    if len(payload) < FACE_HEAD.size:
        raise ProtocolError("FACE payload too short")
    flags, nb, nv = FACE_HEAD.unpack_from(payload, 0)
    expected = FACE_HEAD.size + 4 * (_FACE_FIXED_FLOATS + nb + nv * 3)
    if len(payload) != expected:
        raise ProtocolError(f"FACE payload size {len(payload)} != {expected}")
    a = np.frombuffer(payload, dtype="<f4", offset=FACE_HEAD.size)
    return FaceFrame(
        tracked=bool(flags & FACE_TRACKED),
        head=_mat_in(a[0:16]),
        left_eye=_mat_in(a[16:32]),
        right_eye=_mat_in(a[32:48]),
        look_at=a[48:51].copy(),
        camera=_mat_in(a[51:67]),
        blend=a[67:67 + nb].copy(),
        vertices=a[67 + nb:].reshape(nv, 3).copy(),
        seq=seq, timestamp=timestamp,
    )


# ---------------------------------------------------------------- TOPOLOGY

TOPO_HEAD = struct.Struct("<II")


@dataclass
class Topology:
    uv: np.ndarray       # (V,2) float32
    indices: np.ndarray  # (T,3) uint16


def encode_topology(t: Topology) -> bytes:
    uv = np.asarray(t.uv, dtype="<f4").reshape(-1, 2)
    idx = np.asarray(t.indices, dtype="<u2").ravel()
    return TOPO_HEAD.pack(len(uv), len(idx)) + uv.tobytes() + idx.tobytes()


def decode_topology(payload: bytes) -> Topology:
    nv, ni = TOPO_HEAD.unpack_from(payload, 0)
    expected = TOPO_HEAD.size + nv * 8 + ni * 2
    if len(payload) != expected or ni % 3:
        raise ProtocolError("bad TOPOLOGY payload")
    off = TOPO_HEAD.size
    uv = np.frombuffer(payload, dtype="<f4", count=nv * 2, offset=off).reshape(nv, 2).copy()
    idx = np.frombuffer(payload, dtype="<u2", count=ni, offset=off + nv * 8).reshape(-1, 3).copy()
    return Topology(uv, idx)


# ---------------------------------------------------------------- IMAGE

IMAGE_HEAD = struct.Struct("<BBHHBB4f")
IMAGE_JPEG = 1
IMAGE_KIND_MOUTH = 1


@dataclass
class ImageFrame:
    kind: int
    width: int
    height: int
    roi: np.ndarray      # (4,) centre x, centre y, size (normalized by image width), roll in radians
    points: np.ndarray   # (N,2) crop-normalized
    data: bytes          # encoded image
    codec: int = IMAGE_JPEG
    seq: int = 0
    timestamp: float = 0.0

    def decode_bgr(self) -> np.ndarray:
        import cv2
        img = cv2.imdecode(np.frombuffer(self.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ProtocolError("cannot decode image")
        return img


def encode_image(f: ImageFrame) -> bytes:
    pts = np.asarray(f.points, dtype="<f4").reshape(-1, 2)
    roi = [float(v) for v in f.roi]
    return IMAGE_HEAD.pack(f.codec, f.kind, f.width, f.height, len(pts), 0, *roi) + pts.tobytes() + f.data


def decode_image(payload: bytes, seq: int = 0, timestamp: float = 0.0) -> ImageFrame:
    if len(payload) < IMAGE_HEAD.size:
        raise ProtocolError("IMAGE payload too short")
    codec, kind, w, h, n, _pad, *roi = IMAGE_HEAD.unpack_from(payload, 0)
    off = IMAGE_HEAD.size
    if len(payload) < off + n * 8:
        raise ProtocolError("IMAGE payload too short for its points")
    pts = np.frombuffer(payload, "<f4", n * 2, off).reshape(n, 2).copy()
    return ImageFrame(kind, w, h, np.array(roi, np.float32), pts, payload[off + n * 8:], codec, seq, timestamp)


# ---------------------------------------------------------------- small messages

def encode_json(obj: dict) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def decode_json(payload: bytes) -> dict:
    return json.loads(payload.decode("utf-8"))


PING = struct.Struct("<d")
