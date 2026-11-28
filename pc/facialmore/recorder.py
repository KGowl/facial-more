"""Raw stream recording (.fmrec). Format: see protocol/FMP.md."""
from __future__ import annotations

import struct
import threading
from pathlib import Path
from typing import Iterator, Optional

from . import protocol as P
from .protocol import Frame

FILE_MAGIC = b"FMREC1\n"
_TS = struct.Struct("<d")


class Recorder:
    """Thread-safe writer. Use write as FMPClient.on_frame.

    HELLO and TOPOLOGY arrive once per connection, so the latest of each is
    remembered and written at the head of every recording.
    """

    def __init__(self) -> None:
        self._fh = None
        self._lock = threading.Lock()
        self._preamble: dict[int, tuple[Frame, float]] = {}
        self.path: Optional[Path] = None
        self.frames = 0

    @property
    def recording(self) -> bool:
        return self._fh is not None

    def start(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self._fh is not None:
                raise RuntimeError("already recording")
            fh = open(path, "wb")
            fh.write(FILE_MAGIC)
            self._fh, self.path, self.frames = fh, path, 0
            for fr, t in self._preamble.values():
                self._write(fr, t)
        return path

    def stop(self) -> Optional[Path]:
        with self._lock:
            if self._fh is None:
                return None
            self._fh.close()
            self._fh = None
            return self.path

    def _write(self, fr: Frame, recv_time: float) -> None:
        self._fh.write(_TS.pack(recv_time))
        self._fh.write(fr.encode())
        self.frames += 1

    def write(self, fr: Frame, recv_time: float) -> None:
        with self._lock:
            if fr.type in (P.MsgType.HELLO, P.MsgType.TOPOLOGY, P.MsgType.CAMERA):
                self._preamble[fr.type] = (fr, recv_time)
            if fr.type == P.MsgType.PONG:
                return
            if self._fh is not None:
                self._write(fr, recv_time)


def read_recording(path) -> Iterator[tuple[float, Frame]]:
    with open(path, "rb") as fh:
        if fh.read(len(FILE_MAGIC)) != FILE_MAGIC:
            raise P.ProtocolError("not an .fmrec file")
        while True:
            head = fh.read(_TS.size + P.HEADER_SIZE)
            if len(head) < _TS.size + P.HEADER_SIZE:
                return  # clean EOF or truncated tail
            (t,) = _TS.unpack_from(head, 0)
            type_, flags, seq, ts, length = P.decode_header(head[_TS.size:])
            payload = fh.read(length)
            if len(payload) < length:
                return
            yield t, Frame(type_, flags, seq, ts, payload)
