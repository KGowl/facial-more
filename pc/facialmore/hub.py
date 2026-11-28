"""Hub: phone stream -> channel set -> engine outputs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .client import FMPClient
from .outputs import mat_to_quat
from .protocol import FaceFrame


@dataclass
class HubFrame:
    tracked: bool
    names: list[str]
    values: np.ndarray
    head_pos: np.ndarray        # relative to the reference pose, metres
    head_quat: np.ndarray       # (x,y,z,w), relative to the reference pose
    left_eye_quat: np.ndarray   # face-local
    right_eye_quat: np.ndarray
    timestamp: float = 0.0


_IDENT_Q = np.array([0, 0, 0, 1], dtype=np.float32)


class Hub:
    """Turns FaceFrames into HubFrames and fans them out.

    For now the channel set is the phone's blendshapes passed through; the extended
    solver (video/depth derived channels) plugs in at solve().
    """

    def __init__(self, client: FMPClient, outputs: list) -> None:
        self.client = client
        self.outputs = outputs
        self._ref: Optional[np.ndarray] = None   # inverse of the reference head transform
        self._names: list[str] = []
        self.last: Optional[HubFrame] = None
        client.on_face = self.on_face

    def recenter(self) -> None:
        """Use the next tracked frame as the neutral head pose."""
        self._ref = None

    def solve(self, face: FaceFrame) -> tuple[list[str], np.ndarray]:
        names = self.client.blendshape_names
        if len(names) != len(face.blend):
            names = [f"bs{i}" for i in range(len(face.blend))]
        return names, face.blend

    def on_face(self, face: FaceFrame) -> None:
        if face.tracked and len(face.blend):
            self._names, values = self.solve(face)
            if self._ref is None:
                self._ref = np.linalg.inv(face.head.astype(np.float64))
            rel = self._ref @ face.head
            out = HubFrame(True, self._names, values, rel[:3, 3].astype(np.float32), mat_to_quat(rel[:3, :3]),
                           mat_to_quat(face.left_eye[:3, :3]), mat_to_quat(face.right_eye[:3, :3]), face.timestamp)
        else:
            out = HubFrame(False, self._names, np.zeros(len(self._names), np.float32), np.zeros(3, np.float32),
                           _IDENT_Q, _IDENT_Q, _IDENT_Q, face.timestamp)
        self.last = out
        for o in self.outputs:
            o.send(out)
