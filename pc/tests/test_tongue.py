import socket

import numpy as np
import pytest

from facialmore import outputs as O
from facialmore import protocol as P
from facialmore import tongue as T
from facialmore.client import FMPClient
from facialmore.fake_phone import TONGUE_CYCLE, FakePhone, synthetic_mouth
from facialmore.hub import Hub

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")


def test_image_roundtrip():
    img = synthetic_mouth((1, -1, 0))
    import cv2
    jpeg = cv2.imencode(".jpg", img)[1].tobytes()
    f = P.ImageFrame(1, 96, 96, np.array([0.5, 0.6, 0.3, 0.1], np.float32), np.arange(40, dtype=np.float32).reshape(20, 2), jpeg)
    g = P.decode_image(P.encode_image(f), 3, 1.5)
    assert (g.kind, g.width, g.height, g.seq, g.timestamp) == (1, 96, 96, 3, 1.5)
    np.testing.assert_allclose(g.roi, f.roi)
    np.testing.assert_array_equal(g.points, f.points)
    assert g.data == jpeg and g.decode_bgr().shape == (96, 96, 3)


def test_capture_session_schedule():
    poses = [T.Pose("a", "", (0, 0, 0), 2.0), T.Pose("b", "", (1, 1, 0), 2.0)]
    s = T.CaptureSession(rounds=2, poses=poses, settle=0.5)
    img = np.zeros((96, 96, 3), np.uint8)
    s.feed(img, 0.0)                      # not started yet
    assert not s.images
    s.start(10.0)
    for i in range(81):                   # 8.1 s at 10 Hz
        s.feed(img, 10.0 + i * 0.1)
    assert s.done
    # per pose: 2.0 s minus 0.5 s settle at 10 Hz -> 15 frames (give or take float edges)
    counts = np.bincount(s.segments, minlength=4)
    assert len(counts) == 4 and all(14 <= c <= 16 for c in counts), counts
    assert set(s.targets) == {(0, 0, 0), (1, 1, 0)}
    assert all(t == poses[seg % 2].target for t, seg in zip(s.targets, s.segments))


def _synthetic_session(directory, n_per_state=60, seed=0):
    rng = np.random.default_rng(seed)
    s = T.CaptureSession(rounds=1, poses=[T.Pose(str(i), "", st, 1.0) for i, st in enumerate(TONGUE_CYCLE)], settle=0.0)
    s.start(0.0)
    for i, st in enumerate(TONGUE_CYCLE):
        for k in range(n_per_state):
            s.feed(synthetic_mouth(st, float(rng.random()), rng), i + k / n_per_state * 0.999)
    return s.save(directory)


def test_train_and_estimate(tmp_path):
    _synthetic_session(tmp_path / "data")
    model = tmp_path / "tongue.pt"
    logs = []
    m = T.train(tmp_path / "data", model, epochs=12, log=logs.append)
    assert m["val_frames"] > 0 and m["out_accuracy"] > 0.95, (m, logs)
    assert m["direction_mae"] < 0.25, m

    est = T.TongueEstimator(model, smoothing=0.0, device="cpu")
    rng = np.random.default_rng(99)
    est.update(synthetic_mouth((0, 0, 0), 0.8, rng))
    assert est.channels()["tongueOut"] < 0.3
    est.update(synthetic_mouth((1, -1, 0), 0.2, rng))
    c = est.channels()
    assert c["tongueOut"] > 0.7 and c["tongueLeft"] > 0.5 and c["tongueRight"] == 0.0, c
    est.update(synthetic_mouth((1, 0, 1), 0.2, rng))
    c = est.channels()
    assert c["tongueUp"] > 0.5 and c["tongueDown"] == 0.0, c


def test_hub_appends_tongue_channels(tmp_path):
    _synthetic_session(tmp_path / "data")
    model = tmp_path / "tongue.pt"
    T.train(tmp_path / "data", model, epochs=12, log=lambda s: None)
    est = T.TongueEstimator(model, device="cpu")

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(5)
    try:
        with FakePhone(port=0, fps=30, images=True) as phone:
            c = FMPClient("127.0.0.1", phone.port)
            Hub(c, [O.FMOSender(f"127.0.0.1:{rx.getsockname()[1]}")], est)
            c.start()
            try:
                names, outs = None, []
                for _ in range(30 * 8):          # 8 s: more than one full tongue cycle
                    d = O.decode(rx.recvfrom(65535)[0])
                    if d["kind"] == "schema":
                        names = d["names"]
                    elif names:
                        outs.append(d["values"][names.index("tongueOut")])
                        assert len(d["values"]) == len(names)
            finally:
                c.stop()
        # the fake phone speaks ARKit, which already has tongueOut: that one is overridden in
        # place and only the four directions are appended
        assert names[:52] == c.blendshape_names and names[52:] == T.CHANNELS[1:]
        outs = np.array(outs)
        # 5 of 7 seconds in the cycle have the tongue out
        assert outs.max() > 0.8 and outs.min() < 0.2, (outs.min(), outs.max())
        assert 0.5 < (outs > 0.5).mean() < 0.9, (outs > 0.5).mean()
    finally:
        rx.close()
