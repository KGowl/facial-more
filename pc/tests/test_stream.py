import time

import numpy as np

from facialmore.arkit import BLENDSHAPE_NAMES, VERTEX_COUNT
from facialmore.client import FMPClient
from facialmore.fake_phone import CLOCK_SKEW, FakePhone
from facialmore.protocol import MsgType
from facialmore.recorder import Recorder, read_recording


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_live_stream_rate_latency_and_clock_sync():
    faces = []
    with FakePhone(port=0, fps=60) as phone, FMPClient("127.0.0.1", phone.port) as c:
        c.on_face = faces.append
        assert _wait(lambda: c.stats.received >= 120)
        assert c.hello["blendshape_names"] == BLENDSHAPE_NAMES
        assert c.topology is not None and len(c.topology.uv) == VERTEX_COUNT
        assert 55 < c.stats.fps < 65
        assert c.stats.dropped == 0
        assert abs(c.clock_offset - CLOCK_SKEW) < 0.005
        assert c.stats.latency_ms is not None and -1 < c.stats.latency_ms < 20
    f = faces[-1]
    assert f.vertices.shape == (VERTEX_COUNT, 3) and f.blend.shape == (52,)
    assert [a.seq for a in faces] == list(range(faces[0].seq, faces[0].seq + len(faces)))


def test_config_turns_mesh_off():
    faces = []
    with FakePhone(port=0) as phone, FMPClient("127.0.0.1", phone.port) as c:
        c.on_face = faces.append
        assert _wait(lambda: len(faces) > 5)
        assert c.send_config(mesh=False)
        assert _wait(lambda: len(faces[-1].vertices) == 0)


def test_client_reconnects():
    with FakePhone(port=0) as phone:
        port = phone.port
        c = FMPClient("127.0.0.1", port).start()
        assert _wait(lambda: c.stats.received > 10)
    try:
        assert _wait(lambda: not c.connected)
        n = c.stats.received
        with FakePhone(port=port):
            assert _wait(lambda: c.stats.received > n + 10)
    finally:
        c.stop()


def test_record_then_replay(tmp_path):
    path = tmp_path / "take.fmrec"
    rec = Recorder()
    with FakePhone(port=0) as phone, FMPClient("127.0.0.1", phone.port) as c:
        c.on_frame = rec.write
        assert _wait(lambda: c.stats.received > 20)   # start mid-stream: preamble must still be saved
        rec.start(path)
        n0 = c.stats.received
        assert _wait(lambda: c.stats.received > n0 + 60)
        rec.stop()
    items = list(read_recording(path))
    types = [fr.type for _, fr in items]
    assert types[0] == MsgType.HELLO and MsgType.TOPOLOGY in types[:3]
    recorded = [fr for _, fr in items if fr.type == MsgType.FACE]
    assert len(recorded) >= 60 and MsgType.PONG not in types

    got = []
    with FakePhone(port=0, replay=str(path)) as phone, FMPClient("127.0.0.1", phone.port) as c:
        c.on_frame = lambda fr, t: got.append(fr) if fr.type == MsgType.FACE else None
        assert _wait(lambda: len(got) >= 30)
        assert c.hello["device"] == "FakePhone" and c.topology is not None
        assert 50 < c.stats.fps < 70
    by_seq = {fr.seq: fr.payload for fr in recorded}
    assert all(by_seq[fr.seq] == fr.payload for fr in got)
