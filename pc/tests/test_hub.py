import socket
import struct
import time

import numpy as np

from facialmore import outputs as O
from facialmore.arkit import BLENDSHAPE_NAMES
from facialmore.client import FMPClient
from facialmore.fake_phone import FakePhone, _rot_y
from facialmore.hub import Hub


def test_quat_from_matrix():
    q = O.mat_to_quat(_rot_y(0.5)[:3, :3])
    np.testing.assert_allclose(q, [0, np.sin(0.25), 0, np.cos(0.25)], atol=1e-6)
    yaw, pitch, roll = O._yaw_pitch_roll(q)
    np.testing.assert_allclose([yaw, pitch, roll], [0.5, 0, 0], atol=1e-6)
    for seed in range(20):  # all four branches, compare by rotating a vector
        rng = np.random.default_rng(seed)
        m, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(m) < 0:
            m[:, 0] *= -1
        x, y, z, w = O.mat_to_quat(m)
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        np.testing.assert_allclose(r, m, atol=1e-5)


def test_fmo_roundtrip():
    names = ["jawOpen", "혀_내밀기", "x" * 40]
    s = O.decode(O.encode_schema(names))
    assert s["names"] == names and s["schema_id"] == O.schema_id(names)
    q = np.array([0, 0, 0, 1], np.float32)
    d = O.decode(O.encode_data(s["schema_id"], 7, 1.5, True, [1, 2, 3], q, q, q, [0.1, 0.2, 0.3]))
    assert d["seq"] == 7 and d["tracked"] and d["schema_id"] == s["schema_id"]
    np.testing.assert_allclose(d["head_pos"], [1, 2, 3])
    np.testing.assert_allclose(d["values"], [0.1, 0.2, 0.3], atol=1e-7)


def test_livelink_packet_layout():
    v = np.arange(61, dtype=np.float32) / 100
    p = O.encode_livelink("$ID", "Subj", 12, 60, v)
    assert p[0] == 6
    assert struct.unpack_from("!i", p, 1)[0] == 3 and p[5:8] == b"$ID"
    assert struct.unpack_from("!i", p, 8)[0] == 4 and p[12:16] == b"Subj"
    assert struct.unpack_from("!if2i", p, 16) == (12, 0.0, 60, 1)
    assert p[32] == 61 and len(p) == 33 + 61 * 4
    np.testing.assert_allclose(np.frombuffer(p, ">f4", 61, 33), v)


def test_hub_end_to_end():
    fmo = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    fmo.bind(("127.0.0.1", 0))
    fmo.settimeout(3)
    ll = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ll.bind(("127.0.0.1", 0))
    ll.settimeout(3)
    try:
        with FakePhone(port=0) as phone:
            c = FMPClient("127.0.0.1", phone.port)
            hub = Hub(c, [O.FMOSender(f"127.0.0.1:{fmo.getsockname()[1]}"),
                          O.LiveLinkSender(f"127.0.0.1:{ll.getsockname()[1]}")])
            c.start()
            try:
                first = O.decode(fmo.recvfrom(65535)[0])
                assert first["kind"] == "schema" and first["names"] == BLENDSHAPE_NAMES
                datas = [O.decode(fmo.recvfrom(65535)[0]) for _ in range(40)]
                datas = [d for d in datas if d["kind"] == "data"]
                d0 = datas[0]
                assert d0["tracked"] and len(d0["values"]) == 52 and d0["schema_id"] == first["schema_id"]
                # first tracked frame is the reference pose -> identity
                np.testing.assert_allclose(d0["head_pos"], 0, atol=1e-5)
                np.testing.assert_allclose(np.abs(d0["head_quat"]), [0, 0, 0, 1], atol=1e-4)
                # the fake head keeps turning, so later frames are not identity
                assert abs(datas[-1]["head_quat"][3]) < 0.99999
                assert [d["seq"] for d in datas] == list(range(d0["seq"], d0["seq"] + len(datas)))
                pkt = ll.recvfrom(65535)[0]
                assert pkt[0] == 6 and pkt[-245] == 61
                vals = np.frombuffer(pkt, ">f4", 61, len(pkt) - 244)
                assert vals[:52].min() >= 0 and vals[:52].max() <= 1 and vals[:52].max() > 0.1
                time.sleep(0.05)
                assert hub.last is not None and hub.last.tracked
            finally:
                c.stop()
    finally:
        fmo.close()
        ll.close()
