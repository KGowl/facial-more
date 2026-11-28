import numpy as np
import pytest

from facialmore import protocol as P
from facialmore.arkit import BLENDSHAPE_NAMES, VERTEX_COUNT
from facialmore.fake_phone import SyntheticFace


def test_header_size():
    assert P.HEADER_SIZE == 24


def test_face_roundtrip_and_wire_layout():
    f = SyntheticFace().frame(1.23)
    f.head[:3, 3] = (1, 2, 3)
    payload = P.encode_face(f)
    assert len(payload) == 4 + 4 * (67 + 52 + VERTEX_COUNT * 3)
    # column-major: translation sits in floats 12..14 of the head matrix
    assert np.frombuffer(payload, "<f4", 16, 4)[12:15].tolist() == [1, 2, 3]
    g = P.decode_face(payload, 5, 9.5)
    assert g.tracked and g.seq == 5 and g.timestamp == 9.5
    for a, b in [(f.head, g.head), (f.left_eye, g.left_eye), (f.right_eye, g.right_eye),
                 (f.look_at, g.look_at), (f.camera, g.camera), (f.blend, g.blend), (f.vertices, g.vertices)]:
        np.testing.assert_array_equal(np.asarray(a, np.float32), b)


def test_face_without_mesh():
    f = SyntheticFace().frame(0.0, mesh=False)
    g = P.decode_face(P.encode_face(f))
    assert g.vertices.shape == (0, 3) and len(g.blend) == len(BLENDSHAPE_NAMES)


def test_face_bad_size():
    payload = P.encode_face(SyntheticFace().frame(0.0))
    with pytest.raises(P.ProtocolError):
        P.decode_face(payload[:-4])


def test_topology_roundtrip():
    t = SyntheticFace().topology()
    g = P.decode_topology(P.encode_topology(t))
    np.testing.assert_array_equal(t.uv, g.uv)
    np.testing.assert_array_equal(t.indices, g.indices)
    assert g.indices.max() < VERTEX_COUNT


def test_parser_handles_arbitrary_chunking():
    frames = [P.encode_frame(P.MsgType.LOG, f"m{i}".encode() * i, i, i * 0.5) for i in range(20)]
    blob = b"".join(frames)
    rng = np.random.default_rng(0)
    parser, out, pos = P.FrameParser(), [], 0
    while pos < len(blob):
        n = int(rng.integers(1, 40))
        out += parser.feed(blob[pos:pos + n])
        pos += n
    assert [f.seq for f in out] == list(range(20))
    assert out[3].payload == b"m3m3m3" and out[3].timestamp == 1.5
    assert out[0].encode() == frames[0]


def test_bad_magic():
    with pytest.raises(P.ProtocolError):
        P.FrameParser().feed(b"XXXX" + bytes(20))
