"""Command line entry: python -m facialmore <monitor|record|view> ..."""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from . import protocol as P
from .client import FMPClient
from .recorder import Recorder


def _status(c: FMPClient) -> str:
    lat = c.stats.latency_ms
    return (f"{'connected' if c.connected else 'waiting  '} "
            f"fps={c.stats.fps:5.1f} latency={'--' if lat is None else f'{lat:6.1f}ms'} "
            f"rtt={'--' if c.rtt is None else f'{c.rtt * 1000:5.1f}ms'} "
            f"recv={c.stats.received} dropped={c.stats.dropped} "
            f"device={c.hello.get('device', '?')}")


def default_recording_path() -> Path:
    return Path("recordings") / datetime.now().strftime("%Y%m%d_%H%M%S.fmrec")


def cmd_monitor(a) -> None:
    c = FMPClient(a.host, a.port)
    c.on_log = lambda s: print(f"[phone] {s}", flush=True)
    rec = Recorder()
    c.on_frame = rec.write
    c.start()
    if a.record:
        path = rec.start(a.record if isinstance(a.record, str) else default_recording_path())
        print(f"recording to {path}", flush=True)
    end = time.time() + a.seconds if a.seconds else None
    try:
        while end is None or time.time() < end:
            time.sleep(1.0)
            print(_status(c), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        c.stop()
        p = rec.stop()
        if p:
            print(f"saved {rec.frames} frames to {p}", flush=True)


def cmd_hub(a) -> None:
    from .hub import Hub
    from .outputs import FMOSender, LiveLinkSender
    outputs = []
    if a.out:
        outputs.append(FMOSender(a.out))
    if a.livelink:
        outputs.append(LiveLinkSender(a.livelink, a.subject))
    c = FMPClient(a.host, a.port)
    c.on_log = lambda s: print(f"[phone] {s}", flush=True)
    tongue = None
    if not a.no_tongue:
        from .tongue import TongueEstimator
        if TongueEstimator.available():
            tongue = TongueEstimator()
            print(f"tongue model loaded ({tongue.device}): {tongue.metrics}", flush=True)
        else:
            print("no tongue model yet (run tongue-capture, then tongue-train)", flush=True)
    Hub(c, outputs, tongue)
    c.start()
    print(f"hub: phone {a.host}:{a.port} -> " + ", ".join(
        f"{type(o).__name__} {o.addr[0]}:{o.addr[1]}" for o in outputs), flush=True)
    end = time.time() + a.seconds if a.seconds else None
    try:
        while end is None or time.time() < end:
            time.sleep(1.0)
            print(_status(c), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        c.stop()


def cmd_view(a) -> None:
    from .viewer import run
    run(a.host, a.port, screenshot=a.screenshot)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="facialmore")
    ap.add_argument("--host", default="127.0.0.1", help="phone IP (or 127.0.0.1 for fake phone / USB forward)")
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("monitor", help="print stream statistics")
    m.add_argument("--seconds", type=float, default=0)
    m.add_argument("--record", nargs="?", const=True, default=None, help="record to .fmrec (optional path)")
    m.set_defaults(fn=cmd_monitor)
    hb = sub.add_parser("hub", help="forward the stream to Blender/Unity (FMO) and Unreal (Live Link)")
    hb.add_argument("--out", default="127.0.0.1", help="FMO target host[:port] (Blender/Unity), '' to disable")
    hb.add_argument("--livelink", default="", help="Unreal Live Link target host[:port], e.g. 127.0.0.1")
    hb.add_argument("--subject", default="FacialMore", help="Live Link subject name")
    hb.add_argument("--seconds", type=float, default=0)
    hb.add_argument("--no-tongue", action="store_true", help="do not run the tongue model")
    hb.set_defaults(fn=cmd_hub)
    tc = sub.add_parser("tongue-capture", help="record labelled mouth images for the tongue model")
    tc.add_argument("--rounds", type=int, default=2)
    tc.set_defaults(fn=lambda a: __import__("facialmore.tongue", fromlist=["x"]).run_capture(a.host, a.port, a.rounds))
    tt = sub.add_parser("tongue-train", help="train the tongue model from the captured sessions")
    tt.add_argument("--epochs", type=int, default=30)
    tt.set_defaults(fn=lambda a: __import__("facialmore.tongue", fromlist=["x"]).train(epochs=a.epochs))
    v = sub.add_parser("view", help="open the live viewer")
    v.add_argument("--screenshot", help="save a screenshot after 2 s and exit (for testing)")
    v.set_defaults(fn=cmd_view)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
