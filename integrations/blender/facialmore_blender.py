"""Facial More receiver for Blender.

Install: Edit > Preferences > Add-ons > Install from Disk, pick this file.
Use: 3D Viewport sidebar (N) > Facial More. Run the hub on the PC:  python -m facialmore --host <phone ip> hub
"""
bl_info = {
    "name": "Facial More Receiver",
    "author": "Facial More",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Facial More",
    "description": "Drive shape keys and head rotation from the Facial More hub (FMO over UDP)",
    "category": "Animation",
}

import socket
import struct

import bpy

HEADER = struct.Struct("<4sBBHIId")
KIND_SCHEMA, KIND_DATA = 1, 2
POSE_FLOATS = 15


def normalize(name):
    """jawOpen / JawOpen / jaw_open / eyeBlink_L / eyeBlinkLeft -> one comparable key."""
    n = name.strip().lower().replace(" ", "")
    for suffix, full in (("_l", "left"), ("_r", "right"), (".l", "left"), (".r", "right")):
        if n.endswith(suffix):
            n = n[: -len(suffix)] + full
    return n.replace("_", "").replace(".", "").replace("-", "")


class Receiver:
    def __init__(self, port, host="0.0.0.0"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.names = []
        self.schema_id = None
        self.packets = 0

    def close(self):
        self.sock.close()

    def poll(self):
        """Drain the socket; return the newest data packet matching the current schema, or None."""
        latest = None
        while True:
            try:
                pkt = self.sock.recv(65535)
            except (BlockingIOError, ConnectionResetError):
                break
            except OSError:
                break
            if len(pkt) < HEADER.size:
                continue
            magic, kind, tracked, count, sid, seq, ts = HEADER.unpack_from(pkt, 0)
            if magic != b"FMO1":
                continue
            off = HEADER.size
            if kind == KIND_SCHEMA:
                if sid != self.schema_id:
                    names = []
                    for _ in range(count):
                        n = pkt[off]
                        names.append(pkt[off + 1: off + 1 + n].decode("utf-8", "replace"))
                        off += 1 + n
                    self.names, self.schema_id = names, sid
            elif kind == KIND_DATA and sid == self.schema_id:
                need = off + 4 * (POSE_FLOATS + count)
                if len(pkt) < need:
                    continue
                f = struct.unpack_from("<%df" % (POSE_FLOATS + count), pkt, off)
                latest = {"tracked": bool(tracked), "timestamp": ts, "head_pos": f[0:3], "head_quat": f[3:7],
                          "left_eye_quat": f[7:11], "right_eye_quat": f[11:15], "values": f[15:]}
                self.packets += 1
        return latest


_state = {"rx": None, "maps": {}, "rec_t0": None, "rec_frame0": 0, "last": None}


def _targets(settings):
    obj = settings.target
    if obj is None:
        return []
    objs = [obj] + (list(obj.children_recursive) if settings.include_children else [])
    return [o for o in objs if o.type == "MESH" and o.data.shape_keys is not None]


def _mapping(obj, rx):
    keys = obj.data.shape_keys.key_blocks
    cache_key = (obj.name, rx.schema_id, len(keys))
    m = _state["maps"].get(cache_key)
    if m is None:
        by_norm = {normalize(k.name): k.name for k in keys[1:]}
        m = [(i, by_norm[normalize(n)]) for i, n in enumerate(rx.names) if normalize(n) in by_norm]
        _state["maps"] = {k: v for k, v in _state["maps"].items() if k[0] != obj.name}
        _state["maps"][cache_key] = m
    return m


def _quat_to_blender(q, weight=1.0):
    from mathutils import Quaternion
    x, y, z, w = q
    out = Quaternion((w, x, -z, y))
    if weight != 1.0:
        out = Quaternion().slerp(out, weight)
    return out


def apply(scene, data):
    rx = _state["rx"]
    s = scene.facialmore
    if rx is None or data is None or not data["tracked"]:
        return 0
    frame = None
    if s.record:
        fps = scene.render.fps / scene.render.fps_base
        if _state["rec_t0"] is None:
            _state["rec_t0"], _state["rec_frame0"] = data["timestamp"], scene.frame_current
        frame = _state["rec_frame0"] + (data["timestamp"] - _state["rec_t0"]) * fps
    else:
        _state["rec_t0"] = None

    values = data["values"]
    applied = 0
    for obj in _targets(s):
        keys = obj.data.shape_keys.key_blocks
        for i, key_name in _mapping(obj, rx):
            kb = keys[key_name]
            kb.value = min(max(values[i] * s.strength, kb.slider_min), kb.slider_max)
            if frame is not None:
                kb.keyframe_insert("value", frame=frame)
            applied += 1

    head = s.head_target
    if head is not None:
        q = _quat_to_blender(data["head_quat"], s.head_weight)
        target = head
        if head.type == "ARMATURE" and s.head_bone and s.head_bone in head.pose.bones:
            target = head.pose.bones[s.head_bone]
        target.rotation_mode = "QUATERNION"
        target.rotation_quaternion = q
        if frame is not None:
            target.keyframe_insert("rotation_quaternion", frame=frame)
    return applied


def tick():
    """Timer callback; also callable directly (tests, background mode)."""
    rx = _state["rx"]
    if rx is None:
        return None
    data = rx.poll()
    if data is not None:
        _state["last"] = data
        apply(bpy.context.scene, data)
    return 1.0 / 120.0


def start(scene):
    stop()
    _state["rx"] = Receiver(scene.facialmore.port)
    _state["maps"] = {}
    _state["rec_t0"] = None
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=0.0, persistent=True)


def stop():
    rx = _state["rx"]
    if rx is not None:
        rx.close()
        _state["rx"] = None
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)


class FacialMoreSettings(bpy.types.PropertyGroup):
    port: bpy.props.IntProperty(name="Port", default=39550, min=1, max=65535)
    target: bpy.props.PointerProperty(name="Face", type=bpy.types.Object,
                                      description="Mesh whose shape keys are driven (matched by name)")
    include_children: bpy.props.BoolProperty(name="Include Children", default=True,
                                             description="Also drive child meshes (teeth, lashes, brows)")
    strength: bpy.props.FloatProperty(name="Strength", default=1.0, min=0.0, max=3.0)
    head_target: bpy.props.PointerProperty(name="Head", type=bpy.types.Object,
                                           description="Object or armature that receives the head rotation")
    head_bone: bpy.props.StringProperty(name="Head Bone")
    head_weight: bpy.props.FloatProperty(name="Head Weight", default=1.0, min=0.0, max=1.0)
    record: bpy.props.BoolProperty(name="Record Keyframes", default=False,
                                   description="Insert keyframes while receiving, starting at the current frame")


class FACIALMORE_OT_start(bpy.types.Operator):
    bl_idname = "facialmore.start"
    bl_label = "Start"
    bl_description = "Start receiving from the Facial More hub"

    def execute(self, context):
        try:
            start(context.scene)
        except OSError as e:
            self.report({"ERROR"}, "Cannot open UDP port: %s" % e)
            return {"CANCELLED"}
        return {"FINISHED"}


class FACIALMORE_OT_stop(bpy.types.Operator):
    bl_idname = "facialmore.stop"
    bl_label = "Stop"
    bl_description = "Stop receiving"

    def execute(self, context):
        stop()
        return {"FINISHED"}


class FACIALMORE_PT_panel(bpy.types.Panel):
    bl_label = "Facial More"
    bl_idname = "FACIALMORE_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Facial More"

    def draw(self, context):
        s = context.scene.facialmore
        layout = self.layout
        rx = _state["rx"]
        row = layout.row(align=True)
        if rx is None:
            row.operator("facialmore.start", icon="PLAY")
        else:
            row.operator("facialmore.stop", icon="PAUSE")
        col = layout.column()
        col.enabled = rx is None
        col.prop(s, "port")
        layout.prop(s, "target")
        layout.prop(s, "include_children")
        layout.prop(s, "strength")
        layout.separator()
        layout.prop(s, "head_target")
        if s.head_target is not None and s.head_target.type == "ARMATURE":
            layout.prop_search(s, "head_bone", s.head_target.pose, "bones")
        layout.prop(s, "head_weight")
        layout.separator()
        layout.prop(s, "record", icon="REC")
        if rx is not None:
            matched = sum(len(_mapping(o, rx)) for o in _targets(s)) if rx.schema_id is not None else 0
            layout.label(text="%d channels, %d matched, %d packets" % (len(rx.names), matched, rx.packets))


_classes = (FacialMoreSettings, FACIALMORE_OT_start, FACIALMORE_OT_stop, FACIALMORE_PT_panel)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.facialmore = bpy.props.PointerProperty(type=FacialMoreSettings)


def unregister():
    stop()
    del bpy.types.Scene.facialmore
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
