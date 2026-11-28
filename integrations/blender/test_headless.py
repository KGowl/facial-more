"""End-to-end check, run by Blender in background mode while the hub is sending:

    blender --background --factory-startup --python test_headless.py -- <udp port>
"""
import importlib.util
import os
import sys
import time

import bpy

port = int(sys.argv[sys.argv.index("--") + 1])
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("facialmore_blender", os.path.join(here, "facialmore_blender.py"))
addon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(addon)
addon.register()

assert addon.normalize("eyeBlink_L") == addon.normalize("EyeBlinkLeft") == "eyeblinkleft"

bpy.ops.mesh.primitive_cube_add()
face = bpy.context.active_object
face.shape_key_add(name="Basis")
for name in ("jawOpen", "eyeBlink_L", "MouthSmileRight", "notAChannel"):
    face.shape_key_add(name=name)
bpy.ops.mesh.primitive_cube_add()
teeth = bpy.context.active_object
teeth.parent = face
teeth.shape_key_add(name="Basis")
teeth.shape_key_add(name="jaw_open")
bpy.ops.object.empty_add()
head = bpy.context.active_object

scene = bpy.context.scene
scene.facialmore.port = port
scene.facialmore.target = face
scene.facialmore.head_target = head
scene.facialmore.record = True
scene.frame_set(10)
addon.start(scene)

keys = face.data.shape_keys.key_blocks
untouched = keys["notAChannel"].value
seen = {n: set() for n in ("jawOpen", "eyeBlink_L", "MouthSmileRight")}
quats = set()
end = time.time() + 3.0
while time.time() < end:
    addon.tick()
    for n in seen:
        seen[n].add(round(keys[n].value, 3))
    quats.add(tuple(round(c, 3) for c in head.rotation_quaternion))
    time.sleep(0.01)

rx = addon._state["rx"]
print("FMTEST packets=%d channels=%d" % (rx.packets, len(rx.names)))
assert rx.packets > 100, rx.packets
assert len(rx.names) == 52
# every matched key holds exactly the last received value (channels are slow sines, so a
# single one may sit at 0 for the whole window; together they must have moved)
last = addon._state["last"]["values"]
for key_name, channel in (("jawOpen", "jawOpen"), ("eyeBlink_L", "eyeBlinkLeft"), ("MouthSmileRight", "mouthSmileRight")):
    assert abs(keys[key_name].value - last[rx.names.index(channel)]) < 1e-6, key_name
assert len(set().union(*seen.values())) > 20, seen
assert keys["notAChannel"].value == untouched
assert abs(teeth.data.shape_keys.key_blocks["jaw_open"].value - keys["jawOpen"].value) < 1e-6
assert len(quats) > 5, "head did not rotate"
fc = face.data.shape_keys.animation_data.action
assert fc is not None, "no keyframes recorded"
addon.stop()
addon.unregister()
print("FMTEST OK blender", bpy.app.version_string)
