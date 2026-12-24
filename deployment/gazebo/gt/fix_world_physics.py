#!/usr/bin/env python3
"""A CMU world with the Go2 stack's physics (scene-level fixes, no region; campus).

    fix_world_physics.py <cmu world> <indoor_bounded.world> <out.world>

- gravity 0 0 -9.81 at world level (CMU campus / forest have 0 0 0 for their kinematic vehicle);
- the ODE <physics> block of indoor_bounded / tunnel_bounded (the default 50-iteration solver made
  loco_1 flip at RL entry, see fix_forest_world.py);
- every model's own <pose> set to the pose its saved <state> gives (campus: the map mesh is at
  0 0 1 in the model but 0 0 0 in the state, which is where the preview point cloud and the GT have it).
make_region.py cuts bounded regions from the output.
"""
import re
import sys

src, indoor, out = sys.argv[1:4]
s = open(src).read()
s = re.sub(r"""(<[^<>]*?)\b(\w+)='([^'"<>]*)'""", lambda m: f'{m.group(1)}{m.group(2)}="{m.group(3)}"', s)
while re.search(r"""<[^<>]*\b\w+='[^'"<>]*'""", s):
    s = re.sub(r"""(<[^<>]*?)\b(\w+)='([^'"<>]*)'""", lambda m: f'{m.group(1)}{m.group(2)}="{m.group(3)}"', s)

s, n_g = re.subn(r"<gravity>\s*[-\d.e]+\s+[-\d.e]+\s+[-\d.e]+\s*</gravity>", "<gravity>0 0 -9.81</gravity>", s)
if n_g == 0:
    s = re.sub(r"(<world name=[^>]*>)", r"\1\n    <gravity>0 0 -9.81</gravity>", s, count=1)

phys_re = re.compile(r"[ \t]*<physics.*?</physics>", re.S)
block = phys_re.search(open(indoor).read()).group(0).strip()
block = re.sub(r"\s*<gravity>[^<]*</gravity>", "", block)
assert len(phys_re.findall(s)) == 1, "expected one <physics> block"
s = phys_re.sub(lambda m: "    " + block, s, count=1)

n_pose = 0
st = re.search(r"<state .*?</state>", s, re.S)
if st:
    for name, body in re.findall(r'<model name="([^"]+)">(.*?)</model>', st.group(0), re.S):
        p = re.match(r'\s*<pose[^>]*>([^<]+)</pose>', body)
        if not p:
            continue
        # the model definition (outside <state>): its own pose follows its last </link>
        i = s.find(f'<model name="{name}">', st.end())
        if i < 0:
            i = s.find(f'<model name="{name}">')
            if st.start() <= i < st.end():
                continue
        j = s.find("</model>", i)
        defn = s[i:j]
        m = re.search(r"(</link>\s*<pose[^>]*>)([^<]+)(</pose>)", defn)
        if m and m.group(2).split() != p.group(1).split():
            defn = defn[:m.start(2)] + p.group(1).strip() + defn[m.end(2):]
            s = s[:i] + defn + s[j:]
            n_pose += 1
open(out, "w").write(s)
print(f"{out}: gravity tags {n_g}, physics block replaced, {n_pose} model pose(s) set to their saved state")
