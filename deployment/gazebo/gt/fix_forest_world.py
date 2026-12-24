#!/usr/bin/env python3
"""CMU forest.world -> a forest world the Go2 stack can walk in (scene-level fixes, no region).

    fix_forest_world.py <cmu forest.world> <indoor_bounded.world> <out.world>

- gravity 0 0 -9.81: the CMU forest has 0 0 0 (kinematic vehicle), the Go2 floats at its spawn pose;
- the ODE <physics> block of indoor_bounded / tunnel_bounded: the forest's default 50-iteration solver
  made loco_1 flip at RL entry in 4/6 bring-ups (1/16 indoor);
- grass ground plane friction mu 100 / mu2 50 (Gazebo's ground_plane) instead of 0.5;
- oak trees collide with a trunk cylinder (r 0.4 m, 2 m, centred on the bark mesh trunk) plus their
  crown submesh (Branch, from 1.23 m up). The bark mesh roots reach 1.8 m out below 0.45 m, where neither
  the octomap band nor the REASAN rays (~0.25-0.55 m above ground) see them; loco_1 tripped on them.
  Visuals are unchanged. Pine trees (0.15 m trunk, no roots, branches from 0.6 m) keep their mesh.

The output is the full forest map; make_region.py cuts bounded regions from it.
"""
import re
import sys

src, indoor, out = sys.argv[1:4]
s = open(src).read()
# attribute quotes as in the rest of the pipeline (CMU worlds use name='...'; Gazebo accepts both)
s = re.sub(r"""(<[^<>]*?)\b(\w+)='([^'"<>]*)'""", lambda m: f'{m.group(1)}{m.group(2)}="{m.group(3)}"', s)
while re.search(r"""<[^<>]*\b\w+='[^'"<>]*'""", s):
    s = re.sub(r"""(<[^<>]*?)\b(\w+)='([^'"<>]*)'""", lambda m: f'{m.group(1)}{m.group(2)}="{m.group(3)}"', s)
phys_re = re.compile(r"[ \t]*<physics.*?</physics>", re.S)

# world-level gravity (3-vector); link-level <gravity>0|1</gravity> flags are left alone
s, n_g = re.subn(r"<gravity>\s*[-\d.e]+\s+[-\d.e]+\s+[-\d.e]+\s*</gravity>", "<gravity>0 0 -9.81</gravity>", s)
if n_g == 0:
    s = re.sub(r"(<world name=[^>]*>)", r"\1\n    <gravity>0 0 -9.81</gravity>", s, count=1)

block = phys_re.search(open(indoor).read()).group(0).strip()
block = re.sub(r"\s*<gravity>[^<]*</gravity>", "", block)
assert len(phys_re.findall(s)) == 1, "expected one <physics> block"
s = phys_re.sub(lambda m: "    " + block, s, count=1)

i = s.find('<model name="vrc_driving_terrain">')
j = s.find("</model>", i)
ground = s[i:j]
assert ground.count("<mu>0.5</mu>") == 1 and ground.count("<mu2>0.5</mu2>") == 1, "grass friction not found"
s = s[:i] + ground.replace("<mu>0.5</mu>", "<mu>100</mu>").replace("<mu2>0.5</mu2>", "<mu2>50</mu2>") + s[j:]

oak = re.compile(
    r'(?P<ind>[ \t]*)<collision name="collision">\s*<geometry>\s*<mesh>\s*'
    r"<uri>model://forest/oak_tree/meshes/oak_tree.dae</uri>\s*</mesh>\s*</geometry>(?P<rest>.*?)</collision>",
    re.S)


def trunk_only(m):
    ind, rest = m.group("ind"), m.group("rest")
    return (f'{ind}<collision name="crown">\n{ind}  <geometry>\n{ind}    <mesh>\n'
            f"{ind}      <uri>model://forest/oak_tree/meshes/oak_tree.dae</uri>\n"
            f"{ind}      <submesh>\n{ind}        <name>Branch</name>\n{ind}      </submesh>\n"
            f"{ind}    </mesh>\n{ind}  </geometry>{rest}</collision>\n"
            f"{ind}<!-- trunk only: the Bark mesh roots (to 1.8 m out, below 0.45 m) are invisible to the "
            f"octomap and the REASAN rays -->\n"
            f'{ind}<collision name="trunk">\n{ind}  <pose>-0.08 -0.19 1.0 0 0 0</pose>\n{ind}  <geometry>\n'
            f"{ind}    <cylinder>\n{ind}      <radius>0.4</radius>\n{ind}      <length>2.0</length>\n"
            f"{ind}    </cylinder>\n{ind}  </geometry>{rest}</collision>")


s, n_oak = oak.subn(trunk_only, s)
open(out, "w").write(s)
print(f"{out}: gravity tags {n_g}, physics block replaced, grass mu 100/50, {n_oak} oak trees trunk-only")
