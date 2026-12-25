#!/usr/bin/env python3
"""Drops virtual cups into the exported model and reports how they sit. usage: python fit.py model.stl"""
import sys, math, numpy as np, trimesh, manifold3d as m3
sys.path.insert(0, __file__.rsplit("/", 1)[0])
m = trimesh.load(sys.argv[1]); m.merge_vertices()
body = m3.Manifold(m3.Mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32)))
CX, CY = 52.0, 2.0
part = body ^ m3.Manifold.cube([104, 110, 210]).translate([0, -55, 0])          # right tower is enough, both are equal
# name, rim, bottom, height (mm)
CUPS = [("plastic 200 ml", 70.3, 45, 99), ("plastic 7 oz", 68, 45, 87), ("paper 180 ml", 70, 45.5, 93),
        ("paper 7 oz", 73, 51, 81), ("paper 7 oz (b)", 73, 53, 77), ("paper 8 oz", 79.4, 57.2, 89), ("paper 8 oz (b)", 80, 56, 92),
        ("paper 8 oz (c)", 80, 55, 92), ("paper 8 oz US", 82.6, 57.2, 89), ("large, 90 mm rim", 90, 60, 112)]
def cup(top, bot, h, rim=1.5):
    return m3.Manifold.revolve(m3.CrossSection([[(0, 0), (bot / 2, 0), (top / 2 - rim, h - 2), (top / 2, h - 2), (top / 2, h), (0, h)]]), 120)
def hits(c, x, y, z): return (part ^ c.translate([CX + x, CY + y, z])).volume() > 0.5
print(f"{'cup':18s} rim  bottom | enters | stands at z | side play of the bottom | room around the rim")
for n, t, b, h in CUPS:
    c = cup(t, b, h)
    if hits(c, 0, 0, 100):
        print(f"{n:18s} {t:5.1f} {b:5.1f} | NO"); continue
    z = next((z for z in np.arange(3.0, 14.0, 0.05) if not hits(c, 0, 0, z)), None)
    play = next((d for d in np.arange(0.1, 12, 0.1) if hits(c, 0, d, z + 0.05)), 12)
    print(f"{n:18s} {t:5.1f} {b:5.1f} | yes    | {z:5.2f}       | +-{play:.1f} mm                 | {42 - t/2:.1f} mm per side")
