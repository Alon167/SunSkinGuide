#!/usr/bin/env python3
"""Checks an exported STL: closed mesh, size, overhangs, wall thickness, bore. usage: python check.py model.stl"""
import sys, numpy as np, trimesh, manifold3d as m3
m = trimesh.load(sys.argv[1]); m.merge_vertices()
print("file", sys.argv[1].split("/")[-1], "| triangles", len(m.faces), "| watertight", m.is_watertight, "| winding ok", m.is_winding_consistent)
man = m3.Manifold(m3.Mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32)))
print("manifold", man.status(), "| separate bodies", len(man.decompose()), "| size", np.round(m.extents, 2))
nz = m.face_normals[:, 2]; ar = m.area_faces; z = m.triangles_center[:, 2]
bed = (z < 0.01) & (nz < -0.99)
print("bed contact cm2", round(ar[bed].sum() / 100, 1))
ang = np.degrees(np.arcsin(np.clip(-nz, -1, 1)))      # 0 = vertical wall, 90 = flat ceiling
for lim in (46, 50, 55, 60, 75):
    k = (ang > lim) & ~bed
    print(f"  overhang > {lim} deg from vertical: {ar[k].sum():8.1f} mm2", ("z %.1f..%.1f" % (z[k].min(), z[k].max())) if k.any() else "")
CX = 52.0; CY = (-51 + 55) / 2
for zz in (15.0, 30.0, 60.0, 100.0, 150.0, 190.0):
    s = m.section([0, 0, 1], [0, 0, zz]).vertices[:, :2] - [CX, CY]
    r = np.hypot(*s.T); a = np.degrees(np.arctan2(s[:, 1], s[:, 0]))
    inner = r[r < 43.5]; outer = r[(r > 44) & (r < 52) & (np.abs(a + 90) > 28)]
    if zz < 20: outer = np.array([np.nan])
    print(f"  z {zz:5.0f}: bore dia {2*inner.min():.2f}..{2*inner.max():.2f}  outer r {outer.min():.2f}..{outer.max():.2f}")
