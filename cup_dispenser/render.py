#!/usr/bin/env python3
"""Shaded previews of the STL (z-buffer rasteriser with soft shadows and ambient occlusion from depth).
usage: python render.py model.stl out.png [--az 0] [--el 18] [--zoom 1] [--at x,y,z] [--size 1600,1200]"""
import argparse, math
import numpy as np, trimesh
from numba import njit
from PIL import Image, ImageFilter
ap = argparse.ArgumentParser()
ap.add_argument("stl"); ap.add_argument("png")
ap.add_argument("--az", type=float, default=0); ap.add_argument("--el", type=float, default=18)
ap.add_argument("--zoom", type=float, default=1); ap.add_argument("--at", default="0,0,97")
ap.add_argument("--size", default="1600,1200"); ap.add_argument("--color", default="66,67,70")
ap.add_argument("--extra", action="append", default=[], help="more.stl:r,g,b")
a = ap.parse_args()

@njit(cache=True)
def raster(P, F, W, H):
    zb = np.full((H, W), -1e9, np.float64); ib = np.full((H, W), -1, np.int32)
    for k in range(F.shape[0]):
        A, B, C = P[F[k, 0]], P[F[k, 1]], P[F[k, 2]]
        d = (B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0])
        if abs(d) < 1e-9: continue
        x0 = max(0, int(min(A[0], B[0], C[0]))); x1 = min(W-1, int(max(A[0], B[0], C[0]))+1)
        y0 = max(0, int(min(A[1], B[1], C[1]))); y1 = min(H-1, int(max(A[1], B[1], C[1]))+1)
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                u = ((x-A[0])*(C[1]-A[1]) - (y-A[1])*(C[0]-A[0]))/d
                v = ((B[0]-A[0])*(y-A[1]) - (B[1]-A[1])*(x-A[0]))/d
                if u >= -1e-6 and v >= -1e-6 and u+v <= 1.000001:
                    z = A[2]+u*(B[2]-A[2])+v*(C[2]-A[2])
                    if z > zb[y, x]: zb[y, x] = z; ib[y, x] = k
    return zb, ib

W, H = map(int, a.size.split(",")); ss = 2; w, h = W*ss, H*ss
m = trimesh.load(a.stl); fc = [np.tile([float(v) for v in a.color.split(',')], (len(m.faces), 1))]
for e in a.extra:
    q_, c_ = e.rsplit(':', 1); q_ = trimesh.load(q_)
    fc.append(np.tile([float(v) for v in c_.split(',')], (len(q_.faces), 1))); m = trimesh.util.concatenate([m, q_])
fc = np.vstack(fc)
az, el = math.radians(a.az), math.radians(a.el)
view = np.array([math.sin(az)*math.cos(el), -math.cos(az)*math.cos(el), math.sin(el)])   # towards the camera
right = np.array([math.cos(az), math.sin(az), 0]); up = np.cross(view, right)
D = 900.0; c = np.array([float(v) for v in a.at.split(",")])
def proj(V):
    q = V - c; x, y, z = q@right, q@up, q@view
    k = D/(D - z); s = min(w/275, h/235)*a.zoom
    return np.c_[w/2 + x*k*s, h/2 - y*k*s, 1e4/(D - z)]          # 1/distance is linear on screen, z is not
zb, ib = raster(proj(m.vertices), m.faces, w, h)
hit = ib >= 0
zb = np.where(hit, D - 1e4/np.where(hit, zb.astype(np.float64), 1), -1e9)
N = np.zeros((h, w, 3)); N[hit] = m.face_normals[ib[hit]]
# shadow map from the key light
L = right*-0.55 + up*0.75 + view*0.75; L /= np.linalg.norm(L)
lx = np.cross([0, 0, 1], L); lx /= np.linalg.norm(lx); ly = np.cross(L, lx)
sc = 5.0; q = m.vertices - m.bounds.mean(0)
SP = np.c_[q@lx*sc+900, q@ly*sc+900, q@L]
sz, _ = raster(SP, m.faces, 1800, 1800)
n = N[hit]; yy, xx = np.nonzero(hit); k = D/(D-zb[hit]); s = min(w/275, h/235)*a.zoom
pos = c + ((xx-w/2)/(k*s))[:, None]*right + (-(yy-h/2)/(k*s))[:, None]*up + zb[hit][:, None]*view
pq = pos - m.bounds.mean(0); sx = pq@lx*sc+900; sy = pq@ly*sc+900; sd = pq@L; lit = 0
for dx in (-2, 0, 2):
    for dy in (-2, 0, 2):
        lit = lit + (sd + 0.4 + 0.7*np.clip(1/np.clip(n@L, 0.05, 1) - 1, 0, 12) > sz[np.clip(sy+dy, 0, 1799).astype(int), np.clip(sx+dx, 0, 1799).astype(int)])
lit = lit/9
F = right*0.8 + up*0.1 + view*0.55; F /= np.linalg.norm(F)
hv = (L+view)/np.linalg.norm(L+view)
fade = np.clip(n@L/0.35, 0, 1); lit = 1 - (1 - lit)*fade
dif = 0.16 + 0.72*np.clip((n@L + 0.35)/1.35, 0, 1)**1.3*(0.35 + 0.65*lit) + 0.30*np.clip((n@F + 0.3)/1.3, 0, 1)
spec = 0.22*np.clip(n@hv, 0, 1)**18*lit
img = np.full((h, w, 3), 226.0)
col = fc[ib[hit]]
# depth based occlusion
zf = np.where(hit, zb, -60).astype(np.float32); ao = 0
for r in (4, 10, 24):
    r = max(1, int(r*a.zoom*ss/2)); b = np.zeros_like(zf)
    for ax, sg in ((0, 1), (0, -1), (1, 1), (1, -1)): b += np.clip(np.roll(zf, sg*r, ax)-zf, 0, 3)
    ao = ao + b/12
ao = np.clip(1 - 0.28*ao, 0.35, 1)
img[hit] = np.clip(col*(dif*ao[hit])[:, None]*1.45 + 255*spec[:, None]*0.8, 0, 255)
Image.fromarray(img.astype(np.uint8)).resize((W, H), Image.LANCZOS).save(a.png)
