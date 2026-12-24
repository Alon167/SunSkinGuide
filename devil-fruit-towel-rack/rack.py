"""Devil-fruit towel rack - parametric model (Blender >= 4.0, only bundled modules: bpy, bmesh, numpy).

  blender --background --factory-startup --python rack.py -- [--out DIR] [--only fruit_1_purple,...] [--render]

World axes: X along the plate, Y up, Z away from the wall. Plate back = z 0. "zf" = distance from the plate FRONT face.
Writes stl/<part>.stl (print orientation, lying on z=0), build_report.json and, with --render, renders/*.png.
"""
# ============================== PARAMETERS (mm) ==============================
BED = (256.0, 256.0, 256.0)     # assumed printer volume (P1S class)

# backplate: held by double-sided tape, no screws. Tall + thin on purpose: peel stress ~ load * lever / height^2
PLATE_L, PLATE_H, PLATE_T = 400.0, 150.0, 8.0
PLATE_CHAMFER = 2.5             # front edge chamfer
PLATE_CORNER = 8.0              # cut corners seen from the front
HOOK_X = (-150.0, -50.0, 50.0, 150.0)
FRUIT_Y = 38.0                  # fruit centre above the plate centre

# plate joint: two dovetail tabs on the wall side, hidden behind the front skin, no hardware
TAB_L, TAB_W0, TAB_W1, TAB_Y = 14.0, 26.0, 36.0, 45.0   # length, root width, end width, +-centre height
TAB_T, TAB_CLEAR = 4.8, 0.2     # thickness; clearance per side

# optional fallback: two hidden keyholes on the wall side (only if the tape cannot hold on your wall)
KEY_X, KEY_Y, KEY_HEAD_D, KEY_NECK_D, KEY_LIP, KEY_DEPTH = 100.0, 55.0, 9.5, 4.8, 2.0, 5.2

# fruit <-> plate: tapered sliding dovetail. The fruit drops on from above; the load wedges it tighter.
DT_TOP, DT_BOT = 9.0, -20.0     # rail ends, relative to the fruit centre
DT_NECK0, DT_NECK1 = 14.0, 16.4 # neck width at the top / bottom end
DT_WING = 4.0                   # overhang per side (45 deg, prints without supports)
DT_FOOT, DT_H = 1.0, 6.0        # straight foot, total rail height
DT_CLEAR = 0.15                 # per side
CLICK_X, CLICK_Y, CLICK_H, CLICK_L = 14.5, 1.0, 0.6, 5.0   # two bumps on the plate that snap into the fruit's back
CLICK_W = 4.0

# fruit
FRUIT_D = 65.0
FRUIT_CZ = 14.0                 # fruit centre above the plate face (flat back at zf 0)
MOUTH_Y = -28.5                 # flat seat for the hook shoulder
MAX_OVERHANG = 48.0             # deg from vertical, enforced on every fruit (flat back on the bed)
BULB_OVERHANG = 60.0            # same for the bulb fruit, which is printed standing on its foot
VOXEL = 0.40
FRUIT_TRIS = 170000

# press fits
PRESS = 0.2                     # total clearance (0.1 per side)

# hook: T-head drops into the fruit from behind and is locked in by the plate rail
ARM_W = 12.0                    # along X = printed height
ARM_T = 12.0
ARM_Z0 = 6.3                    # back of the arm, zf
HEAD_Y0, HEAD_Y1, HEAD_OUT = 0.5, 8.0, 5.0   # head bottom/top and how far it sticks out
THROAT = 18.0
HOOK_CY = -56.0                 # centre of the J bend
TIP_T, TIP_UP = 12.0, 9.0
HOOK_CHAMFER = 1.5
GLUE_W, GLUE_D = 2.0, 0.8

# stem
STEM_R = 2.0                    # tube radius -> 4.0 wide, 3.2 thick
STEM_FLAT = 0.6                 # tube axis height over the flat back, in radii
PEG_W, PEG_T, PEG_L = 5.0, 4.6, 9.0
HEART_NECK = 9.0                # extra stem neck so the curls clear the heart lobes
STEM_VOXEL = 0.25
STEM_TRIS = 24000
STEM_GLUE_W, STEM_GLUE_D = 1.5, 0.7

FRUITS = [  # name, texture, base radius, texture settings, stem style, colours
    dict(name="1_purple", kind="swirl", R=29.9, seeds=54, seed=4, stem="branch", color="#6B4FC0", stem_color="#4E9A4B"),
    dict(name="2_orange", kind="flame", R=28.1, seeds=62, seed=7, stem="fork", color="#FF7A12", stem_color="#178F86"),
    dict(name="3_red", kind="heart", R=0, seeds=42, seed=5, stem="mirror", color="#C81E26", stem_color="#4E9A4B"),
    dict(name="4_darkpurple", kind="bulb", R=27.6, seeds=20, seed=3, stem="branch", color="#2E1F3D", stem_color="#4E9A4B"),
]
PLATE_COLOR = "#161618"
# =============================================================================
import bpy, bmesh, sys, os, json, math, time, struct
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def arg(n, d=None): return argv[argv.index(n) + 1] if n in argv else d
OUT = os.path.abspath(arg("--out", os.path.dirname(os.path.abspath(__file__))))
ONLY = arg("--only")
sstep = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

# ------------------------------ implicit -> mesh ------------------------------
CORN = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
TETS = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])

def marching_tets(F, origin, h):
    """Closed, manifold by construction (F must be > 0 on the grid border)."""
    F = np.where(np.abs(F) < 0.03 * h, np.where(F < 0, -0.03 * h, 0.03 * h), F)
    nx, ny, nz = F.shape
    S = F < 0
    cnt = sum(S[a:nx - 1 + a, b:ny - 1 + b, c:nz - 1 + c].astype(np.int8) for a, b, c in CORN)
    cub = np.argwhere((cnt > 0) & (cnt < 8))
    nid = lambda ijk: (ijk[..., 0] * ny + ijk[..., 1]) * nz + ijk[..., 2]
    cn = nid(cub[:, None, :] + CORN[None])
    f, s = F.ravel(), S.ravel()
    tris = []
    for T in TETS:
        t = cn[:, T]; m = (s[t] * [1, 2, 4, 8]).sum(1)
        for case in range(1, 15):
            sel = t[m == case]
            if not len(sel): continue
            ins = [i for i in range(4) if case >> i & 1]; out = [i for i in range(4) if i not in ins]
            e = lambda a, b: np.stack([sel[:, a], sel[:, b]], 1)
            if len(ins) == 1: q = [[e(ins[0], o) for o in out]]
            elif len(ins) == 3: q = [[e(i, out[0]) for i in ins]]
            else:
                a, b = ins; c, d = out
                p = [e(a, c), e(a, d), e(b, d), e(b, c)]
                q = [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
            tris += [np.stack(x, 1) for x in q]
    E = np.concatenate(tris)                                   # (n,3,2) node pairs
    # orient: normal must point from inside to outside
    pos = lambda n: np.stack([n // (ny * nz), (n // nz) % ny, n % nz], -1).astype(float)
    A, B = pos(E[..., 0]), pos(E[..., 1])
    fa, fb = f[E[..., 0]], f[E[..., 1]]
    V = A + (B - A) * (fa / (fa - fb))[..., None]
    d = np.where((fa < 0)[..., None], B - A, A - B).sum(1)
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    flip = (n * d).sum(1) < 0
    lo, hi = E.min(-1), E.max(-1)
    key = lo.astype(np.int64) * F.size + hi
    uk, first, inv = np.unique(key.ravel(), return_index=True, return_inverse=True)
    verts = V.reshape(-1, 3)[first] * h + np.asarray(origin)
    tri = inv.reshape(-1, 3); tri[flip] = tri[flip][:, ::-1]
    return verts, tri

def largest_shell(v, t):
    lab = np.arange(len(v))
    while True:                              # label propagation with pointer jumping
        m = lab[t].min(1); new = lab.copy(); np.minimum.at(new, t.ravel(), np.repeat(m, 3)); new = new[new]
        if (new == lab).all(): break
        lab = new
    keep = np.bincount(lab[t[:, 0]]).argmax(); t = t[lab[t[:, 0]] == keep]
    u, inv = np.unique(t.ravel(), return_inverse=True)
    return v[u], inv.reshape(-1, 3)

def shift2(L, dx, dy):
    """bilinear shift of a layer by a sub-cell offset"""
    n = np.pad(L, 2, mode="edge")
    ix, iy = math.floor(dx), math.floor(dy); fx, fy = dx - ix, dy - iy
    a, b = L.shape; g = lambda i, j: n[2 + i:2 + i + a, 2 + j:2 + j + b]
    return (g(ix, iy) * (1 - fx) * (1 - fy) + g(ix + 1, iy) * fx * (1 - fy) + g(ix, iy + 1) * (1 - fx) * fy + g(ix + 1, iy + 1) * fx * fy)

def self_support(F, deg):
    """Walk down from the top: each layer must contain the layer above eroded by tan(deg)*dz.
    Adds a little material under overhangs, so nothing is steeper than `deg` and no supports are needed."""
    r = math.tan(math.radians(deg))
    offs = [(r * math.cos(a), r * math.sin(a)) for a in np.arange(12) * math.pi / 6]
    for k in range(F.shape[2] - 2, -1, -1):
        up = F[:, :, k + 1]
        er = up.copy()
        for o in offs: np.maximum(er, shift2(up, *o), out=er)
        np.minimum(F[:, :, k], er, out=F[:, :, k])
    return F

# ------------------------------ fruit bodies ------------------------------
def round_cone(p, a, b, r1, r2):
    ba = b - a; l2 = ba @ ba; rr = r1 - r2; a2 = l2 - rr * rr; il2 = 1 / l2
    pa = p - a; y = pa @ ba; z = y - l2
    w = pa * l2 - y[:, None] * ba; x2 = (w * w).sum(1)
    y2 = y * y * l2; z2 = z * z * l2; k = np.sign(rr) * rr * rr * x2
    d = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    d = np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1, d)
    return np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2, d)

def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4

def heart(p):
    q = p * [1, 1, 1 / 1.35]
    P = lambda x, y: np.array([x, y, 0.0])
    lobes = [round_cone(q, P(s * 15.2, 13.0), P(0, -26), 15.2, 8.6) for s in (-1, 1)]
    d = smin(lobes[0], lobes[1], 3.0)
    return smin(d, round_cone(q, P(0, 5), P(0, -26), 14.8, 8.6), 4.0)

def base_sdf(spec):
    if spec["kind"] != "heart": return lambda p: np.linalg.norm(p, axis=1) - spec["R"]
    def f(p, e=0.05):
        v = heart(p)
        g = np.stack([(heart(p + e * a) - heart(p - e * a)) / (2 * e) for a in np.eye(3)], 1)
        return v / np.maximum(np.linalg.norm(g, axis=1), 0.3)
    return f

def grad(f, p, e=0.1):
    g = np.stack([f(p + e * a) - f(p - e * a) for a in np.eye(3)], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

def make_seeds(f, n, rs):
    """evenly spread cell centres on the visible surface (Lloyd / k-means)"""
    p = rs.uniform([-36, -36, -FRUIT_CZ - 4], [36, 36, 36], (900000, 3))
    p = p[np.abs(f(p)) < 0.5][:26000]
    c = p[rs.choice(len(p), n, replace=False)]
    for _ in range(40):
        lab = np.argmin(((p[:, None] - c[None]) ** 2).sum(2), 1)
        c = np.stack([p[lab == i].mean(0) if (lab == i).any() else c[i] for i in range(n)])
    for _ in range(4): c = c - f(c)[:, None] * grad(f, c)
    return c, grad(f, c)

def texture(spec, q, d, C, N, rs):
    """relief height in mm at surface points q (d = elevation of the query point)"""
    up = np.array([0, 1.0, 0]); n = len(C)
    V = up - N * (N @ up)[:, None]
    bad = np.linalg.norm(V, axis=1) < 0.2; V[bad] = np.cross(N[bad], [1.0, 0, 0])
    V /= np.linalg.norm(V, axis=1, keepdims=True); U = np.cross(V, N)
    hand = rs.choice([-1, 1], n); ph = rs.uniform(0, 1, n)
    D = np.stack([((q - c) ** 2).sum(1) for c in C], 1)
    kind = spec["kind"]
    if kind in ("swirl", "heart"):
        # round coils of rope; every coil ends where its spiral arm ends, neighbours overlap slightly
        if kind == "swirl": p, A, sharp, Rc, bg = 5.0, 2.3, 0.5, 10.6, 0.5
        else:               p, A, sharp, Rc, bg = 5.2, 1.7, 0.30, 11.4, 0.5
        H = np.full(len(q), bg); rank = rs.permutation(n) / n
        for i in range(n):
            near = np.nonzero(D[:, i] < (Rc + 1) ** 2)[0]; w = q[near] - C[i]; l = np.sqrt(D[near, i])
            a = np.arctan2(w @ V[i], w @ U[i]) / (2 * np.pi) * hand[i] + ph[i]; a -= np.floor(a)
            k = np.round(l / p - a); k = np.where(k + a > (Rc - p / 2) / p, k - 1, k)
            lc = np.maximum((k + a) * p, 0); x = np.abs(l - lc) / (p / 2)
            x = np.where(k < 0, 1.0, x); x = np.where(l < p * 0.35, np.minimum(x, 0.55), x)
            rope = np.clip(1 - x ** 2, 0, 1) ** sharp
            h = rope * A + (rope > 0) * (0.35 * rank[i] + 0.5 * (1 - l / Rc))
            H[near] = np.maximum(H[near], h)
        return H
    # flames: overlapping scales that point up to the stem and lean outwards at the tip
    H = np.zeros(len(q))
    w0, L, lift, dome, p, lean = 5.8, 16.0, 3.4, 1.9, 3.8, 0.9
    for i in range(n):
        near = np.nonzero(D[:, i] < (L + 7) ** 2)[0]
        w = q[near] - C[i]
        u, v = w @ U[i], w @ V[i] - lean * np.clip(d[near] - 1.0, 0, 6)
        s = np.clip(v / L, 0, 1)
        uc = hand[i] * (3.0 * np.sin(s * np.pi * 0.9) - 4.0 * s ** 2.5)          # S-curved tongue
        W = np.where(v < 0, np.sqrt(np.clip(w0 ** 2 - v ** 2, 0, None)), w0 * (0.5 + 0.5 * np.cos(np.pi * s ** 0.85)) + 1.0 * s)
        inside = (v > -w0) & (v < L) & (np.abs(u - uc) < W)
        e = np.clip(np.abs(u - uc) / np.maximum(W, 1e-6), 0, 1)
        h = lift * sstep(-0.35, 1.0, v / L) + dome * np.sqrt(1 - e ** 2)
        l = np.hypot(u, v); a = np.arctan2(v, u) / (2 * np.pi)
        t = l / p - hand[i] * a - ph[i]; x = (0.5 - np.abs(t - np.round(t))) * p
        disc = 1 - sstep(w0 * 0.72, w0 * 0.92, l)
        h -= 1.15 * disc * np.exp(-(x / 0.95) ** 2) * sstep(0.8, 1.6, l)
        H[near] = np.maximum(H[near], np.where(inside, h, 0))
    return H

# bulb fruit: round bulbs, each with a pupil in a shallow crater and one curling flame tip
BULB_CORE, BULB_C, BULB_R = 25.0, 20.6, 9.7      # core radius, radius the bulb centres sit on, bulb radius
BULB_FOOT_Y, BULB_FOOT_R = -27.3, 15.0           # flat foot that the fruit is printed on
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)

def bulb_seeds(n, rs):
    p = unit(rs.normal(size=(60000, 3))) * BULB_C; p = p[p[:, 2] > 1.5 - FRUIT_CZ]
    a = np.degrees(np.arccos(p[:, 1] / BULB_C)); p = p[(a > 33) & (a < 158)]      # free zone for the stem and the hook
    c = p[rs.choice(len(p), n, replace=False)]
    for _ in range(60):
        lab = np.argmin(((p[:, None] - c[None]) ** 2).sum(2), 1); c = unit(np.stack([p[lab == i].mean(0) for i in range(n)])) * BULB_C
    return c

def bulb_tip(c, cs):
    """centre line and radii of a flame tip: rises to the stem, leans into the gap between neighbours, curls outwards"""
    N = unit(c); V = np.array([0, 1.0, 0]) - N * N[1]; V = unit(unit(V) + [0, 0.35, 0]); U = unit(np.cross(V, N)); best = None
    others = cs[np.linalg.norm(cs - c, axis=1) > 1e-6]
    for a in np.radians(np.arange(-42, 43, 6)):
        D = V * math.cos(a) + U * math.sin(a); m = np.linalg.norm(others - (c + D * 15 + N * 5), axis=1).min() - 1.2 * abs(a)
        if best is None or m > best[0]: best = (m, a, D)
    _, a, D = best; S = unit(np.cross(D, N)) * (1 if a >= 0 else -1); t = np.linspace(0, 1, 41)[:, None]
    P = c + D * (3 + 15 * t) + N * (1 + 1.5 * t + 4.5 * t ** 2.2) + S * (3.4 * np.sin(np.pi * t) - 2.4 * t ** 2)
    return P, 5.6 * (1 - t[:, 0]) ** 1.05 + 1.25

def bulb_sdf(p, c, cs):
    N = unit(c); P, r = bulb_tip(c, cs); t = np.full(len(p), 1e3)
    for a, b, ra, rb in zip(P[:-1], P[1:], r[:-1], r[1:]):
        ba = b - a; h = np.clip(((p - a) @ ba) / (ba @ ba), 0, 1)
        t = np.minimum(t, np.linalg.norm(p - a - h[:, None] * ba, axis=1) - (ra + (rb - ra) * h))
    d = smin(np.linalg.norm(p - c, axis=1) - BULB_R, t, 4.0)
    E = unit(N + [0, -0.1, 0]); q = p - c; x = q @ E; rad = np.sqrt(np.maximum((q ** 2).sum(1) - x ** 2, 0))
    d = -smin(-d, np.hypot(rad, x - BULB_R - 3.2) - 6.2, 0.8)                     # crater
    return np.minimum(d, np.linalg.norm(q - E * (BULB_R - 2.6), axis=1) - 3.5)    # pupil

def bulb_mesh(spec):
    h = VOXEL; lo, hi = np.array([-42.0, BULB_FOOT_Y - 1.2, -2 * h]), np.array([42.0, 42, 54]); top = spec["R"]
    ax = [lo[i] + h * np.arange(int(math.ceil((hi[i] - lo[i]) / h)) + 1) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) - [0, 0, FRUIT_CZ]
    F = np.linalg.norm(G, axis=1) - BULB_CORE; cs = bulb_seeds(spec["seeds"], np.random.RandomState(spec["seed"]))
    for c in cs:
        m = np.nonzero(((G - c) ** 2).sum(1) < 27 ** 2)[0]; F[m] = np.minimum(F[m], bulb_sdf(G[m], c, cs))
    a = np.hypot(G[:, 0], G[:, 2])
    F = np.minimum(F, np.maximum(np.maximum(a - 5.2 - np.maximum(top - G[:, 1], 0) * 0.8, G[:, 1] - top), -G[:, 1]))   # stem foot
    F = np.maximum(F, -np.maximum(a - 5.6, top - G[:, 1]))                                                            # free space above it
    F = np.minimum(F, np.maximum(a - BULB_FOOT_R, G[:, 1] + 18))                                                # flat foot, hidden behind the lowest bulbs
    F = np.clip(F, -1.6, 1.6).reshape([len(x) for x in ax]); shp = F.shape
    F = np.maximum(F, (BULB_FOOT_Y - G[:, 1]).reshape(shp))
    self_support(F.transpose(0, 2, 1), BULB_OVERHANG)                             # overhangs seen from the foot, along y
    F = np.maximum(np.maximum(F, (BULB_FOOT_Y - G[:, 1]).reshape(shp)), -(G[:, 2] + FRUIT_CZ).reshape(shp))
    F[[0, -1]] = 1; F[:, [0, -1]] = 1; F[:, :, [0, -1]] = 1
    v, t = largest_shell(*marching_tets(F, lo, h)); v[np.abs(v[:, 2]) < 0.05 * h, 2] = 0
    y = np.abs(v[:, 1] - BULB_FOOT_Y) < 0.05 * h; v[y, 1] = BULB_FOOT_Y
    return v, t

def fruit_mesh(spec):
    if spec["kind"] == "bulb": return bulb_mesh(spec)
    rs = np.random.RandomState(spec["seed"]); f = base_sdf(spec); h = VOXEL
    lo, hi = np.array([-37.0, -37, -2 * h]), np.array([37.0, 40, 52])
    ax = [lo[i] + h * np.arange(int(math.ceil((hi[i] - lo[i]) / h)) + 1) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) - [0, 0, FRUIT_CZ]
    d = np.concatenate([f(g) for g in np.array_split(G, 24)])
    C, N = make_seeds(f, spec["seeds"], rs)
    hmax = 8.0
    sel = np.nonzero((d > -1.5) & (d < hmax))[0]
    st = rs.get_state(); F = d.copy()
    ytop = top_of(spec)
    for part in np.array_split(sel, 16):
        rs.set_state(st)
        p = G[part]; dp = d[part]; g = grad(f, p); q = p - dp[:, None] * g
        ht = texture(spec, q, dp, C, N, rs)
        # calm the relief around the hook seat and the stem foot
        ax_d = np.hypot(q[:, 0], q[:, 2])
        near = np.where(q[:, 1] < 0, sstep(9, 14, ax_d), sstep(4.0, 8.0, np.sqrt(ax_d ** 2 + (q[:, 1] - ytop) ** 2)))
        F[part] = dp - (ht * near + 0.4 * (1 - near))
    Gz = G[:, 2] + FRUIT_CZ
    F = np.clip(F, -1.6, 1.6).reshape([len(a) for a in ax])
    for axis in range(3):                    # light blur: rounds relief steps, removes sub-nozzle detail
        for _ in range(2): F = (np.roll(F, 1, axis) + 2 * F + np.roll(F, -1, axis)) / 4
    F = np.maximum(F, (MOUTH_Y - G[:, 1]).reshape(F.shape))
    F = self_support(F, MAX_OVERHANG)
    F = np.maximum(F, -Gz.reshape(F.shape))
    F[[0, -1]] = 1; F[:, [0, -1]] = 1; F[:, :, [0, -1]] = 1
    v, t = largest_shell(*marching_tets(F, lo, h))
    v[np.abs(v[:, 2]) < 0.05 * h, 2] = 0
    return v, t

def top_of(spec):
    """height of the base surface on the stem axis"""
    f = base_sdf(spec); y = np.linspace(5, 40, 1401)
    return float(y[np.nonzero(f(np.stack([0 * y, y, 0 * y], 1)) < 0)[0][-1]])

# ------------------------------ stems ------------------------------
def catmull(P, n=24):
    P = np.array(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); o = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = Q[i:i + 4]; t = np.linspace(0, 1, n, endpoint=False)[:, None]
        o.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.vstack(o + [P[-1:]])

def spiral(c, r0, r1, a0, turns, n=140):
    """clockwise inward spiral starting at angle a0 (deg)"""
    s = np.linspace(0, 1, n); a = math.radians(a0) - 2 * np.pi * turns * s; r = r0 + (r1 - r0) * s ** 0.85
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)

def stem_paths(style):
    R = STEM_R
    neck = (np.array([[0, -1.0], [0, 2], [0.2, 5], [0.6, 7.5]]), 3.1, 2.5)
    curl = np.vstack([catmull([[0.4, 6.6], [4, 8.8], [9, 12.3], [12, 13.8], [15.25, 14.49]])[:-1], spiral((16.5, 7.4), 7.2, 1.6, 100, 1.12)])
    if style in ("branch", "mirror"):
        left = catmull([[0.4, 6.9], [-5, 8.0], [-11, 10.6], [-16, 12.4]])
        paths = [neck, (curl, 2.4, R), (left, 2.4, 2.9)]
        if style == "mirror":
            up = np.array([0, HEART_NECK]); paths = [(p + up, a, b) for p, a, b in paths] + [(np.array([[0, -1.0], [0, HEART_NECK]]), 3.1, 3.1)]
        return paths, style == "mirror"
    # fork: left end sweeps up into a flame-like double tip
    left = catmull([[0.4, 6.8], [-6, 6.9], [-13, 8.6], [-16.8, 13], [-15.6, 18.5], [-17.6, 23.5]])
    barb = catmull([[-13.5, 8.8], [-10.6, 11.6], [-9.6, 14.2], [-10.8, 16.8]])
    return [neck, (curl, 2.4, R), (left, 2.4, 1.9), (barb, 2.1, 1.9)], False

def stem_mesh(style):
    paths, mir = stem_paths(style); h = STEM_VOXEL
    lo = np.array([-27.0, -PEG_L - 2, -2 * h]); hi = np.array([29.0, 30, 8.0])
    ax = [lo[i] + h * np.arange(int(math.ceil((hi[i] - lo[i]) / h)) + 1) for i in range(3)]
    X, Y = np.meshgrid(ax[0], ax[1], indexing="ij"); P2 = np.stack([X, Y], -1).reshape(-1, 2)
    Z = ax[2][None, :]; F = np.full((len(P2), len(ax[2])), 9.0, np.float64)
    for path, r0, r1 in paths:
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)] / seg.sum()
        for a, b, sa, sb in zip(path[:-1], path[1:], s[:-1], s[1:]):
            box = np.nonzero((np.abs(P2 - (a + b) / 2) < 5).all(1))[0]
            ab = b - a; t = np.clip(((P2[box] - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
            r = r0 + (r1 - r0) * (sa + (sb - sa) * t)
            dl = np.linalg.norm(P2[box] - a - t[:, None] * ab, axis=1)
            dd = np.sqrt(dl[:, None] ** 2 + (Z - (STEM_FLAT * r)[:, None]) ** 2) - r[:, None]
            F[box] = np.minimum(F[box], dd)
    if style != "fork":        # cut end of the branch
        nrm = np.array([-0.93, 0.37]); cut = (P2 - [-15.8, 12.3 + (HEART_NECK if mir else 0)]) @ nrm
        F = np.where((P2[:, 0] < -9)[:, None], np.maximum(F, cut[:, None]), F)
    if mir: F = F.reshape(len(ax[0]), len(ax[1]), -1)
    # press-fit peg (chamfered box, flat on the bed)
    c = 0.6; px, py = np.abs(P2[:, 0]) - PEG_W / 2, np.maximum(P2[:, 1] - 1.0, -PEG_L - P2[:, 1])
    pz = np.abs(Z - PEG_T / 2) - PEG_T / 2
    box = np.maximum(np.maximum(px[:, None], py[:, None]), pz)
    box = np.maximum(box, (px[:, None] + pz + c) * .7071); box = np.maximum(box, (py[:, None] + pz + c) * .7071)
    box = np.maximum(box, ((px + py + c) * .7071)[:, None])
    F = np.maximum(F.reshape(len(P2), -1), -P2[:, 1:2])        # flat shoulder that seats on the fruit
    F = np.minimum(F, box)
    F = np.maximum(F, -Z).reshape([len(a) for a in ax])
    F[[0, -1]] = 1; F[:, [0, -1]] = 1; F[:, :, [0, -1]] = 1
    v, t = marching_tets(F, lo, h); v[np.abs(v[:, 2]) < 0.05 * h, 2] = 0
    if mir: v[:, 0] *= -1; t = t[:, ::-1]
    return v, t

# ------------------------------ blender helpers ------------------------------
def new_obj(name, v, f):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, x)) for x in v], [], [tuple(map(int, x)) for x in f]); me.update()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o

def apply_mod(o, m):
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); old = o.data; o.data = me
    bpy.data.meshes.remove(old)

def boolean(o, cutter, op="DIFFERENCE", keep=False):
    m = o.modifiers.new("b", "BOOLEAN"); m.operation = op; m.object = cutter
    m.solver = "EXACT"
    apply_mod(o, m)
    if not keep: bpy.data.objects.remove(cutter)
    return o

def decimate(o, target):
    n = len(o.data.polygons)
    if n <= target: return
    m = o.modifiers.new("d", "DECIMATE"); m.ratio = target / n; m.use_collapse_triangulate = True; apply_mod(o, m)

def box(x0, x1, y0, y1, z0, z1):
    v = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return new_obj("c", v, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])

def lathe(x, y, prof, n=64, rot=0.0):
    """solid of revolution about Z through (x,y); prof = [(z, radius), ...] ascending"""
    v = [(x + r * math.cos(2 * math.pi * i / n + rot), y + r * math.sin(2 * math.pi * i / n + rot), z) for z, r in prof for i in range(n)]
    k = len(prof); f = [tuple(range(n))[::-1], tuple(range((k - 1) * n, k * n))]
    f += [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(k - 1) for i in range(n)]
    return new_obj("c", v, f)
cyl = lambda x, y, z0, z1, d, n=64, rot=0.0: lathe(x, y, [(z0, d / 2), (z1, d / 2)], n, rot)

def prism(layers):
    """stack of equal-length outlines [(z, [(x,y)...])] -> closed solid"""
    n = len(layers[0][1]); v = [(p[0], p[1], z) for z, o in layers for p in o]; k = len(layers)
    f = [tuple(range(n))[::-1], tuple(range((k - 1) * n, k * n))]
    f += [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(k - 1) for i in range(n)]
    return new_obj("p", v, f)

# ------------------------------ parts ------------------------------
def make_plate(side):
    """side -1: left segment with the tabs, +1: right segment with the hidden slots"""
    H, L, c = PLATE_H / 2, PLATE_L / 2, PLATE_CHAMFER
    def outline(i):
        k = PLATE_CORNER - i * 0.5858        # keeps the corner chamfer an even width
        o = [(0, -H + i), (L - i - k, -H + i), (L - i, -H + i + k), (L - i, H - i - k), (L - i - k, H - i), (0, H - i)]
        return o if side > 0 else [(-x, y) for x, y in o][::-1]
    o = prism([(0, outline(0)), (PLATE_T - c, outline(0)), (PLATE_T, outline(c))])
    for s in (-1, 1):
        y, g = s * TAB_Y, TAB_CLEAR if side > 0 else 0.0
        a, b = TAB_W0 / 2 + g, TAB_W1 / 2 + g; k = (b - a) / TAB_L; x0, x1 = -2.0, TAB_L + (0.3 if side > 0 else 0)
        q = [(x0, y - a - k * x0), (x1, y - a - k * x1), (x1, y + a + k * x1), (x0, y + a + k * x0)]
        if side < 0: boolean(o, prism([(0, q), (TAB_T, q)]), "UNION")
        else: boolean(o, prism([(-1, q), (TAB_T + 0.3, q)]))
    for x in HOOK_X:
        if x * side < 0: continue
        boolean(o, rail(x, FRUIT_Y, PLATE_T, -1.0), "UNION")
        for s in (-1, 1): boolean(o, click(x + s * CLICK_X, FRUIT_Y + CLICK_Y, PLATE_T, 0.0), "UNION")
    x, r, R = side * KEY_X, KEY_NECK_D / 2, KEY_HEAD_D / 2
    boolean(o, cyl(x, KEY_Y - 9, -1, KEY_DEPTH, KEY_HEAD_D))                       # screw head goes in here ...
    boolean(o, box(x - r, x + r, KEY_Y - 9, KEY_Y, -1, KEY_LIP + 0.5))             # ... and the plate drops onto the screw
    boolean(o, box(x - R, x + R, KEY_Y - 9, KEY_Y, KEY_LIP, KEY_DEPTH))
    return o

def rail(x, y, z, below, grow=0.0):
    """male dovetail rail, wider at the bottom end; grow > 0 gives the matching cutter"""
    y0, y1 = DT_BOT, DT_TOP
    def lay(zz, w): return (z + zz, [(x - n1 - w, y + y0), (x + n1 + w, y + y0), (x + n0 + w, y + y1), (x - n0 - w, y + y1)])
    n0, n1 = DT_NECK0 / 2, DT_NECK1 / 2; f, e = DT_FOOT, DT_FOOT + DT_WING
    return prism([lay(below, 0), lay(f, 0), lay(e, DT_WING), lay(DT_H, DT_WING)])

def click(x, y, z, g):
    """low ramped bump (g = 0) or its dimple cutter (g > 0)"""
    a, b, h = CLICK_W / 2 + g, CLICK_L / 2 + g, CLICK_H + g; r = 1.8
    q = lambda i: [(x - a, y - b + i), (x + a, y - b + i), (x + a, y + b - i), (x - a, y + b - i)]
    return prism([(z - 1, q(0)), (z, q(0)), (z + h, q(r))])

def rail_slot():
    """female side: clearance all round, open at the bottom, 45 deg roof so it prints without supports"""
    c, sl = DT_CLEAR, (DT_NECK1 - DT_NECK0) / 2 / (DT_TOP - DT_BOT)
    ya, yb = MOUTH_Y - 9, DT_TOP + 0.1
    n = lambda y: DT_NECK0 / 2 + sl * (DT_TOP - y) + c
    lay = lambda z, w: (z, [(-n(ya) - w, ya), (n(ya) + w, ya), (n(yb) + w, yb), (-n(yb) - w, yb)])
    e = DT_FOOT + DT_WING; w2 = DT_WING - 6.0
    return prism([lay(-1, 0), lay(DT_FOOT - 0.1, 0), lay(e - 0.1, DT_WING), lay(DT_H + 0.25, DT_WING), lay(DT_H + 0.25 + 6.0, w2)])

def make_fruit(spec):
    v, t = fruit_mesh(spec); o = new_obj("fruit", v, t); decimate(o, FRUIT_TRIS); o["skin_overhang"] = overhang(o)
    p = PRESS / 2; w = ARM_W / 2 + p; z1 = ARM_Z0 + ARM_T + p
    boolean(o, rail_slot())
    for s in (-1, 1): boolean(o, click(s * CLICK_X, CLICK_Y, 0.0, 0.2))
    boolean(o, box(-16, 16, MOUTH_Y - 9, DT_BOT, -1, DT_H + 0.25))                  # wide lead-in below the rail, no thin lips
    boolean(o, box(-w, w, MOUTH_Y - 9, HEAD_Y1 + 0.3, -1, z1))                      # arm, inserted from behind
    boolean(o, box(-w, w, HEAD_Y0, HEAD_Y1 + 0.3, -1, z1 + HEAD_OUT))               # T-head pocket; its floor carries the load
    yt = top_of(spec); sx, sz = PEG_W / 2 + p, PEG_T / 2 + p
    boolean(o, box(-sx, sx, yt - PEG_L - 0.6, yt + 12, FRUIT_CZ - sz, FRUIT_CZ + sz))
    boolean(o, box(-3.4, 3.4, yt + 0.35, yt + 14, FRUIT_CZ - sz - 0.2, FRUIT_CZ + sz + 0.4))   # room for the stem neck
    return o

def hook_outline(i):
    """J outline in (zf, y), inset by i. Head at the top sticks out to the room side."""
    a0, a1, h1 = ARM_Z0 + i, ARM_Z0 + ARM_T - i, ARM_Z0 + ARM_T + HEAD_OUT - i
    ri = THROAT / 2 + i; cx = ARM_Z0 + ARM_T + THROAT / 2
    top, bot = HEAD_Y1 - i, HEAD_Y0 + i; n = 40; q = 1.0
    p = [(h1 - q, top), (a0 + q, top), (a0, top - q)]
    ang = np.linspace(math.pi, 2 * math.pi, n); ro_a, ro_t = THROAT / 2 + ARM_T - i, THROAT / 2 + TIP_T - i
    for k, a in enumerate(ang):                       # outer arc, blends arm depth into tip depth
        s = k / (n - 1); r = ro_a + (ro_t - ro_a) * s * s * (3 - 2 * s)
        p.append((cx + r * math.cos(a), HOOK_CY + r * math.sin(a)))
    rt = TIP_T / 2 - i; cy = HOOK_CY + TIP_UP - TIP_T / 2; ct = cx + THROAT / 2 + TIP_T / 2
    p += [(ct + rt * math.cos(a), cy + rt * math.sin(a)) for a in np.linspace(0, math.pi, 17)]
    p += [(cx + ri * math.cos(a), HOOK_CY + ri * math.sin(a)) for a in ang[::-1]]
    p += [(a1, bot), (h1, bot), (h1, top - q)]
    return p

def make_hook():
    """built in print orientation: (x,y,z) = (zf, y, height along ARM_W)"""
    c = HOOK_CHAMFER
    o = prism([(0, hook_outline(c)), (c, hook_outline(0)), (ARM_W - c, hook_outline(0)), (ARM_W, hook_outline(c))])
    f, m = ARM_Z0 + ARM_T, ARM_W / 2
    boolean(o, box(f - GLUE_D, f + 2, MOUTH_Y + 3, HEAD_Y0 - 3, m - GLUE_W / 2, m + GLUE_W / 2))   # optional glue slot
    return o

def make_stem(style):
    v, t = stem_mesh(style); o = new_obj("stem", v, t); decimate(o, STEM_TRIS)
    boolean(o, box(-STEM_GLUE_W / 2, STEM_GLUE_W / 2, -PEG_L + 1.5, -1.5, PEG_T - STEM_GLUE_D, PEG_T + 3))
    return o

# ------------------------------ checks / export ------------------------------
def tris(o):
    me = o.data; me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v)
    t = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", t)
    return v.reshape(-1, 3), t.reshape(-1, 3)

def overhang(o, deg=55):
    v, t = tris(o); a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; n = np.cross(b - a, c - a); ar = np.linalg.norm(n, axis=1)
    sel = ((a + b + c)[:, 2] / 3 > 0.3) & (n[:, 2] < -math.sin(math.radians(deg)) * np.maximum(ar, 1e-12))
    return round(float(ar[sel].sum() / 2), 1)

def finish(o):
    """triangulate, merge coincident vertices, drop sliver faces, consistent normals"""
    for dist in (1e-4, 1e-5, 1e-6, 0):       # gentler clean-up until the mesh stays closed
        bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.triangulate(bm, faces=bm.faces)
        if dist:
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist); bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=dist)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        hole = [e for e in bm.edges if e.is_boundary]
        if hole: bmesh.ops.holes_fill(bm, edges=hole, sides=0); bmesh.ops.triangulate(bm, faces=bm.faces)
        if all(e.is_manifold for e in bm.edges) and all(v.is_manifold for v in bm.verts): break
        if dist: bm.free()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for _ in range(25):                      # relax the few folded triangles left by decimation
        bm.faces.ensure_lookup_table(); tr = BVHTree.FromBMesh(bm, epsilon=0.0); vs = set()
        for a, b in tr.overlap(tr):
            A, B = set(bm.faces[a].verts), set(bm.faces[b].verts)
            if a < b and not A & B: vs |= A | B
        if not vs: break
        bmesh.ops.smooth_vert(bm, verts=list(vs), factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(o.data); bm.free(); o.data.update()

def check(o):
    bm = bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table(); bm.verts.ensure_lookup_table()
    r = dict(triangles=len(bm.faces), non_manifold_edges=sum(not e.is_manifold for e in bm.edges),
             boundary_edges=sum(e.is_boundary for e in bm.edges), non_manifold_verts=sum(not v.is_manifold for v in bm.verts),
             bad_winding=sum(not e.is_contiguous for e in bm.edges), volume_cm3=round(bm.calc_volume(signed=True) / 1000, 2))
    seen, shells = set(), 0
    for f in bm.faces:
        if f.index in seen: continue
        shells += 1; st = [f]; seen.add(f.index)
        while st:
            for e in st.pop().edges:
                for g in e.link_faces:
                    if g.index not in seen: seen.add(g.index); st.append(g)
    r["shells"] = shells
    tree = BVHTree.FromBMesh(bm, epsilon=0.0)
    r["self_intersections"] = sum(1 for a, b in tree.overlap(tree) if a < b and not set(bm.faces[a].verts) & set(bm.faces[b].verts))
    bm.free()
    v, t = tris(o); sz = v.max(0) - v.min(0); r["size_mm"] = [round(float(x), 2) for x in sz]
    r["fits_bed"] = bool((sz <= BED).all()); r["min_z"] = round(float(v[:, 2].min()), 4)
    r["overhang_gt55deg_mm2"] = overhang(o)
    if "skin_overhang" in o: r["visible_skin_overhang_gt55deg_mm2"] = o["skin_overhang"]
    r["watertight"] = r["non_manifold_edges"] == r["boundary_edges"] == r["non_manifold_verts"] == r["bad_winding"] == 0 and r["volume_cm3"] > 0 and shells == 1
    return r

def write_stl(o, path):
    v, t = tris(o); p = v[t].astype("<f4"); n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); l = np.linalg.norm(n, axis=1, keepdims=True)
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n / np.maximum(l, 1e-12); rec["v"] = p
    with open(path, "wb") as f: f.write(b"devil-fruit-towel-rack".ljust(80, b" ")); f.write(struct.pack("<I", len(t))); f.write(rec.tobytes())

def read_stl(name):
    b = open(os.path.join(OUT, "stl", name + ".stl"), "rb").read(); k = struct.unpack("<I", b[80:84])[0]
    p = np.frombuffer(b, offset=84, count=k, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])["v"].reshape(-1, 3)
    v, t = np.unique(p, axis=0, return_inverse=True); return new_obj(name, v, t.reshape(-1, 3))

def main():
    t0 = time.time()
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    os.makedirs(os.path.join(OUT, "stl"), exist_ok=True)
    hook_to_world = lambda x: Matrix(((0, 0, 1, x - ARM_W / 2), (0, 1, 0, FRUIT_Y), (1, 0, 0, PLATE_T), (0, 0, 0, 1)))
    jobs = [("backplate_left", lambda: make_plate(-1), Matrix(), PLATE_COLOR), ("backplate_right", lambda: make_plate(1), Matrix(), PLATE_COLOR)]
    for x, s in zip(HOOK_X, FRUITS):
        jobs.append(("fruit_" + s["name"], lambda s=s: make_fruit(s), Matrix.Translation((x, FRUIT_Y, PLATE_T)), s["color"]))
        jobs.append(("hook_" + s["name"], make_hook, hook_to_world(x), s["color"]))
        jobs.append(("stem_" + s["name"], lambda s=s: make_stem(s["stem"]),
                     Matrix.Translation((x, FRUIT_Y + top_of(s) + 0.4, PLATE_T + FRUIT_CZ - PEG_T / 2)), s["stem_color"]))
    rep, objs = {}, {}
    for name, fn, M, col in jobs:
        if ONLY and not any(k in name for k in ONLY.split(",")): continue
        side = os.path.join(OUT, "stl", ".%s.json" % name)
        if "--reuse" in argv:                # re-check / render existing STL files without rebuilding them
            o = read_stl(name)
            if os.path.exists(side): o["skin_overhang"] = json.load(open(side))["skin_overhang"]
        else:
            o = fn(); finish(o)
            if "skin_overhang" in o: json.dump(dict(skin_overhang=o["skin_overhang"]), open(side, "w"))
        o.name = name; rep[name] = check(o)
        if "--reuse" not in argv: write_stl(o, os.path.join(OUT, "stl", name + ".stl"))
        rep[name]["color"] = col; o["col"] = col; o.matrix_world = M; objs[name] = o
        print(f"[{time.time() - t0:6.1f}s] {name}: {rep[name]}", flush=True)
    if not ONLY:
        # assembled interference: volume shared by mating parts (must be ~0)
        inter = {}
        pairs = [("backplate_left", "backplate_right")]
        for x, s in zip(HOOK_X, FRUITS):
            n = s["name"]; pairs += [("fruit_" + n, "hook_" + n), ("fruit_" + n, "stem_" + n), ("fruit_" + n, "backplate_left" if x < 0 else "backplate_right"),
                                     ("hook_" + n, "backplate_left" if x < 0 else "backplate_right")]
        for a, b in pairs:
            for nudge in (0, 2e-4, -3e-4):       # Blender's exact solver can glitch on coplanar faces: retry nudged
                A = objs[a].copy(); A.data = objs[a].data.copy(); bpy.context.scene.collection.objects.link(A)
                A.data.transform(Matrix.Translation((nudge, 0, 0)) @ A.matrix_world); A.matrix_world = Matrix()
                B = objs[b].copy(); B.data = objs[b].data.copy(); bpy.context.scene.collection.objects.link(B)
                B.data.transform(B.matrix_world); B.matrix_world = Matrix(); bpy.context.view_layer.update()
                if nudge: A, B = B, A
                boolean(A, B, "INTERSECT"); bm = bmesh.new(); bm.from_mesh(A.data)
                vol = round(abs(bm.calc_volume()), 2); bm.free(); bpy.data.objects.remove(A)
                inter[a + " x " + b] = vol
                if vol < 1000: break
        rep = dict(parts=rep, interference_mm3=inter, all_watertight=all(r["watertight"] for r in rep.values()),
                   all_fit_bed=all(r["fits_bed"] for r in rep.values()), part_count=len(rep), bed=BED, blender=bpy.app.version_string)
        json.dump(rep, open(os.path.join(OUT, "build_report.json"), "w"), indent=1)
        print("interference mm3:", inter); print("ALL WATERTIGHT", rep["all_watertight"], "| ALL FIT BED", rep["all_fit_bed"], "| PARTS", rep["part_count"])
    if "--render" in argv: render(objs)
    print("done", round(time.time() - t0, 1), "s")

def render(objs):
    sc = bpy.context.scene; os.makedirs(os.path.join(OUT, "renders"), exist_ok=True)
    lin = lambda h: tuple((int(h[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)) + (1,)
    def mat(h, r=0.45):
        m = bpy.data.materials.new(h); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = lin(h); b.inputs["Roughness"].default_value = r; return m
    for o in objs.values(): o.data.materials.clear(); o.data.materials.append(mat(o["col"]))
    wall = box(-900, 900, -700, 700, -5, 0); wall.data.materials.append(mat("#D9D9D6", 0.9))
    def look(ob, eye, tgt):
        from mathutils import Vector
        z = (Vector(eye) - Vector(tgt)).normalized(); x = Vector((0, 1, 0)).cross(z).normalized(); y = z.cross(x)
        ob.matrix_world = Matrix.Translation(eye) @ Matrix((x, y, z)).transposed().to_4x4()
    for eye, e, s in (((-350, 500, 600), 6e6, 300), ((500, 200, 700), 3e6, 400)):
        L = bpy.data.lights.new("l", "AREA"); L.energy = e; L.size = s; lo = bpy.data.objects.new("l", L); sc.collection.objects.link(lo); look(lo, eye, (0, 0, 0))
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.8, .85, .9, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.35
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.clip_end = 5000
    sc.render.engine = "CYCLES"; sc.cycles.samples = int(arg("--samples", "48")); sc.cycles.use_denoising = False
    sc.view_settings.view_transform = "Standard"
    xs = [o.matrix_world.translation.x for n, o in objs.items() if n.startswith("fruit")]
    shots = {"hero": ((-170, 40, 640), (0, -14, 20), 45, 1600, 900), "front": ((0, 0, 1100), (0, -14, 20), 80, 1600, 700), "side": ((-420, 30, 60), (-150, -14, 40), 50, 1000, 900)}
    if ONLY: shots = {"part_%d" % i: ((x - 60, 60, 330), (x, 22, 30), 72, 900, 900) for i, x in enumerate(xs)}
    for n, (eye, tgt, lens, W, H) in shots.items():
        look(cam, eye, tgt); cam.data.lens = lens; sc.render.resolution_x, sc.render.resolution_y = W, H
        sc.render.filepath = os.path.join(OUT, "renders", n + ".png"); bpy.ops.render.render(write_still=True)

main()
