#!/usr/bin/env python3
"""Double cup dispenser with swirl-fruit / cloud relief and a straw-hat skull badge.

    pip install numpy trimesh manifold3d numba
    python cup_dispenser/generate.py
    python cup_dispenser/generate.py --relief 1.6         # flatter decoration
    python cup_dispenser/generate.py --inner 76           # other cup size

How it works: all decoration is a height map (mm above the surface). Each tower is a cylinder whose radius is
R + height(u, z); the badge is the same thing on a plane. Before meshing, the height map is slope limited from
the bed upwards, so no relief detail overhangs more than MAX_OVERHANG degrees from vertical.
"""
import argparse, math, os
import numpy as np, trimesh, manifold3d as m3
from numba import njit

ap = argparse.ArgumentParser()
ap.add_argument("--inner", type=float, default=84.0, help="inner diameter of a tower")
ap.add_argument("--wall", type=float, default=3.5)
ap.add_argument("--height", type=float, default=200.0)
ap.add_argument("--relief", type=float, default=3.6, help="highest point of the relief above the wall")
ap.add_argument("--slot", type=float, default=33.0, help="width of the front opening")
ap.add_argument("--grid", type=float, default=0.2, help="height map resolution on the towers")
ap.add_argument("--tol", type=float, help="mesh simplification tolerance, default 0.025 (0.035 for deep relief)")
ap.add_argument("--name", default="cup_dispenser")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
A = ap.parse_args()

R_IN = A.inner / 2
R = R_IN + A.wall
SCALE_W = (2 * R - 91.0)                 # base grows with the towers
WIDTH, DEPTH = 212.0 + 2 * SCALE_W, 110.0 + SCALE_W
BASE_H, BASE_CH, BASE_R = 20.0, 4.0, 24.0
# stepped seat: every cup stands flat on the first ring that is narrower than its bottom, so the stack is centred.
# (radius, height above the table) of each flat ring, inside out; bottoms of about 42-46, 48-53 and 55-58 mm.
SEAT = [(23.5, 4.0), (27.0, 6.0), (29.4, 8.0)]
FLOOR = 10.0                             # flat floor around the seat
CX = 52.0 + SCALE_W / 2                  # tower centres at +-CX
BADGE_Y = -DEPTH / 2 + 1.0               # badge face; its relief is 1.0 high and ends at -DEPTH/2
BASE_Y0, BASE_Y1 = BADGE_Y + 3.0, DEPTH / 2
CY = (BASE_Y0 + BASE_Y1) / 2
Z0, Z1 = BASE_H, A.height
MAX_OVERHANG = 45.0
rng = np.random.default_rng(7)


# ------------------------------------------------------------------ height map drawing
@njit(cache=True)
def stamp(H, x0, y0, g, P, wrap):
    """max-stamps round-topped discs: P rows = x, y, radius, height."""
    ny, nx = H.shape
    for k in range(P.shape[0]):
        x, y, r, h = P[k]
        i0 = int(math.floor((x - r - x0) / g)); i1 = int(math.ceil((x + r - x0) / g))
        j0 = max(0, int(math.floor((y - r - y0) / g))); j1 = min(ny - 1, int(math.ceil((y + r - y0) / g)))
        for j in range(j0, j1 + 1):
            dy = (y0 + j * g - y) / r
            for i in range(i0, i1 + 1):
                if not wrap and (i < 0 or i >= nx):
                    continue
                dx = (x0 + i * g - x) / r
                t = dx * dx + dy * dy
                if t < 1.0:
                    v = h * math.sqrt(1.0 - t ** 1.35)
                    ii = i % nx
                    if v > H[j, ii]:
                        H[j, ii] = v


@njit(cache=True)
def slope_limit(H, step):
    """going up from the bed, a surface may move outwards by at most `step` per row (incl. sideways support)."""
    ny, nx = H.shape
    for j in range(1, ny):
        for i in range(nx):
            m = H[j - 1, i] + step
            if H[j, i] > m:
                H[j, i] = m


def blur(H, sigma, wrap):
    """small gaussian, takes the pixel steps off steep edges"""
    r = int(3 * sigma + 1); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    P = np.pad(H, ((0, 0), (r, r)), mode="wrap" if wrap else "edge")
    H = sum(w * P[:, i:i + H.shape[1]] for i, w in enumerate(k))
    P = np.pad(H, ((r, r), (0, 0)), mode="edge")
    return sum(w * P[i:i + H.shape[0], :] for i, w in enumerate(k))


def dense(pts, step=0.12):
    pts = np.asarray(pts, float)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.hypot(*(b[:2] - a[:2])) / step))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.vstack(out)


def smooth_curve(ctrl, n=24):
    """Catmull-Rom through rows of (x, y, radius)."""
    c = np.asarray(ctrl, float)
    c = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
    out = []
    for i in range(1, len(c) - 2):
        p0, p1, p2, p3 = c[i - 1:i + 3]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3))
    out.append(c[-2:-1])
    r = np.vstack(out)
    r[:, 2] = np.maximum(r[:, 2], 0.25)
    return r


def spiral(cx, cy, rad, turns, a_end, hand, w0, w1, n=140):
    """from the eye to the rim; ends at angle a_end. rows (x, y, half width)."""
    t = np.linspace(0, 1, n)
    ang = a_end - hand * (1 - t) * turns * 2 * np.pi
    rr = rad * (0.10 + 0.90 * t**0.85)
    return np.c_[cx + rr * np.cos(ang), cy + rr * np.sin(ang), w0 + (w1 - w0) * t]


class Relief:
    """drawing surface: x = position along the wall, y = height."""

    def __init__(self, x0, y0, w, h, g, wrap):
        self.x0, self.y0, self.g, self.wrap = x0, y0, g, wrap
        self.nx = int(round(w / g)) + (0 if wrap else 1)
        self.ny = int(round(h / g)) + 1
        if wrap:
            self.gx = w / self.nx
        self.H = np.zeros((self.ny, self.nx))

    def layer(self):
        return np.zeros_like(self.H)

    def stroke(self, H, pts, height, taper=None):
        """a rope. Its height follows its width so that tips fade out."""
        p = dense(pts)
        rmax = taper or p[:, 2].max()
        h = height * np.minimum(1.0, (p[:, 2] / rmax))
        stamp(H, self.x0, self.y0, self.g, np.c_[p[:, 0], p[:, 1], p[:, 2], h], self.wrap)

    def over(self, L):
        """puts layer L in front of what is already there, with a narrow gap around it."""
        m = (L > 0.02).astype(float)
        near = blur(m, 0.35 / self.g, self.wrap)
        keep = np.where(m > 0, 0.0, 1 - smoothstep((near - 0.02) / 0.25))
        self.H = np.maximum(self.H * keep, L)

    def grid(self, x, y, rad):
        """local coordinates of a window, handles wrap-around."""
        g = self.g
        i = np.arange(int((x - rad - self.x0) / g) - 1, int((x + rad - self.x0) / g) + 2)
        j = np.arange(max(0, int((y - rad - self.y0) / g) - 1), min(self.ny, int((y + rad - self.y0) / g) + 2))
        X, Y = np.meshgrid(self.x0 + i * g - x, self.y0 + j * g - y)
        return (i % self.nx if self.wrap else i), j, X, Y


# ------------------------------------------------------------------ motifs (proportions traced from the picture)
def fruit(S, x, y, a, b, stem=True, seed=0, flip=1, D=1.0):
    """round fruit covered with curls. a, b = half axes. D = relief height."""
    r = np.random.default_rng(seed)
    T = S.layer()
    rope_h = min(0.45 * D, 0.9)                              # deeper grooves than this print as gaps
    dome_h = D - rope_h
    i, j, X, Y = S.grid(x, y, max(a, b) + 1)
    # slightly wider at the shoulders than at the bottom
    ax = a * (1 + 0.05 * Y / b)
    q = np.clip((X / ax) ** 2 + (Y / b) ** 2, 0, None)
    dome = np.where(q < 1, dome_h * np.sqrt(np.clip(1 - q, 0, 1)) ** 0.8, 0)

    # curls sit on a hexagonal packing on the ball, projected to the front: the outer ones get narrower
    curls = np.zeros_like(S.H)
    pitch = 6.0 if a > 9.5 else 5.2
    amax = math.radians(58)
    Rb = a / math.sin(amax)
    rot = r.uniform(0, 1)
    pts = []
    for q1 in range(-5, 6):
        for q2 in range(-5, 6):
            px, py = pitch * (q1 + q2 / 2), pitch * math.sqrt(3) / 2 * q2
            c, s = math.cos(rot), math.sin(rot)
            px, py = c * px - s * py, s * px + c * py
            px += r.uniform(-.3, .3); py += r.uniform(-.3, .3)
            if math.hypot(px, py) < Rb * amax + 0.8:
                pts.append((px, py))

    def ball(P):
        d = np.hypot(P[:, 0], P[:, 1]) + 1e-9
        k = Rb * np.sin(np.minimum(d / Rb, 1.45)) / d
        return np.c_[x + P[:, 0] * k, y + P[:, 1] * k * b / a, P[:, 2]]

    for px, py in pts:
        s = spiral(px, py, pitch * 0.42, 1.50, r.uniform(0, 2 * np.pi), 1 if r.random() < 0.8 else -1, 0.62, 1.0, 110)
        S.stroke(curls, ball(s), 1.0, taper=0.6)
    c = curls[np.ix_(j, i)]
    c = np.where(q < 1, c * np.clip((1 - q) / 0.10, 0, 1), 0)
    H = dome + rope_h * c
    # keep a crisp outline: a fruit always starts with a small step
    H = np.where(q < 1, np.maximum(H, min(0.30 * D, 0.7) * np.clip((1 - q) / 0.06, 0, 1)), 0)
    T[np.ix_(j, i)] = H

    if stem:
        f = flip
        S.stroke(T, [(x, y + b - 0.8, 1.0), (x - 0.2 * f, y + b + 3.4, 0.95)], 0.75 * D)
        k = a / 11.0
        lead = smooth_curve([(x - 7.6 * f * k, y + b + 4.6, 0.75), (x - 4.6 * f * k, y + b + 3.1, 1.15),
                             (x - 0.8 * f * k, y + b + 3.7, 1.25), (x + 2.6 * f * k, y + b + 5.5, 1.15)])
        S.stroke(T, lead, 0.75 * D)
        cx, cy, rad = x + 4.6 * f * k, y + b + 3.6, 2.75
        a_end = math.atan2(lead[-1, 1] - cy, lead[-1, 0] - cx)
        S.stroke(T, spiral(cx, cy, rad, 1.15, a_end, 1 * f, 0.65, 1.1), 0.75 * D)
    S.over(T)


def cloud(S, x, y, flip=1, D=1.0, k=1.0, curls=2, tail="wave"):
    """stepping curls that run out into a tail. flip=1: tail to the right, -1: to the left.
    (x, y) is the centre of the lowest curl."""
    f = flip; k = k * 1.06
    H = S.layer()
    P = lambda px, py: (x + f * px * k, y + py * k)
    C = [(0, 0, 4.7), (-11.2, 6.6, 5.3), (-21.6, 13.0, 4.4)][:curls]      # centre, radius of the rope's centre line
    for n, (px, py, rad) in enumerate(C):
        cx, cy = P(px, py)
        i, j, X, Y = S.grid(cx, cy, rad * k + 2)                 # floor of the grooves
        q = (X**2 + Y**2) / (rad * k) ** 2
        H[np.ix_(j, i)] = np.maximum(H[np.ix_(j, i)], np.where(q < 1, 0.42 * D, 0))
        a_end = math.radians(-75) if f > 0 else math.radians(255)
        S.stroke(H, spiral(cx, cy, rad * k, 1.42, a_end, f, 1.0 * k, 2.5 * k), D, taper=1.5 * k)
        if n + 1 < len(C):                                       # the next curl flows in under this one
            ux, uy, ur = C[n + 1]
            b = smooth_curve([(*P(ux + ur * .20, uy - ur * .97), 2.35 * k), (*P(px - rad * 1.30, py - rad * .55), 2.3 * k),
                              (*P(px - rad * .55, py - rad * 1.10), 1.9 * k), (*P(px + rad * .25, py - rad * 1.05), 1.4 * k)])
            S.stroke(H, b, D, taper=1.5 * k)
    if tail == "wave":
        t = [(0.8, -4.7, 2.4), (5.0, -4.2, 2.8), (8.8, -3.8, 2.7), (12.2, -5.4, 2.1), (14.6, -8.6, 1.3), (16.6, -11.8, 0.4)]
    else:                                                        # hook: sweeps out, down and back
        t = [(0.8, -4.7, 2.4), (5.0, -4.9, 2.8), (9.6, -6.6, 3.1), (12.0, -11.0, 2.9), (10.4, -15.4, 2.1), (6.2, -17.2, 1.1), (3.6, -16.6, 0.4)]
    S.stroke(H, smooth_curve([(*P(u, v), w * k) for u, v, w in t]), D, taper=1.5 * k)
    S.over(H)


def tower_relief(D):
    U = 2 * math.pi * R
    n = int(round(U / A.grid)); g = U / n
    S = Relief(-U / 2, Z0, U, math.floor((Z1 - Z0) / g) * g, g, True)
    k = R / 45.5                                            # motifs keep their angular position for other diameters
    Y = lambda z: Z0 + z * (Z1 - Z0) / 180.0             # z = 0..180 along the tower
    F = lambda u, z, r, seed, flip=1, stem=True: fruit(S, u * k, Y(z), r, r * 1.10, stem, seed, flip, D)
    C = lambda u, z, flip, size=1.0, curls=2, tail="wave": cloud(S, u * k, Y(z), flip, D, size, curls, tail)
    # ---- left of the opening (as in the picture, top to bottom)
    F(-40, 151, 11.3, 1)
    C(-37.5, 121.5, 1)
    F(-36.5, 92.5, 11.3, 2)
    C(-37, 66.5, 1)
    F(-33, 43.5, 8.6, 3, stem=False)
    C(-37, 17.5, 1)
    # ---- right of the opening
    F(40, 148, 12.6, 4, -1)
    C(41, 121, -1, 1.0, 2, "hook")
    C(38, 87.5, -1)
    F(33, 66, 9.0, 5, stem=False)
    C(41, 46.5, -1, 1.0, 2, "hook")
    C(38, 13.5, -1, 0.92)
    # ---- sides
    C(-70, 157, 1, 0.95)
    F(-69, 121, 10.8, 6)
    C(-70, 90, 1, 1.0, 2, "hook")
    F(-66, 44, 10.8, 7, -1)
    C(-71, 17, 1, 0.85)
    C(72, 158, -1, 0.95)
    C(67, 102, -1, 0.9)
    F(63, 74, 10.6, 8, -1)
    F(66, 21, 11.4, 9)
    # ---- back: three columns, u = 143 is the middle of the back
    F(-104, 146, 11.8, 10, -1)
    C(-104, 114, 1, 1.0)
    F(-103, 79, 11.8, 11)
    C(-105, 51, 1, 0.95)
    F(-103, 21, 9.0, 12, stem=False)
    F(104, 134, 11.8, 13)
    C(106, 164, -1, 0.85)
    C(103, 105, -1, 0.95)
    F(103, 68, 11.4, 14, -1)
    C(103, 39, -1, 1.0, 2, "hook")
    F(108, 11, 7.6, 17, stem=False)
    C(-139, 157, 1, 1.0)
    F(143, 119, 12.2, 15)
    C(-139, 91, 1, 1.0)
    F(142, 52, 12.0, 16, -1)
    C(-139, 18, 1, 1.0)
    S.H = blur(S.H, 0.2 / S.g, True)
    return S


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ meshes
def grid_faces(ny, nx, wrap):
    i = np.arange(nx if wrap else nx - 1); j = np.arange(ny - 1)
    J, I = np.meshgrid(j, i, indexing="ij")
    a = J * nx + I; b = J * nx + (I + 1) % nx; c = a + nx; d = b + nx
    return np.vstack([np.c_[a.ravel(), b.ravel(), d.ravel()], np.c_[a.ravel(), d.ravel(), c.ravel()]])


def to_man(v, f):
    m = m3.Manifold(m3.Mesh(np.asarray(v, np.float32), np.asarray(f, np.uint32)))
    assert m.status() == m3.Error.NoError, m.status()
    return m


def tower_outer(S, z_sink):
    """closed solid: cylinder of radius R + H, running from z_sink (inside the base) to Z1."""
    H = S.H
    ny, nx = H.shape
    ang = (S.x0 + np.arange(nx) * S.g) / R - math.pi / 2          # u = 0 looks to -Y (front)
    z = np.linspace(Z0, Z1, ny)
    rr = R + np.vstack([np.zeros((1, nx)), H])
    zz = np.r_[z_sink, z]
    v = np.c_[(rr * np.cos(ang)).ravel(), (rr * np.sin(ang)).ravel(), np.repeat(zz, nx)]
    f = grid_faces(ny + 1, nx, True)
    n = len(v)
    v = np.vstack([v, [0, 0, z_sink], [0, 0, Z1]])
    i = np.arange(nx); i2 = (i + 1) % nx; top = ny * nx
    f = np.vstack([f, np.c_[np.full(nx, n), i2, i], np.c_[np.full(nx, n + 1), top + i, top + i2]])
    return to_man(v, f)


def slot_profile(w, z0, ztop, ch, n=48):
    """U-shaped opening, 45 degree corners at the top. 2D polygon in (x, z)."""
    r = w / 2
    t = np.linspace(math.pi, 2 * math.pi, n)
    p = [(r * math.cos(a), z0 + r + r * math.sin(a)) for a in t]
    p += [(r, ztop - ch), (r + ch + 3, ztop + 3), (-r - ch - 3, ztop + 3), (-r, ztop - ch)]
    return p


def extrude_y(poly, y0, y1):
    m = m3.Manifold.extrude(m3.CrossSection([poly]), y1 - y0)     # polygon in x,z -> extruded along +z
    return m.rotate([90, 0, 0]).translate([0, y1, 0])


def lathe(profile, seg=360):
    return m3.Manifold.revolve(m3.CrossSection([profile]), seg)


def rounded_slab(x0, x1, y0, y1, r, z0, z1):
    c = m3.CrossSection.square([x1 - x0 - 2 * r, y1 - y0 - 2 * r]).translate([x0 + r, y0 + r]).offset(r, m3.JoinType.Round, 2.0, 192)
    return m3.Manifold.extrude(c, z1 - z0).translate([0, 0, z0])


def rounded_frustum(x0, x1, y0, y1, r, z0, z1, inset0, inset1):
    s = lambda i, z: rounded_slab(x0 + i, x1 - i, y0 + i, y1 - i, r - i, z, z + 0.001)
    return m3.Manifold.batch_hull([s(inset0, z0), s(inset1, z1 - 0.001)])


# ------------------------------------------------------------------ badge
BW, BZ0, BZ1 = 44.0, 1.2, 29.5           # badge face: width, bottom, top


def badge_art(g=0.1):
    """straw-hat skull with crossed bones, drawn as signed distances; returns a height map (0..1 mm)."""
    S = Relief(-BW / 2, BZ0, BW, BZ1 - BZ0, g, False)
    X, Y = np.meshgrid(S.x0 + np.arange(S.nx) * g, S.y0 + np.arange(S.ny) * g)
    Y = Y - 14.9
    ell = lambda cx, cy, a, b: (np.sqrt(((X - cx) / a) ** 2 + ((Y - cy) / b) ** 2) - 1) * min(a, b)

    def cap(ax, ay, bx, by, r):
        px, py, dx, dy = X - ax, Y - ay, bx - ax, by - ay
        t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1)
        return np.hypot(px - t * dx, py - t * dy) - r

    solid = lambda d, h, e=0.35: h * smoothstep(-d / e)
    H = np.zeros_like(X)
    cut = lambda d, to, e=0.2: np.where(d < e, np.minimum(H, to + (H - to) * smoothstep(d / e)), H)
    # crossed bones, two knobs at every end
    bones = np.full_like(X, 9.0)
    for ex, ey in ((-10.4, 9.6), (10.4, 9.6), (-10.0, -9.2), (10.0, -9.2)):
        L = math.hypot(ex, ey); tx, ty = ex / L, ey / L
        bones = np.minimum(bones, cap(0, 0, ex, ey, 1.25))
        for q in (-1, 1):
            bones = np.minimum(bones, np.hypot(X - (ex + tx * .5 - ty * 1.4 * q), Y - (ey + ty * .5 + tx * 1.4 * q)) - 1.6)
    H = np.maximum(H, solid(bones, 0.55))
    # head, teeth and chin, hat
    skull = np.maximum(ell(0, 1.7, 7.5, 6.6), Y - 2.6)
    bend = Y - 0.045 * X**2                                      # the grin curves upwards
    teeth = np.maximum(np.maximum(np.abs(X) - 4.6, bend + 4.9), -bend - 8.7)
    chin = np.maximum(ell(0, -7.5, 4.7, 3.9), bend + 8.2)
    crown = np.maximum(ell(0, 4.2, 7.5, 6.1), 4.2 - Y)
    brim = np.maximum(np.abs(X) - 10.9, np.abs(Y - 3.05) - 0.85)
    outline = np.minimum.reduce([skull, teeth, chin, crown, brim])
    H = np.where(outline < 0.6, H * smoothstep((outline - 0.4) / 0.2), H)   # gap between the head and the bones
    H = np.maximum(H, np.maximum(solid(skull, 0.80), np.maximum(solid(teeth, 0.80), solid(chin, 0.80))))
    for sx in (-1, 1):
        H = cut(ell(3.2 * sx, -0.75, 2.35, 2.25), 0.0)
    H = cut(ell(0, -3.35, 0.95, 0.85), 0.0)
    lines = np.minimum(np.abs(bend + 4.9), np.minimum(np.abs(bend + 6.7), np.abs(bend + 8.45))) - 0.24
    for tx in (-2.7, 0.0, 2.7):
        lines = np.minimum(lines, np.maximum(np.abs(X - tx) - 0.25, np.maximum(bend + 4.9, -bend - 8.45)))
    H = cut(np.maximum(lines, np.abs(X) - 5.0), 0.15, 0.1)
    H = np.maximum(H, solid(crown, 0.90))
    H = cut(np.maximum(np.abs(Y - 6.35) - 0.24, crown), 0.25, 0.1)          # ribbon
    for sx in (-1, 1):
        for d in (0.0, 1.15):
            H = cut(cap((3.0 + d) * sx, 8.4 - d * .45, (3.7 + d) * sx, 7.4 - d * .3, .2), 0.35, 0.1)
    H = np.where(np.abs(Y - 3.05) < 1.25, np.minimum(H, 0.2), H)            # shadow gap above and below the brim
    H = np.maximum(H, solid(brim, 1.0, 0.25))
    H = np.minimum(1.0, blur(H, 0.8, False))
    S.H = H
    return S


def badge():
    """plaque on the front of the base with sloping cheeks; its face is a height map."""
    ch, y_back = 7.0, BASE_Y0 + 9.0
    face = [(-BW / 2, BZ0), (BW / 2, BZ0), (BW / 2, BZ1 - ch), (BW / 2 - ch, BZ1), (-BW / 2 + ch, BZ1), (-BW / 2, BZ1 - ch)]
    face0 = [(-BW / 2 + 1, 0), (BW / 2 - 1, 0)] + face[2:]
    back = [(x * 1.17, 0 if z <= BZ0 else z - 0.5) for x, z in face]
    front = extrude_y(face, BADGE_Y, BADGE_Y + 0.01)
    foot = extrude_y([(-BW / 2, 0), (BW / 2, 0), (BW / 2, 1), (-BW / 2, 1)], BADGE_Y + 0.8, BADGE_Y + 0.81)
    body = m3.Manifold.batch_hull([front, foot, extrude_y(back, BASE_Y0 + 0.6, BASE_Y0 + 0.61),
                                   extrude_y([(x, min(z, BASE_H - 1)) for x, z in back], y_back, y_back + 0.01)])
    S = badge_art()
    slope_limit(S.H, S.g * math.tan(math.radians(MAX_OVERHANG)))
    H = S.H
    ny, nx = H.shape
    X, Z = np.meshgrid(S.x0 + np.arange(nx) * S.g, S.y0 + np.arange(ny) * S.g)
    # the art is a thin plate that starts 0.4 inside the plaque; empty areas stay just below the plaque face
    yf = np.where(H > 0.02, BADGE_Y - H, BADGE_Y + 0.05)
    v = np.vstack([np.c_[X.ravel(), yf.ravel(), Z.ravel()], np.c_[X.ravel(), np.full(X.size, BADGE_Y + 0.5), Z.ravel()]])
    f = grid_faces(ny, nx, False)
    n = nx * ny
    idx = np.arange(n).reshape(ny, nx)
    ring = np.r_[idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]]
    r2 = np.roll(ring, -1)
    f = np.vstack([f, f[:, ::-1] + n, np.c_[ring, ring + n, r2 + n], np.c_[ring, r2 + n, r2]])
    art = to_man(v, f)
    clip = extrude_y([(x * 0.985, BZ0 + 0.4 if z == BZ0 else z - 0.4) for x, z in face], BADGE_Y - 3, BADGE_Y + 1)
    return body + (art ^ clip)


# ------------------------------------------------------------------ assembly
def build():
    S = tower_relief(A.relief)
    ny, nx = S.H.shape
    z = np.linspace(Z0, Z1, ny)[:, None]
    u = (S.x0 + np.arange(nx) * S.g)[None, :]
    H = S.H * (A.relief / S.H.max())
    # opening: distance from its edge measured on the wall (the opening is cut straight through, so x = R sin(u/R))
    slot_z, tch = BASE_H + 13.0, 5.0
    hw = A.slot / 2
    x = np.where(np.abs(u) < R * math.pi / 2, R * np.sin(u / R), np.sign(u) * 1e3)
    zc = slot_z + hw
    d_slot = np.where(z < zc, np.hypot(x, z - zc) - hw, np.abs(x) - hw)
    corner = (np.abs(x) - hw - (z - (Z1 - tch))) / math.sqrt(2)
    d_slot = np.minimum(d_slot, np.where(z > Z1 - tch - 6, corner, 1e3))
    H *= smoothstep((d_slot - 1.6) / 1.2)                        # decoration stays clear of the edge
    H *= smoothstep((Z1 - 3.5 - z) / 2.0)                        # ... and of the rim
    H = np.minimum(H, np.maximum(0, d_slot - 1.2) + 0)
    H = np.where(d_slot < 1.0, np.minimum(H, np.maximum(d_slot, -0.4) - 1.0), H)   # 1 mm chamfer around the opening
    H = np.minimum(H, (Z1 - z) - 1.6)                            # rim chamfer
    slope_limit(H, S.g * math.tan(math.radians(MAX_OVERHANG)))
    S.H = H

    outer = tower_outer(S, BASE_H - 6)
    rim = 0.8
    seat = [(0, SEAT[0][1])]
    for (r, z), up in zip(SEAT, [z for _, z in SEAT[1:]] + [FLOOR]):
        seat += [(r, z), (r, up - 0.4), (r + 0.4, up)]          # small lead-in at every edge
    bore = lathe(seat + [(R_IN - 2, FLOOR), (R_IN, FLOOR + 2), (R_IN, Z1 - rim), (R_IN + rim + 1, Z1 + 1), (0, Z1 + 1)])
    slot = extrude_y(slot_profile(A.slot, slot_z, Z1, tch), -R - 10, 0)

    x1 = WIDTH / 2
    base = rounded_frustum(-x1, x1, BASE_Y0, BASE_Y1, BASE_R, 0, 0.8, 0.8, 0) \
        + rounded_slab(-x1, x1, BASE_Y0, BASE_Y1, BASE_R, 0.79, BASE_H - BASE_CH) \
        + rounded_frustum(-x1, x1, BASE_Y0, BASE_Y1, BASE_R, BASE_H - BASE_CH - 0.001, BASE_H, 0, BASE_CH)
    body = base + badge()
    for sx in (-1, 1):
        body += outer.translate([sx * CX, CY, 0])
    for sx in (-1, 1):
        body -= (bore + slot).translate([sx * CX, CY, 0])
    return body, S


if __name__ == "__main__":
    os.makedirs(A.out, exist_ok=True)
    body, S = build()
    n0 = body.num_tri()
    body = body.simplify(A.tol or (0.025 if A.relief < 2.5 else 0.035))
    print("status", body.status(), "tris", n0, "->", body.num_tri(), "genus", body.genus(), "parts", len(body.decompose()))
    me = body.to_mesh()
    t = trimesh.Trimesh(me.vert_properties[:, :3], me.tri_verts, process=False)
    t.apply_translation([0, 0, -t.bounds[0, 2]])
    path = os.path.join(A.out, A.name + ".stl")
    t.export(path)
    print(path, "%.1f MB" % (os.path.getsize(path) / 1e6), "size", np.round(t.extents, 2), "volume cm3", round(t.volume / 1000, 1))
    print("relief max", round(S.H.max(), 2))
