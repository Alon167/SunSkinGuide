#!/usr/bin/env python3
"""Two-colour Hebrew bubble keychains -> STL parts, Bambu Studio 3MF, PNG preview.

The base silhouette is the grown outline of the three text lines plus a keyring loop on the left.
Usage: python3 generate_keychains.py [--only N]
Needs: numpy, pillow, fonttools, shapely, mapbox_earcut
"""
import math
import os
import struct
import sys
import unicodedata
import uuid
import zipfile
from xml.sax.saxutils import escape, quoteattr

import mapbox_earcut as earcut
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'

# ---- geometry (mm) ----
MAX_W = 70.0                # including the keyring loop
BASE_T = 2.8
TEXT_T = 1.2                # total 4.0
BORDER = 2.6                # base = text grown by this much
FUSE_R = 3.0                # closing radius that fuses letters and lines into one bubble
RING_R = 5.75               # loop outer diameter 11.5
HOLE_D = 5.0
RING_OVERLAP = 3.2          # how far the loop disc reaches into the body
BASE_STEPS = ((0.16, 0.30), (0.16, 0.60))   # stepped round-over on the base top edge: (height, inset)
TEXT_STEPS = ((0.16, 0.15), (0.16, 0.30))   # same on the letters (bevel)
LINE_GAP = 1.0
MAX_EM = (13.0, 8.0, 11.0)  # name, role, 417
BOLD_K = 0.035              # extra stroke per side as a fraction of em (heavier than the font)
MIN_GAP = 0.55              # smallest gap kept between / inside letters for a 0.4 nozzle

PINK = ('#E90070', '#FFC1DC')
BLUE = ('#005BDB', '#75E7FF')

KEYCHAINS = [  # (file stem, name, role, line3, colours)
    ('01_Noa_Kadosh', 'נועה קדוש', 'רל״שית סמח״ט', '417', PINK),
    ('02_Yuval_Hachmon', 'יובל חכמון', 'ק׳ זירה מזרחית', '417', PINK),
    ('03_Goni_Samama', 'גוני סממה', 'רל״ש קל״ח', '417', BLUE),
    ('04_Shira_Abergel', 'שירה אברגל', 'קא״רית', '417', PINK),
    ('05_Gaia_Ovadia', 'גאיה עובדיה', 'ע׳ קשר״ח', '417', PINK),
    ('06_Lin_Halili', 'לין חלילי', 'ק.ת״ש', '417', PINK),
    ('07_Romi_Lerner', 'רומי לרנר', 'ע׳ קמש״ח', '417', PINK),
    ('08_Agam_Hamo', 'אגם חמו', 'ע׳ קט״א', '417', PINK),
    ('09_Gaia_Hasid', 'גאיה חסיד', 'מש״קית משא״ן', '417', PINK),
    ('10_Daniel_Rotem', 'דניאל רותם', 'ע׳ קה״נח', '417', BLUE),
    ('11_Shani_Shpongin', 'שני שפונגין', 'נגדת משא״ן הגמ״ר', '417', PINK),
    ('12_Chen_Katznelson', 'חן כצנלסון', 'מש״קית מיל', '417', PINK),
]

# ---------------------------------------------------------------- text
FONT_TT = TTFont(FONT)
GS = FONT_TT.getGlyphSet()
CMAP = FONT_TT.getBestCmap()
UPM = FONT_TT['head'].unitsPerEm
HMTX = FONT_TT['hmtx']


class FlatPen(BasePen):
    """Collects glyph contours as flattened polylines."""

    def __init__(self, glyphset):
        super().__init__(glyphset)
        self.contours, self.cur = [], []

    def _moveTo(self, p):
        self.cur = [p]

    def _lineTo(self, p):
        self.cur.append(p)

    def _qCurveToOne(self, p1, p2):
        p0 = self.cur[-1]
        for t in np.linspace(0, 1, 7)[1:]:
            u = 1 - t
            self.cur.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                             u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))

    def _curveToOne(self, p1, p2, p3):
        p0 = self.cur[-1]
        for t in np.linspace(0, 1, 9)[1:]:
            u = 1 - t
            self.cur.append(tuple(u ** 3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t ** 3 * d
                                  for a, b, c, d in zip(p0, p1, p2, p3)))

    def _closePath(self):
        if len(self.cur) >= 3:
            self.contours.append(self.cur)
        self.cur = []

    _endPath = _closePath


_glyph_cache = {}


def glyph(ch):
    """Glyph outline at em = 1 mm, plus advance."""
    if ch not in _glyph_cache:
        if ord(ch) not in CMAP:
            raise SystemExit(f'font is missing U+{ord(ch):04X} ({ch!r})')
        name = CMAP[ord(ch)]
        pen = FlatPen(GS)
        GS[name].draw(pen)
        shp = None
        for c in pen.contours:  # even-odd fill
            p = Polygon(np.array(c) / UPM).buffer(0)
            shp = p if shp is None else shp.symmetric_difference(p)
        _glyph_cache[ch] = (shp, HMTX[name][0] / UPM)
    return _glyph_cache[ch]


def visual_order(s):
    """Minimal bidi for an RTL line: digit/Latin runs stay LTR, the rest is reversed."""
    if not any(unicodedata.bidirectional(c) in ('R', 'AL') for c in s):
        return s
    runs = []
    for ch in s:
        ltr = ch.isdigit() or ('a' <= ch.lower() <= 'z')
        if runs and runs[-1][0] == ltr:
            runs[-1][1].append(ch)
        else:
            runs.append([ltr, [ch]])
    return ''.join(''.join(r if ltr else r[::-1]) for ltr, r in reversed(runs))


def line_raw(s, track=0.0):
    x, parts = 0.0, []
    for ch in visual_order(s):
        shp, adv = glyph(ch)
        if shp is not None and not shp.is_empty:
            parts.append(affinity.translate(shp, x, 0))
        x += adv + track
    return unary_union(parts)


def polys(g):
    return [] if g.is_empty else list(g.geoms) if hasattr(g, 'geoms') else [g]


def n_parts(g):
    return len(polys(g))


def close(g, r):
    return g.buffer(r, quad_segs=6).buffer(-r, quad_segs=6)


def separate(pieces):
    """Cut a symmetric MIN_GAP groove wherever two grown pieces got too close (keeps ק / ה / ״ legible)."""
    m = MIN_GAP
    out = list(pieces)
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            if out[i].distance(out[j]) >= m:
                continue
            zone = out[i].buffer(m / 2, quad_segs=6).intersection(out[j].buffer(m / 2, quad_segs=6)).buffer(m / 2, quad_segs=6)
            out[i], out[j] = out[i].difference(zone), out[j].difference(zone)
    return [p for g in out for p in polys(g) if p.area > 0.15]


def build_line(s, em):
    """Line outline at em mm; each piece is emboldened as far as its own counters/notches allow."""
    gmax = BOLD_K * em
    raw = affinity.scale(line_raw(s, 2 * gmax / em), em, em, origin=(0, 0))
    grown, gs = [], []
    for p0 in (close(p, 0.2) for p in polys(raw)):
        for f in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
            g = gmax * f
            p = p0.buffer(g, quad_segs=6) if g else p0
            filled = close(p, MIN_GAP / 2).difference(p)
            if not g or (len(p.interiors) == len(p0.interiors) and not any(q.area > 0.4 for q in polys(filled))):
                break
        grown.append(p)
        gs.append(g)
    line = unary_union([p.buffer(-0.1, quad_segs=6).buffer(0.1, quad_segs=6) for p in separate(grown)])
    return line.simplify(0.01), (min(gs), max(gs))


def layout_text(lines, avail_w):
    built = []
    for s, mx in zip(lines, MAX_EM):
        em = mx
        for _ in range(4):
            geo, g = build_line(s, em)
            w = geo.bounds[2] - geo.bounds[0]
            if w <= avail_w + 1e-6:
                break
            em *= avail_w / w * 0.995
        built.append((geo, em, g))
    y, out = 0.0, []
    for geo, em, g in built:
        x0, y0, x1, y1 = geo.bounds
        out.append(affinity.translate(geo, -(x0 + x1) / 2, y - y1))
        y -= y1 - y0 + LINE_GAP
    return out, [b[1] for b in built], [b[2] for b in built]


def make_base(line_geos):
    text = unary_union(line_geos)
    body = Polygon(close(text.buffer(BORDER, quad_segs=8), FUSE_R).exterior)
    # keyring loop on the left, level with the line that reaches furthest left (name or role)
    li = min((0, 1), key=lambda i: line_geos[i].bounds[0])
    y = (line_geos[li].bounds[1] + line_geos[li].bounds[3]) / 2
    x0, _, x1, _ = body.bounds
    xl = body.intersection(LineString([(x0 - 1, y), (x1 + 1, y)])).bounds[0]
    cx = xl + RING_OVERLAP - RING_R
    neck = unary_union([Point(cx, y).buffer(RING_R, quad_segs=16),
                        Point(xl + 3.5, y).buffer(RING_R * 0.9, quad_segs=16)]).convex_hull
    shape = Polygon(close(unary_union([body, neck]), 1.5).exterior)
    hole = Point(cx, y).buffer(HOLE_D / 2, quad_segs=24)
    return shape.difference(hole).simplify(0.01), hole


def design(lines):
    """Fit the whole keychain (loop included) into MAX_W; returns base, text, hole, ems, bold."""
    avail = MAX_W - 2 * BORDER - (2 * RING_R - RING_OVERLAP)
    for _ in range(6):
        line_geos, ems, bold = layout_text(lines, avail)
        base, hole = make_base(line_geos)
        w = base.bounds[2] - base.bounds[0]
        if w <= MAX_W:
            break
        avail -= w - MAX_W + 0.2
    text = unary_union(line_geos)
    dx, dy = -base.bounds[0], -base.bounds[1]
    base, text, hole = (affinity.translate(g, dx, dy) for g in (base, text, hole))
    if not isinstance(base, Polygon) or len(base.interiors) != 1:
        raise SystemExit(f'base is not one piece with one hole: {lines}')
    if not text.within(base.buffer(-BORDER + 0.3)) or hole.distance(text) < 1.5:
        raise SystemExit(f'text too close to the edge or the keyring hole: {lines}')
    return base, text, hole, ems, bold


# ---------------------------------------------------------------- mesh
class Mesh:
    def __init__(self):
        self.v, self.f, self.n = [], [], 0

    def verts(self, xy, z):
        xy = np.asarray(xy, float)
        self.v.append(np.c_[xy, np.full(len(xy), z)])
        idx = np.arange(self.n, self.n + len(xy))
        self.n += len(xy)
        return idx

    def wall(self, lo, hi):
        """Quads between two rings with equal vertex counts; outward = right of ring direction."""
        b0, b1 = np.roll(lo, -1), np.roll(hi, -1)
        self.f += [np.c_[lo, b0, b1], np.c_[lo, b1, hi]]

    def cap(self, idx_rings, xy_rings, top):
        xy = np.vstack(xy_rings)
        ends = np.cumsum([len(r) for r in xy_rings]).astype(np.uint32)
        tri = np.asarray(earcut.triangulate_float64(xy, ends), dtype=np.int64).reshape(-1, 3)
        p = xy[tri]
        cross = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
        flip = cross < 0 if top else cross > 0
        tri[flip] = tri[flip][:, ::-1]
        self.f.append(np.concatenate(idx_rings)[tri])

    def extrude(self, geom, z0, z1):
        for p in polys(geom):
            p = orient(p, 1.0)  # exterior CCW, holes CW
            rings = [np.array(p.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in p.interiors]
            lo = [self.verts(r, z0) for r in rings]
            hi = [self.verts(r, z1) for r in rings]
            self.cap(lo, rings, top=False)
            self.cap(hi, rings, top=True)
            for a, b in zip(lo, hi):
                self.wall(a, b)

    def arrays(self):
        return np.vstack(self.v), np.vstack(self.f).astype(np.int64)


def stepped_solid(geom, z0, height, steps):
    """Flat-bottomed extrusion whose top edge is rounded over by inset steps (one per layer)."""
    m = Mesh()
    z = z0 + height - sum(h for h, _ in steps)
    m.extrude(geom, z0, z)
    for h, inset in steps:
        m.extrude(unary_union([p for p in polys(geom.buffer(-inset, quad_segs=6)) if p.area > 0.05]).simplify(0.01), z, z + h)
        z += h
    return m.arrays()


def validate(V, F, label):
    e = np.c_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]].reshape(-1, 2)
    _, dcount = np.unique(e, axis=0, return_counts=True)
    _, ucount = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    t = V[F]
    vol = np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    ok = (ucount == 2).all() and (dcount == 1).all() and vol > 0
    print(f'  {label:5s} tris={len(F):6d} watertight={bool((ucount == 2).all())} '
          f'oriented={bool((dcount == 1).all())} vol={vol:8.1f}mm3 z={V[:, 2].min():.2f}..{V[:, 2].max():.2f} '
          f'degenerate={int((area < 1e-9).sum())}')
    if not ok:
        raise SystemExit(f'{label}: mesh is not a closed, consistently oriented solid')


# ---------------------------------------------------------------- export
def write_stl(path, V, F):
    t = V[F].astype(np.float32)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec['n'], rec['v'] = n, t
    with open(path, 'wb') as fh:
        fh.write(b'keychain'.ljust(80, b' ') + struct.pack('<I', len(F)) + rec.tobytes())


def mesh_xml(V, F):
    vs = '\n'.join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in V)
    ts = '\n'.join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in F)
    return f'<mesh><vertices>\n{vs}\n</vertices><triangles>\n{ts}\n</triangles></mesh>'


NS = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
      'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
      'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p"')
IDENT = '1 0 0 0 1 0 0 0 1 0 0 0'
IDENT4 = '1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1'


def write_3mf(path, objects, title):
    """objects: [(display name, [(part name, V, F, extruder), ...], (x, y))] - Bambu Studio project layout."""
    files, res, build, cfg, plate, assemble, rels = {}, [], [], [], [], [], []
    oid = 0
    for k, (name, parts, (px, py)) in enumerate(objects):
        sub = f'3D/Objects/object_{k + 1}.model'
        sub_objs, comps, cfg_parts = [], [], []
        for pname, V, F, ext in parts:
            oid += 1
            sub_objs.append(f'<object id="{oid}" p:UUID="{uuid.uuid4()}" type="model">{mesh_xml(V, F)}</object>')
            comps.append(f'<component p:path="/{sub}" objectid="{oid}" p:UUID="{uuid.uuid4()}" transform="{IDENT}"/>')
            cfg_parts.append(f'<part id="{oid}" subtype="normal_part"><metadata key="name" value={quoteattr(pname)}/>'
                             f'<metadata key="matrix" value="{IDENT4}"/><metadata key="extruder" value="{ext}"/></part>')
        oid += 1
        files[sub] = (f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" {NS}>\n'
                      f'<metadata name="BambuStudio:3mfVersion">1</metadata>\n<resources>\n' + '\n'.join(sub_objs) +
                      '\n</resources>\n<build/>\n</model>\n')
        rels.append(f'<Relationship Target="/{sub}" Id="rel-{k + 1}" '
                    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>')
        res.append(f'<object id="{oid}" p:UUID="{uuid.uuid4()}" type="model"><components>{"".join(comps)}</components></object>')
        tr = f'1 0 0 0 1 0 0 0 1 {px:.3f} {py:.3f} 0'
        build.append(f'<item objectid="{oid}" p:UUID="{uuid.uuid4()}" transform="{tr}" printable="1"/>')
        cfg.append(f'<object id="{oid}"><metadata key="name" value={quoteattr(name)}/>'
                   f'<metadata key="extruder" value="{parts[0][3]}"/>{"".join(cfg_parts)}</object>')
        plate.append(f'<model_instance><metadata key="object_id" value="{oid}"/><metadata key="instance_id" value="0"/>'
                     f'<metadata key="identify_id" value="{100 + k}"/></model_instance>')
        assemble.append(f'<assemble_item object_id="{oid}" instance_id="0" transform="{tr}" offset="0 0 0"/>')
    files['3D/3dmodel.model'] = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" {NS}>\n'
        '<metadata name="Application">BambuStudio-01.09.00.70</metadata>\n'
        '<metadata name="BambuStudio:3mfVersion">1</metadata>\n'
        f'<metadata name="Title">{escape(title)}</metadata>\n'
        '<resources>\n' + '\n'.join(res) + '\n</resources>\n'
        f'<build p:UUID="{uuid.uuid4()}">\n' + '\n'.join(build) + '\n</build>\n</model>\n')
    files['3D/_rels/3dmodel.model.rels'] = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        + '\n'.join(rels) + '\n</Relationships>\n')
    files['_rels/.rels'] = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n')
    files['[Content_Types].xml'] = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        '<Default Extension="config" ContentType="text/xml"/>\n</Types>\n')
    files['Metadata/model_settings.config'] = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n' + '\n'.join(cfg) +
        '\n<plate><metadata key="plater_id" value="1"/><metadata key="plater_name" value=""/>'
        '<metadata key="locked" value="false"/>' + ''.join(plate) + '</plate>\n'
        '<assemble>' + ''.join(assemble) + '</assemble>\n</config>\n')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ['[Content_Types].xml', '_rels/.rels'] + [n for n in files if n not in ('[Content_Types].xml', '_rels/.rels')]:
            z.writestr(name, files[name])


def grid(n, cols, cw, ch, gap=8.0, bed=256.0):
    rows = math.ceil(n / cols)
    w, h = cols * cw + (cols - 1) * gap, rows * ch + (rows - 1) * gap
    return [(bed / 2 - w / 2 + (i % cols) * (cw + gap) + cw / 2,
             bed / 2 + h / 2 - (i // cols) * (ch + gap) - ch / 2) for i in range(n)]


# ---------------------------------------------------------------- preview
def shade(hex_colour, k):
    return tuple(int(int(hex_colour[i:i + 2], 16) * k) for i in (1, 3, 5))


def preview(models, path, s=10):
    cw = MAX_W
    ch = max(m['base'].bounds[3] for m in models)
    tw, th, lab, pad = int(cw * s), int(ch * s), 60, 30
    cols = min(3, len(models))
    rows = math.ceil(len(models) / cols)
    img = Image.new('RGB', (cols * (tw + pad) + pad, rows * (th + lab + pad) + pad + 50), 'white')
    d = ImageDraw.Draw(img)
    f_lab = ImageFont.truetype(FONT, 26)
    f_num = ImageFont.truetype(FONT, 22)
    d.text((pad, 12), 'Keychains 417 - top view of the actual print geometry (darker rim = rounded edge)', font=f_num, fill='black')

    def fill(geom, ox, oy, colour, hole_colour=None):
        for p in polys(geom):
            if colour:
                d.polygon([(ox + x * s, oy + (ch - y) * s) for x, y in p.exterior.coords], fill=colour)
        for p in polys(geom) if hole_colour else []:
            for r in p.interiors:
                d.polygon([(ox + x * s, oy + (ch - y) * s) for x, y in r.coords], fill=hole_colour)

    for i, m in enumerate(models):
        ox = pad + (i % cols) * (tw + pad)
        oy = pad + 50 + (i // cols) * (th + lab + pad)
        cb, ct = m['colours']
        fill(affinity.translate(m['base'], 0.5, -0.5), ox, oy, (215, 215, 215), 'white')  # drop shadow
        fill(m['base'], ox, oy, shade(cb, 0.78), 'white')
        fill(m['base'].buffer(-BASE_STEPS[-1][1]), ox, oy, shade(cb, 1.0), shade(cb, 0.78))
        fill(m['base'], ox, oy, None, 'white')  # true keyring hole
        fill(m['text'], ox, oy, shade(ct, 0.82))
        fill(m['text'].buffer(-TEXT_STEPS[-1][1]), ox, oy, shade(ct, 1.0), shade(ct, 0.82))
        fill(m['text'], ox, oy, None, cb)  # letter counters show the base
        d.text((ox, oy + th + 8), f'#{m["n"]}', font=f_num, fill='gray')
        d.text((ox + tw, oy + th + 8), f'{m["name"]}  |  {m["role"]}', font=f_lab, fill='black', anchor='ra', direction='rtl')
    img.save(path)


# ---------------------------------------------------------------- main
def main():
    only = int(sys.argv[sys.argv.index('--only') + 1]) if '--only' in sys.argv else None
    for sub in ('STL', '3MF'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    models = []
    for n, (stem, name, role, l3, cols) in enumerate(KEYCHAINS, 1):
        if only and n != only:
            continue
        base, text, hole, ems, bold = design([name, role, l3])
        bV, bF = stepped_solid(base, 0.0, BASE_T, BASE_STEPS)
        tV, tF = stepped_solid(text, BASE_T, TEXT_T, TEXT_STEPS)
        x0, y0, x1, y1 = base.bounds
        print(f'{stem}: {x1 - x0:.1f} x {y1 - y0:.1f} mm  em={ems[0]:.1f}/{ems[1]:.1f}/{ems[2]:.1f}  '
              'bold+=' + '/'.join(f'{lo:.2f}-{hi:.2f}' for lo, hi in bold))
        validate(bV, bF, 'base')
        validate(tV, tF, 'text')
        write_stl(os.path.join(OUT, 'STL', f'{stem}_base.stl'), bV, bF)
        write_stl(os.path.join(OUT, 'STL', f'{stem}_text.stl'), tV, tF)
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0])
        parts = [(f'base {cols[0]}', bV - centre, bF, 1), (f'text {cols[1]}', tV - centre, tF, 2)]
        write_3mf(os.path.join(OUT, '3MF', f'{stem}.3mf'), [(f'{n:02d} {name}', parts, (128, 128))], name)
        models.append(dict(n=n, stem=stem, name=name, role=role, colours=cols, base=base, text=text, parts=parts))
    if only:
        preview(models, os.path.join(OUT, f'preview_{only:02d}.png'))
        return
    ch = max(m['base'].bounds[3] for m in models)
    pink = [m for m in models if m['colours'] == PINK]
    blue = [m for m in models if m['colours'] == BLUE]
    for fname, group, cols_n in (('PLATE_1_Pink_x10.3mf', pink, 2), ('PLATE_2_Blue_x2.3mf', blue, 1)):
        objs = [(f'{m["n"]:02d} {m["name"]}', m['parts'], pos) for m, pos in zip(group, grid(len(group), cols_n, MAX_W, ch))]
        write_3mf(os.path.join(OUT, fname), objs, fname[:-4])
    # all 12 on one plate: pink = filaments 1/2, blue = filaments 3/4
    objs = []
    for m, pos in zip(models, grid(len(models), 3, MAX_W, ch, gap=5.0)):
        off = 0 if m['colours'] == PINK else 2
        objs.append((f'{m["n"]:02d} {m["name"]}', [(p[0], p[1], p[2], p[3] + off) for p in m['parts']], pos))
    write_3mf(os.path.join(OUT, 'ALL_12_one_plate_4_colours.3mf'), objs, 'Keychains 417')
    preview(models, os.path.join(OUT, 'preview_all_12.png'))
    print('done ->', OUT)


if __name__ == '__main__':
    main()
