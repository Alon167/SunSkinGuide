#!/usr/bin/env python3
"""Two-colour Hebrew keychains -> STL parts, Bambu Studio 3MF, PNG preview.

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
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'

# ---- geometry (mm) ----
W, H = 70.0, 30.0
CORNER_R = 6.0
BASE_T = 3.08          # 0.20 first layer + 18 x 0.16 -> colour change lands exactly on a layer boundary
TEXT_T = 0.80          # 5 layers @ 0.16
EDGE_R = 1.0           # top-edge round-over (bottom stays flat)
HOLE_D = 5.0
HOLE_WALL = 3.5        # material between hole and left edge (spec minimum 2.5)
HOLE_X, HOLE_Y = HOLE_WALL + HOLE_D / 2, H / 2
TEXT_X0, TEXT_X1 = HOLE_X + HOLE_D / 2 + 2.0, W - 3.0
TEXT_Y0, TEXT_Y1 = 2.6, H - 2.6
LINE_GAP = 1.5
MAX_EM = (11.0, 7.0, 6.0)   # name, role, 417
GROW = 0.10                 # stroke thickening for a 0.4 nozzle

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


def line_raw(s):
    x, parts = 0.0, []
    for ch in visual_order(s):
        shp, adv = glyph(ch)
        if shp is not None and not shp.is_empty:
            parts.append(affinity.translate(shp, x, 0))
        x += adv
    return unary_union(parts)


def n_parts(g):
    return len(g.geoms) if isinstance(g, MultiPolygon) else (0 if g.is_empty else 1)


def soften(g):
    """Round inner + outer corners (rounded-font look) and thicken strokes slightly."""
    g = g.buffer(0.25, quad_segs=4).buffer(-0.25, quad_segs=4)
    g = g.buffer(-0.15, quad_segs=4).buffer(0.15 + GROW, quad_segs=4)
    return g.simplify(0.01)


def layout_text(lines):
    raws = [line_raw(s) for s in lines]
    avail_w = TEXT_X1 - TEXT_X0 - 2 * GROW
    ems = []
    for raw, mx in zip(raws, MAX_EM):
        x0, _, x1, _ = raw.bounds
        ems.append(min(mx, avail_w / (x1 - x0)))
    heights = [(r.bounds[3] - r.bounds[1]) * e for r, e in zip(raws, ems)]
    total = sum(heights) + LINE_GAP * (len(lines) - 1)
    avail_h = TEXT_Y1 - TEXT_Y0 - 2 * GROW
    if total > avail_h:  # shrink every line together until the block fits
        k = (avail_h - LINE_GAP * (len(lines) - 1)) / sum(heights)
        ems = [e * k for e in ems]
        heights = [h * k for h in heights]
        total = sum(heights) + LINE_GAP * (len(lines) - 1)
    cx = (TEXT_X0 + TEXT_X1) / 2
    y = (TEXT_Y0 + TEXT_Y1) / 2 + total / 2
    out = []
    for raw, em, h, s in zip(raws, ems, heights, lines):
        g = affinity.scale(raw, em, em, origin=(0, 0))
        x0, y0, x1, y1 = g.bounds
        g = affinity.translate(g, cx - (x0 + x1) / 2, y - y1)
        pieces = [soften(p) for p in (g.geoms if isinstance(g, MultiPolygon) else [g])]  # per piece: no bridging
        soft = unary_union(pieces)
        if any(n_parts(p) != 1 for p in pieces) or n_parts(soft) != n_parts(g):
            raise SystemExit(f'softening changed glyph pieces in {s!r}: {n_parts(g)} -> {n_parts(soft)}')
        out.append(soft)
        y -= h + LINE_GAP
    return unary_union(out), ems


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

    def arrays(self):
        return np.vstack(self.v), np.vstack(self.f).astype(np.int64)


def rrect(inset, n=12):
    r = CORNER_R - inset
    pts = []
    for cx, cy, a0 in ((W - CORNER_R, H - CORNER_R, 0), (CORNER_R, H - CORNER_R, 90),
                       (CORNER_R, CORNER_R, 180), (W - CORNER_R, CORNER_R, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)  # CCW


def base_shape():
    hole = Polygon(np.c_[HOLE_X + HOLE_D / 2 * np.cos(np.linspace(0, 2 * np.pi, 48, endpoint=False)),
                         HOLE_Y + HOLE_D / 2 * np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))])
    return Polygon(rrect(0)).difference(hole), hole


def base_mesh():
    m = Mesh()
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    hole = np.c_[HOLE_X + HOLE_D / 2 * np.cos(a), HOLE_Y + HOLE_D / 2 * np.sin(a)][::-1]  # CW
    rings = [(rrect(0), 0.0), (rrect(0), BASE_T - EDGE_R)]
    rings += [(rrect(EDGE_R * (1 - math.cos(t))), BASE_T - EDGE_R + EDGE_R * math.sin(t))
              for t in np.linspace(0, math.pi / 2, 7)[1:]]
    idx = [m.verts(xy, z) for xy, z in rings]
    for lo, hi in zip(idx, idx[1:]):
        m.wall(lo, hi)
    hb, ht = m.verts(hole, 0.0), m.verts(hole, BASE_T)
    m.wall(hb, ht)
    m.cap([idx[0], hb], [rings[0][0], hole], top=False)
    m.cap([idx[-1], ht], [rings[-1][0], hole], top=True)
    return m.arrays()


def text_mesh(geom):
    m = Mesh()
    polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    for p in polys:
        p = orient(p, 1.0)  # exterior CCW, holes CW
        rings = [np.array(p.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in p.interiors]
        lo = [m.verts(r, BASE_T) for r in rings]
        hi = [m.verts(r, BASE_T + TEXT_T) for r in rings]
        m.cap(lo, rings, top=False)
        m.cap(hi, rings, top=True)
        for a, b in zip(lo, hi):
            m.wall(a, b)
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


def grid(n, cols, gap=8.0, bed=256.0):
    rows = math.ceil(n / cols)
    w, h = cols * W + (cols - 1) * gap, rows * H + (rows - 1) * gap
    return [(bed / 2 - w / 2 + (i % cols) * (W + gap) + W / 2,
             bed / 2 + h / 2 - (i // cols) * (H + gap) - H / 2) for i in range(n)]


# ---------------------------------------------------------------- preview
def preview(models, path, s=10):
    tw, th, lab, pad = int(W * s), int(H * s), 70, 30
    cols, rows = 3, math.ceil(len(models) / 3)
    img = Image.new('RGB', (cols * (tw + pad) + pad, rows * (th + lab + pad) + pad + 50), 'white')
    d = ImageDraw.Draw(img)
    f_lab = ImageFont.truetype(FONT, 26)
    f_num = ImageFont.truetype(FONT, 22)
    d.text((pad, 12), 'Keychains 417 - top view of the actual print geometry', font=f_num, fill='black')
    base_poly, hole = base_shape()

    def pts(coords, ox, oy):
        return [(ox + x * s, oy + (H - y) * s) for x, y in coords]

    for i, (stem, name, role, _, (cb, ct), text) in enumerate(models):
        ox = pad + (i % cols) * (tw + pad)
        oy = pad + 50 + (i // cols) * (th + lab + pad)
        d.polygon(pts(base_poly.exterior.coords, ox, oy), fill=cb)
        d.polygon(pts(hole.exterior.coords, ox, oy), fill='white')
        for p in (text.geoms if isinstance(text, MultiPolygon) else [text]):
            d.polygon(pts(p.exterior.coords, ox, oy), fill=ct)
            for r in p.interiors:
                d.polygon(pts(r.coords, ox, oy), fill=cb)
        d.text((ox, oy + th + 8), f'#{int(stem[:2])}', font=f_num, fill='gray')
        d.text((ox + tw, oy + th + 8), f'{name}  |  {role}', font=f_lab, fill='black', anchor='ra', direction='rtl')
    img.save(path)


# ---------------------------------------------------------------- main
def main():
    only = int(sys.argv[sys.argv.index('--only') + 1]) if '--only' in sys.argv else None
    for sub in ('STL', '3MF'):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    bV, bF = base_mesh()
    print('base:')
    validate(bV, bF, 'base')
    centre = np.array([W / 2, H / 2, 0])
    models = []
    for n, (stem, name, role, l3, cols) in enumerate(KEYCHAINS, 1):
        if only and n != only:
            continue
        text, ems = layout_text([name, role, l3])
        tV, tF = text_mesh(text)
        print(f'{stem}: em name/role/417 = {ems[0]:.2f}/{ems[1]:.2f}/{ems[2]:.2f} mm')
        validate(tV, tF, 'text')
        x0, y0, x1, y1 = text.bounds
        assert TEXT_X0 - GROW - 1e-6 <= x0 and x1 <= TEXT_X1 + GROW + 1e-6 and y0 >= TEXT_Y0 - GROW - 1e-6 and y1 <= TEXT_Y1 + GROW + 1e-6, text.bounds
        write_stl(os.path.join(OUT, 'STL', f'{stem}_base.stl'), bV, bF)
        write_stl(os.path.join(OUT, 'STL', f'{stem}_text.stl'), tV, tF)
        parts = [(f'base {cols[0]}', bV - centre, bF, 1), (f'text {cols[1]}', tV - centre, tF, 2)]
        write_3mf(os.path.join(OUT, '3MF', f'{stem}.3mf'), [(f'{n:02d} {name}', parts, (128, 128))], name)
        models.append((stem, name, role, l3, cols, text, n, parts))
    if only:
        return
    pink = [m for m in models if m[4] == PINK]
    blue = [m for m in models if m[4] == BLUE]
    for fname, group, cols_n in (('PLATE_1_Pink_x10.3mf', pink, 2), ('PLATE_2_Blue_x2.3mf', blue, 1)):
        objs = [(f'{m[6]:02d} {m[1]}', m[7], pos) for m, pos in zip(group, grid(len(group), cols_n))]
        write_3mf(os.path.join(OUT, fname), objs, fname[:-4])
    # all 12 on one plate: pink = filaments 1/2, blue = filaments 3/4
    objs = []
    for m, pos in zip(models, grid(len(models), 3)):
        off = 0 if m[4] == PINK else 2
        parts = [(p[0], p[1], p[2], p[3] + off) for p in m[7]]
        objs.append((f'{m[6]:02d} {m[1]}', parts, pos))
    write_3mf(os.path.join(OUT, 'ALL_12_one_plate_4_colours.3mf'), objs, 'Keychains 417')
    preview([m[:6] for m in models], os.path.join(OUT, 'preview_all_12.png'))
    print('done ->', OUT)


if __name__ == '__main__':
    main()
