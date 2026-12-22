#!/usr/bin/env python3
"""Builds the Bambu Studio projects from stl/ with the official Bambu Studio command line (no GUI needed).

  python make_plates.py --studio "C:\\Program Files\\Bambu Studio\\bambu-studio.exe" [--no-slice]

Output: plates/devil-fruit-towel-rack.3mf (all plates), plates/single/*.3mf, plates/slice_report.json
"""
import argparse, json, os, re, shutil, struct, subprocess, sys, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--studio", required=True, help="path of the bambu-studio executable")
ap.add_argument("--resources", help="Bambu Studio 'resources' folder (default: next to the executable)")
ap.add_argument("--printer", default="Bambu Lab P1S 0.4 nozzle")
ap.add_argument("--process", default="0.20mm Standard @BBL X1C")
ap.add_argument("--filament", default="Generic PLA")
ap.add_argument("--work", help="scratch folder"); ap.add_argument("--work-alias", help="how the studio process sees --work (chroot/containers)")
ap.add_argument("--no-slice", action="store_true")
A = ap.parse_args()
RES = A.resources or next(p for p in (os.path.join(os.path.dirname(A.studio), "resources"), os.path.join(os.path.dirname(A.studio), "..", "resources")) if os.path.isdir(p))
WORK = A.work or tempfile.mkdtemp(prefix="rack_"); os.makedirs(WORK, exist_ok=True); ALIAS = A.work_alias or WORK
seen = lambda f: (ALIAS.rstrip("/\\") + ("\\" if "\\" in ALIAS else "/") + f)

# ---- settings ---------------------------------------------------------------
LOAD = {"wall_loops": "4", "sparse_infill_density": "40%", "sparse_infill_pattern": "gyroid"}
LIGHT = {"wall_loops": "4", "sparse_infill_density": "15%", "sparse_infill_pattern": "gyroid"}
FRUIT = dict(LIGHT, layer_height="0.16", enable_support="0")
STEM = dict(LIGHT, brim_type="outer_only", brim_width="4", enable_support="0")
HOOK = dict(LOAD, layer_height="0.16", wall_loops="6", brim_type="outer_only", brim_width="3", enable_support="0")
BLACK, GREEN, TEAL = "#161618", "#4E9A4B", "#178F86"
F = [("1_purple", "#6B4FC0"), ("2_orange", "#FF7A12"), ("3_red", "#C81E26"), ("4_darkpurple", "#2E1F3D")]
COLORS = [BLACK] + [c for _, c in F] + [GREEN, TEAL]
CORE = [-17, 17, -28.4, 13, 0, 28]                    # 40 % gyroid block inside each fruit: rail slot + hook pocket
# plate = (file name, colour index, [(part, x, y, params, [(helper box, subtype, params)])])   x,y = position of the STL origin on the bed
PLATE = dict(LOAD, enable_support="0", brim_type="no_brim")
P = [("1_backplate_left_black", 1, [("backplate_left", 221, 128, PLATE, [])]), ("2_backplate_right_black", 1, [("backplate_right", 28, 128, PLATE, [])])]
for i, (n, _) in enumerate(F):
    P.append((f"{i + 3}_fruit_hook_{n}", i + 2, [("fruit_" + n, 90, 130, FRUIT, [(CORE, "modifier_part", LOAD)]), ("hook_" + n, 145, 160, HOOK, [])]))
P.append(("7_stems_green", 6, [("stem_1_purple", 80, 140, STEM, []), ("stem_3_red", 130, 140, STEM, []), ("stem_4_darkpurple", 180, 140, STEM, [])]))
P.append(("8_stem_teal", 7, [("stem_2_orange", 128, 128, STEM, [])]))

# ---- helpers ----------------------------------------------------------------
def box_stl(path, b):
    x0, x1, y0, y1, z0, z1 = b; v = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    q = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    t = [(a, b_, c) for a, b_, c, d in q] + [(a, c, d) for a, b_, c, d in q]
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(t)))
        for tri in t: f.write(struct.pack("<3f", 0, 0, 0) + b"".join(struct.pack("<3f", *v[i]) for i in tri) + b"\0\0")

def flat(kind, name):
    """resolve 'inherits' and 'include' of a system profile"""
    d = json.load(open(os.path.join(RES, "profiles", "BBL", kind, name + ".json"), encoding="utf-8")); out = {}
    if d.get("inherits"): out.update(flat(kind, d["inherits"]))
    for i in d.get("include", []): out.update({k: v for k, v in flat(kind, i).items() if k not in ("name", "type", "from", "instantiation")})
    out.update({k: v for k, v in d.items() if k not in ("inherits", "include")}); return out

def cfg(kind, name, extra, fname):
    d = flat(kind, name); d.update(extra); json.dump(d, open(os.path.join(WORK, fname), "w"), indent=1); return seen(fname)

def run(*a):
    r = subprocess.run([A.studio, "--debug", "2", *a], capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(f"bambu-studio failed: {r.returncode}")
    return r.stdout + r.stderr

def fix_names(src, dst, names):
    """the CLI calls merged objects 'assemble_N'; give them the part names"""
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zo:
        for it in zi.infolist():
            b = zi.read(it)
            if it.filename.endswith((".config", ".model")) and b"assemble_" in b:
                b = re.sub(rb'"assemble_(\d+)"', lambda m: b'"' + names[int(m[1])].encode() + b'"', b)
            zo.writestr(it, b)

machine = cfg("machine", A.printer, {}, "machine.json")
process = cfg("process", A.process, dict(name="Devil fruit rack 0.20mm", inherits=A.process, **{"from": "User"}, **LOAD, enable_prime_tower="0", curr_bed_type="Textured PEI Plate"), "process.json")

def build(plates, out):
    cols = sorted({p[1] for p in plates}); idx = {c: i + 1 for i, c in enumerate(cols)}; names = {}; lst = []; n = 0
    fil = [cfg("filament", A.filament, dict(filament_colour=[COLORS[c - 1]], default_filament_colour=[COLORS[c - 1]]), f"filament_{c}.json") for c in cols]
    for name, c, parts in plates:
        objs, asm = [], []
        for part, x, y, prm, helpers in parts:
            n += 1; names[n] = part; shutil.copy(os.path.join(HERE, "stl", part + ".stl"), os.path.join(WORK, part + ".stl"))
            ent = lambda f, sub, pr: dict(path=seen(f), count=1, filaments=[idx[c]], assemble_index=[n], pos_x=[x], pos_y=[y], pos_z=[0.0], subtype=sub, print_params=pr)
            objs.append(ent(part + ".stl", "normal_part", {}))
            for k, (b, sub, pr) in enumerate(helpers):
                f = f"{'infill40' if sub == 'modifier_part' else 'support'}_{part}_{k}.stl"; box_stl(os.path.join(WORK, f), b); objs.append(ent(f, sub, pr))
            asm.append(dict(assemble_index=n, print_params=dict(prm, extruder=str(idx[c]))))
        lst.append(dict(plate_name=name, need_arrange=False, plate_params={}, objects=objs, assembled_params=asm))
    json.dump(dict(plates=lst), open(os.path.join(WORK, "list.json"), "w"), indent=1)
    run("--load-settings", machine + ";" + process, "--load-filaments", ";".join(fil), "--load-assemble-list", seen("list.json"), "--export-3mf", seen("raw.3mf"))
    os.makedirs(os.path.dirname(out), exist_ok=True); fix_names(os.path.join(WORK, "raw.3mf"), out, names)

def slice_info(path):
    """slice every plate with Bambu Studio and read time / weight / warnings back"""
    b = os.path.basename(path)[:-4]; shutil.copy(path, os.path.join(WORK, "in_" + b + ".3mf"))
    run("--slice", "0", "--export-3mf", seen("sliced_" + b + ".3mf"), seen("in_" + b + ".3mf"))
    z = zipfile.ZipFile(os.path.join(WORK, "sliced_" + b + ".3mf")); x = z.read("Metadata/slice_info.config").decode(); r = []
    for p in re.findall(r"<plate>.*?</plate>", x, re.S):
        m = dict(re.findall(r'<metadata key="(\w+)" value="([^"]*)"', p)); w = re.findall(r"<warning [^>]*>", p)
        fl = re.findall(r'<filament [^>]*used_m="([\d.]+)" used_g="([\d.]+)"', p)
        if len(fl) != 1: sys.exit(f"{b} plate {m['index']}: {len(fl)} filaments on a single-colour plate")
        r.append(dict(index=int(m["index"]), minutes=round(int(m["prediction"]) / 60), grams=float(m["weight"]), color=re.search(r'<filament [^>]*color="([^"]*)"', p)[1], meters=sum(float(a) for a, _ in fl), support_used=m.get("support_used"), warnings=w))
    return r

out = os.path.join(HERE, "plates"); master = os.path.join(out, "devil-fruit-towel-rack.3mf")
single = lambda p: os.path.join(out, "single", p[0] + ".3mf")
build(P, master)
for p in P: build([p], single(p))
print("master", os.path.getsize(master) // 1000, "KB")
if not A.no_slice:
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(slice_info, [master] + [single(p) for p in P]))
    rep = {"printer": A.printer, "process": A.process, "filament": A.filament, "plates": [dict(name=p[0], **s) for p, s in zip(P, res[0])],
           "single": [dict(name=p[0], minutes=r[0]["minutes"], grams=r[0]["grams"], warnings=r[0]["warnings"]) for p, r in zip(P, res[1:])]}
    for a, b in zip(rep["plates"], rep["single"]): print(a, "| single file:", b["minutes"], b["grams"], b["warnings"])
    print("total h", round(sum(r["minutes"] for r in rep["plates"]) / 60, 1), "g", round(sum(r["grams"] for r in rep["plates"])))
    json.dump(rep, open(os.path.join(out, "slice_report.json"), "w"), indent=1)
