#!/usr/bin/env python3
"""Packs the STL as a Bambu Studio project (P1S, one plate) with the print settings already chosen.
usage: python make_3mf.py output/cup_dispenser.stl output/cup_dispenser_bambu.3mf"""
import json, os, sys, zipfile
import numpy as np, trimesh

SETTINGS = {                       # solid 3-wall shell keeps the solid feel; the time is saved in layers and infill
    "layer_height": "0.24",
    "wall_loops": "3",
    "sparse_infill_density": "10%",
    "sparse_infill_pattern": "gyroid",
    "top_shell_layers": "5",
    "bottom_shell_layers": "4",
    "enable_support": "0",
}
src, dst = sys.argv[1:3]
NAME = "cup_dispenser"
m = trimesh.load(src); m.merge_vertices()
b = m.bounds
v = m.vertices - [b[:, 0].mean() - 128, b[:, 1].mean() - 128, b[0, 2]]          # middle of the 256 mm plate
model = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
         'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">',
         ' <metadata name="BambuStudio:3mfVersion">1</metadata>',
         ' <metadata name="Application">BambuStudio-01.09.00.00</metadata>',
         ' <metadata name="Title">Double cup dispenser</metadata>',
         f' <resources>\n  <object id="2" name="{NAME}" type="model">\n   <mesh>\n    <vertices>']
model += ['<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(p) for p in v]
model += ["    </vertices>\n    <triangles>"]
model += ['<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t) for t in m.faces]
model += ['    </triangles>\n   </mesh>\n  </object>\n </resources>\n <build>',
          '  <item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 0" printable="1"/>\n </build>\n</model>']
meta = lambda k, val, ind: f'{" " * ind}<metadata key="{k}" value="{val}"/>'
cfg = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>", '  <object id="2">', meta("name", NAME, 4), meta("extruder", 1, 4)]
cfg += [meta(k, x, 4) for k, x in SETTINGS.items()]
cfg += ['    <part id="1" subtype="normal_part">', meta("name", NAME, 6), meta("extruder", 1, 6), "    </part>", "  </object>",
        "  <plate>", meta("plater_id", 1, 4), meta("plater_name", "Cup dispenser", 4), meta("locked", "false", 4), "    <model_instance>",
        meta("object_id", 2, 6), meta("instance_id", 0, 6), meta("identify_id", 102, 6), "    </model_instance>", "  </plate>", "</config>"]
proj = {"printer_model": "Bambu Lab P1S", "printer_settings_id": "Bambu Lab P1S 0.4 nozzle", "nozzle_diameter": ["0.4"],
        "filament_colour": ["#1A1A1A"], "filament_type": ["PLA"], "filament_settings_id": ["Bambu PLA Basic"],
        **SETTINGS, "different_settings_to_system": [""] * 3}
ct = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
      '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
      '<Default Extension="config" ContentType="text/xml"/></Types>')
rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    z.writestr("[Content_Types].xml", ct); z.writestr("_rels/.rels", rels)
    z.writestr("3D/3dmodel.model", "\n".join(model))
    z.writestr("Metadata/model_settings.config", "\n".join(cfg))
    z.writestr("Metadata/project_settings.config", json.dumps(proj, indent=1))
print(dst, "%.1f MB" % (os.path.getsize(dst) / 1e6))
