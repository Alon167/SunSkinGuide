# Double cup dispenser, swirl-fruit relief + straw-hat skull badge

Print `output/cup_dispenser_bambu.3mf` in Bambu Studio (settings included), or `output/cup_dispenser.stl` in any slicer. One part, upright, no supports. 212 x 110 x 200 mm, bore 84 mm, wall 3.5 mm.

Both towers are the same and take cups with a rim of 68-82 mm. A stepped seat in the floor centres the bottom cup:

| cup | rim / bottom mm | sits on step |
|---|---|---|
| plastic 180-200 ml, paper 180 ml | 68-70 / 45 | lowest |
| paper 7 oz | 73 / 51-53 | middle |
| paper 8 oz (single wall) | 79-83 / 55-57 | upper |
| 12 oz and other 90 mm rims | 90 / 60 | does not fit |

Quick test: lay a bank card (85.6 mm) across the cup. It must stick out on both sides.

Settings in the 3MF: 0.24 mm layers, 3 walls, 10 % gyroid. PrusaSlicer 2.7.2 estimates with Bambu-like speeds:

| layer / walls / infill | time | filament |
|---|---|---|
| 0.20 / 3 / 15 % | 14.6 h | 509 g |
| **0.24 / 3 / 10 %** | **11.6 h** | **486 g** |
| 0.28 / 2 / 10 % | 9.6 h | 396 g, hollow walls |

Also checked with virtual cups (`fit.py`) and a mesh check (`check.py`).
**Not test printed, not opened in Bambu Studio.** Cup sizes come from supplier listings, not from measured cups.

    pip install numpy trimesh manifold3d numba pillow
    python generate.py [--relief 3.6] [--inner 84]      # --relief 1.6 = flatter decoration
    python fit.py output/cup_dispenser.stl
    python render.py output/cup_dispenser.stl out.png --az=-28
