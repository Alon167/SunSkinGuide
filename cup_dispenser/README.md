# Double cup dispenser, swirl-fruit relief + straw-hat skull badge

Print `output/cup_dispenser.stl` (one part, upright, no supports). 212 x 110 x 200 mm, bore 84 mm, wall 3.5 mm.

Both towers are the same and take cups with a rim of 68-82 mm. A stepped seat in the floor centres the bottom cup:

| cup | rim / bottom mm | sits on step |
|---|---|---|
| plastic 180-200 ml, paper 180 ml | 68-70 / 45 | lowest |
| paper 7 oz | 73 / 51-53 | middle |
| paper 8 oz (single wall) | 79-83 / 55-57 | upper |
| 12 oz and other 90 mm rims | 90 / 60 | does not fit |

Quick test: lay a bank card (85.6 mm) across the cup. It must stick out on both sides.

Checked with virtual cups (`fit.py`), mesh check (`check.py`) and PrusaSlicer 2.7.2 on a 220 x 220 bed
(0.2 mm, 3 walls, 15 % gyroid, no supports, generic speeds): 509 g, about 18 h.
**Not test printed, not opened in Bambu Studio.** Cup sizes come from supplier listings, not from measured cups.

    pip install numpy trimesh manifold3d numba pillow
    python generate.py [--relief 3.6] [--inner 84]      # --relief 1.6 = flatter decoration
    python fit.py output/cup_dispenser.stl
    python render.py output/cup_dispenser.stl out.png --az=-28
