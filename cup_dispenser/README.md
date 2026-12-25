# Double cup dispenser, swirl-fruit relief + straw-hat skull badge

| file | relief | use |
|---|---|---|
| `output/double_cup_dispenser_onepiece.stl` | up to 1.6 mm | the written spec |
| `output/double_cup_dispenser_onepiece_deep_relief.stl` | up to 3.6 mm | closer to the reference picture |

Both: 212 x 110 x 200 mm, bore 84 mm, wall 3.5 mm, one closed body, prints upright without supports.

Checked: closed manifold mesh; practically nothing overhangs more than 50 degrees from vertical (< 2 mm2); sliced in
PrusaSlicer 2.7.2 on a 220 x 220 bed (0.2 mm, 3 walls, 15 % gyroid, no supports, density 1.31, generic speeds):
483 g / 16 h (spec), 507 g / 18 h (deep). **Not test printed, not opened in Bambu Studio.**

Cup fit: the rim should be 1.5-4 mm smaller than the bore. 8 oz single wall is about 79-80 mm (fits); 180 ml paper cups are
about 70 mm (loose, the stack leans); 8 oz double wall is about 89 mm (does not fit). Other size: `--inner 74`.

    pip install numpy trimesh manifold3d numba pillow
    python generate.py [--relief 1.6] [--inner 84] [--name NAME]
    python check.py output/NAME.stl
    python render.py output/NAME.stl out.png --az=-28
