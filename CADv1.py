import cadquery as cq
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

print("=" * 60)
print("CadQuery Test Script")
print("=" * 60)
print(f"CadQuery Version: {cq.__version__}")
print(f"Output Directory: {OUTPUT_DIR}")
print()

# simple box
print("1. Creating simple rectangular box...")
box = cq.Workplane("XY").box(30, 20, 10)
print(f"   Box volume: {box.val().Volume():.2f} cubic mm")

# plate with hole
print("2. Creating plate with center hole...")
length = 80.0
height = 60.0
thickness = 10.0
center_hole_dia = 22.0

plate_with_hole = (
    cq.Workplane("XY")
    .box(length, height, thickness)
    .faces(">Z")
    .workplane()
    .hole(center_hole_dia)
)
print(f"   Plate volume: {plate_with_hole.val().Volume():.2f} cubic mm")

# extruded prismatic
print("3. Creating extruded prismatic solid...")
prismatic = (
    cq.Workplane("front")
    .circle(15.0)
    .rect(5.0, 8.0)
    .extrude(10.0)
)
print(f"   Prismatic volume: {prismatic.val().Volume():.2f} cubic mm")

# profile with arcs
print("4. Creating profile with lines and arcs...")
arc_profile = (
    cq.Workplane("front")
    .lineTo(20.0, 0)
    .lineTo(20.0, 10.0)
    .threePointArc((10.0, 15.0), (0.0, 10.0))
    .close()
    .extrude(5.0)
)
print(f"   Arc profile volume: {arc_profile.val().Volume():.2f} cubic mm")

# shell
print("5. Creating hollow shell...")
hollow_box = (
    cq.Workplane("front")
    .box(30, 30, 30)
    .faces("+Z")
    .shell(2.0)
)
print(f"   Hollow box volume: {hollow_box.val().Volume():.2f} cubic mm")

# loft
print("6. Creating lofted transition...")
lofted = (
    cq.Workplane("front")
    .box(40.0, 40.0, 5.0)
    .faces(">Z")
    .circle(15.0)
    .workplane(offset=30.0)
    .rect(10.0, 10.0)
    .loft(combine=True)
)
print(f"   Lofted volume: {lofted.val().Volume():.2f} cubic mm")

# bearing pillow block
print("7. Creating parametric bearing pillow block...")

block_height = 60.0
block_width = 80.0
block_thickness = 10.0
bearing_diameter = 22.0
screw_padding = 12.0
fillet_radius = 2.0

pillow_block = (
    cq.Workplane("XY")
    .box(block_height, block_width, block_thickness)
    .faces(">Z")
    .workplane()
    .hole(bearing_diameter)
    .faces(">Z")
    .workplane()
    .rect(block_height - screw_padding, block_width - screw_padding, forConstruction=True)
    .vertices()
    .cboreHole(2.4, 4.4, 2.1)
    .edges("|Z")
    .fillet(fillet_radius)
)
print(f"   Pillow block volume: {pillow_block.val().Volume():.2f} cubic mm")

# hex pattern plate
print("8. Creating hexagonal pattern plate...")
hex_plate = (
    cq.Workplane("XY")
    .box(100, 80, 5)
    .faces(">Z")
    .workplane()
    .rarray(20, 17.32, 4, 4)
    .polygon(6, 8)
    .cutThruAll()
)
print(f"   Hex plate volume: {hex_plate.val().Volume():.2f} cubic mm")

# gear shape
print("9. Creating gear-like shape...")
gear_like = (
    cq.Workplane("XY")
    .circle(40)
    .circle(10)
    .extrude(8)
    .faces(">Z")
    .workplane()
    .polarArray(25, 0, 360, 6)
    .hole(8)
)
print(f"   Gear-like volume: {gear_like.val().Volume():.2f} cubic mm")

# bracket
print("10. Creating complex bracket...")
bracket = (
    cq.Workplane("XY")
    .box(50, 30, 5)
    .faces(">Y")
    .workplane()
    .transformed(offset=(0, 2.5, 15))
    .box(50, 5, 25, centered=(True, True, False))
    .faces(">Z")
    .workplane()
    .pushPoints([(15, 0), (-15, 0)])
    .hole(4)
)
print(f"   Bracket volume: {bracket.val().Volume():.2f} cubic mm")

print()
print("=" * 60)
print("Exporting files...")
print("=" * 60)

step_path = os.path.join(OUTPUT_DIR, "pillow_block.step")
cq.exporters.export(pillow_block, step_path)
print(f"✓ Exported: {step_path}")

stl_path = os.path.join(OUTPUT_DIR, "pillow_block.stl")
cq.exporters.export(pillow_block, stl_path)
print(f"✓ Exported: {stl_path}")

dxf_path = os.path.join(OUTPUT_DIR, "pillow_block_section.dxf")
cq.exporters.export(pillow_block.section(), dxf_path)
print(f"✓ Exported: {dxf_path}")

hex_stl_path = os.path.join(OUTPUT_DIR, "hex_plate.stl")
cq.exporters.export(hex_plate, hex_stl_path)
print(f"✓ Exported: {hex_stl_path}")

print()
print("=" * 60)
print("All tests completed successfully!")
print("=" * 60)
print()
print("Next steps:")
print("  - View .step files in any CAD software (FreeCAD, Fusion360, etc.)")
print("  - Print .stl files on a 3D printer")
print("  - Use .dxf files for laser cutting")
print()
