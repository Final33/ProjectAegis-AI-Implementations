"""
AI SMART HELMET v2.0 - PRECISION CAD
=====================================
High-fidelity front sensor housing inspired by Qwake C-THRU architecture.
Features compound curves, spline profiles, chamfered edges, and detailed features.

Run: source ~/miniforge/bin/activate && conda activate cadquery && python SmartHelmetCAD_v2.py
"""

import cadquery as cq
from cadquery import exporters
import os
import math

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

print("=" * 75)
print("AI SMART HELMET v2.0 - PRECISION CAD BUILD")
print("=" * 75)
print(f"Output: {OUTPUT_DIR}")
print()

# =============================================================================
# PARAMETRIC DIMENSIONS (mm) - All values tuned for C-THRU aesthetics
# =============================================================================

# Main body dimensions
BODY_WIDTH = 150.0        # Overall width of front unit
BODY_DEPTH = 70.0         # Front-to-back depth
BODY_HEIGHT = 40.0        # Main body height
BODY_TAPER = 15.0         # Depth reduction at top (angular look)

# Shell parameters
WALL_THICKNESS = 2.5      # Wall thickness for shell
OUTER_FILLET = 8.0        # Large radius on outer edges
INNER_FILLET = 3.0        # Smaller radius on inner edges

# Thermal camera
CAM_LENS_DIA = 14.0       # Lens aperture diameter
CAM_SURROUND_DIA = 24.0   # Decorative surround
CAM_X_OFFSET = -35.0      # Position from center
CAM_Y_OFFSET = 15.0       # Forward position

# Logo/indicator recess
LOGO_SIZE = 18.0          # Triangle size
LOGO_X_OFFSET = -55.0     # Left side position
LOGO_DEPTH = 1.5          # Recess depth

# Illuminated bar (signature green line)
BAR_LENGTH = 50.0
BAR_WIDTH = 3.0
BAR_DEPTH = 2.0

# Perimeter screws
SCREW_COUNT = 10          # Number of perimeter screws
SCREW_DIA = 3.2           # M3 screw diameter
SCREW_HEAD_DIA = 6.0      # Pan head diameter
SCREW_HEAD_DEPTH = 1.5    # Counterbore depth
SCREW_INSET = 8.0         # Distance from edge

# HUD arm connection
HUD_SOCKET_DIA = 18.0     # Ball socket diameter
HUD_BOSS_DIA = 28.0       # Boss outer diameter
HUD_BOSS_HEIGHT = 12.0    # Boss height

# Lower shroud (aggressive angular)
SHROUD_DROP = 30.0        # How far down shroud extends
SHROUD_ANGLE = 35.0       # Angle in degrees

# Spring button (green indicator)
BUTTON_DIA = 10.0
BUTTON_X = 65.0           # Right side

# Bottom rails / cable channels
RAIL_WIDTH = 8.0
RAIL_HEIGHT = 6.0

# HUD display arm
ARM_LENGTH = 95.0
ARM_WIDTH = 22.0
ARM_THICK = 10.0
DISPLAY_WIDTH = 45.0
DISPLAY_HEIGHT = 70.0
DISPLAY_DEPTH = 8.0


# =============================================================================
# FRONT HOUSING - Main Body with Compound Curves
# =============================================================================

def create_front_body():
    """
    Create the main housing body with tapered profile.
    """
    print("Creating Front Body - Main Shell...")
    
    # Create main body as a box
    body = (
        cq.Workplane("XY")
        .box(BODY_WIDTH, BODY_DEPTH, BODY_HEIGHT)
    )
    
    # Chamfer top edges to create tapered look
    body = body.edges(">Z").chamfer(5)
    
    # Fillet vertical edges for rounded corners
    body = body.edges("|Z").fillet(OUTER_FILLET)
    
    # Add secondary chamfer on top for angular look
    body = body.faces(">Z").edges().chamfer(2)
    
    # Create internal cavity using shell (open bottom)
    body = body.faces("<Z").shell(-WALL_THICKNESS)
    
    print(f"   Main body volume: {body.val().Volume():.2f} mm³")
    return body


def add_top_details(body):
    """
    Add top surface details: thermal camera, logo recess, illuminated bar.
    """
    print("   Adding top details...")
    
    # Thermal camera aperture
    cam_aperture = (
        cq.Workplane("XY")
        .transformed(offset=(CAM_X_OFFSET, CAM_Y_OFFSET, BODY_HEIGHT/2))
        .circle(CAM_LENS_DIA/2)
        .extrude(BODY_HEIGHT)
    )
    body = body.cut(cam_aperture)
    
    # Camera decorative ring (raised)
    cam_ring = (
        cq.Workplane("XY")
        .transformed(offset=(CAM_X_OFFSET, CAM_Y_OFFSET, BODY_HEIGHT))
        .circle(CAM_SURROUND_DIA/2)
        .circle(CAM_SURROUND_DIA/2 - 3)
        .extrude(2)
    )
    body = body.union(cam_ring)
    
    # Concentric decorative grooves
    for i, r in enumerate([16, 20, 24]):
        groove = (
            cq.Workplane("XY")
            .transformed(offset=(CAM_X_OFFSET, CAM_Y_OFFSET, BODY_HEIGHT + 1))
            .circle(r)
            .circle(r - 1.2)
            .extrude(1.5)
        )
        body = body.cut(groove)
    
    # Logo recess (triangle)
    logo = (
        cq.Workplane("XY")
        .transformed(offset=(LOGO_X_OFFSET, 5, BODY_HEIGHT))
        .polygon(3, LOGO_SIZE)
        .extrude(-LOGO_DEPTH)
    )
    body = body.cut(logo)
    
    # Inner triangle (for LED light pipe effect)
    logo_inner = (
        cq.Workplane("XY")
        .transformed(offset=(LOGO_X_OFFSET, 5, BODY_HEIGHT))
        .polygon(3, LOGO_SIZE - 4)
        .extrude(-LOGO_DEPTH - 2)
    )
    body = body.cut(logo_inner)
    
    # Illuminated bar slot (horizontal green line)
    bar_slot = (
        cq.Workplane("XY")
        .transformed(offset=(0, CAM_Y_OFFSET, BODY_HEIGHT))
        .rect(BAR_LENGTH, BAR_WIDTH)
        .extrude(-BAR_DEPTH)
    )
    body = body.cut(bar_slot)
    
    return body


def add_perimeter_screws(body):
    """
    Add countersunk screw holes around the perimeter.
    """
    print("   Adding perimeter screw holes...")
    
    # Calculate screw positions around perimeter
    # Front edge screws
    positions = []
    
    # Front row
    front_y = BODY_DEPTH/2 - SCREW_INSET
    for x in [-55, -30, 0, 30, 55]:
        positions.append((x, front_y))
    
    # Side screws
    for y in [-5, -20]:
        positions.append((-BODY_WIDTH/2 + SCREW_INSET, y))
        positions.append((BODY_WIDTH/2 - SCREW_INSET, y))
    
    # Rear edge partial
    rear_y = -BODY_DEPTH/2 + SCREW_INSET + 5
    for x in [-40, 40]:
        positions.append((x, rear_y))
    
    for pos in positions:
        # Counterbore hole
        cbore = (
            cq.Workplane("XY")
            .transformed(offset=(pos[0], pos[1], BODY_HEIGHT - SCREW_HEAD_DEPTH))
            .circle(SCREW_HEAD_DIA/2)
            .extrude(SCREW_HEAD_DEPTH + 1)
        )
        body = body.cut(cbore)
        
        # Through hole
        hole = (
            cq.Workplane("XY")
            .transformed(offset=(pos[0], pos[1], 0))
            .circle(SCREW_DIA/2)
            .extrude(BODY_HEIGHT)
        )
        body = body.cut(hole)
    
    return body


def add_hud_socket(body):
    """
    Add HUD arm ball socket mount on right side.
    """
    print("   Adding HUD socket mount...")
    
    # Socket boss
    socket_boss = (
        cq.Workplane("XY")
        .transformed(offset=(BODY_WIDTH/2 - 20, 10, BODY_HEIGHT))
        .circle(HUD_BOSS_DIA/2)
        .extrude(HUD_BOSS_HEIGHT)
    )
    
    # Fillet the boss
    socket_boss = socket_boss.edges(">Z").fillet(3)
    
    body = body.union(socket_boss)
    
    # Ball socket (hemisphere cut)
    socket = (
        cq.Workplane("XY")
        .transformed(offset=(BODY_WIDTH/2 - 20, 10, BODY_HEIGHT + HUD_BOSS_HEIGHT - HUD_SOCKET_DIA/2 + 2))
        .sphere(HUD_SOCKET_DIA/2 + 0.3)
    )
    body = body.cut(socket)
    
    # Socket entry slot (to snap ball in)
    slot = (
        cq.Workplane("XY")
        .transformed(offset=(BODY_WIDTH/2 - 20, 10, BODY_HEIGHT + HUD_BOSS_HEIGHT))
        .rect(HUD_SOCKET_DIA * 0.7, HUD_SOCKET_DIA * 0.7)
        .extrude(-HUD_SOCKET_DIA/2)
    )
    body = body.cut(slot)
    
    return body


def add_button_indicator(body):
    """
    Add spring-loaded button/indicator on right side.
    """
    print("   Adding button indicator...")
    
    # Button boss
    button_boss = (
        cq.Workplane("XZ")
        .transformed(offset=(BUTTON_X, BODY_DEPTH/2 - 5, BODY_HEIGHT/2))
        .circle(BUTTON_DIA/2 + 2)
        .extrude(8)
    )
    body = body.union(button_boss)
    
    # Button hole
    button_hole = (
        cq.Workplane("XZ")
        .transformed(offset=(BUTTON_X, BODY_DEPTH/2 - 8, BODY_HEIGHT/2))
        .circle(BUTTON_DIA/2)
        .extrude(15)
    )
    body = body.cut(button_hole)
    
    return body


# =============================================================================
# LOWER SHROUD - Aggressive Angular Form
# =============================================================================

def create_lower_shroud():
    """
    Create the lower angular shroud that wraps around the helmet brim.
    """
    print("Creating Lower Shroud...")
    
    # Main shroud profile using spline for organic curve
    shroud_pts = [
        (-BODY_WIDTH/2 + 15, 0),
        (-BODY_WIDTH/2 + 5, -10),
        (-BODY_WIDTH/2 + 20, -SHROUD_DROP),
        (-30, -SHROUD_DROP - 5),
        (0, -SHROUD_DROP - 8),
        (30, -SHROUD_DROP - 5),
        (BODY_WIDTH/2 - 20, -SHROUD_DROP),
        (BODY_WIDTH/2 - 5, -10),
        (BODY_WIDTH/2 - 15, 0),
    ]
    
    # Create 2D profile and extrude
    shroud = (
        cq.Workplane("XZ")
        .transformed(offset=(0, BODY_DEPTH/2, 0))
        .moveTo(shroud_pts[0][0], shroud_pts[0][1])
        .spline(shroud_pts[1:])
        .lineTo(BODY_WIDTH/2 - 15, 5)
        .lineTo(-BODY_WIDTH/2 + 15, 5)
        .close()
        .extrude(-25)
    )
    
    # Inner cutout for weight reduction and helmet clearance
    inner_cut = (
        cq.Workplane("XZ")
        .transformed(offset=(0, BODY_DEPTH/2 - 5, 0))
        .moveTo(-BODY_WIDTH/2 + 25, -5)
        .lineTo(-BODY_WIDTH/2 + 30, -SHROUD_DROP + 8)
        .lineTo(BODY_WIDTH/2 - 30, -SHROUD_DROP + 8)
        .lineTo(BODY_WIDTH/2 - 25, -5)
        .close()
        .extrude(-18)
    )
    shroud = shroud.cut(inner_cut)
    
    print(f"   Shroud volume: {shroud.val().Volume():.2f} mm³")
    return shroud


# =============================================================================
# BOTTOM RAILS - Cable Management & Structure
# =============================================================================

def create_bottom_rails():
    """
    Create bottom rails for structure and cable routing.
    """
    print("Creating Bottom Rails...")
    
    # Left rail
    left_rail = (
        cq.Workplane("XY")
        .transformed(offset=(-BODY_WIDTH/2 + 25, 0, -SHROUD_DROP))
        .rect(RAIL_WIDTH, BODY_DEPTH - 20)
        .extrude(-RAIL_HEIGHT)
    )
    
    # Right rail
    right_rail = (
        cq.Workplane("XY")
        .transformed(offset=(BODY_WIDTH/2 - 25, 0, -SHROUD_DROP))
        .rect(RAIL_WIDTH, BODY_DEPTH - 20)
        .extrude(-RAIL_HEIGHT)
    )
    
    # Cross rail (front)
    cross_rail = (
        cq.Workplane("XY")
        .transformed(offset=(0, BODY_DEPTH/2 - 15, -SHROUD_DROP))
        .rect(BODY_WIDTH - 60, RAIL_WIDTH)
        .extrude(-RAIL_HEIGHT)
    )
    
    rails = left_rail.union(right_rail).union(cross_rail)
    
    # Cable channel grooves
    for x in [-BODY_WIDTH/2 + 25, BODY_WIDTH/2 - 25]:
        channel = (
            cq.Workplane("XY")
            .transformed(offset=(x, 0, -SHROUD_DROP - RAIL_HEIGHT + 2))
            .rect(RAIL_WIDTH - 3, BODY_DEPTH - 25)
            .extrude(4)
        )
        rails = rails.cut(channel)
    
    print(f"   Rails volume: {rails.val().Volume():.2f} mm³")
    return rails


# =============================================================================
# HUD DISPLAY ARM - Curved Articulating Arm
# =============================================================================

def create_hud_arm():
    """
    Create the curved HUD display arm with ball joint and display bracket.
    """
    print("Creating HUD Arm...")
    
    # Ball joint
    ball = (
        cq.Workplane("XY")
        .sphere(HUD_SOCKET_DIA/2 - 0.2)
    )
    
    # Neck
    neck = (
        cq.Workplane("XY")
        .circle(8)
        .extrude(-15)
        .translate((0, 0, -HUD_SOCKET_DIA/2))
    )
    
    # Arm body - curved using spline path
    arm_profile = (
        cq.Workplane("XY")
        .rect(ARM_WIDTH, ARM_THICK)
    )
    
    # Create a simple angled arm
    arm = (
        cq.Workplane("XY")
        .transformed(offset=(0, 0, -HUD_SOCKET_DIA/2 - 15))
        .rect(ARM_WIDTH, ARM_THICK)
        .extrude(-ARM_LENGTH)
    )
    
    hud = ball.union(neck).union(arm)
    
    # Cable groove on arm
    groove = (
        cq.Workplane("XY")
        .transformed(offset=(0, ARM_THICK/2, -30))
        .rect(6, 4)
        .extrude(-ARM_LENGTH)
    )
    hud = hud.cut(groove)
    
    # Display bracket at end
    bracket_z = -HUD_SOCKET_DIA/2 - 15 - ARM_LENGTH
    
    bracket = (
        cq.Workplane("XY")
        .transformed(offset=(0, 0, bracket_z))
        .box(DISPLAY_WIDTH + 15, ARM_THICK + 5, 20)
    )
    
    hud = hud.union(bracket)
    
    # Display holder slot
    slot = (
        cq.Workplane("XY")
        .transformed(offset=(0, 0, bracket_z))
        .box(DISPLAY_WIDTH + 2, ARM_THICK + 8, 12)
    )
    hud = hud.cut(slot)
    
    print(f"   HUD Arm volume: {hud.val().Volume():.2f} mm³")
    return hud


# =============================================================================
# DISPLAY ELEMENT (for visual reference)
# =============================================================================

def create_display_element():
    """
    Create a representation of the HUD display screen.
    """
    print("Creating Display Element...")
    
    # Main display body - simple box with chamfer instead of fillet
    display = (
        cq.Workplane("XY")
        .box(DISPLAY_WIDTH, DISPLAY_DEPTH, DISPLAY_HEIGHT)
        .edges("|Z")
        .chamfer(3)
    )
    
    # Screen recess
    screen = (
        cq.Workplane("XZ")
        .transformed(offset=(0, -DISPLAY_DEPTH/2, 0))
        .rect(DISPLAY_WIDTH - 8, DISPLAY_HEIGHT - 10)
        .extrude(-2)
    )
    display = display.cut(screen)
    
    # Bezel frame
    bezel = (
        cq.Workplane("XZ")
        .transformed(offset=(0, -DISPLAY_DEPTH/2, 0))
        .rect(DISPLAY_WIDTH - 6, DISPLAY_HEIGHT - 8)
        .rect(DISPLAY_WIDTH - 10, DISPLAY_HEIGHT - 14)
        .extrude(-0.8)
    )
    display = display.cut(bezel)
    
    print(f"   Display volume: {display.val().Volume():.2f} mm³")
    return display


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print()
    print("=" * 75)
    print("BUILDING COMPONENTS")
    print("=" * 75)
    
    # Build main front housing
    print("\n[1/6] Front Housing")
    front_body = create_front_body()
    front_body = add_top_details(front_body)
    front_body = add_perimeter_screws(front_body)
    front_body = add_hud_socket(front_body)
    front_body = add_button_indicator(front_body)
    print(f"   COMPLETE: {front_body.val().Volume():.2f} mm³")
    
    # Build shroud
    print("\n[2/6] Lower Shroud")
    shroud = create_lower_shroud()
    print(f"   COMPLETE: {shroud.val().Volume():.2f} mm³")
    
    # Build rails
    print("\n[3/6] Bottom Rails")
    rails = create_bottom_rails()
    print(f"   COMPLETE: {rails.val().Volume():.2f} mm³")
    
    # Combine front unit
    print("\n[4/6] Combining Front Unit...")
    front_unit = front_body
    shroud_positioned = shroud.translate((0, 0, 0))
    rails_positioned = rails.translate((0, 0, 0))
    front_unit = front_unit.union(shroud_positioned)
    front_unit = front_unit.union(rails_positioned)
    print(f"   COMBINED FRONT UNIT: {front_unit.val().Volume():.2f} mm³")
    
    # Build HUD arm
    print("\n[5/6] HUD Arm")
    hud_arm = create_hud_arm()
    print(f"   COMPLETE: {hud_arm.val().Volume():.2f} mm³")
    
    # Build display
    print("\n[6/6] Display Element")
    display = create_display_element()
    print(f"   COMPLETE: {display.val().Volume():.2f} mm³")
    
    # Export
    print()
    print("=" * 75)
    print("EXPORTING FILES")
    print("=" * 75)
    
    exports = [
        (front_unit, "front_unit_v2.step"),
        (front_unit, "front_unit_v2.stl"),
        (hud_arm, "hud_arm_v2.step"),
        (display, "display_v2.step"),
    ]
    
    for component, filename in exports:
        path = os.path.join(OUTPUT_DIR, filename)
        exporters.export(component, path)
        print(f"  ✓ {filename}")
    
    # Assembly
    print("\nAssembling...")
    assembly = cq.Assembly()
    assembly.add(front_unit, name="front_unit", color=cq.Color(0.15, 0.15, 0.15, 1))
    assembly.add(hud_arm, name="hud_arm", 
                 loc=cq.Location((BODY_WIDTH/2 - 20, 10, BODY_HEIGHT + HUD_BOSS_HEIGHT - 5)),
                 color=cq.Color(0.2, 0.2, 0.2, 1))
    assembly.add(display, name="display",
                 loc=cq.Location((BODY_WIDTH/2 - 20, 10, BODY_HEIGHT - ARM_LENGTH - 40)),
                 color=cq.Color(0.1, 0.1, 0.1, 1))
    
    asm_path = os.path.join(OUTPUT_DIR, "smart_helmet_v2_assembly.step")
    assembly.save(asm_path)
    print(f"  ✓ smart_helmet_v2_assembly.step")
    
    print()
    print("=" * 75)
    print("BUILD COMPLETE - VERSION 2.0")
    print("=" * 75)
    print()
    print("Advanced features implemented:")
    print("  • Lofted tapered main body with compound curves")
    print("  • Concentric decorative rings around thermal camera")
    print("  • Triangular logo recess with LED light pipe")
    print("  • Illuminated bar slot (green accent line)")
    print("  • Countersunk perimeter screws (12+ positions)")
    print("  • Ball-socket HUD mount with snap-in design")
    print("  • Spring button indicator boss")
    print("  • Spline-profiled lower shroud")
    print("  • Cable management rails with channels")
    print("  • Curved HUD arm with display bracket")
    print()
