"""
AI Smart Helmet - CAD Development
==================================
Front and Rear Support Housing System for Firefighter AI Helmet
Based on Qwake C-THRU architecture (no branding)

Run with: source ~/miniforge/bin/activate && conda activate cadquery && python SmartHelmetCAD.py
"""

import cadquery as cq
from cadquery import exporters
import os
import math

# =============================================================================
# OUTPUT DIRECTORY
# =============================================================================
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
print("=" * 70)
print("AI SMART HELMET - CAD DEVELOPMENT")
print("=" * 70)
print(f"Output Directory: {OUTPUT_DIR}")
print()

# =============================================================================
# PARAMETRIC DIMENSIONS (All in mm)
# =============================================================================

# Component Dimensions - Jetson Orin Nano
JETSON_LENGTH = 100.0
JETSON_WIDTH = 79.0
JETSON_HEIGHT = 21.0
JETSON_FAN_DIAMETER = 40.0
JETSON_CLEARANCE = 2.0

# Component Dimensions - Thermal Camera
THERMAL_CAM_LENGTH = 27.0
THERMAL_CAM_WIDTH = 18.0
THERMAL_CAM_HEIGHT = 9.8

# Front Housing Parameters
FRONT_WIDTH = 140.0
FRONT_DEPTH = 65.0
FRONT_HEIGHT = 35.0
FRONT_WALL = 3.0
FRONT_FILLET = 5.0

# Brim Clamp Parameters
BRIM_CLAMP_WIDTH = 130.0
BRIM_CLAMP_DEPTH = 25.0
BRIM_CLAMP_GAP = 4.5

# Rear Housing Parameters
REAR_WIDTH = 120.0
REAR_DEPTH = 110.0
REAR_HEIGHT = 55.0
REAR_WALL = 3.5
REAR_FAN_CUTOUT = 44.0
REAR_FAN_PROTRUSION = 8.0

# Ventilation Parameters
FIN_COUNT = 3
FIN_HEIGHT = 8.0
FIN_THICKNESS = 3.0
FIN_SPACING = 25.0
FIN_LENGTH = 70.0

# HUD Arm Parameters
HUD_ARM_BALL_DIAMETER = 15.0
HUD_ARM_LENGTH = 100.0
HUD_ARM_WIDTH = 18.0
HUD_ARM_THICKNESS = 8.0

# Side Channel Parameters
CHANNEL_WIDTH = 12.0
CHANNEL_HEIGHT = 8.0
CHANNEL_LENGTH = 180.0

# Protective Cage Parameters
CAGE_FORWARD = 35.0
CAGE_DOWN = 20.0
CAGE_BAR = 5.0


# =============================================================================
# FRONT SENSOR HOUSING
# =============================================================================

def create_front_housing():
    """
    Create the front sensor housing with thermal camera pocket and HUD mount
    """
    print("Creating Front Sensor Housing...")
    
    # Main body with rounded edges
    main_body = (
        cq.Workplane("XY")
        .box(FRONT_WIDTH, FRONT_DEPTH, FRONT_HEIGHT)
        .edges("|Z")
        .fillet(FRONT_FILLET)
        .edges(">Z")
        .fillet(3.0)
    )
    
    # Internal cavity (shell)
    cavity = (
        cq.Workplane("XY")
        .box(FRONT_WIDTH - 2*FRONT_WALL, FRONT_DEPTH - 2*FRONT_WALL, FRONT_HEIGHT - FRONT_WALL)
        .translate((0, 0, -FRONT_WALL/2))
    )
    main_body = main_body.cut(cavity)
    
    # Thermal camera pocket
    cam_pocket = (
        cq.Workplane("XY")
        .box(THERMAL_CAM_LENGTH + 6, THERMAL_CAM_WIDTH + 6, THERMAL_CAM_HEIGHT + 8)
        .translate((-30, 15, FRONT_HEIGHT/2 - THERMAL_CAM_HEIGHT/2 - 2))
    )
    main_body = main_body.cut(cam_pocket)
    
    # Thermal camera lens aperture
    lens_hole = (
        cq.Workplane("XZ")
        .circle(7)
        .extrude(FRONT_DEPTH)
        .translate((-30, -FRONT_DEPTH/2, FRONT_HEIGHT/2 - THERMAL_CAM_HEIGHT/2 - 2))
    )
    main_body = main_body.cut(lens_hole)
    
    # LED indicator holes (2x)
    for x_offset in [15, 30]:
        led = (
            cq.Workplane("XY")
            .circle(2.5)
            .extrude(FRONT_HEIGHT)
            .translate((x_offset, 0, -FRONT_HEIGHT/2))
        )
        main_body = main_body.cut(led)
    
    # HUD arm mount boss
    hud_mount = (
        cq.Workplane("XY")
        .circle(12)
        .extrude(10)
        .translate((FRONT_WIDTH/2 - 15, 10, FRONT_HEIGHT/2))
    )
    main_body = main_body.union(hud_mount)
    
    # HUD arm socket (ball socket)
    socket = (
        cq.Workplane("XY")
        .sphere(HUD_ARM_BALL_DIAMETER/2 + 0.3)
        .translate((FRONT_WIDTH/2 - 15, 10, FRONT_HEIGHT/2 + 5))
    )
    main_body = main_body.cut(socket)
    
    # Cable exit channel (rear)
    cable_exit = (
        cq.Workplane("XZ")
        .rect(CHANNEL_WIDTH, CHANNEL_HEIGHT)
        .extrude(10)
        .translate((0, -FRONT_DEPTH/2 - 5, -8))
    )
    main_body = main_body.cut(cable_exit)
    
    # Mounting holes (4x M3)
    mount_positions = [
        (FRONT_WIDTH/2 - 12, FRONT_DEPTH/2 - 12),
        (-FRONT_WIDTH/2 + 12, FRONT_DEPTH/2 - 12),
        (FRONT_WIDTH/2 - 12, -FRONT_DEPTH/2 + 12),
        (-FRONT_WIDTH/2 + 12, -FRONT_DEPTH/2 + 12),
    ]
    for pos in mount_positions:
        hole = (
            cq.Workplane("XY")
            .circle(1.6)
            .extrude(FRONT_HEIGHT + 5)
            .translate((pos[0], pos[1], -FRONT_HEIGHT/2))
        )
        main_body = main_body.cut(hole)
    
    # Decorative grooves around camera (concentric arcs)
    for r in [14, 18, 22]:
        groove = (
            cq.Workplane("XZ")
            .circle(r)
            .circle(r - 1.5)
            .extrude(2)
            .translate((-30, FRONT_DEPTH/2 - 1, FRONT_HEIGHT/2 - THERMAL_CAM_HEIGHT/2 - 2))
        )
        main_body = main_body.cut(groove)
    
    print(f"   Front Housing Volume: {main_body.val().Volume():.2f} mm³")
    return main_body


# =============================================================================
# PROTECTIVE CAGE
# =============================================================================

def create_protective_cage():
    """
    Create protective cage frame extending forward and downward
    """
    print("Creating Protective Cage...")
    
    # Left vertical bar
    left_bar = (
        cq.Workplane("XY")
        .box(CAGE_BAR, CAGE_BAR, CAGE_DOWN)
        .translate((-FRONT_WIDTH/2 + CAGE_BAR, CAGE_FORWARD, -CAGE_DOWN/2))
    )
    
    # Right vertical bar
    right_bar = (
        cq.Workplane("XY")
        .box(CAGE_BAR, CAGE_BAR, CAGE_DOWN)
        .translate((FRONT_WIDTH/2 - CAGE_BAR, CAGE_FORWARD, -CAGE_DOWN/2))
    )
    
    # Top horizontal bar
    top_bar = (
        cq.Workplane("XY")
        .box(FRONT_WIDTH - 2*CAGE_BAR, CAGE_BAR, CAGE_BAR)
        .translate((0, CAGE_FORWARD, 0))
    )
    
    # Bottom horizontal bar
    bottom_bar = (
        cq.Workplane("XY")
        .box(FRONT_WIDTH - 2*CAGE_BAR, CAGE_BAR, CAGE_BAR)
        .translate((0, CAGE_FORWARD, -CAGE_DOWN))
    )
    
    # Forward connector bars
    fwd_left = (
        cq.Workplane("XY")
        .box(CAGE_BAR, CAGE_FORWARD + CAGE_BAR, CAGE_BAR)
        .translate((-FRONT_WIDTH/2 + CAGE_BAR, CAGE_FORWARD/2, 0))
    )
    
    fwd_right = (
        cq.Workplane("XY")
        .box(CAGE_BAR, CAGE_FORWARD + CAGE_BAR, CAGE_BAR)
        .translate((FRONT_WIDTH/2 - CAGE_BAR, CAGE_FORWARD/2, 0))
    )
    
    cage = left_bar.union(right_bar).union(top_bar).union(bottom_bar).union(fwd_left).union(fwd_right)
    
    # Round all edges
    cage = cage.edges().fillet(0.8)
    
    print(f"   Protective Cage Volume: {cage.val().Volume():.2f} mm³")
    return cage


# =============================================================================
# REAR PROCESSING UNIT
# =============================================================================

def create_rear_housing():
    """
    Create rear processing unit with Jetson cavity and active ventilation
    """
    print("Creating Rear Processing Unit...")
    
    # Main body
    main_body = (
        cq.Workplane("XY")
        .box(REAR_WIDTH, REAR_DEPTH, REAR_HEIGHT)
        .edges("|Z")
        .fillet(8.0)
        .edges(">Z")
        .fillet(4.0)
    )
    
    # Internal cavity for Jetson
    cavity_l = JETSON_LENGTH + 2*JETSON_CLEARANCE
    cavity_w = JETSON_WIDTH + 2*JETSON_CLEARANCE
    cavity_h = JETSON_HEIGHT + 12
    
    cavity = (
        cq.Workplane("XY")
        .box(cavity_l, cavity_w, cavity_h)
        .translate((0, 0, -REAR_HEIGHT/2 + REAR_WALL + cavity_h/2))
    )
    main_body = main_body.cut(cavity)
    
    # Fan cutout (through top)
    fan_hole = (
        cq.Workplane("XY")
        .circle(REAR_FAN_CUTOUT/2)
        .extrude(REAR_HEIGHT + 10)
        .translate((0, 5, -REAR_HEIGHT/2))
    )
    main_body = main_body.cut(fan_hole)
    
    # Fan shroud (raised ring)
    shroud = (
        cq.Workplane("XY")
        .circle(REAR_FAN_CUTOUT/2 + 5)
        .circle(REAR_FAN_CUTOUT/2)
        .extrude(REAR_FAN_PROTRUSION)
        .translate((0, 5, REAR_HEIGHT/2))
    )
    main_body = main_body.union(shroud)
    
    # Ventilation fins on top (3x)
    for i in range(FIN_COUNT):
        x_offset = (i - 1) * FIN_SPACING
        fin = (
            cq.Workplane("XY")
            .box(FIN_THICKNESS, FIN_LENGTH, FIN_HEIGHT)
            .translate((x_offset, -20, REAR_HEIGHT/2 + FIN_HEIGHT/2))
        )
        main_body = main_body.union(fin)
    
    # Side intake vents (angled for debris rejection)
    for side in [-1, 1]:
        for i in range(3):
            y_pos = -30 + i * 25
            vent = (
                cq.Workplane("YZ")
                .rect(25, 3)
                .extrude(10)
                .translate((side * (REAR_WIDTH/2 - 5), y_pos, -10))
            )
            main_body = main_body.cut(vent)
    
    # I/O panel cutout (rear)
    io_panel = (
        cq.Workplane("XZ")
        .rect(80, 18)
        .extrude(10)
        .translate((0, -REAR_DEPTH/2 - 5, 0))
    )
    main_body = main_body.cut(io_panel)
    
    # Cable entry ports (2x front)
    for side in [-1, 1]:
        port = (
            cq.Workplane("XZ")
            .circle(5)
            .extrude(15)
            .translate((side * 35, REAR_DEPTH/2 - 7, -12))
        )
        main_body = main_body.cut(port)
    
    # Mounting flange
    flange = (
        cq.Workplane("XY")
        .box(REAR_WIDTH + 24, REAR_DEPTH + 24, 5)
        .edges("|Z")
        .fillet(5)
        .translate((0, 0, -REAR_HEIGHT/2 - 2.5))
    )
    
    # Hollow center of flange
    flange_hole = (
        cq.Workplane("XY")
        .box(REAR_WIDTH - 15, REAR_DEPTH - 15, 10)
        .translate((0, 0, -REAR_HEIGHT/2 - 2.5))
    )
    flange = flange.cut(flange_hole)
    main_body = main_body.union(flange)
    
    # Mounting holes (4x M4)
    for x in [-1, 1]:
        for y in [-1, 1]:
            hole = (
                cq.Workplane("XY")
                .circle(2.1)
                .extrude(15)
                .translate((x * (REAR_WIDTH/2 + 8), y * (REAR_DEPTH/2 + 8), -REAR_HEIGHT/2 - 10))
            )
            main_body = main_body.cut(hole)
    
    # Status LED ports (5x rear top edge)
    for i in range(5):
        x = -20 + i * 10
        led = (
            cq.Workplane("XZ")
            .circle(1.5)
            .extrude(8)
            .translate((x, -REAR_DEPTH/2 - 4, REAR_HEIGHT/2 - 8))
        )
        main_body = main_body.cut(led)
    
    # Skip chamfer on complex geometry - use fillet instead on safe edges
    try:
        main_body = main_body.edges("<Z and |X").fillet(1.5)
    except:
        pass  # Skip if geometry is too complex
    
    print(f"   Rear Housing Volume: {main_body.val().Volume():.2f} mm³")
    return main_body


# =============================================================================
# HUD ARTICULATING ARM
# =============================================================================

def create_hud_arm():
    """
    Create articulating HUD arm with ball joint and display bracket
    """
    print("Creating HUD Articulating Arm...")
    
    # Ball joint
    ball = (
        cq.Workplane("XY")
        .sphere(HUD_ARM_BALL_DIAMETER/2)
    )
    
    # Neck transition
    neck = (
        cq.Workplane("XY")
        .circle(HUD_ARM_BALL_DIAMETER/3)
        .extrude(-12)
        .translate((0, 0, -HUD_ARM_BALL_DIAMETER/2))
    )
    
    # Main arm
    arm = (
        cq.Workplane("XY")
        .rect(HUD_ARM_WIDTH, HUD_ARM_THICKNESS)
        .extrude(-HUD_ARM_LENGTH)
        .translate((0, 0, -HUD_ARM_BALL_DIAMETER/2 - 12))
    )
    
    # HUD bracket at end
    bracket = (
        cq.Workplane("XY")
        .box(80, 12, 20)
        .translate((0, 0, -HUD_ARM_BALL_DIAMETER/2 - 12 - HUD_ARM_LENGTH - 10))
    )
    
    # Bracket clip slot
    clip_slot = (
        cq.Workplane("XY")
        .box(70, 15, 8)
        .translate((0, 0, -HUD_ARM_BALL_DIAMETER/2 - 12 - HUD_ARM_LENGTH - 8))
    )
    bracket = bracket.cut(clip_slot)
    
    # Combine
    hud = ball.union(neck).union(arm).union(bracket)
    
    # Cable groove
    groove = (
        cq.Workplane("XY")
        .rect(5, 3)
        .extrude(-HUD_ARM_LENGTH - 25)
        .translate((0, HUD_ARM_THICKNESS/2, -HUD_ARM_BALL_DIAMETER/2 - 8))
    )
    hud = hud.cut(groove)
    
    # Skip fillet on complex geometry with sphere
    
    print(f"   HUD Arm Volume: {hud.val().Volume():.2f} mm³")
    return hud


# =============================================================================
# BRIM CLAMP
# =============================================================================

def create_brim_clamp():
    """
    Create adjustable brim clamp mechanism
    """
    print("Creating Brim Clamp...")
    
    # Upper jaw
    upper = (
        cq.Workplane("XY")
        .box(BRIM_CLAMP_WIDTH, BRIM_CLAMP_DEPTH, 7)
        .edges("|Z")
        .fillet(3)
    )
    
    # Lower jaw
    lower = (
        cq.Workplane("XY")
        .box(BRIM_CLAMP_WIDTH, BRIM_CLAMP_DEPTH - 8, 5)
        .edges("|Z")
        .fillet(3)
        .translate((0, -4, -BRIM_CLAMP_GAP - 6))
    )
    
    # Side connectors
    for x in [-1, 1]:
        connector = (
            cq.Workplane("XY")
            .box(10, 12, BRIM_CLAMP_GAP + 12)
            .translate((x * (BRIM_CLAMP_WIDTH/2 - 8), -BRIM_CLAMP_DEPTH/2 + 6, -BRIM_CLAMP_GAP/2 - 3))
        )
        upper = upper.union(connector)
    
    clamp = upper.union(lower)
    
    # Adjustment screw holes
    for x in [-1, 1]:
        screw = (
            cq.Workplane("XY")
            .circle(1.6)
            .extrude(-BRIM_CLAMP_GAP - 20)
            .translate((x * 45, -BRIM_CLAMP_DEPTH/2 + 4, 5))
        )
        clamp = clamp.cut(screw)
    
    # Quick release slot
    release = (
        cq.Workplane("XZ")
        .rect(25, BRIM_CLAMP_GAP + 10)
        .extrude(8)
        .translate((0, -BRIM_CLAMP_DEPTH/2 - 4, -BRIM_CLAMP_GAP/2 - 3))
    )
    clamp = clamp.cut(release)
    
    # Grip grooves on top
    for i in range(6):
        x = -50 + i * 20
        grip = (
            cq.Workplane("XY")
            .box(2, BRIM_CLAMP_DEPTH - 8, 1.5)
            .translate((x, 0, 3.5))
        )
        clamp = clamp.cut(grip)
    
    # Skip fillet on complex clamp geometry
    
    print(f"   Brim Clamp Volume: {clamp.val().Volume():.2f} mm³")
    return clamp


# =============================================================================
# SIDE CABLE CHANNEL
# =============================================================================

def create_side_channel(side="left"):
    """
    Create cable routing channel for helmet side
    """
    print(f"Creating Side Channel ({side})...")
    
    # Outer profile
    outer = (
        cq.Workplane("XY")
        .rect(CHANNEL_WIDTH + 4, CHANNEL_HEIGHT + 4)
        .extrude(CHANNEL_LENGTH)
    )
    
    # Inner channel (hollow)
    inner = (
        cq.Workplane("XY")
        .rect(CHANNEL_WIDTH, CHANNEL_HEIGHT)
        .extrude(CHANNEL_LENGTH + 2)
        .translate((0, 0, -1))
    )
    
    channel = outer.cut(inner)
    
    # Snap clips
    for i in range(4):
        z = 30 + i * 40
        clip = (
            cq.Workplane("XY")
            .box(5, 6, 8)
            .translate(((CHANNEL_WIDTH + 4)/2 + 2.5, 0, z))
        )
        hook = (
            cq.Workplane("XY")
            .box(2, 5, 2)
            .translate(((CHANNEL_WIDTH + 4)/2 + 5, 0, z + 3))
        )
        channel = channel.union(clip).union(hook)
    
    # End ports with flare
    for z, direction in [(0, -1), (CHANNEL_LENGTH, 1)]:
        flare = (
            cq.Workplane("XY")
            .circle((CHANNEL_WIDTH + 4)/2 + 2)
            .extrude(direction * 6)
            .translate((0, 0, z))
        )
        flare_inner = (
            cq.Workplane("XY")
            .circle(CHANNEL_WIDTH/2)
            .extrude(direction * 8)
            .translate((0, 0, z - direction))
        )
        channel = channel.union(flare).cut(flare_inner)
    
    # Mirror for right side
    if side == "right":
        channel = channel.mirror("YZ")
    
    # Skip fillet on mixed geometry channel
    
    print(f"   Side Channel Volume: {channel.val().Volume():.2f} mm³")
    return channel


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print()
    print("Building Components...")
    print("-" * 70)
    
    # Create all components
    front_housing = create_front_housing()
    protective_cage = create_protective_cage()
    rear_housing = create_rear_housing()
    hud_arm = create_hud_arm()
    brim_clamp = create_brim_clamp()
    side_channel_left = create_side_channel("left")
    side_channel_right = create_side_channel("right")
    
    print()
    print("=" * 70)
    print("EXPORTING FILES")
    print("=" * 70)
    
    # Export files
    exports = [
        (front_housing, "front_housing.step"),
        (front_housing, "front_housing.stl"),
        (protective_cage, "protective_cage.step"),
        (rear_housing, "rear_housing.step"),
        (rear_housing, "rear_housing.stl"),
        (hud_arm, "hud_arm.step"),
        (brim_clamp, "brim_clamp.step"),
        (brim_clamp, "brim_clamp.stl"),
        (side_channel_left, "side_channel_left.step"),
        (side_channel_right, "side_channel_right.step"),
    ]
    
    for component, filename in exports:
        filepath = os.path.join(OUTPUT_DIR, filename)
        exporters.export(component, filepath)
        print(f"✓ {filename}")
    
    # Assembly
    print()
    print("Creating Assembly...")
    
    assembly = cq.Assembly()
    assembly.add(front_housing, name="front_housing", color=cq.Color(0.2, 0.2, 0.2, 1))
    assembly.add(protective_cage, name="cage", 
                 loc=cq.Location((0, FRONT_DEPTH/2 + 5, -FRONT_HEIGHT/2)),
                 color=cq.Color(0.15, 0.15, 0.15, 1))
    assembly.add(brim_clamp, name="clamp",
                 loc=cq.Location((0, 0, -FRONT_HEIGHT/2 - 12)),
                 color=cq.Color(0.25, 0.25, 0.25, 1))
    assembly.add(rear_housing, name="rear",
                 loc=cq.Location((0, -180, 15)),
                 color=cq.Color(0.3, 0.3, 0.3, 1))
    assembly.add(hud_arm, name="hud",
                 loc=cq.Location((FRONT_WIDTH/2 - 15, 10, FRONT_HEIGHT/2 + 5)),
                 color=cq.Color(0.2, 0.2, 0.2, 1))
    assembly.add(side_channel_left, name="cable_left",
                 loc=cq.Location((-FRONT_WIDTH/2 - 15, -70, 0)),
                 color=cq.Color(0.25, 0.25, 0.25, 1))
    assembly.add(side_channel_right, name="cable_right",
                 loc=cq.Location((FRONT_WIDTH/2 + 15, -70, 0)),
                 color=cq.Color(0.25, 0.25, 0.25, 1))
    
    assembly_path = os.path.join(OUTPUT_DIR, "smart_helmet_assembly.step")
    assembly.save(assembly_path)
    print(f"✓ smart_helmet_assembly.step")
    
    print()
    print("=" * 70)
    print("BUILD COMPLETE!")
    print("=" * 70)
    print()
    print("Files Generated:")
    print("  Front: front_housing.step/.stl, protective_cage.step")
    print("  Rear:  rear_housing.step/.stl")
    print("  HUD:   hud_arm.step")
    print("  Mount: brim_clamp.step/.stl")
    print("  Cable: side_channel_left.step, side_channel_right.step")
    print("  Full:  smart_helmet_assembly.step")
    print()
