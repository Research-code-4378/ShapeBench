"""Parametric supersonic transport (fuselage + main wing + tail + optional canard)
evaluated with the SUAVE vortex-lattice method.

Fixed dimensions are taken from SUAVE's Concorde regression vehicle; the nine
design variables (see design_actions.DESIGN_KEYS) set wing planform, wing and
canard placement, and configuration booleans.
"""

import math

import numpy as np
import SUAVE
from SUAVE.Core import Units
from SUAVE.Methods.Aerodynamics.Common.Fidelity_Zero.Lift import VLM
from SUAVE.Methods.Aerodynamics.Common.Fidelity_Zero.Lift.generate_vortex_distribution import \
    generate_vortex_distribution
from SUAVE.Methods.Geometry.Two_Dimensional.Planform import wing_segmented_planform

CRUISE_ALT_FT = 50000.0
N_SPANWISE = 30
N_CHORDWISE = 10

FUSELAGE = dict(length=61.66, width=2.88, height=3.32, fineness_nose=4.3, fineness_tail=6.4)
MAIN_WING = dict(root_chord=33.8, tip_chord=1.1, semi_span=12.8, z=-0.8)
VERTICAL_TAIL = dict(x=42.0, z=1.0, root_chord=14.5, tip_chord=2.7, semi_span=6.0, qc_sweep=50.0)
HORIZONTAL_TAIL = dict(root_chord=5.0, tip_chord=1.5, semi_span=4.5, qc_sweep=45.0,
                       x_conventional=FUSELAGE['length'] - 6.0, z_conventional=0.5)
CANARD = dict(root_chord=4.0, tip_chord=1.2, semi_span=3.5, qc_sweep=45.0, z=0.6)


def _wing(tag, cls, origin, semi_span, stations, vertical=False):
    """Build a segmented SUAVE wing from (span_fraction, chord, outboard quarter-chord sweep deg) stations."""
    w = cls()
    w.tag = tag
    root_chord, tip_chord = stations[0][1], stations[-1][1]
    w.chords.root = root_chord
    w.chords.tip = tip_chord
    w.taper = tip_chord / root_chord
    w.spans.projected = semi_span if vertical else 2.0 * semi_span
    w.origin = [list(origin)]
    w.vertical = vertical
    w.symmetric = not vertical
    w.thickness_to_chord = 0.03
    w.twists.root = 0.0
    w.twists.tip = 0.0
    w.dihedral = 0.0
    for i, (eta, chord, qc_sweep) in enumerate(stations):
        seg = SUAVE.Components.Wings.Segment()
        seg.tag = f'section_{i}'
        seg.percent_span_location = eta
        seg.root_chord_percent = chord / root_chord
        seg.twist = 0.0
        seg.dihedral_outboard = 0.0
        seg.thickness_to_chord = 0.03
        seg.sweeps.quarter_chord = qc_sweep * Units.deg
        w.Segments.append(seg)
    return wing_segmented_planform(w, overwrite_reference=True)


def build_vehicle(design: dict):
    """Return a SUAVE Vehicle for a design dict keyed by design_actions.DESIGN_KEYS."""
    L = FUSELAGE['length']
    mw = MAIN_WING
    v = SUAVE.Vehicle()
    v.tag = 'supersonic_transport'

    root_x = design['wing_x_frac'] * L - 0.5 * mw['root_chord']
    if design['if_cranked']:
        stations = [(0.0, mw['root_chord'], design['sweep_in_deg']),
                    (design['break_span_frac'], design['break_chord_frac'] * mw['root_chord'],
                     design['sweep_out_deg']),
                    (1.0, mw['tip_chord'], 0.0)]
    else:
        stations = [(0.0, mw['root_chord'], design['sweep_in_deg']), (1.0, mw['tip_chord'], 0.0)]
    v.append_component(_wing('main_wing', SUAVE.Components.Wings.Main_Wing,
                             (root_x, 0.0, mw['z']), mw['semi_span'], stations))
    v.reference_area = v.wings.main_wing.areas.reference

    def surface(tag, cls, spec, origin, vertical=False):
        v.append_component(_wing(tag, cls, origin, spec['semi_span'],
                                 [(0.0, spec['root_chord'], spec['qc_sweep']), (1.0, spec['tip_chord'], 0.0)],
                                 vertical=vertical))

    vt, ht = VERTICAL_TAIL, HORIZONTAL_TAIL
    surface('vertical_stabilizer', SUAVE.Components.Wings.Vertical_Tail, vt, (vt['x'], 0.0, vt['z']), vertical=True)
    if design['if_Ttail']:
        fin_tip_le = (vt['x'] + vt['semi_span'] * math.tan(vt['qc_sweep'] * Units.deg)
                      + 0.25 * (vt['root_chord'] - vt['tip_chord']))
        ht_origin = (fin_tip_le, 0.0, vt['z'] + vt['semi_span'])
    else:
        ht_origin = (ht['x_conventional'], 0.0, ht['z_conventional'])
    surface('horizontal_stabilizer', SUAVE.Components.Wings.Horizontal_Tail, ht, ht_origin)
    if design['if_canard']:
        surface('canard', SUAVE.Components.Wings.Horizontal_Tail, CANARD,
                (design['canard_x_frac'] * L, 0.0, CANARD['z']))

    f = SUAVE.Components.Fuselages.Fuselage()
    f.tag = 'fuselage'
    f.origin = [[0.0, 0.0, 0.0]]
    f.width = FUSELAGE['width']
    f.heights.maximum = FUSELAGE['height']
    f.effective_diameter = 0.5 * (FUSELAGE['width'] + FUSELAGE['height'])
    f.fineness.nose = FUSELAGE['fineness_nose']
    f.fineness.tail = FUSELAGE['fineness_tail']
    f.lengths.total = L
    f.lengths.nose = FUSELAGE['fineness_nose'] * FUSELAGE['width']
    f.lengths.tail = FUSELAGE['fineness_tail'] * FUSELAGE['width']
    f.lengths.cabin = L - f.lengths.nose - f.lengths.tail
    v.append_component(f)
    return v


def vlm_settings():
    s = SUAVE.Analyses.Aerodynamics.Vortex_Lattice().settings
    s.number_spanwise_vortices = N_SPANWISE
    s.number_chordwise_vortices = N_CHORDWISE
    s.spanwise_cosine_spacing = False
    s.model_fuselage = True
    s.model_nacelle = False
    s.propeller_wake_model = False
    s.leading_edge_suction_multiplier = 1.0
    s.discretize_control_surfaces = False
    s.use_VORLAX_matrix_calculation = False
    s.floating_point_precision = np.float64
    return s


def _conditions(aoa_deg: float, mach: float):
    c = SUAVE.Analyses.Mission.Segments.Conditions.Aerodynamics()
    atmo = SUAVE.Analyses.Atmospheric.US_Standard_1976().compute_values(np.array([CRUISE_ALT_FT * Units.ft]))
    c.freestream.mach_number = np.array([[mach]])
    c.freestream.velocity = mach * atmo.speed_of_sound
    c.aerodynamics.angle_of_attack = np.array([[aoa_deg * Units.deg]])
    c.aerodynamics.side_slip_angle = np.zeros((1, 1))
    c.stability.dynamic.pitch_rate = np.zeros((1, 1))
    c.stability.dynamic.roll_rate = np.zeros((1, 1))
    c.stability.dynamic.yaw_rate = np.zeros((1, 1))
    return c


def run_vlm(design: dict, aoa_deg: float, mach: float):
    """Run SUAVE VLM; return (CL, CDi, vehicle, VLM results)."""
    vehicle = build_vehicle(design)
    res = VLM(_conditions(aoa_deg, mach), vlm_settings(), vehicle)
    cl, cdi = float(res.CL[0, 0]), float(res.CDi[0, 0])
    if not (math.isfinite(cl) and math.isfinite(cdi)):
        raise FloatingPointError(f'VLM returned non-finite CL={cl} CDi={cdi}')
    return cl, cdi, vehicle, res


def surface_points(design: dict):
    """Panel control points (n, 3) and unit normals (n, 3) of the VLM discretisation."""
    VD = generate_vortex_distribution(build_vehicle(design), vlm_settings())
    pts = np.stack([VD.XC, VD.YC, VD.ZC], axis=-1)
    return pts.astype(np.float32), np.asarray(VD.normals, dtype=np.float32)


def plot_planform(res, design: dict, title: str, out_path: str):
    """Top view of all VLM panels coloured by panel lifting pressure coefficient."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    VD = res.VD
    quads = np.stack([np.stack([VD.XA1, VD.YA1], -1), np.stack([VD.XB1, VD.YB1], -1),
                      np.stack([VD.XB2, VD.YB2], -1), np.stack([VD.XA2, VD.YA2], -1)], axis=1)
    cp = np.asarray(res.CP[0])
    lim = float(np.percentile(np.abs(cp), 98))
    fig, ax = plt.subplots(figsize=(7, 9))
    pc = PolyCollection(quads[:, :, ::-1], array=cp, cmap='coolwarm', clim=(-lim, lim),
                        edgecolors='k', linewidths=0.1)
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xlabel('y [m]')
    ax.set_ylabel('x [m] (nose at top)')
    fig.colorbar(pc, ax=ax, label='panel lifting pressure dCp', shrink=0.6)
    flags = ', '.join(k for k in ('if_cranked', 'if_Ttail', 'if_canard') if design[k])
    ax.set_title(f'{title}\nconfig: {flags or "baseline"}', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
