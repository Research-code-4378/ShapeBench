"""FAST-OAD CeRAS MDA: design dict -> FAST-OAD CeRAS case-study sizing process -> outputs.

Baseline = the CeRAS case study shipped with fast-oad-cs25 (oad_sizing.yml process,
CeRAS_missions.yml 'MTOW_mission', CeRAS_reference_data.xml inputs). Only the 10
design variables below are overridden.
"""
import os
import json
import logging
import contextlib

import numpy as np
import yaml
import fastoad.api as oad
import fastoad_cs25

logging.getLogger('fastoad').setLevel(logging.WARNING)

CASE_STUDY_DIR = os.path.join(os.path.dirname(fastoad_cs25.__file__),
                              'notebooks', '02_CeRAS_case_study', 'data')
CONFIG_FILE = os.path.join(CASE_STUDY_DIR, 'oad_sizing.yml')
SOURCE_FILE = os.path.join(CASE_STUDY_DIR, 'CeRAS_reference_data.xml')
MISSION_FILE = os.path.join(CASE_STUDY_DIR, 'CeRAS_missions.yml')

# design key -> (FAST-OAD input variable, units of the design value)
INPUT_VARS = {
    'wing_mac_x':         ('data:geometry:wing:MAC:at25percent:x', 'm'),
    'wing_ar':            ('data:geometry:wing:aspect_ratio', None),
    'vt_ar':              ('data:geometry:vertical_tail:aspect_ratio', None),
    'ht_ar':              ('data:geometry:horizontal_tail:aspect_ratio', None),
    'wing_taper':         ('data:geometry:wing:virtual_taper_ratio', None),
    'wing_sweep':         ('data:geometry:wing:sweep_25', 'deg'),
    'cruise_altitude_ft': ('data:mission:sizing:main_route:cruise:altitude_input', 'ft'),
    'engine_count':       ('data:geometry:propulsion:engine:count', None),
    'tail_type':          ('data:geometry:has_T_tail', None),
    'engine_position':    ('data:geometry:propulsion:layout', None),
}
# engine_position -> FAST-OAD propulsion layout (1 = under the wing, 2 = rear fuselage)
ENGINE_LAYOUT = {1: 1, 0: 2}

# output key -> (FAST-OAD output variable, units)
OUTPUT_VARS = {
    'fuel_mass':     ('data:mission:MTOW_mission:needed_block_fuel', 'kg'),
    'static_margin': ('data:handling_qualities:static_margin', None),
    'mtow':          ('data:weight:aircraft:MTOW', 'kg'),
    'owe':           ('data:weight:aircraft:OWE', 'kg'),
    'specific_fuel': ('data:mission:MTOW_mission:specific_burned_fuel', '1/nmi'),
    'cruise_fuel':   ('data:mission:MTOW_mission:main_route:cruise:fuel', 'kg'),
}
TARGETS_REACHED = 'data:mission:MTOW_mission:all_targets_reached'


def _write_config(case_dir: str) -> str:
    conf = yaml.safe_load(open(CONFIG_FILE))
    conf['input_file'] = './problem_inputs.xml'
    conf['output_file'] = './problem_outputs.xml'
    conf['model']['performance']['mission_file_path'] = MISSION_FILE
    del conf['model']['performance']['out_file']  # per-time-step flight points (~5 MB/case)
    # Raise on MDA non-convergence instead of returning an unconverged point.
    solver = conf['model']['nonlinear_solver']
    conf['model']['nonlinear_solver'] = solver[:-1] + ', err_on_non_converge=True)'
    path = os.path.join(case_dir, 'oad_process.yml')
    with open(path, 'w') as f:
        yaml.safe_dump(conf, f, sort_keys=False)
    return path


def _write_inputs(conf_path: str, design: dict):
    input_file = oad.generate_inputs(conf_path, SOURCE_FILE, overwrite=True)
    inputs = oad.DataFile(input_file)
    values = dict(design, engine_position=ENGINE_LAYOUT[design['engine_position']])
    for key, (var, units) in INPUT_VARS.items():
        inputs[var].value = [float(values[key])]
        if units is not None:
            inputs[var].units = units
    inputs.save()


def _save_geometry_png(output_file: str, out_path: str, title: str) -> str:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = oad.aircraft_geometry_plot(output_file)
    _, ax = plt.subplots(figsize=(7, 7))
    for trace in fig.data:
        ax.plot(trace.x, trace.y, 'k-', lw=1.5)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xlabel('y [m]')
    ax.set_ylabel('x [m]')
    ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def run_mda(design: dict, case_dir: str, plot: bool = True) -> dict:
    """Run the FAST-OAD MDA for one design. Writes all FAST-OAD files into case_dir.

    Returns dict with 'success', 'error', 'images' and the OUTPUT_VARS keys.
    """
    os.makedirs(case_dir, exist_ok=True)
    conf_path = _write_config(case_dir)
    _write_inputs(conf_path, design)

    with open(os.path.join(case_dir, 'mda.log'), 'w') as log, contextlib.redirect_stdout(log):
        try:
            problem = oad.evaluate_problem(conf_path, overwrite=True)
            error = None
        except Exception as e:  # failed MDA -> explicit failure result (handled by rewards)
            error = f'{type(e).__name__}: {e}'

    result = {'success': False, 'error': error, 'images': [], 'mission_targets_reached': None,
              **{k: None for k in OUTPUT_VARS}}
    if error is None:
        for key, (var, units) in OUTPUT_VARS.items():
            result[key] = float(problem.get_val(var, units=units)[0])
        # Reported, not used for success: the reference pipeline (2,981/3,000 successful LHS
        # MDAs) counted converged MDAs as successful regardless of this mission flag.
        result['mission_targets_reached'] = bool(problem.get_val(TARGETS_REACHED)[0])
        result['success'] = all(np.isfinite(result[k]) for k in OUTPUT_VARS)
        if not result['success']:
            result['error'] = 'non-finite MDA outputs'

    if result['success'] and plot:
        title = (f"fuel={result['fuel_mass']:.1f} kg  SM={result['static_margin']:.4f}  "
                 f"MTOW={result['mtow']:.0f} kg")
        result['images'] = [_save_geometry_png(problem.output_file_path,
                                               os.path.join(case_dir, 'geometry.png'), title)]

    with open(os.path.join(case_dir, 'results.json'), 'w') as f:
        json.dump({'design': design, **result}, f, indent=2)
    return result
