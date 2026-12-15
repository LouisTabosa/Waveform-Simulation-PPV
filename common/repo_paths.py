"""Paths of the repository: every input and output folder in one place.

Import it as `import repo_paths as RP`. The folders that the scripts write
to are created on import, so that a fresh clone runs without preparation.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _p(*a):
    return os.path.join(ROOT, *a)


# 1. field data
DATA_INPUTS = _p('1.Data', 'inputs')
WAVEFORMS = _p('1.Data', 'inputs', 'waveforms')
DATA = _p('1.Data', 'RESULTS')
EVENTS_JSON = _p('1.Data', 'RESULTS', 'events.json')
SEGMENTS = _p('1.Data', 'RESULTS', 'segments_batch')
SEGMENTS_SIGNATURE = _p('1.Data', 'RESULTS', 'segments_signature')

# 2. models
MODEL_INPUTS = _p('2.Build_Models', 'inputs')
MODELS = _p('2.Build_Models', 'RESULTS')
UPSCALED = _p('2.Build_Models', 'RESULTS', 'upscaled')
SHIFTED = _p('2.Build_Models', 'RESULTS', 'shifted')

# 3. source time function
STF = _p('3.Source_STF', 'RESULTS')

# 4. elastic simulations
ELASTIC_SIM = _p('4.Elastic_Simulations')
BASELINE_1M = _p('4.Elastic_Simulations', 'RESULTS', 'baseline_1m')
MULTIRES = _p('4.Elastic_Simulations', 'RESULTS', 'multires')
SIGNATURE_VARIANTS = _p('4.Elastic_Simulations', 'RESULTS',
                        'signature_variants')
CALIB_STF = _p('4.Elastic_Simulations', 'RESULTS', 'calib_stf')

# 5. elastic analyses
ELASTIC_DATA = _p('5.Elastic_Analysis', 'RESULTS', 'data')
ELASTIC_FIGS = _p('5.Elastic_Analysis', 'RESULTS', 'figs')

# 6. solver verification
SOLVER = _p('6.Solver_Verification')
SOLVER_BIN = _p('6.Solver_Verification', 'bin')
VERIF_DATA = _p('6.Solver_Verification', 'RESULTS', 'data')
BENCH_RUNS = _p('6.Solver_Verification', 'RESULTS', 'runs')
BENCH_REFS = _p('6.Solver_Verification', 'RESULTS', 'refs')
BENCH_REFS_MZZ = _p('6.Solver_Verification', 'RESULTS', 'refs_mzz')

# 7. viscoelastic simulations
VISCO_SIM = _p('7.Viscoelastic_Simulations')
VISCO_DATA = _p('7.Viscoelastic_Simulations', 'RESULTS', 'data')
VISCO_FIGS = _p('7.Viscoelastic_Simulations', 'RESULTS', 'figs')
VISCO_RUNS = _p('7.Viscoelastic_Simulations', 'RESULTS', 'runs')
VISCO_GATES = _p('7.Viscoelastic_Simulations', 'RESULTS', 'gates')

# 8. viscoelastic analyses
ANALYSIS_DATA = _p('8.Viscoelastic_Analysis', 'RESULTS', 'data')
ANALYSIS_FIGS = _p('8.Viscoelastic_Analysis', 'RESULTS', 'figs')

# 9. pilot studies
PILOT_RESULTS = _p('9.Pilot_Studies', 'RESULTS')
PILOT_DATA = _p('9.Pilot_Studies', 'RESULTS', 'data')
PILOT_FIGS = _p('9.Pilot_Studies', 'RESULTS', 'figs')
SECTION_F8 = _p('9.Pilot_Studies', 'RESULTS', 'section_F8')

for _d in (_p('1.Data', 'RESULTS', 'figs'), _p('1.Data', 'RESULTS', 'data'),
           _p('2.Build_Models', 'RESULTS', 'figs'),
           _p('2.Build_Models', 'RESULTS', 'data'),
           _p('3.Source_STF', 'RESULTS', 'figs'),
           ELASTIC_DATA, _p('5.Elastic_Analysis', 'RESULTS', 'figs', 'batch'),
           CALIB_STF,
           VERIF_DATA, BENCH_RUNS, BENCH_REFS, BENCH_REFS_MZZ,
           VISCO_DATA, VISCO_FIGS, VISCO_RUNS, VISCO_GATES,
           ANALYSIS_DATA, ANALYSIS_FIGS, PILOT_DATA, PILOT_FIGS):
    try:
        os.makedirs(_d, exist_ok=True)
    except OSError:          # read-only checkout
        pass


# ---- inputs that are not committed ---------------------------------------
_PACK = ('unpack the results pack (GitHub Release v2.0):\n'
         '      bash 0.Environment/03.unpack_results.sh\n'
         '    or run the simulations: %s')
_NEEDS = {
    'models': ([_p('2.Build_Models', 'RESULTS', m, 'model3d_id.rsf@')
                for m in ('Model3D', 'Model3D_1911', 'Model3D_F8')],
               'the 1-m models',
               'run 2.Build_Models/01.build_model123.py and '
               '02.build_model_crop.py (2 min)'),
    'variants': ([_p('4.Elastic_Simulations', 'RESULTS',
                     'signature_variants', '2_f0fit', 'rec_model.rsf')],
                 'the variants of the calibration shot',
                 _PACK % '4.Elastic_Simulations/02'),
    'multires': ([_p('4.Elastic_Simulations', 'RESULTS', 'multires',
                     '2__D10', 'rec_model.rsf')],
                 'the coarse elastic runs', _PACK % '4.Elastic_Simulations/03'),
    'visco': ([_p('7.Viscoelastic_Simulations', 'RESULTS', 'runs', '2',
                  'dat_visco_vm1.rsf')],
              'the viscoelastic runs',
              _PACK % '7.Viscoelastic_Simulations/13'),
    'bench': ([_p('6.Solver_Verification', 'RESULTS', 'refs',
                  'lamb_dx5.npz')],
              'the benchmarks', _PACK % '6.Solver_Verification/03 to 05'),
    'section': ([_p('9.Pilot_Studies', 'RESULTS', 'section_F8', 'par.json')],
                'the 2.5-D section', _PACK % '9.Pilot_Studies/06 and 08'),
    'solver': ([_p('6.Solver_Verification', 'bin', 'sfewefd3d_visco_vac')],
               'the viscoelastic solvers',
               'run bash 0.Environment/02.compile_solvers.sh (1 min)'),
}


def need(*keys):
    """stops, before anything is written, if an input is not on disk"""
    miss = [k for k in keys
            if not all(os.path.exists(f) for f in _NEEDS[k][0])]
    if miss:
        import sys
        sys.exit('\n'.join('MISSING: %s\n    %s' % _NEEDS[k][1:]
                           for k in miss))
