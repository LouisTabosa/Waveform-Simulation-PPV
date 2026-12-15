# 6. Solver and its verification

`src/` holds the viscoelastic solvers (one standard linear solid per cell,
vacuum and topography, clamped or traction-free surface). They are compiled
by `0.Environment/02.compile_solvers.sh`.

The benchmarks compare the solver with independent solutions: closed forms
for the whole space, and frequency–wavenumber integration for the half-space
and the layer. The traces and the reference solutions are in the results
pack, so **06 to 08 reproduce the numbers of the article without 01 to 05**.

| Script | What it does | Needs | Time |
|---|---|---|---|
| `01.validate_solver_3d.py` | gates on small boxes (elastic limit, inertia of the new terms, attenuation, surface) | solver | ~10 min |
| `02.install_fk_reference.py` | copy of pyfk with the exact modulus of the standard linear solid | `requirements_benchmarks.txt` | 1 min |
| `03.prepare_benchmarks.py` | models of the benchmarks (`--caso <case> --dx <spacing>`) | container | minutes |
| `04.run_benchmarks.py` | runs the solver on them (`--run <name>` or `--todos`, all) | solver | minutes to hours |
| `05.compute_references.py` | reference solutions (same options) | 02, 03 | minutes to hours |
| `06.benchmark_errors.py` | phase, amplitude and peak errors | results pack | seconds |
| `07.error_vs_distance.py` | the same against distance | committed files | seconds |
| `08.moment_source.py` | the production source | results pack | seconds |

Outputs in `RESULTS/data/`.

To redo one benchmark from scratch (a few minutes):

```bash
W=0.Environment/run_madagascar.sh
$W "python3 6.Solver_Verification/03.prepare_benchmarks.py --caso lamb --dx 5"
$W "python3 6.Solver_Verification/04.run_benchmarks.py --run lamb_dx5"
python3 6.Solver_Verification/02.install_fk_reference.py     # with requirements_benchmarks.txt
python3 6.Solver_Verification/05.compute_references.py --run lamb_dx5
```

| Case | Problem | Reference |
|---|---|---|
| `lamb`, `lamb_fundo` | half-space, vertical force, shallow or deeper source | frequency–wavenumber |
| `incl` | the same half-space, inclined by 30° on the grid | frequency–wavenumber, rotated |
| `sls` | viscoelastic whole space | closed form |
| `camada` | layer over half-space, elastic and viscoelastic | frequency–wavenumber |
| `lamb_mzz`, `sls_mzz` | production source (M<sub>zz</sub>) | frequency–wavenumber, closed form |
