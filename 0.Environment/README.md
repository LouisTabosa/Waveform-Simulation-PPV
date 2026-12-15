# 0. Environment

| File | What it does | Time |
|---|---|---|
| `01.build_container.sh` | builds the Docker image `madagascar:1.0` (Madagascar pinned to the commit of the article, plus the elastic solver in `docker/custom-progs/`) | ~1–2 h, once |
| `02.compile_solvers.sh` | compiles the viscoelastic solvers into `6.Solver_Verification/bin/`; only needed to simulate | 1 min |
| `03.unpack_results.sh` | verifies and unpacks `results_pack.tar.gz` (GitHub Release v2.0) | 1 min |
| `04.run_analyses.sh` | runs every analysis in order: `tables` (committed files only) or `all` | ~3 / ~25 min |
| `05.check_results.py` | compares the files in `RESULTS/` with `reference_outputs.tar.gz` | seconds |
| `run_madagascar.sh` | runs one command inside the container: `run_madagascar.sh "python3 <script>"` | |

`THREADS` and `CPUS` limit the container, for example
`THREADS=8 CPUS=8 bash 4.Elastic_Simulations/03.run_multires.sh`. Scripts
that read the spreadsheet or the geological sections need `--pip-openpyxl`
before the command (it installs openpyxl inside the container, which
requires network access).

Optional packages, outside the container:

```bash
python3 -m venv learners && learners/bin/pip install -r 0.Environment/requirements_learners.txt
LEARNER_PYTHON=learners/bin/python bash 0.Environment/04.run_analyses.sh all residual_learner
```
