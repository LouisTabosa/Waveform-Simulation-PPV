# 9. Pilot studies and controls

Work that preceded the main experiment, kept because the article or the
Supplementary Information cites some of its results. **Nothing in the main
path depends on this folder.**

| Scripts | Study | Simulates? |
|---|---|---|
| `01`–`04` | 2-D viscoelastic solver on a homogeneous medium and on vertical slices | yes (hours) |
| `05`–`08` | 2.5-D section through event 2023_F8 | 07 and 08 |
| `09`–`14` | analyses of that section: grid convergence, two *t*\* estimators, comparison with the 1-D operator | no |
| `15`–`16` | 3-D runs of event 2023_F8 with a dense line of receivers | yes (hours) |
| `17`–`26` | analyses of the 3-D runs of the reference event of each sub-area | no |
| `27`–`30` | controls on a coarse grid: attenuation averaging, width of the source, α/2 and 4α | only if the runs are missing |

The analyses need the results pack. 03, 05, 06, 15, 19, 27, 29 and 30 also need the 1-m models.
Scripts 27, 29 and 30 read the input grids of the run `2023_F8__L25dx25`,
which are not in the pack; prepare them first (1 min):

```bash
0.Environment/run_madagascar.sh "python3 7.Viscoelastic_Simulations/05.prepare_event_3d.py --event 2023_F8 --config L25dx25"
```
