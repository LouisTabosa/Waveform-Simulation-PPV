# 1. Data

`inputs/` holds the field dataset: 65 waveform files (numeric samples only)
and the blast and monitoring spreadsheet. `RESULTS/` holds what the scripts
below cut from it, already committed.

| Script | What it does | Writes |
|---|---|---|
| `01.audit_mirroring.py` | matches each row of the spreadsheet to a window of the records by its three component peaks | `mirror_audit.json` |
| `02.extract_signature.py` | cuts the records of the calibration campaign | `segments_signature/` |
| `03.make_events_json.py` | geometry of the simulated events | `events.json` |
| `04.extract_batch_segments.py` | cuts the records of the other 13 events | `segments_batch/` |
| `05.campaign_bbox.py` | (check) extent of each campaign | console |
| `06.diagnose_untabulated_sequence.py` | (check) a recorded sequence with no row in the spreadsheet | `untabulated_sequence.json` |

Seconds each, with `0.Environment/run_madagascar.sh --pip-openpyxl`.
Needs: nothing else.
