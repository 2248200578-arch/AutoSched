# AutoSched — Genetic Algorithm for Automated University Timetabling

AutoSched assigns every course event to a timeslot and room while minimizing hard-constraint violations and timetable-quality penalties. The core optimizer uses only the Python standard library.

## Project scope

The included teaching instance contains **19 course events, 6 student groups, 4 lecturers, 4 rooms, and 20 timeslots**. It is synthetic and is not presented as real university data.

### Hard constraints

- No room, lecturer, or student-group clashes.
- Room capacity must be sufficient.
- Lecture/lab room type must match.
- Lecturer availability must be respected.

### Soft constraints

- Avoid the 16:00–18:00 period.
- Avoid more than two sessions per student group or lecturer per day.
- Reduce unused seat capacity.

## Run the demo

```bash
python autosched.py --seed 117 --output outputs
```

Outputs:

- `outputs/best_timetable.csv` — generated master timetable.
- `outputs/metrics.json` — configuration and measured result.

## Reproduce the report experiment

```bash
python run_experiments.py
python make_assets.py
```

The experiment runs 30 GA seeds and 30 random-search seeds with the same 20,080-evaluation budget per run. It overwrites the report metrics and timetable with the newly measured results.

## Run tests

```bash
python -m unittest -v test_autosched.py
```

## Main files

- `autosched.py` — data model, objective function, GA, random-search baseline, CLI, CSV export.
- `run_experiments.py` — reproducible multi-run benchmark.
- `make_assets.py` — result charts, timetable figure, generated HTML report, optional MP4 demo.
- `test_autosched.py` — regression tests.

## Presentation links

Upload the supplied demo video and source code to your group's preferred YouTube/GitHub/cloud accounts, then replace the clearly marked submission placeholders on the final PPT slide. Do not submit placeholder URLs as public links.
