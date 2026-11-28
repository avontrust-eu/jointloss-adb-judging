# Dependency sets

The repository-root `requirements.txt` is the standard installation file. The files in this folder provide exact or task-specific dependency sets for release review, quantum simulation, document generation, and circuit rendering.

Run installation commands from the repository root:

```bash
python -m pip install -r requirements/review.txt
python -m pip install -r requirements/quantum.txt
python -m pip install -r requirements/docs.txt
python -m pip install -r requirements/quantum-drawing.txt
```

`lock.txt` records the reviewed exact environment. `compatible.txt` lists supported version ranges. Install only the sets required for the work you plan to run.
