# Numerical-Methods-Project

```
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
.venv/bin/python -m pytest                       # tests
.venv/bin/python -m nmproj run A1                # experiment, saved in results/ (A1 to A7; A4_tune for ADAM)
.venv/bin/python tools/mutations.py             # known errors: do the tests notice?
.venv/bin/python tools/random_mutations.py 120 1 # the same with random errors
.venv/bin/python -m uvicorn app.server:app       # UI at http://127.0.0.1:8000
```

Third party: `nmproj/data/canonical_face_model.obj` (MediaPipe, Apache 2.0), Three.js 0.160.0 in `app/static/vendor` (MIT).
