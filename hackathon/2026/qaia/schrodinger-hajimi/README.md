# Schrödinger Hajimi / QAIA submission

Submission for the 2026 QAIA hackathon track.

## Files

- `main.py`: Max-Cut solver.
- `requirements.txt`: runtime dependencies.

## Run

Place `Graph_data/` beside `main.py`, then run:

```bash
pip install -r requirements.txt
python main.py
```

The solver uses MindQuantum QAIA when available and falls back to its included NumPy implementation otherwise.
