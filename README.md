# Discrete Convolution Explorer

Interactive local app for visualizing:
- `x[n]`
- `h[n]`
- `y[n] = x[n] * h[n]`
- intermediate alignment steps (`h[-m]`, `h[n-m]`, pointwise product, cumulative sum)

Built with Dash + Plotly, and designed to run locally on Ubuntu.

## Features

- Sidebar inputs for both `x[n]` and `h[n]`:
  - expression mode
  - sinusoid mode
  - CSV upload mode
- Global integer domain (`n_min`, `n_max`) for expression/sinusoid sampling.
- Convolution slider for output index `n0`, with live update of:
  - highlighted sample on `y[n]`
  - intermediate convolution plots at that `n0`
- Transport controls for `n0`:
  - `Back` (one sample)
  - `Play/Pause` (auto-step loop)
  - `Next` (one sample)
- Safe expression evaluator (no `eval`), including:
  - `u(...)` unit step
  - `delta(...)`
  - `sin`, `cos`, `exp`, `abs`, `sqrt`
  - constants `pi`, `e`
  - bracket style like `u[n-4]` is accepted.
  - adjacent grouped factors are accepted, e.g. `(n-3)(u[n-4]-u[n-8])`

## Quick Start

```bash
uv sync
uv run python main.py
```

Or with plain `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python main.py
```

Open:

`http://127.0.0.1:8050`

## Input Examples

- `u[n] - u[n-4]`
- `(n-3)(u[n-4]-u[n-8])`
- `delta[n-2] + 0.5*delta[n-5]`
- `sin(0.2*pi*n)`
- `1.2*cos(2*pi*0.08*n + 0.3)`

## CSV Formats

- One column: treated as values at `n = 0, 1, 2, ...`
- Two columns: first column is `n`, second is value
  - duplicate `n` entries are summed
  - missing integer indices between min/max are filled with `0`

## Notes

- Keep domain sizes moderate for responsiveness.
- `debug=True` is enabled in `main.py` for local development.
