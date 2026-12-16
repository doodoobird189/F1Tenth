# Development (v2)

The v2 code lives in `src/f1tenth_rl/`. `full_rl/` is the archived v1 code and is excluded from
linting, type checks and tests.

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 automatically.

```bash
uv sync                                  # create .venv and install pinned dependencies
uv run python -m f1tenth_rl.track_files  # download track files into data/tracks/ (~4 MB, once)
```

## Checks (the same ones CI runs)

```bash
uv run ruff check          # lint
uv run ruff format --check # formatting (run `uv run ruff format` to fix)
uv run pyright             # type check: strict for src/, standard for tests/
uv run pytest              # tests; any unexpected warning fails the run
```

## Layout

| Path | What |
|---|---|
| `src/f1tenth_rl/` | The package |
| `tests/` | Unit tests and simulator smoke tests |
| `third_party/f110_gym/` | Vendored simulator core, unmodified (see `VENDORED.md`) |
| `data/tracks/` | Downloaded track files (gitignored, GPL-3.0) |
| `docs/decisions/` | Architecture decision records |
