"""Shim so `uv run agent_cli.py` works, per the sponsor proposal."""

from kaggle_ml_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
