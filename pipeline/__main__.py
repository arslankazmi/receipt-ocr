"""Entry point so ``python -m pipeline …`` works."""
from pipeline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
