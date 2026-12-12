"""Allow launching with `python -m transcribe`."""

from transcribe.main import main

if __name__ == "__main__":
    raise SystemExit(main())
