#!/usr/bin/env python3
"""CLI entry point: ``python main.py demo|bench|search|plot``.

Equivalent to ``python -m vector_db ...``.  (A top-level ``vector_db.py``
cannot coexist with the ``vector_db/`` package, so the script is main.py.)
"""

from vector_db.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
