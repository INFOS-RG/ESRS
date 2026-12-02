"""CLI: analyse the ESRS user study.

    python3 -m esrs.userstudy.run_analysis                    # CSV files in esrs/data
    python3 -m esrs.userstudy.run_analysis --data DIR         # another CSV folder
    python3 -m esrs.userstudy.run_analysis --db esrs_userstudy.sqlite

Run from the repository root. Isolated mode
(python3 -I -m ...) cannot import the package this way; see esrs/userstudy/README.md.
"""
from .analysis import main

if __name__ == "__main__":
    raise SystemExit(main())
