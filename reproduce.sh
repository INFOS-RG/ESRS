#!/usr/bin/env bash
# Reproduces every result in esrs/results/ from the code and the data in esrs/data/.
#
#   ./reproduce.sh                    about 10 minutes on one CPU core
#   PYTHON=python3.12 ./reproduce.sh  choose the interpreter
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
R=esrs/results

"$PY" -m esrs.datacheck
"$PY" -m unittest discover -s tests

"$PY" -m esrs.esrs_offline_multiseed --force       # seeds 1 to 10 -> $R/offline/seed*.json
"$PY" -m esrs.summarise "$R/offline" | tee "$R/summary.txt"
"$PY" -m esrs.esrs_make_tables "$R/offline"         # -> $R/tables/
"$PY" -m esrs.esrs_make_figures "$R/offline"        # -> $R/figures/
"$PY" -m esrs.userstudy.run_analysis | tee "$R/userstudy_analysis.txt"
echo "Done. Results are in $R/"
