#!/bin/bash
# Analyses the CSV files in esrs/data (no argument) or a study database (path to a .sqlite file).
DB=""
if [ -n "$1" ]; then DB="$(realpath "$1")"; fi
cd "$(dirname "$0")/../.." || exit 1
if [ -n "$DB" ]; then
  exec python3 -m esrs.userstudy.run_analysis --db "$DB"
else
  exec python3 -m esrs.userstudy.run_analysis
fi
