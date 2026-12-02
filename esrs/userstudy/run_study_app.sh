#!/bin/bash
# Starts the participant web app. The database is $ESRS_DB (default: esrs_userstudy.sqlite
# in the repository root). Then open http://127.0.0.1:5000/
cd "$(dirname "$0")/../.." || exit 1
export ESRS_DB="${ESRS_DB:-esrs_userstudy.sqlite}"
exec python3 -m esrs.userstudy.app
