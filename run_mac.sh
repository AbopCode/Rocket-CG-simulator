#!/usr/bin/env bash
# Rocket CG Simulator - macOS / Linux launcher.
# First run: creates .venv and installs the requirements (needs internet once).
# Extra arguments are passed through, e.g.  ./run_mac.sh --safe
set -e
cd "$(dirname "$0")"

if [ ! -f .venv/installed.ok ]; then
    echo "=== First run: setting up the Python environment (needs internet, 2-5 minutes) ==="
    if [ ! -x .venv/bin/python ]; then
        PY=""
        for cand in python3.13 python3.12 python3.11 python3; do
            if command -v "$cand" >/dev/null 2>&1 && \
               "$cand" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)'; then
                PY="$cand"; break
            fi
        done
        if [ -z "$PY" ]; then
            echo "Python 3.11-3.13 not found. Install one from https://www.python.org and try again."
            exit 1
        fi
        "$PY" -m venv .venv
    fi
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
    touch .venv/installed.ok
fi

exec .venv/bin/python -m rocketcg "$@"
