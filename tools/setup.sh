#!/usr/bin/env bash
# One-time setup for pu_phytodx (macOS Apple Silicon; Linux works too).
#
#   cd ~/pu_phytodx && ./tools/setup.sh            # the benchmark code + the colour-histogram baseline
#   cd ~/pu_phytodx && ./tools/setup.sh --models   # also PyTorch and the foundation-model libraries
#
# Makes .venv/ (Python 3.14 when it is there) and installs phytodx into it. Everything stays in this
# folder (delete .venv/ to undo). Log: log/setup_<time>.log
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p log
LOG="$ROOT/log/setup_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
trap 'printf "\n\033[1;31mERROR:\033[0m setup failed at line %s: %s\nLog: %s\n" "$LINENO" "$BASH_COMMAND" "$LOG" >&2' ERR

EXTRAS="dev"
[[ "${1:-}" == "--models" ]] && EXTRAS="dev,models"

step "Choosing Python"
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for cand in /opt/homebrew/bin/python3.14 "$(command -v python3.14 2>/dev/null || true)" \
              "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then PY="$cand"; break; fi
  done
fi
[[ -n "$PY" ]] || die "No Python found: brew install python@3.14 (or PYTHON=/path/to/python3)"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "$PY is older than 3.10"
echo "    $PY ($("$PY" -c 'import platform; print(platform.python_version())'))"

step "Virtual environment (.venv)"
[[ -x .venv/bin/python ]] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip >/dev/null

step "Installing phytodx [$EXTRAS]"
.venv/bin/python -m pip install -e ".[$EXTRAS]"

step "Tests"
.venv/bin/python -m pytest -q

step "Done"
echo "    source .venv/bin/activate && phytodx status"
echo "    Log: $LOG"
