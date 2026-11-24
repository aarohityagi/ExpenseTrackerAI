#!/usr/bin/env bash
# Runs the checks this project treats as its definition of done, in order, and stops at the first failure.
# The list is an assumption (the original definition was not available): see "Definition of done" in README.md.
# Checks that need a package that is not installed are reported as SKIPPED, never as passed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
SKIPPED=()
WORK="$(mktemp -d)"
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
  rm -rf "$WORK"
}
trap cleanup EXIT

step() { printf '\nstep %s: %s\n' "$1" "$2"; }
have() { "$PY" -c "import $1" 2>/dev/null; }
free_port() { "$PY" -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])"; }
fetch() { "$PY" - "$1" <<'PYEOF'
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=3) as r:
    print(r.status, r.read(80).decode("utf-8", "replace").replace("\n", " "))
PYEOF
}
wait_for() {  # url, log file, seconds
  for _ in $(seq 1 "$3"); do
    if fetch "$1" >"$WORK/last_fetch" 2>/dev/null; then cat "$WORK/last_fetch"; return 0; fi
    sleep 1
  done
  echo "no answer from $1 after $3 seconds; server log:"; cat "$2"; return 1
}

step 1 "pytest with no LLM configured (the tests also block network access themselves)"
env -u LLM_BASE_URL -u LLM_MODEL -u LLM_API_KEY -u LLM_TIMEOUT_S -u LLM_CACHE_DIR \
    -u LLM_PRICE_IN_PER_M -u LLM_PRICE_OUT_PER_M "$PY" -m pytest -q -rs

step 2 "the ambiguous date 05-11-26 is 5 November, never 11 May"
"$PY" -m pytest -q tests/test_normalize.py -k "ambiguous_date or day_first"

step 3 "the synthetic dataset is byte identical across runs and matches the committed file"
"$PY" scripts/make_synthetic.py --out "$WORK/a.csv"
"$PY" scripts/make_synthetic.py --out "$WORK/b.csv" >/dev/null
cmp "$WORK/a.csv" "$WORK/b.csv"
cmp "$WORK/a.csv" data/labeled/synthetic.csv
echo "identical: $(sha256sum "$WORK/a.csv" | cut -c1-16)"

step 4 "how many test-split messages no regex parser handles (a count from the script)"
"$PY" scripts/parse_report.py --split test

step 5 "evaluation on the test split, then the README results block"
"$PY" scripts/evaluate.py
"$PY" scripts/render_results.py
"$PY" - <<'PYEOF'
import json
r = json.load(open("results/results.json"))
c = r["extraction"]["regex_only"]["overall"]["overall"]
print(f"regex only, all five fields right: {c['correct']}/{c['n']}; llm only: {r['extraction']['llm_only']['status']}; hybrid: {r['extraction']['hybrid']['status']}")
PYEOF

step 6 "anomaly detection on injected synthetic anomalies"
"$PY" scripts/evaluate_anomaly.py --iforest

step 7 "nothing private is tracked by git"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git ls-files | grep -E '(^|/)\.env$|^data/labeled/real|\.db$|\.db-journal$|^\.cache/|failures_real\.csv$'; then
    echo "tracked files that must stay private (listed above)"; exit 1
  fi
  echo "no .env, real data, database or cache file is tracked"
else
  echo "not a git checkout"; SKIPPED+=("private-file check (not a git checkout)")
fi

step 8 "the API starts and /docs loads"
if have fastapi && have sqlalchemy && have uvicorn; then
  PORT="$(free_port)"
  PYTHONPATH=src TRACKER_DB_URL="sqlite:///$WORK/api.db" "$PY" -m uvicorn tracker.api:app --host 127.0.0.1 --port "$PORT" >"$WORK/api.log" 2>&1 &
  PIDS+=("$!")
  wait_for "http://127.0.0.1:$PORT/docs" "$WORK/api.log" 40
  fetch "http://127.0.0.1:$PORT/openapi.json"
  echo "startup log:"; cat "$WORK/api.log"
else
  echo "SKIPPED: fastapi, sqlalchemy or uvicorn is not installed"; SKIPPED+=("API startup")
fi

step 9 "the dashboard starts"
if have streamlit && have fastapi && have sqlalchemy; then
  PORT="$(free_port)"
  TRACKER_DB_URL="sqlite:///$WORK/dash.db" "$PY" -m streamlit run dashboard/app.py --server.headless true \
    --server.port "$PORT" --browser.gatherUsageStats false >"$WORK/dash.log" 2>&1 &
  PIDS+=("$!")
  wait_for "http://127.0.0.1:$PORT/_stcore/health" "$WORK/dash.log" 60
  echo "startup log:"; cat "$WORK/dash.log"
else
  echo "SKIPPED: streamlit, fastapi or sqlalchemy is not installed"; SKIPPED+=("dashboard startup")
fi

printf '\nrun_all: every check that could run passed.\n'
if [ "${#SKIPPED[@]}" -gt 0 ]; then
  printf 'NOT RUN here (%s):\n' "${#SKIPPED[@]}"
  printf '  - %s\n' "${SKIPPED[@]}"
fi
