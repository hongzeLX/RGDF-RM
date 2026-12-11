#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m pytest -q tests
TMP="$(mktemp -d -t rgdf_rm_smoke_XXXXXX)"
trap 'rm -rf "$TMP"' EXIT
python - "$TMP" <<'PYCODE'
from rgdf_rm.eval_structured import ensure_bank
from pathlib import Path
import sys
ensure_bank(Path(sys.argv[1])/'small.npz',20,8,2,seed=20261231)
PYCODE
python -m rgdf_rm.cli train --case B1 --dim 20 --seed 2101 --device cpu --pilot --steps 2 --m 2 --eval-every 2 --test-bank "$TMP/small.npz" --out "$TMP/B1_smoke"
python - "$TMP" <<'PYCODE'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])/'B1_smoke'/'result.json'
r=json.loads(p.read_text())
assert r['status']=='PILOT_NONPAPER' and r['optimizer_steps']==2
print('CPU smoke PASS, output explicitly labeled non-paper pilot')
PYCODE
