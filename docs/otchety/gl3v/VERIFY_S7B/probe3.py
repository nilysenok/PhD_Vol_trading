"""Проба LightGBM h5 (служебный файл проверяющего): эффективные параметры, состав 23 признаков, мета рядов автора."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb  # noqa: E402

from models_v2.gl3v.t3 import eng  # noqa: E402
from models_v2.gl3v.t3s2 import spec as S2  # noqa: E402
from models_v2.gl3v.common import data  # noqa: E402

spec, names, R = S2.spec_of(S2.state_dict({"hp": "common", "retr": 2}))
print("lightgbm", lgb.__version__)
print("spec", json.dumps({k: v for k, v in spec.items() if k != "hp_by_year"}, ensure_ascii=False), "names", names, "R", R)
print("hp_by_year[2017]", spec["hp_by_year"]["2017"], "== [2025]", spec["hp_by_year"]["2017"] == spec["hp_by_year"]["2025"])
for Y in (2017, 2025):
    print(Y, "params n=250", eng._params(spec, 5, 42, Y, 250))
print("params ES", eng._params(spec, 5, 42, 2017, None))
pr, X, y, cols = eng.matrix(5, spec["feat"], "full")
print(X.shape, len(cols))
print("OWN_FEATURES", data.OWN_FEATURES)
m = json.loads((ROOT / "data/regen/gl3v/T3/T3S4.h5.F15.h5.s42.json").read_text())
print({k: v for k, v in m.items() if k not in ("models", "features")})
print("features", m["features"])
print(m["models"][:2])
print("pr cols", [c for c in pr.columns if c not in cols][:20], pr.shape)
