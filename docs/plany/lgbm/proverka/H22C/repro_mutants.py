"""G5: мутанты в памяти (модуль-подмена mutplug.py из scratch, код автора на диске не меняется).
Использование: MUT=M1 python3 repro_mutants.py  → числа мутанта (М17 и эффект к F3 / к немутированному S3) и флаги вердиктов.
Тесты автора на мутанте: MUT=M1 python3 -m pytest -p mutplug tests/test_gl3v_lgbm_h22c_*.py -q (PYTHONPATH = scratch)."""
import json
import os
import sys

SCR = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/6448fdf1-f6ed-4b0f-a82f-5f6adf9c5a67/scratchpad/prov_h22c/"
sys.path.insert(0, SCR)
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22C")
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm")
import mutplug  # noqa: E402,F401  (применяет MUT из окружения)
import h22c_own as C  # noqa: E402
from models_v2.gl3v.lgbm_h22c import run  # noqa: E402

ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v"


def main():
    R = run.build(ROOT, check_file=False)
    D, S = R["e"].D, R["S"]
    out = {"MUT": os.environ.get("MUT", "base")}
    for nm in ("S3", "CAP", "CAL", "S4", "MON.ALL"):
        m = C.metrics(D, S["F3"], S[nm])
        out[nm] = dict(m17=round(m["m17"], 6), к_F3=round(m["eff"], 3), p=round(m["p"], 3), yrs=m["years"])
    fl = R["fl"]
    out["flags"] = dict(cap=bool(fl["cap"][0]), cal=bool(fl["cal"][0]), use_cal=fl["use_cal"], s4=bool(fl["s4"][0]), MON=str(fl["ens"]["MON"])[:140])
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
