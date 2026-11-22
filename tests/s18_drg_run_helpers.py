"""RG, T1: состояние «зарегистрировано» во временном каталоге и синтетические данные для `run` / `check` / `require` (тестов в этом файле нет). Боевые файлы не пишутся."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import s18_drg_helpers as H

IDS = ("RG-e", "RG-r", "RG-s")
HDR = "id,name,formula,params,status,registered_at\n"


def sha(p) -> str:
    return H.sha(p)


def reg_state(tmp, tail: bool = True) -> Path:
    """Корень с ALL_TRIALS (RG-строки, затем хвост ZZ), CHECKPOINT с ключом S.RG.registered, REG.json, ADMIT.json (admitted = true), копией DX_T4.csv."""
    r = Path(tmp)
    rg = r / "docs/otchety/harj_struct/DRE/RG"
    rg.mkdir(parents=True)
    (r / "docs/otchety/harj_struct/DRE/DX").mkdir(parents=True)
    (r / "docs/otchety/harj_x1").mkdir(parents=True)
    (rg / "REG.json").write_text('{"v": "drg-reg-1"}', encoding="utf-8")
    (rg / "ADMIT.json").write_text(json.dumps({"v": "drg-admit-1", "admitted": True}), encoding="utf-8")
    shutil.copy(H.ROOT / "docs/otchety/harj_struct/DRE/DX/DX_T4.csv", r / "docs/otchety/harj_struct/DRE/DX/DX_T4.csv")
    rows = [HDR] + ["%s,n,f,p,s,01.01.2026 00:00:00\n" % i for i in IDS] + (["ZZ,n,f,p,s,01.01.2026 00:00:00\n"] if tail else [])
    (r / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("".join(rows), encoding="utf-8")
    key = dict(ids=list(IDS), reg_sha256=sha(rg / "REG.json"), admit_sha256=sha(rg / "ADMIT.json"))
    (r / "docs/otchety/harj_x1/CHECKPOINT.json").write_text(json.dumps({"S.RG.registered": key}, indent=1, sort_keys=True), encoding="utf-8")
    return r


def data(seed: int = 42220, n: int = 700):
    """Синтетические d, t⁺, rv, W9, DRe, DRr и склад (dates, rv сессии d = RV_d там, где пара есть) — без реальных данных."""
    from models_v2.s18 import drg_rule as R
    import s18_drg_checks as C
    d, tp, rv, W, E, Rr = C.rnd_frame(seed, n)
    L = R.labels(d, tp, rv)
    store = dict(dates=d.copy(), rv=np.where(np.isfinite(L["rv_d"]), L["rv_d"], 0.0))
    return dict(d=d, tp=tp, rv=rv, W9=W, DRe=E, DRr=Rr, shas={}), store


def break_state(r: Path, how: str) -> None:
    """Разрушает один элемент регистрации (для require / run)."""
    ck, tr = r / "docs/otchety/harj_x1/CHECKPOINT.json", r / "docs/otchety/harj_x1/ALL_TRIALS.csv"
    rg = r / "docs/otchety/harj_struct/DRE/RG"
    cp = json.loads(ck.read_text(encoding="utf-8"))
    if how == "no_key":
        ck.write_text("{}", encoding="utf-8")
    elif how == "ids_incomplete":
        cp["S.RG.registered"]["ids"] = ["RG-e", "RG-r"]
        ck.write_text(json.dumps(cp), encoding="utf-8")
    elif how == "missing_id":
        tr.write_text("".join(x for x in tr.read_text(encoding="utf-8").splitlines(True) if not x.startswith("RG-s,")), encoding="utf-8")
    elif how == "reg_sha":
        (rg / "REG.json").write_text('{"v": "drg-reg-1", "x": 1}', encoding="utf-8")
    elif how == "no_admit":
        (rg / "ADMIT.json").unlink()
    elif how == "admit_false":
        (rg / "ADMIT.json").write_text(json.dumps({"v": "drg-admit-1", "admitted": False}), encoding="utf-8")
    elif how == "admit_false_sha_ok":              # ADMIT с admitted = false, а ключ уже хранит его sha: отказ обязан сработать именно по admitted
        (rg / "ADMIT.json").write_text(json.dumps({"v": "drg-admit-1", "admitted": False, "x": 2}), encoding="utf-8")
        cp["S.RG.registered"]["admit_sha256"] = sha(rg / "ADMIT.json")
        ck.write_text(json.dumps(cp), encoding="utf-8")
    elif how == "admit_sha":
        (rg / "ADMIT.json").write_text(json.dumps({"v": "drg-admit-1", "admitted": True, "x": 1}), encoding="utf-8")
    elif how == "no_trials":
        tr.unlink()
    else:
        raise ValueError(how)


BREAKS = ("no_key", "ids_incomplete", "missing_id", "reg_sha", "no_admit", "admit_false", "admit_false_sha_ok", "admit_sha", "no_trials")
