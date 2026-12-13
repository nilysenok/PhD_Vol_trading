"""Общие помощники тестов регистратора W1 (не тест). Независимы от кода автора (hashlib, json, pandas); только копии в tmp_path.
Модуль под тестом — боевой; при `W1_MUT_DIR` — копия `w1_reg.py` оттуда (`test_s18_w1_reg_mut.py`). Контракт N — `W1_STAT_PLAN.md` разд. 5: единые 933 / 3571."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd


def _module():
    d = os.environ.get("W1_MUT_DIR")
    if not d:
        from models_v2.s18 import w1_reg
        return w1_reg
    spec = importlib.util.spec_from_file_location("w1_reg_under_test", Path(d) / "w1_reg.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


RG = _module()
BATTLE = (RG.CKPT, RG.TRIALS)
NOW = "01.01.2026 00:00:00"
HEAD = "id,name,formula,params,status,registered_at\n"
OLD = 'S0,имя,ф,п,зарегистрирована,10.11.2026 04:21:03\nS1,имя,"a, b",п,зарегистрирована,10.11.2026 04:21:03\n'   # байт-в-байт как pandas to_csv
KEYS = {"S.RR.registered": dict(n=885, n_wide=3475), "S.AA.registered": dict(n=2000, n_wide=9000), "S.CC.eval": dict(n=999, n_wide=9999),
        "S.DD.registered": dict(note="без n"), "plain": {"x": 1}, "list": [1, 2]}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(cp) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def world(tmp: Path, extra=None) -> dict:
    (tmp / "ALL_TRIALS.csv").write_text(HEAD + OLD, encoding="utf-8")
    (tmp / "CHECKPOINT.json").write_text(dump({**KEYS, **(extra or {})}), encoding="utf-8")
    return dict(trials=tmp / "ALL_TRIALS.csv", ckpt=tmp / "CHECKPOINT.json", tmp=tmp)


def team(w: dict, x: str = "A", ids=None, extra=None) -> dict:
    ids = ids or ["%s%d" % (x, i) for i in (1, 2, 3)]
    docs, out = w["tmp"] / "docs" / x, w["tmp"] / "out" / x
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "CARD.md").write_text("карточка %s\n" % x, encoding="utf-8")
    rows = [dict(id=i, name="имя " + i, formula="a, b = %s" % i, params="п", status="зарегистрирована", **(extra or {})) for i in ids]
    (docs / "REG.json").write_text(json.dumps(dict(team=x, card_sha256=sha(docs / "CARD.md"), rows=rows, note="н"), ensure_ascii=False), encoding="utf-8")
    return dict(team=x, trials=w["trials"], ckpt=w["ckpt"], docs=docs, out=out, now=NOW)


def snap(kw: dict) -> dict:
    return dict(t=sha(kw["trials"]), c=sha(kw["ckpt"]), docs={p.name: sha(p) for p in sorted(kw["docs"].iterdir())},
                out=sorted(str(p) for p in kw["out"].rglob("*")) if kw["out"].exists() else [])


def chk(kw: dict) -> list:
    return RG.check(kw["team"], trials=kw["trials"], ckpt=kw["ckpt"], docs=kw["docs"], out=kw["out"])


def reg(kw: dict) -> int:
    return RG.register(**kw)


def key_of(kw: dict, team_: str = "A") -> dict:
    return json.loads(kw["ckpt"].read_text(encoding="utf-8"))["S.W1.%s.registered" % team_]


def rewrite_reg(kw: dict, f) -> None:
    p = kw["docs"] / "REG.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    f(m)
    p.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")


def edit_key(kw: dict, **ch) -> None:
    cp = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
    cp["S.W1.A.registered"].update(ch)
    kw["ckpt"].write_text(dump(cp), encoding="utf-8")


def edit_trials(kw: dict, f) -> None:
    df = pd.read_csv(kw["trials"], dtype=str, keep_default_na=False)
    f(df)
    df.to_csv(kw["trials"], index=False, lineterminator="\n")


def append_row(kw: dict, row: str) -> None:
    kw["trials"].write_text(kw["trials"].read_text(encoding="utf-8") + row, encoding="utf-8")
