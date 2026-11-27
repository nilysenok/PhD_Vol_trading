"""Р2-U: регистрация (до счёта) и расчёт рядов упрощения на full. T1 — `c2_engine.forecast(K6x0, h, "full")`;
T2 — `steps.run_config` на Ctx full с побитно той же спецификацией, что у записанного dev-ряда (мета `*_meta.json`)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t1c2 import c2_engine, c2_spec
from models_v2.gl3v.t2 import ctx as C, steps
from models_v2.gl3v.t2.spec import Spec
from models_v2.gl3v.upr import series, spec as S

YEARS = tuple(range(2017, 2027))
HERE = Path(__file__).parent


def code_sha(team: str) -> str:
    """sha расчётного кода ряда: код движка команды (T1 — замыкание c2_engine, T2 — steps.code_sha) + модули upr (spec, calc)."""
    base = c2_engine.code_sha() if team == "T1" else steps.code_sha()
    return hashlib.sha256(base.encode() + b"".join((HERE / n).read_bytes() for n in ("spec.py", "series.py", "calc.py"))).hexdigest()


def spec_of(cell: S.Cell):
    """T1 — cfg K6x0 цикла 2; T2 — Spec из меты записанного dev-ряда кандидата (побитно та же спецификация)."""
    if cell.team == "T1":
        return c2_spec.DIAG["K6x0"][0]
    return Spec(**json.loads(S.meta_path(cell.simple_dev, cell.h).read_text())["spec"])


def params_sha(cell: S.Cell) -> str:
    sp = spec_of(cell)
    d = {"cfg": c2_engine.cfg_full(sp)} if cell.team == "T1" else {"spec": sp.d(), "seeds": list(S.SEEDS)}
    return hashlib.sha256(json.dumps({**d, "h": cell.h, "scope": "full", "dev_ref": cell.simple_dev, "years": list(YEARS)},
                                     sort_keys=True, default=str).encode()).hexdigest()


def register_all(reg: Path = reestr.REESTR, cells=S.CELLS) -> int:
    """Строки реестра ДО счёта: (uid, h) для каждой ячейки; повтор пары — не ошибка. Возвращает число новых строк."""
    n = 0
    for c in cells:
        try:
            reestr.register(c.uid, c.team, S.CYCLE, "full", code_sha(c.team), params_sha(c), path=reg, h=c.h,
                            note=f"упрощение (10): кандидат вместо {c.precise_full}, full 2017–2026; dev-ряд {c.simple_dev}")
            n += 1
        except reestr.RegistryError as e:
            if "уже зарегистрирована" not in str(e):
                raise
    return n


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp)
    os.replace(tmp, path)


def _write_meta(cell: S.Cell, secs: dict, out: Path) -> None:
    mp = out / S.meta_path(cell.uid, cell.h).name
    old = json.loads(mp.read_text())["secs"] if mp.exists() else {}
    meta = {"id": cell.uid, "h": cell.h, "scope": "full", "code_sha": code_sha(cell.team), "params_sha": params_sha(cell),
            "dev_ref": cell.simple_dev, "secs": {**old, **secs}, "nthread": 1}
    if cell.team == "T2":
        meta["spec"] = spec_of(cell).d()
    mp.write_text(json.dumps(meta, indent=1, sort_keys=True))


def _reg_row(cell: S.Cell, reg: Path) -> dict:
    rows = [r for r in reestr.read(reg) if r["kind"] == "reg" and r["id"] == cell.uid and r["h"] == str(cell.h)]
    if not rows:
        raise SystemExit(f"{cell.uid} h={cell.h}: нет строки реестра — расчёт без регистрации запрещён")
    if rows[0]["code_sha"] != code_sha(cell.team) or rows[0]["params_sha"] != params_sha(cell):
        raise SystemExit(f"{cell.uid} h={cell.h}: код или параметры изменены после регистрации — нужен новый id")
    return rows[0]


def _frames_d1(cell: S.Cell, out: Path) -> float:
    ds =[evalq.d1(evalq.align({"m": f}), ["m"])["m"] for f in series.load(cell.uid, cell.h, out)]
    return float(sum(ds) / len(ds))


def compute(cell: S.Cell, out: Path = S.OUT, reg: Path = reestr.REESTR) -> None:
    """Расчёт ряда ячейки (регистрация обязана быть); готовый ряд не перезаписывается — продолжается с диска."""
    _reg_row(cell, reg)
    sp, secs = spec_of(cell), {}
    if cell.team == "T1":
        p = out / f"{cell.uid}_h{cell.h}.parquet"
        if not p.exists():
            t0 = time.time()
            _save(c2_engine.forecast(sp, cell.h, "full"), p)
            secs["all"] = round(time.time() - t0, 1)
    else:
        assert sp.level == "S0", "уровень S1–S4 не предусмотрен"
        cx = None
        for seed in S.SEEDS:
            p = out / f"{cell.uid}_h{cell.h}_s{seed}.parquet"
            if p.exists():
                continue
            cx = cx or C.Ctx(cell.h, sp.feat, sp.extra, sp.cols8, scope="full")
            t0 = time.time()
            _save(steps.run_config(cx, sp, seed, years=YEARS), p)
            secs[str(seed)] = round(time.time() - t0, 1)
    if secs:
        _write_meta(cell, secs, out)
    if not any(r["kind"] == "res" and r["id"] == cell.uid and r["h"] == str(cell.h) for r in reestr.read(reg)):
        reestr.record(cell.uid, _frames_d1(cell, out), path=reg, h=cell.h)  # qlike_dev: D1 full 2017–2025, как у T1/T2 full


def run(cells=S.CELLS) -> None:
    n = register_all(cells=cells)  # все пары — до первого расчёта
    print(f"зарегистрировано новых пар: {n}", flush=True)
    for c in cells:
        compute(c)
        print(f"{c.uid} h={c.h}: готово", flush=True)
