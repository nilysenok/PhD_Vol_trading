"""Лестница XG5, расчётчик (критерий В2): командная строка. Порядок: `--control` → `--register` (до счёта) → `--dev` → `--full` → `--table`; `--check` — только чтение.
Потоки: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` задаёт вызывающий. Регистрация и результаты — в `REESTR.csv` этой копии через `common/reestr.py` (с блокировкой)."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4 import reg as T2reg
from models_v2.gl3v.t2s5 import calc as xc
from models_v2.gl3v.upr8 import evalr as E, gbm, spec as U

from . import decide, frames, series as SR, spec as S

NEW = ("XL1", "XL2", "XL3", "XL4", "XL5", "XL6")
TOL_M17, TOL_SER = 1e-6, 1e-9
ROWS = S.REZ / "ROWS.json"


def inputs_sha() -> str:
    """sha входов: ряды опор (K2, D1) и записанные ряды I4, I5."""
    h = hashlib.sha256()
    for p in sorted(set(E.ref_files("XG5")) | {str(U.series_path("XG5", k, st, s)) for k in ("I4", "I5") for st in ("dev", "add") for s in S.SEEDS3 if (k, st) != ("I4", "add")}):
        h.update(p.encode() + hashlib.sha256(open(p, "rb").read()).digest())
    return h.hexdigest()


def register(path=None) -> list:
    """14 пар (id, h = 5) до счёта: XL1…XL6 × К0/К1 и К0 у I4, I5; sha карточки, кода и входов — в примечании."""
    path = path or SR.REG
    if not (S.REZ / "REG_BEFORE.json").exists():  # число строк LAD.XG5 в реестре до регистрации (для отчёта)
        S.REZ.mkdir(parents=True, exist_ok=True)
        (S.REZ / "REG_BEFORE.json").write_text(json.dumps({"mine": sum(r["id"].startswith(S.PFX + ".") for r in reestr.read(path)), "time": pd.Timestamp.now().isoformat(timespec="seconds")}))
    note = f"LAD XG5; карточка {S.card_sha()[:16]}; входы {inputs_sha()[:16]}"
    out = []
    for i in S.reg_ids():
        _, _, st, v = i.split(".")
        obj = {"step": asdict(S.STEPS[st]), "variant": v, "kl": S.KL_OF[v], "card": S.card_sha()}
        reestr.register(i, S.TEAM, S.CYCLE, "dev", S.code_sha(), T2reg.sha_obj(obj), note, path, h=S.H)
        out.append(i)
    return out


def control(ctx) -> dict:
    """Контроль воспроизведения (гейт): (1) М17 I5·К1 dev/full и базы K2 из рядов = записанному до 1e-6; (2) K2 зерно 42, dev, пересчитан нашим кодом = ряд `T2S5.K2` до 1e-9;
    (3) I4 зерно 42, dev, пересчитан `gbm.xgb_series` = ряд UPR8 до 1e-9 (путь для add у I4)."""
    d = json.loads((U.DOCS / "decisions_XG5.json").read_text())
    i5, ref = next(s for s in d["steps"] if s["id"] == "UPR8.XG5.I5"), frames.refs("dev")
    m_dev = decide.own_m17(frames.final("I5", S.K1, "dev"), "dev")
    m_full = decide.own_m17(frames.final("I5", S.K1, "full"), "full")
    k2_dev, k2_full = decide.own_m17(ref["K2"], "dev"), decide.own_m17(frames.refs("full")["K2"], "full")
    res = {"I5K1_dev": [m_dev, i5["m17_dev"]], "I5K1_full": [m_full, d["full"]["m17_cand"]], "K2_dev": [k2_dev, i5["vs_base"]["m17_ref"]], "K2_full": [k2_full, d["full"]["m17_ref"]]}
    k2 = S.Step("K2", tuple(xc.group_names("F7", S.H)), 200, None, (42,), 1)
    mine, _ = SR.series(ctx, k2, 42, S.DEV_YEARS)
    ser = pd.read_parquet(U.ROOT / "data/regen/gl3v/T2/T2S5.K2_h5_dev_s42.parquet")
    res["K2_series_maxdiff"] = _maxdiff(mine, ser)
    cfg = gbm.XCfg(S.H, "F7", 1, 200, None, 1, "h0", S.SEEDS3, topk=4)
    mine4, _ = gbm.xgb_series(ctx, cfg, 42, S.DEV_YEARS)
    res["I4_series_maxdiff"] = _maxdiff(mine4, pd.read_parquet(U.series_path("XG5", "I4", "dev", 42)))
    ok = all(abs(a - b) <= TOL_M17 for a, b in (res[k] for k in ("I5K1_dev", "I5K1_full", "K2_dev", "K2_full"))) and res["K2_series_maxdiff"] <= TOL_SER and res["I4_series_maxdiff"] <= TOL_SER
    return {**res, "ok": bool(ok)}


def _maxdiff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    assert len(a) == len(b) and (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all() and (a["date"].to_numpy() == b["date"].to_numpy()).all(), "ключи рядов расходятся"
    return float(np.max(np.abs(a["F"].to_numpy() - b["F"].to_numpy())))


def _runs(step_id: str, stage: str) -> int:
    """Число обучений (моделей якорей × зёрна; у I4, I5 ещё модель отбора входов) по мета рядов."""
    n = 0
    for s in S.STEPS[step_id].seeds:
        p = (U.series_path("XG5", step_id, stage, s) if S.STEPS[step_id].existing and not (step_id == "I4" and stage == "add") else S.series_path(step_id, stage, s)).with_suffix(".json")
        n += len(json.loads(p.read_text())["models"]) * (2 if S.STEPS[step_id].existing else 1)
    return n


def dev(ctx, path=None) -> dict:
    """Dev всех шести новых ступеней (К0 и К1) и К0 у I4, I5; результаты dev — в реестр (qlike_dev) ровно один раз на пару."""
    for k in NEW:
        if not all(S.series_path(k, "dev", s).exists() for s in S.STEPS[k].seeds):
            SR.compute(k, "dev", ctx, path)
    ref, rows = frames.refs("dev"), {}
    for k in NEW + ("I4", "I5"):
        for v in S.VARIANTS:
            rows[S.rid(k, v)] = frames.dev_row(k, v, ref)
    for i in S.reg_ids():
        if not any(r["kind"] == "res" and r["id"] == i and r.get("h") == str(S.H) for r in reestr.read(path or SR.REG)):
            reestr.record(i, rows[i]["m17_dev"], path or SR.REG, h=S.H)
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    save({"dev": rows, "full": {}, "runs": {"dev": sum(_runs(k, "dev") for k in NEW), "full": 0}})
    return rows


def save(obj: dict) -> None:
    ROWS.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, default=float))


def full(ctx, path=None) -> dict:
    """Ворота на full: допущенные XL3…XL6 и I5 всегда; I4 (add: 3 зерна × 4 якоря) — только если какой-то из критериев В1, В2, В3 не решён ниже I4 (карточка разд. 6)."""
    st = json.loads(ROWS.read_text())
    ref = frames.refs("full")
    rows, devr = {}, st["dev"]
    order = [S.rid(k, v) for k, v in S.ladder()]
    for k in ("XL3", "XL4", "XL5", "XL6"):
        if not all(S.series_path(k, "add", s).exists() for s in S.STEPS[k].seeds):
            SR.compute(k, "add", ctx, path)
        for v in S.VARIANTS:
            rows[S.rid(k, v)] = frames.add_full(devr[S.rid(k, v)], ref)
    if any(x is None for x in decide.select(order, rows).values()):  # ниже I4 нет прошедшей хотя бы по одному критерию: следующая в ключе — I4
        if not all(S.series_path("I4", "add", s).exists() for s in S.SEEDS3):
            SR.compute_i4_add(ctx, path)
        for v in S.VARIANTS:
            rows[S.rid("I4", v)] = frames.add_full(devr[S.rid("I4", v)], ref)
    for v in S.VARIANTS:
        rows[S.rid("I5", v)] = frames.add_full(devr[S.rid("I5", v)], ref)
    st["full"] = rows
    st["runs"]["full"] = sum(_runs(k, "add") for k in ("XL3", "XL4", "XL5", "XL6")) + (_runs("I4", "add") if S.rid("I4", S.K1) in rows else 0)
    save(st)
    return rows


def main(argv: list) -> int:
    from . import report  # noqa: PLC0415
    if len(argv) != 1 or argv[0] not in ("--control", "--register", "--dev", "--full", "--table", "--check"):
        print("использование: --control | --register | --dev | --full | --table | --check", file=sys.stderr)
        return 2
    cmd = argv[0]
    if cmd == "--register":
        print("\n".join(register()))
        return 0
    if cmd == "--table":
        report.write()
        return 0
    if cmd == "--check":
        bad = report.check()
        print("\n".join(bad) if bad else "check: ok")
        return 1 if bad else 0
    ctx = xc.make_ctx(S.H)
    if cmd == "--control":
        res = control(ctx)
        S.REZ.mkdir(parents=True, exist_ok=True)
        (S.REZ / "CONTROL.json").write_text(json.dumps(res, indent=1, sort_keys=True))
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    print(f"{cmd}: строк {len({'--dev': dev, '--full': full}[cmd](ctx))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
