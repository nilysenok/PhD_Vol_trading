"""LEST HJ1: выбор по В1-Ж348 (решение владельца 03.12.2026, отступление от В2 после просмотра результатов; карточка LESTNICA.md, разд. 11).

Правило: ступени в порядке карточки; допущена ступень с d, w, m, J и переоценкой не реже раза в 2 года; выбирается первая допущенная с М17 full ≤ 0,97 × цель.
Пороги устойчивости (1,0 %, 14 из 17, 4 из 5, кризис) ступень НЕ отсекают — печатаются справочно. Новых обучений нет: читаются ряды ступеней из `rezultat/`-расчёта (`LEST/HJ1`)
и сохранённые ряды выпуска (R9 — роль simple в `FIX_h1.json`, точная — роль exact). Прежние выходы `rezultat/*.csv`, `REZULTAT.md` не меняются; новые — `rezultat/V1/`.
"""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core, series as sser

from . import b2, calc, spec as S

FIX = S.ROOT / "docs/otchety/gl3v/FIX/FIX_h1.json"
OUT = S.REZ / "V1"
REEST_MAX = 2  # не реже раза в 2 года
C22 = ("2022-02-01", "2022-04-30")  # окно добавлено дирижёром по слову «кризисам»; только full, справочно
W = ("dev", "full")
FINAL_CX = {"params": 26, "est": {"dev": 5, "full": 9}}  # LESTNICA.md табл. 1.3, строка «верх»: 26 параметров, раз в год (5 / 9 переоценок)


def admitted(r: dict) -> bool:
    """HAR-J (d, w, m, J) и переоценка не реже раза в 2 года (None — одна оценка на старте: не допущена)."""
    return bool(r["d"] and r["w"] and r["m"] and r["J"] and r["reest_years"] is not None and r["reest_years"] <= REEST_MAX)


def choose(rows: list, gate: float):
    """В1-Ж348: первая по порядку лестницы допущенная ступень с М17 full ≤ ворот; пороги устойчивости не участвуют; нет такой — None."""
    for r in sorted(rows, key=lambda r: r["n"]):
        if admitted(r) and r["m17_full"] <= gate:
            return r["name"]
    return None


def fix_version(role: str) -> dict:
    v = [x for x in json.loads(FIX.read_text(encoding="utf-8"))["versions"] if x["role"] == role and x["model"] == "HAR-J"]
    if len(v) != 1:
        raise SystemExit(f"FIX_h1.json: роль {role!r} HAR-J — {len(v)} записей, ожидалась одна")
    return v[0]


def _paths(v: dict) -> dict:
    ks = [k for k in v["series"] if "KL1.dev" in k or "KL1.full" in k or ".R9." in k]  # ряды окон dev / full (не сырой ряд T1-FULL-FINAL)
    return {w: S.ROOT / next(k for k in ks if f".{w}." in k) for w in W}


def frames() -> dict:
    """{ключ: {окно: кадр}}: ступени лестницы (S.ALL), R9 (роль simple) и точная FINAL + КЛ1 (роль exact) из манифеста выпуска. Окна проверяются (не позже 2025)."""
    fr = {s.name: {w: pd.read_parquet(S.series_path(s.name, w)) for w in W} for s in S.ALL}
    for key, role in (("R9", "simple"), ("FINAL", "exact")):
        fr[key] = {w: sser.read_frame(p) for w, p in _paths(fix_version(role)).items()}
    for k, d in fr.items():
        for w in W:
            calc.check_window(d[w], w, ("date",))
    return fr


def m17_own(fr: pd.DataFrame, w: str) -> tuple:
    L = core.pair_losses([fr], [fr], S.H, w)
    core.require_years(L, w)
    return float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS[w]))["a"]), len(L)


def _pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def pair(cand: pd.DataFrame, ref: pd.DataFrame, w: str) -> dict:
    """Кандидат против ссылки на общих строках окна: потери % по бумагам и годам, число бумаг и лет «хуже» (М17 больше), кризисные окна. 17 бумаг обязательно."""
    L = core.pair_losses([cand], [ref], S.H, w)
    core.require_years(L, w)
    T = m17.per_ticker(L, ["a", "b"], WINDOWS[w])
    m17.m17(T)
    Y, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS[w])
    lo, hi = S.thresholds()["crisis"]
    return {"loss": _pct(float(T["a"].mean()), float(T["b"].mean())), "tick": {t: _pct(T.at[t, "a"], T.at[t, "b"]) for t in T.index}, "year": {int(y): _pct(Y.at[y, "a"], Y.at[y, "b"]) for y in Y.index},
            "worse_t": int((T["a"] > T["b"]).sum()), "n_t": len(T), "worse_y": int((Y["a"] > Y["b"]).sum()), "n_y": len(Y),
            "crisis20": b2.E.window_loss(L, lo, hi), "crisis22": b2.E.window_loss(L, *C22) if w == "full" else None}


def meta(key: str) -> dict:
    """Состав, параметры, переоценка, число оценок. Ступени — из `spec.Step` (оценок = параметров × число якорей, давших прогнозы окна: 3 / 5; прогревочный якорь 2016 не считается)."""
    if key in {s.name for s in S.ALL}:
        s = S.by_name(key)
        return {"id": s.id, "n": s.n, **s.flags, "params": s.params, "reest_years": 2, "reest": "раз в 2 года", "est_dev": s.estimates[0], "est_full": s.estimates[1]}
    if key == "R9":
        c = fix_version("simple")["complexity"]["new"]
        return {"id": "UPR11.HJ1.R9", "n": 100, "d": True, "w": True, "m": True, "J": True, "params": c["params"], "reest_years": None, "reest": "один раз на старте (2017)",
                "est_dev": c["estimates"], "est_full": c["estimates"]}
    p = FINAL_CX["params"]
    return {"id": "T1-FULL-FINAL + КЛ1", "n": 101, "d": True, "w": True, "m": True, "J": True, "params": p, "reest_years": 1, "reest": "раз в год",
            "est_dev": p * FINAL_CX["est"]["dev"], "est_full": p * FINAL_CX["est"]["full"]}


def ladder_rows(fr: dict) -> list:
    """Строки лестницы S01…S13 для правила: порядок, допуск, М17 dev / full ряда ступени."""
    out = []
    for s in S.ALL:
        m = meta(s.name)
        out.append({"name": s.name, "n": s.n, **{k: m[k] for k in "dwmJ"}, "reest_years": m["reest_years"], "m17_dev": m17_own(fr[s.name]["dev"], "dev")[0], "m17_full": m17_own(fr[s.name]["full"], "full")[0]})
    return out


def table(fr: dict, picked: str | None = None) -> tuple:
    """(выбранная ступень, строки таблицы владельца, подробности устойчивости). Строки: выбор В1-Ж348, К1Е1 (выбор по В2), R9 (нынешняя простая), FINAL (точная), DJ (справочно)."""
    sel = picked or choose(ladder_rows(fr), S.gate())
    roles = {}
    for key, role in ((sel, "выбор по В1-Ж348"), ("K1E1", "выбор по В2 (прежний)"), ("R9", "нынешняя простая (R14)"), ("FINAL", "точная (хранится отдельно)"),
                      ("DJ", "справочно: не HAR-J (нет w, m), на выбор не влияет")):
        roles[key] = f"{roles[key]}; {role}" if key in roles else role
    tgt, rows, det = S.target(), [], {}
    for key, role in roles.items():
        r = {"role": role, "key": key, **meta(key)}
        for w in W:
            r[f"m17_{w}"], r[f"n_{w}"] = m17_own(fr[key][w], w)
        r["reserve_pct"] = 100.0 * (tgt - r["m17_full"]) / tgt
        for ref in ("R9", "K1E1"):
            for w in W:
                r[f"vs_{ref}_{w}"] = None if key == ref else pair(fr[key][w], fr[ref][w], w)
        for w in W:
            det[(key, w)] = st = pair(fr[key][w], fr["K1E1"][w], w)  # устойчивость — против базы В2 (K1E1); ступень не отсекает
            lim = S.thresholds()["lim_pct"]
            r[f"stab_{w}"] = {"loss": st["loss"], "max_year": max(st["year"].values()), "years_over": sum(v > lim for v in st["year"].values()),
                              "ticks_over": sum(v > lim for v in st["tick"].values()), "crisis20": st["crisis20"], "crisis22": st["crisis22"]}
        rows.append(r)
    return sel, rows, det
