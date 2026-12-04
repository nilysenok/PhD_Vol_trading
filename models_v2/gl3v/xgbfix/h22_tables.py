"""Лист H22: сборка таблиц П1–П7 и вердикта в виде DataFrame (запись — `h22_run`). Все числа — из таблиц потерь `h22_data`, определения — `h22_core`."""
from __future__ import annotations

import pandas as pd

from . import h22_boot as B
from . import h22_core as C
from . import h22_data as D
from . import h22_verdict as V

WINS = ("osn", "strict", "nowk")
WIN_NAME = {"osn": "full основное (даты прогноза 2017–2025)", "strict": "full строгое (дата цели ≤ 31.12.2025)", "nowk": "full без выходных сессий"}


def collect() -> dict:
    """Входы: таблицы потерь окон L6 и Kc (справочно), зёрна L6 (основное и строгое окно)."""
    fr = D.frames_of("L6")
    W = D.windows(fr)
    keys = D.strict_keys(fr[0])
    seeds = {s: (L, D.restrict(L, keys)) for s, L in zip(D.seed_ids("L6"), D.seed_tables(fr))}
    return {"L6": W, "Kc": D.windows(D.frames_of("Kc")), "seeds": seeds, "frame0": fr[0]}


def p1(ctx: dict) -> pd.DataFrame:
    """П1: точка — М17 и D1 в трёх окнах (L6 основная строка, Kc справочно)."""
    rows = []
    for ver in ("L6", "Kc"):
        for w in WINS:
            L = ctx[ver][w]
            m = C.m17_of(L)
            rows.append({"version": D.VERSIONS[ver][0], "window": w, "n_rows": len(L), "m17": m, "d1": C.d1_of(L), "goal": C.GOAL, "ok": m <= C.GOAL})
    return pd.DataFrame(rows)


def p2(ctx: dict) -> tuple:
    """П2: (таблица «без бумаги» L6 по окнам, сводка по окнам для L6 и Kc с проверкой формулы на 17 бумагах)."""
    rows, summ = [], []
    for ver in ("L6", "Kc"):
        for w in WINS:
            L = ctx[ver][w]
            t = C.loto(L)
            if ver == "L6":
                rows += [{"window": w, "ticker": k, "q": r["q"], "m_without": r["m_without"], "ok": bool(r["ok"])} for k, r in t.iterrows()]
            diff = abs(C.subset_m17(C.q_ticker(L)) - C.m17_of(L))
            summ.append({"version": D.VERSIONS[ver][0], "window": w} | C.loto_summary(t) | {"diff17": diff, "formula_ok": bool(diff <= 1e-12)})
    return pd.DataFrame(rows), pd.DataFrame(summ)


def p3(ctx: dict) -> tuple:
    """П3: (по годам с итоговой строкой, без каждого года) для L6 в окнах основном и строгом."""
    yr, wo = [], []
    for w in ("osn", "strict"):
        L = ctx["L6"][w]
        t = C.years_table(L)
        yr += [{"window": w, "year": str(y)} | r.to_dict() for y, r in t.iterrows()]
        yr.append({"window": w, "year": "итого", "n_rows": len(L), "pooled": C.d1_of(L), "m17_year": C.m17_of(L)})
        wo += [{"window": w, "year_removed": y} | r.to_dict() for y, r in C.without_year(L).iterrows()]
    return pd.DataFrame(yr), pd.DataFrame(wo)


def p4(ctx: dict) -> pd.DataFrame:
    """П4: бутстрап М17 по схемам; основное окно — все схемы, строгое и без выходных — основная (блок 44)."""
    rows = []
    for w in WINS:
        L = ctx["L6"][w]
        for scheme, block, s in B.all_schemes(L, C.q_ticker(L), main_only=(w != "osn")):
            rows.append({"window": w, "scheme": scheme, "block": block, "seed": B.SEED, "goal": C.GOAL} | s)
    return pd.DataFrame(rows)


def p5(ctx: dict) -> pd.DataFrame:
    """П5: М17 каждого зерна отдельно (потери зерна, КЛ0) в основном и строгом окнах."""
    return pd.DataFrame([{"seed": s, "m17_osn": C.m17_of(a), "m17_strict": C.m17_of(b), "ok_osn": C.m17_of(a) <= C.GOAL, "ok_strict": C.m17_of(b) <= C.GOAL}
                         for s, (a, b) in ctx["seeds"].items()])


def p6(ctx: dict) -> pd.DataFrame:
    """П6: по бумагам — средняя потеря, ранг, вклад в М17 (основное окно)."""
    t = C.tickers_table(ctx["L6"]["osn"])
    return t.reset_index().rename(columns={"index": "ticker"})


def verdict(ctx: dict, t4: pd.DataFrame, t5: pd.DataFrame, t2s: pd.DataFrame) -> pd.DataFrame:
    """Вердикт: условия и формулировка — основное окно; та же функция на строгом окне — справочно."""
    rows = []
    for w, mark in (("osn", "основной"), ("strict", "справочно")):
        s = t4[(t4["window"] == w) & (t4["scheme"].str.startswith("даты, блок 44"))].iloc[0]
        m = C.m17_of(ctx["L6"][w])
        mx = float(t2s[(t2s["version"] == D.VERSIONS["L6"][0]) & (t2s["window"] == w)].iloc[0]["max"])
        cond = V.conditions(m, mx, float(s["share_ge"]), list(t5["m17_osn" if w == "osn" else "m17_strict"]))
        rows += [{"window": w, "status": mark, "id": k, "ok": bool(v[0]), "value": v[1], "threshold": v[2], "rule": v[3]} for k, v in cond.items()]
        text, bad = V.verdict(cond)
        rows.append({"window": w, "status": mark, "id": "ВЕРДИКТ", "ok": text == V.STABLE, "value": float("nan"), "threshold": float("nan"), "rule": text + (" — не выполнены: " + ", ".join(bad) if bad else "")})
    return pd.DataFrame(rows)
