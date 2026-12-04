"""Таблицы листа: ступени с вердиктами по карточкам (H22A_DEV.csv), параметры PIT по годам (H22A_PARAMS.csv)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22a import verdict as V


def _ns(pfx: str, suf: str = "") -> tuple:
    """Пары зёрен (база, кандидат): ряд зерна `pfx{s}` против `pfx{s}.suf`."""
    return tuple((f"{pfx}{s}", f"{pfx}{s}.{suf}" if suf else f"{pfx}{s}") for s in SEEDS)


# id, карточка, база, кандидат, пары зёрен (база, кандидат), контроли, контроль в вердикте (0 нет, 1 — половина, 2 — половина и сам не проходит R2), вид
SPECS = (
    ("S1", "H22-4 пол", "F3", "F3.S1", tuple((f"N{s}", f"N{s}.S1") for s in SEEDS), ("F3.c.S1.sosed", "F3.c.S1.rynok"), 1, "ступень"),
    ("S2", "H22-5 срез", "F3", "F3.S2", tuple((f"N{s}", f"N{s}.S2") for s in SEEDS), ("F3.c.S2.sosed", "F3.c.S2.flat", "F3.c.S2.x09", "F3.c.S2.x08"), 1, "ступень"),
    ("S3", "H22-2 срез → пол", "F3", "F3.S3", tuple((f"N{s}", f"N{s}.S3") for s in SEEDS), ("F3.c.S3.sosed",), 2, "ступень"),
    ("MON1", "H22-1 условие 1: MON+слои к F3", "F3", "MON.S3", tuple((f"N{s}", f"M{s}.S3") for s in SEEDS), ("MON.c.S3.sosed",), 0, "ступень"),
    ("MON2", "H22-1 условие 2: слои к MON", "MON", "MON.S3", tuple((f"M{s}", f"M{s}.S3") for s in SEEDS), ("MON.c.S3.sosed",), 0, "ступень"),
    ("S10", "H22-6 к базе H22-2 (S3)", "F3.S3", "S10.S3", tuple((f"N{s}.S3", "S10.S3") for s in SEEDS), ("S10.c.S3.sosed",), 0, "ступень"),
    ("S10F", "H22-6 к F3 (справочно)", "F3", "S10.S3", tuple((f"N{s}", "S10.S3") for s in SEEDS), (), 0, "справочно"),
    ("MON0", "MON без слоёв к F3 (справочно)", "F3", "MON", tuple((f"N{s}", f"M{s}") for s in SEEDS), (), 0, "справочно"),
    ("S100", "S10 без слоёв к F3 (справочно)", "F3", "S10", (), (), 0, "справочно"),
    ("S2gd", "S2 на сетке w диагностики (без 0,875)", "F3", "F3.S2.gd", (), (), 0, "устойчивость"),
    ("S3gd", "S3 на сетке w диагностики (без 0,875)", "F3", "F3.S3.gd", (), (), 0, "устойчивость"),
)
CTRL_INFO = {"MON1": "справочно: карточка H22-1 контроль не требует", "MON2": "справочно", "S10": "справочно: карточка H22-6 контроль не требует"}


def row(D: pd.DataFrame, S: dict, spec: tuple) -> dict:
    sid, card, base, cand, sp, ctrl, mode, kind = spec
    m = V.metrics(D, S, base, cand, sp)
    cm = [V.metrics(D, S, base, c) for c in ctrl]
    cond = V.conditions(m)
    c_ok, _ = V.control_ok(m["gain_pct"], cm, strict_r2=(mode == 2)) if cm else (True, [])
    ok, why = V.verdict(m, c_ok if mode else True) if kind == "ступень" else (None, "справочно")
    out = {"id": sid, "карточка": card, "вид": kind, "база": base, "кандидат": cand, "M17_база": m["m17_base"], "M17_dev": m["m17_cand"], "эффект_%": m["gain_pct"]}
    out.update({f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])})
    out.update({"лет_лучше": m["years_better"], "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"]})
    out.update({f"зерно_{s}_%": g for s, g in zip(SEEDS, m["seed_gains"])} if m["seed_gains"] else {f"зерно_{s}_%": float("nan") for s in SEEDS})
    out["условия"] = " ".join(f"({k}){'да' if v else 'нет' if v is False else 'н/п'}" for k, v in cond.items())
    out["контроли_эффект_%"] = "; ".join(f"{c}: {x['gain_pct']:.2f}" for c, x in zip(ctrl, cm)) or "—"
    out["контроль"] = ("да" if c_ok else "нет") if mode else ("справочно" if ctrl else "—")
    out["итог"] = "принята" if ok else ("нет" if ok is False else "—")
    out["причина"] = why + (f" ({CTRL_INFO[sid]})" if sid in CTRL_INFO and ctrl else "")
    return out


def stage_table(D: pd.DataFrame, S: dict) -> pd.DataFrame:
    return pd.DataFrame([row(D, S, sp) for sp in SPECS])


def params_table(D: pd.DataFrame, P: dict) -> pd.DataFrame:
    """Средние по годам параметров PIT: κ пола (k1), w среза (w2), κ после среза (k3)."""
    rows = []
    for name, p in P.items():
        for k, v in p.items():
            for y, x in pd.Series(v).groupby(D["yr"].to_numpy()).mean().items():
                rows.append({"ряд": name, "параметр": {"k1": "κ пол (S1)", "w2": "w срез (S2, S3)", "k3": "κ пол после среза (S3)"}[k], "год": int(y), "среднее": float(x)})
    return pd.DataFrame(rows)
