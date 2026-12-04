"""Строки таблицы ступеней и вердикты по критериям карточек H22-8…12 (R2 (а)–(д), контроли, условия карточек). Пороги карточек не двигаются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22a.load import SEEDS

HALF = V.HALF  # контроль: эффект меньше этой доли эффекта ступени
EXCESS_MIN = 1.0  # H22-12: эффект ансамбля минус эффект контроля уровня, не меньше (в процентных пунктах)
CAL_YEARS, CAL_WORST = 3, -1.0  # H22-9, условие слагаемого: лет лучше ≥ 3, худший год ≥ −1 %
OUT20 = ("2020-02-01", "2020-04-30")


def sn(name: str, s: int) -> str:
    """Имя ряда зерна: F3 → N{s}, остальные — `имя.{s}`."""
    return f"N{s}" if name == "F3" else f"{name}.{s}"


def met(D: pd.DataFrame, S: dict, base: str, cand: str, seeds: bool = True) -> dict:
    """R2-метрики кандидата к базе; (д) — на каждом из трёх зёрен (кандидат зерна против базы зерна); меньше трёх зёрен — отказ."""
    sp = tuple((sn(base, s), sn(cand, s)) for s in SEEDS) if seeds else ()
    if seeds and len(sp) != 3:
        raise SystemExit("отказ: (д) проверяется на трёх зёрнах")
    return V.metrics(D, S, base, cand, sp)


def cond_str(m: dict) -> str:
    return " ".join(f"({k}){'да' if v else 'нет' if v is False else 'н/п'}" for k, v in V.conditions(m).items())


def row(D: pd.DataFrame, S: dict, rid: str, card: str, base: str, cand: str, seeds: bool = True, note: str = "") -> tuple:
    """Строка таблицы и метрики (m): эффект к базе, годы, бумаги, p DM, зёрна, условия; плюс эффект к F3 и к S3."""
    m = met(D, S, base, cand, seeds)
    out = {"id": rid, "карточка": card, "база": base, "кандидат": cand, "M17_база": m["m17_base"], "M17_dev": m["m17_cand"], "эффект_%": m["gain_pct"]}
    out.update({f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])})
    out.update({"лет_лучше": m["years_better"], "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"]})
    out.update({f"зерно_{s}_%": g for s, g in zip(SEEDS, m["seed_gains"])} if m["seed_gains"] else {f"зерно_{s}_%": float("nan") for s in SEEDS})
    out["к_F3_%"] = m["gain_pct"] if base == "F3" else V.metrics(D, S, "F3", cand)["gain_pct"]
    out["к_S3_%"] = m["gain_pct"] if base == "S3" else V.metrics(D, S, "S3", cand)["gain_pct"]
    out["условия"] = cond_str(m)
    out["примечание"] = note
    return out, m


def no20(env, S: dict, cand: str, base: str) -> float:
    """Эффект к базе без дат прогноза 2020-02…04, %."""
    d = env.D["date"]
    return env.sub_eff(S[cand], S[base], ((d < OUT20[0]) | (d > OUT20[1])).to_numpy())


def verdict_cap(D, S) -> tuple:
    """H22-8: R2 (а)–(д) к S3 и оба контроля (режим со сдвигом 252; без условия режима) — меньше половины эффекта."""
    m = met(D, S, "S3", "CAP")
    c = {k: V.metrics(D, S, "S3", f"CAP.{k}")["gain_pct"] for k in ("c252", "call")}
    ok, why = V.verdict(m, all(g < HALF * m["gain_pct"] for g in c.values()), f"; контроли {c['c252']:+.2f} / {c['call']:+.2f} %")
    return ok, why, m


def verdict_cal(D, S) -> tuple:
    """H22-9: как слагаемое — плюс на каждом из трёх зёрен, ≥ 3 лет, худший год ≥ −1 %, контроль «переставленные категории» меньше половины эффекта."""
    m = met(D, S, "S3", "CAL")
    cg = V.metrics(D, S, "S3", "CAL.perm")["gain_pct"]
    bad = [n for n, v in (("зёрна", all(g > 0 for g in m["seed_gains"])), ("лет ≥ 3", m["years_better"] >= CAL_YEARS), ("худший год ≥ −1 %", m["worst_year_pct"] >= CAL_WORST),
                          ("контроль < ½", cg < HALF * m["gain_pct"])) if not v]
    return (not bad), ("условия слагаемого выполнены" if not bad else "не выполнено: " + ", ".join(bad)) + f"; контроль {cg:+.2f} %", m


def verdict_s4(D, S, use_cal: bool) -> tuple:
    """H22-10: R2 (а)–(д) к S3; контроли ступеней — режим 252, без режима (потолок), переставленные категории (календарь); календарь не прошёл — S4 = потолок."""
    m = met(D, S, "S3", "S4")
    c = [V.metrics(D, S, "S3", f"CAP.{k}")["gain_pct"] for k in ("c252", "call")]
    capg = V.metrics(D, S, "S3", "CAP")["gain_pct"]
    ok_c = all(g < HALF * capg for g in c)
    if use_cal:
        calg = V.metrics(D, S, "S3", "CAL")["gain_pct"]
        ok_c = ok_c and V.metrics(D, S, "S3", "CAL.perm")["gain_pct"] < HALF * calg
    return V.verdict(m, ok_c, "" if use_cal else "; календарь не прошёл условие слагаемого — S4 = «S3 → потолок»") + (m,)


def ens_bases(s4_acc: bool) -> tuple:
    return ("S3", "S4") if s4_acc else ("S3",)


def verdict_ens(env, S: dict, name: str, s4_acc: bool, card: str) -> dict:
    """H22-11 / H22-12 для ансамбля name под всеми слоями: R2 к каждой принятой базе, контроль уровня, эффект без 2020-02…04; для MON — вес ¼."""
    D, out = env.D, {"name": name, "bases": ens_bases(s4_acc), "m": {}, "ctrl": {}, "excess": {}, "no20": {}}
    for b in out["bases"]:
        out["m"][b] = met(D, S, b, f"{name}.ALL")
        out["ctrl"][b] = V.metrics(D, S, b, f"{name}.c.ALL")["gain_pct"]
        out["excess"][b] = out["m"][b]["gain_pct"] - out["ctrl"][b]
        out["no20"][b] = no20(env, S, f"{name}.ALL", b)
    out["r2"] = {b: V.r2_ok(m) for b, m in out["m"].items()}
    return out


def fmt_ens(v: dict, card: str, w25: dict | None = None) -> tuple:
    """(принята, причина) по условиям карточки: H22-11 — R2 к обеим базам, контроль уровня < ½, без 2020-02…04 > 0, вес ¼ не хуже по условиям; H22-12 — R2 и эффект сверх контроля ≥ 1 п. п."""
    why = []
    for b in v["bases"]:
        if (f := V.failed(v["m"][b])):
            why.append(f"к {b}: R2 {f}")
        if card == "H22-11" and not v["ctrl"][b] < HALF * v["m"][b]["gain_pct"]:
            why.append(f"к {b}: контроль уровня ≥ ½ ({v['ctrl'][b]:+.2f} %)")
        if card == "H22-11" and not v["no20"][b] > 0:
            why.append(f"к {b}: без 2020-02…04 эффект {v['no20'][b]:+.2f} % ≤ 0")
        if card == "H22-12" and not v["excess"][b] >= EXCESS_MIN:
            why.append(f"к {b}: сверх контроля уровня {v['excess'][b]:+.2f} п. п. < 1,0")
        if w25 is not None and card == "H22-11":
            lost = [k for k, x in V.conditions(v["m"][b]).items() if x and not V.conditions(w25["m"][b])[k]]
            if lost:
                why.append(f"к {b}: вес ¼ теряет условия {''.join(f'({k})' for k in lost)}")
    return (not why), ("; ".join(why) if why else "все условия карточки выполнены")
