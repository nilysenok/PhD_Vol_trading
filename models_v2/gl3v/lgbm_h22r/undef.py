"""Ступень, у которой усреднённая по 8 версия (A8) не определена: у части реализаций прогноз после слоёв не конечен (inf / nan) — например, линейные листья F3 дали ln f > 709, exp переполнился.
Правило приёма (а)–(ж) при этом не вычисляется («не принята: A8 не определена»); но то, что определено, печатается — полный набор строк, одиночные реализации с конечным прогнозом, число нечисловых строк по
реализациям и диагностика прогнозов членов по шагам. Ничего не отсекается и не подставляется: отсечка прогноза после просмотра была бы новой ступенью (после просмотра ничего не меняется). Только dev."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22c import verd as W
from models_v2.gl3v.lgbm_h22n import ens, panel
from models_v2.gl3v.lgbm_h22r import define as D, store as ST
from models_v2.gl3v.lgbm_h22s import outputs as OS, score as SS

NAMES = ["FULL"] + [f"b{b}" for b in range(1, 9)] + ["A8"]
COND = OS.COND


def nonfinite(f: np.ndarray) -> int:
    """Число строк ряда с прогнозом не конечным или ≤ 0."""
    f = np.asarray(f, float)
    return int((~np.isfinite(f) | (f <= 0)).sum())


def is_undefined(w: dict, st: str) -> bool:
    return nonfinite(w["S"][f"{st}.A8.ALL"]) > 0


def block(w: dict, st: str, by: dict) -> dict:
    """Определённое у ступени с неопределённой A8: одиночные (M17 = NaN там, где есть нечисловые строки), полный набор строк, число нечисловых строк по версиям."""
    S, D_ = w["S"], w["D"]
    bad = {n: nonfinite(S[f"{st}.{n}.ALL"]) for n in NAMES}
    one = SS.singles(w, [(b, f"{st}.b{b}.ALL") for b in range(1, 9)], st, by)
    cols = [c for c in one.columns if c.startswith("M17") or c == "эффект_к_ENSK_%"]
    for i, b in enumerate(range(1, 9)):
        if bad[f"b{b}"]:
            one.loc[i, cols] = np.nan
            one.loc[i, "плохо_2020"] = np.nan
    full = W.met(D_, S, "BAG8.ALL", f"{st}.FULL.ALL") if not bad["FULL"] else None
    return {"stage": st, "one": one, "bad": bad, "full_to_bag8": full, "full_to_ensk": W.met(D_, S, "ENS.ALL", f"{st}.FULL.ALL") if not bad["FULL"] else None, "undefined": True}


def svodka_row(R: dict, b: dict) -> dict:
    o = b["one"]["M17_dev"].dropna()
    full = b["full_to_bag8"]
    return {"ступень": b["stage"], "входов": len(R["mats"].get(b["stage"])[3]), "M17_полный": full["m17_cand"] if full else np.nan, "BAG8": full["m17_base"] if full else np.nan,
            "M17_A8": np.nan, "эффект_к_BAG8_%": np.nan, "полный_к_ENSK_%": b["full_to_ensk"]["gain_pct"] if full else np.nan, "полный_к_BAG8_%": full["gain_pct"] if full else np.nan,
            "одиночные_min": o.min() if len(o) else np.nan, "одиночные_медиана": o.median() if len(o) else np.nan, "одиночные_max": o.max() if len(o) else np.nan,
            "размах": o.max() - o.min() if len(o) else np.nan, "плохих_2020_из_8": int(b["one"]["плохо_2020"].fillna(0).sum()), "конечных_одиночных_из_8": int(len(o)),
            "строк_A8_не_конечных": b["bad"]["A8"], "правила_ае": "", "принята": 0}


def verdict_rows(b: dict) -> list:
    msg = f"не определено: A8 — {b['bad']['A8']} строк с прогнозом не конечным или ≤ 0"
    rows = [{"ступень": b["stage"], "условие": f"({k}) {t}", "значение": msg, "выполнено": "нет"} for k, t in COND.items()]
    rows.append({"ступень": b["stage"], "условие": "ИТОГ (а)–(ж)", "значение": "условия не вычисляются: усреднённая по 8 версия не определена", "выполнено": "не принята"})
    return rows


def table_b_rows(R: dict, b: dict) -> list:
    w, st = R["w"], b["stage"]
    mk, rows = ens.masks(w["D"]), []
    key = f"{st}.FULL.ALL"
    if not b["bad"]["FULL"]:
        r = {"ряд": f"{st} полный набор строк", "M17_dev": ens.own_m17(w["D"], w["S"][key])}
        r |= {f"M17_{Y}": SB.year_m17(w["D"], w["S"][key], Y) for Y in SS.YEARS}
        r |= {"эффект_к_BAG8_%": OS.eff(w, key, "BAG8.ALL"), "эффект_к_BAG16_%": OS.eff(w, key, "BAG.ALL"), "эффект_к_ENSK_%": OS.eff(w, key, "ENS.ALL"),
              "без_2020_к_BAG8_%": OS.eff(w, key, "BAG8.ALL", mk["no2020"]), "без_2020-02…04_к_BAG8_%": OS.eff(w, key, "BAG8.ALL", mk["no2004"])}
        rows.append(r)
    rows.append({"ряд": f"{st} усреднённая по 8 — НЕ ОПРЕДЕЛЕНА ({b['bad']['A8']} строк не конечны)"})
    return rows


def realizations_table(b: dict) -> pd.DataFrame:
    return pd.DataFrame([{"ступень": b["stage"], "версия": n, "строк_с_прогнозом_не_конечным": k} for n, k in b["bad"].items()])


def diagnostics(root, mats: ST.Mats, stages, out=ST.OUT) -> pd.DataFrame:
    """Прогнозы членов по шагам (ln f до слоёв): число строк, нечисловых, с ln f > 50 и > 700 (exp переполняется при > 709,78), максимум, минимум, медиана — по всем моделям ступени и члена и году."""
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for st in stages:
        msha = mats.get(st)[4]
        for m in D.MEMBERS:
            for Y in DB.YEARS:
                raws = [ST.load_raw(st, m, Y, s, b, dsha, msha, code, out) for s in DB.SEEDS for b in D.BS]
                a = np.concatenate(raws)
                rows.append({"ступень": st, "член": m, "год": Y, "моделей": len(raws), "строк": len(a), "не_конечных": int((~np.isfinite(a)).sum()), "строк_ln_f_больше_50": int((a > 50).sum()),
                             "строк_ln_f_больше_700": int((a > 700).sum()), "моделей_с_ln_f_больше_700": int(sum((r > 700).any() for r in raws)), "максимум": float(np.nanmax(a)),
                             "минимум": float(np.nanmin(a)), "медиана": float(np.nanmedian(a))})
    return pd.DataFrame(rows)
