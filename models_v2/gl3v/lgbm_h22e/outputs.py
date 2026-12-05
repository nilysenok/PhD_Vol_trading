"""Таблицы листа В22-CHLEN (проход 1): сравнение версий, вердикт правила, бумаги, покрытие, файлы кандидатов и прочитанные файлы BAG; запись и сверка (`--check` ничего не пишет).
Все таблицы — с пометкой «dev-ряд кандидата просмотрен раньше к другому эталону (ENS.K)» (столбец `пометка`).
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22c.env import _ql
from models_v2.gl3v.lgbm_h22e import cand as CD, define as DE, score as MS
from models_v2.gl3v.lgbm_h22mo import outputs as MO, score as MSO
from models_v2.gl3v.lgbm_h22n import ens

DOC = MS.store.REPO / "docs/plany/lgbm/gipotezy_h22_r16"
OUT = MS.store.REPO / "data/regen/gl3v_lgbm/h22e"
FMT = "%.6f"
FILES = ("SHEET.csv", "VERDICT.csv", "TICKERS.csv", "COVERAGE.csv", "CAND_FILES.csv", "READ_FILES.csv")


def years_cols(D: pd.DataFrame, f: np.ndarray) -> dict:
    return {f"M17_{Y}": v for Y, v in MSO.years_m17(D, f).items()}


def sheet_row(R: dict, label: str, cid: str, key: str, seeds: bool) -> dict:
    """Строка сравнения: М17 dev и по годам, метрики R2 к BAG, без 2020 года / без 2020-02…04, доля из 2020, к ENS.K, к копии MON (эффект и p DM)."""
    D, S, e = R["D"], R["S"], R["e"]
    mk, ones = ens.masks(D), np.ones(len(D), bool)
    m = MS.met_row(D, S, "BAG.ALL", key, seeds)
    cp = {"эффект_%": float("nan"), "p_DM": float("nan")} if key == "COPY.ALL" else MS.met_row(D, S, "COPY.ALL", key, False)
    return {"ряд": label, "кандидат": cid, **{k: m[k] for k in ("M17_dev",)}, **years_cols(D, S[key]), "эффект_к_BAG_%": m["эффект_%"], **{k: m[k] for k in m if k.startswith("эфф_")},
            "без_2020_%": e.sub_eff(S[key], S["BAG.ALL"], mk["no2020"]), "без_2020-02…04_%": e.sub_eff(S[key], S["BAG.ALL"], mk["no2004"]), "доля_разности_из_2020_%": MO.share_2020(D, S[key], S["BAG.ALL"]),
            **{k: m[k] for k in ("лет_лучше", "худший_год_%", "бумаг_лучше", "p_DM", *(f"зерно_{s}_%" for s in DE.SEEDS))}, "к_ENS.K_%": e.sub_eff(S[key], S["ENS.ALL"], ones),
            "к_копии_MON_%": cp["эффект_%"], "p_DM_к_копии_MON": cp["p_DM"], "условия_R2": m["условия_R2"] if seeds else "—", "пометка": DE.NOTE}


def sheet(R: dict) -> pd.DataFrame:
    D, S = R["D"], R["S"]
    rows = []
    for lab, key in (("ENS.K", "ENS.ALL"), ("BAG", "BAG.ALL"), ("BAG b = 1…8", "BAG8.ALL"), ("только MON", "BAGM.ALL")):
        rows.append({"ряд": lab, "кандидат": "—", "M17_dev": ens.own_m17(D, S[key]), **years_cols(D, S[key]), "пометка": DE.NOTE})
    rows.append(sheet_row(R, "(3) копия усреднённого MON (MON ⅔)", "—", "COPY.ALL", True))
    for cid in MS.TAG:
        k = f"BAG3.{MS.TAG[cid]}"
        rows += [sheet_row(R, "(1) BAG3 с кандидатом", cid, f"{k}.ALL", True), sheet_row(R, "(2) контроль: X сдвинут на 252 сессии", cid, f"{k}.CTL", False),
                 sheet_row(R, "(4) справочно: кандидат сам под слоями", cid, f"{k}.SOLO", False)]
    return pd.DataFrame(rows)


def verdict(R: dict) -> tuple:
    """(таблица вердикта, {cid: dict условий}) для строки (1) «BAG3 с кандидатом» к BAG."""
    D, S, e = R["D"], R["S"], R["e"]
    cp = MS.met_row(D, S, "BAG.ALL", "COPY.ALL", True)
    rows, info = [], {}
    yn = lambda v: "да" if v else "нет"  # noqa: E731
    for cid in MS.TAG:
        k = f"BAG3.{MS.TAG[cid]}"
        m, ct = MS.met_row(D, S, "BAG.ALL", f"{k}.ALL", True), MS.met_row(D, S, "BAG.ALL", f"{k}.CTL", False)
        no20 = e.sub_eff(S[f"{k}.ALL"], S["BAG.ALL"], ens.masks(D)["no2020"])
        no0204 = e.sub_eff(S[f"{k}.ALL"], S["BAG.ALL"], ens.masks(D)["no2004"])
        cond = MS.V.conditions({"gain_pct": m["эффект_%"], "years_better": m["лет_лучше"], "worst_year_pct": m["худший_год_%"], "tickers_better": m["бумаг_лучше"], "dm_nw_p1": m["p_DM"],
                                "seeds_all_better": all(m[f"зерно_{s}_%"] > 0 for s in DE.SEEDS)})
        acc = DE.accept1(cond, no20, ct["эффект_%"], m["эффект_%"], cp["эффект_%"])
        vals = {"а": f"{m['эффект_%']:+.4f} % (≥ 1)", "б": f"{m['лет_лучше']} лет, худший {m['худший_год_%']:+.2f} % (≥ 3 и ≥ −5)", "в": f"{m['бумаг_лучше']} бумаг (≥ 10)", "г": f"p DM {m['p_DM']:.4f} (< 0,10)",
                "д": " / ".join(f"{m[f'зерно_{s}_%']:+.2f}" for s in DE.SEEDS) + " % (все > 0)"}
        rows += [{"кандидат": cid, "правило": "R2 к BAG", "условие": f"({q})", "значение": vals[q], "выполнено": yn(v)} for q, v in cond.items()]
        rows += [{"кандидат": cid, "правило": "проход 1", "условие": "плюс без 2020 года (по дате прогноза) > 0", "значение": f"{no20:+.4f} %", "выполнено": yn(acc["плюс_без_2020"])},
                 {"кандидат": cid, "правило": "проход 1", "условие": "контроль (сдвиг 252): эффект к BAG < ½ эффекта кандидата", "значение": f"{ct['эффект_%']:+.4f} % против ½ · {m['эффект_%']:+.4f} %", "выполнено": yn(acc["контроль_<_½_эффекта"])},
                 {"кандидат": cid, "правило": "проход 1", "условие": "эффект больше, чем у строки «копия MON»", "значение": f"{m['эффект_%']:+.4f} % против {cp['эффект_%']:+.4f} % (сверх: {m['эффект_%'] - cp['эффект_%']:+.4f} п. п.)", "выполнено": yn(acc["больше_копии_MON"])},
                 {"кандидат": cid, "правило": "проход 1", "условие": "ИТОГ: прошёл", "значение": m["условия_R2"], "выполнено": yn(acc["прошёл"])},
                 {"кандидат": cid, "правило": "раскрыть", "условие": "эффект к BAG без 2020-02…04 (по дате цели)", "значение": f"{no0204:+.4f} %", "выполнено": "справочно"}]
        info[cid] = {"acc": acc, "m": m, "ctl": ct, "no20": no20, "no0204": no0204}
    return pd.DataFrame(rows).assign(пометка=DE.NOTE), info


def tickers(R: dict) -> pd.DataFrame:
    D, S = R["D"], R["S"]
    t = pd.DataFrame({"бумага": sorted(D["ticker"].unique())}).set_index("бумага")
    q = lambda key: pd.Series(_ql(D["rv"], S[key])).groupby(D["ticker"].to_numpy()).mean()  # noqa: E731
    base = q("BAG.ALL")
    t["BAG"], t["копия_MON_%"] = base, 100 * (1 - q("COPY.ALL") / base)
    for cid in MS.TAG:
        t[f"{cid}_BAG3_%"] = 100 * (1 - q(f"BAG3.{MS.TAG[cid]}.ALL") / base)
    return t.reset_index().assign(пометка=DE.NOTE)


def files_tables(R: dict, root) -> dict:
    cf = pd.concat([CD.manifest(series, root) for series, _ in CD.CANDS.values()], ignore_index=True)
    log = pd.DataFrame(R["rd"].log).sort_values("file")[["file", "member", "year", "seed", "b", "max_tp_fit", "max_date_test"]]
    return {"CAND_FILES.csv": cf.to_csv(index=False), "READ_FILES.csv": log.to_csv(index=False)}


def texts(R: dict, root) -> dict:
    V_, _ = verdict(R)
    return {"SHEET.csv": sheet(R).to_csv(index=False, float_format=FMT), "VERDICT.csv": V_.to_csv(index=False), "TICKERS.csv": tickers(R).to_csv(index=False, float_format=FMT),
            "COVERAGE.csv": R["cov"].to_csv(index=False), **files_tables(R, root)}


def show(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_string(buf)
    return buf.getvalue()
