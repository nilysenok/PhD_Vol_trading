"""Таблицы 2.5 (структура признакового пространства: блоки и модели) и 2.6 (перечень признаков с формулой и источником)."""
from __future__ import annotations

from . import src

EXT = "moex_volatility/src/data/external_features.py"
SUFFIX = {"lag1": ("X(t−1)", EXT), "ret1": ("ln(X_t / X_{t−1})", EXT), "ret5": ("ln(X_t / X_{t−5})", EXT),
          "ret22": ("ln(X_t / X_{t−22})", EXT), "ma5": ("среднее X за 5 дней (min_periods=1)", EXT),
          "ma22": ("среднее X за 22 дня (min_periods=1)", EXT), "vol22": ("СКО X за 22 дня (min_periods=5)", EXT),
          "diff1": ("X_t − X_{t−1} (макро)", "moex_volatility/src/data/external_features.py (макро-разности)"),
          "diff22": ("X_t − X_{t−22} (макро)", EXT)}
OWN_SRC = "moex_volatility/src/data/intraday_features.py, features.py"
OWN_KNOWN = {"rskew": "Σr³ / (RV^1,5 + 1e-10)", "rkurt": "Σr⁴ / (RV² + 1e-10)", "rv_annualized": "√RV · коэффициент годовой шкалы",
             "rv_d": "RV дня t−1 (shift лага)", "rv_w": "среднее RV за 5 строк, кончая t−1", "rv_m": "среднее RV за 22 строки, кончая t−1"}
HARJ_ORIG = 8  # блок Ж-314 п. 10.2 (строка 744): первоначальное число признаков HAR-J
BLOCK = {"idx": "Секторальные индексы MOEX", "glob": "Глобальные активы", "macro": "Макроэкономические индикаторы", "own": "Собственные признаки акции"}


def _sets(cols: list) -> dict:
    dp = src.GL / "common/data.py"
    jump = src.literal(dp, "JUMP_COLS")
    return {"own23": set(src.literal(dp, "OWN_FEATURES")), "harj_d0": set(["rv_d0", "rv_w0", "rv_m0"] + jump),
            "nn21": set(src.literal(src.GL / "m7/spec.py", "FC"))}


def t25_blocks(cols: list) -> list:
    g = src.groups(cols)
    o = {lab.split(": ")[1]: v for lab, v in src.ishodnye("Таблица 2.5")}
    rows = []
    for k, assets in (("idx", g["idx_assets"]), ("glob", g["glob_assets"]), ("macro", g["macro_assets"]), ("own", None)):
        d = o[BLOCK[k]]
        rows.append({"block": BLOCK[k], "assets_orig": d["Активов"], "per_asset_orig": d["Признаков на актив"], "total_orig": d["Итого"],
                     "assets_fact": len(assets) if assets is not None else "-", "total_fact": len(g[k]),
                     "per_asset_fact": round(len(g[k]) / len(assets), 3) if assets else "-", "docx_number": "2.5"})
    tot = {"block": "Итого", "assets_orig": "", "per_asset_orig": "", "total_orig": o["Итого"]["Итого"], "assets_fact": "",
           "per_asset_fact": "", "total_fact": len(cols), "docx_number": "2.5"}
    return rows + [tot]


def _reason(v: dict, exact, orig) -> str:
    n = v["n_inputs"]
    if orig is None:
        return "модели нет в первоначальном описании (новая конструкция)"
    if v["model"] in ("XGBoost", "LightGBM") and n is not None and n < 234:
        d = ""
        if exact and exact["m17_full_cal"] and v["m17_full_cal"]:
            d = f"; М17 full против точной {100 * (v['m17_full_cal'] / exact['m17_full_cal'] - 1):+.2f} % (рекомендация — не хуже +2 %)"
        return "сокращено по правилу упрощения (10) tolkovaniya.md: наименьшее число параметров при допустимой потере" + d
    if v["model"] == "HAR-J":
        return "HAR-J: число коэффициентов манифеста (n_inputs), а не число признаков; состав — T1/C1_CARD, T1/C3B"
    return "набор не менялся" if n == orig else "число входов расходится с первоначальным; причина не записана в манифесте"


def t25_models(fx: dict, slo: list, ntot: int) -> list:
    rows = []
    nn_orig = {lab: v for lab, v in src.ishodnye("Таблица 2.7")}["строка 14: Число признаков"]
    o = {"HAR-J": HARJ_ORIG, "XGBoost": ntot, "LightGBM": ntot, "LSTM": int(nn_orig["LSTM"]), "GRU": int(nn_orig["GRU"])}
    for h in src.HORIZONS:
        vs = fx[str(h)]["versions"]
        for v in vs:
            if not (v["role"] in ("exact", "simple") or v["recommended"]):
                continue
            ex = next((x for x in vs if x["model"] == v["model"] and x["role"] == "exact" and x["series_id"] != v["series_id"]), None)
            rows.append({"h": h, "model": v["model"], "series_id": v["series_id"], "role": v["role"], "recommended": "да" if v["recommended"] else "нет",
                         "features_orig": o.get(v["model"], ""), "features_fact": int(v["n_inputs"]) if v["n_inputs"] is not None else "",
                         "reason": _reason(v, ex if ex and ex["role"] == "exact" else None, o.get(v["model"])), "source": src.rel(src.FIX[h])})
    for r in slo:
        if r["model"] in ("LSTM", "GRU", "GJR-GARCH"):
            rows.append({"h": int(r["h"]), "model": r["model"], "series_id": r["version"], "role": r["role"], "recommended": "нет",
                         "features_orig": o.get(r["model"], ""), "features_fact": int(r["features"]) if r["features"] else "",
                         "reason": "набор из 21 как в таблице 2.9; не менялся" if r["features"] else "параметрическая модель без признаков",
                         "source": src.rel(src.SLOZHNOST)})
    return rows


def t26(cols: list) -> list:
    g = src.groups(cols)
    blk = {c: k for k in ("idx", "glob", "macro", "own") for c in g[k]}
    s = _sets(cols)
    rows = []
    for i, c in enumerate(cols, 1):
        k = blk[c]
        suf = c.rsplit("_", 1)[-1] if k != "own" else ""
        form, source = SUFFIX.get(suf, ("значение ряда (сырой столбец)", EXT)) if k != "own" else (OWN_KNOWN.get(c, "не воспроизведено листом"), OWN_SRC)
        if k == "idx" and c.startswith(("rv_", "close_")):
            form, source = ("RV индекса (annualized) / цена закрытия индекса", EXT)
        rows.append({"n": i, "feature": c, "block": BLOCK[k], "formula": form, "source": source,
                     "in_boosters_full": "да", "in_lgb_U5_own23": "да" if c in s["own23"] else "нет",
                     "in_xgb_simple_harj_d0": "да" if c in s["harj_d0"] else "нет", "in_lstm_gru_21": "да" if c in s["nn21"] else "нет"})
    return rows
