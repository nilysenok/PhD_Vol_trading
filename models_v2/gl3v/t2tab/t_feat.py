"""Таблицы 2.5 (структура признакового пространства: блоки и модели) и 2.6 (перечень признаков с формулой и источником)."""
from __future__ import annotations

import re

from . import src, t_m0, t_own

S_CARD = src.G / "T1/S/S_CARD.md"
SPEC_HARC = src.G / "T1/C3B/SPEC_HARC.md"
EXT = "moex_volatility/src/data/external_features.py"
SUFFIX = {"lag1": ("X(t−1)", EXT), "ret1": ("ln(X_t / X_{t−1})", EXT), "ret5": ("ln(X_t / X_{t−5})", EXT),
          "ret22": ("ln(X_t / X_{t−22})", EXT), "ma5": ("среднее X за 5 дней (min_periods=1)", EXT),
          "ma22": ("среднее X за 22 дня (min_periods=1)", EXT), "vol22": ("СКО X за 22 дня (min_periods=5)", EXT),
          "diff1": ("X_t − X_{t−1} (макро)", "moex_volatility/src/data/external_features.py (макро-разности)"),
          "diff22": ("X_t − X_{t−22} (макро)", EXT)}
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


MIN_ROLE = "extra:минимальная"   # роль в манифесте FIX R14: `extra:минимальная, коэффициенты фиксированы`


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


def harj_composition() -> dict:
    """Состав параметров HAR-J по S_CARD.md («25 параметров: 3 наклона RV + 5 скачков + 17 свободных членов бумаг»; «20: 3 наклона + 17 …»): {число: текст}."""
    text = S_CARD.read_text(encoding="utf-8")
    out = {int(m.group(1)): m.group(2) for m in re.finditer(r"\((\d+)(?: параметров)?: ([^)]+)\)", text)}
    s1 = re.search(r"\| S1 \| \*\*[^*]+\*\*: ([^|]+?) \| ([^|=]+?) = (\d+) \|", text)  # строка лестницы: «3 наклона + 1 = 4»
    if s1:
        out[int(s1.group(3))] = f"{s1.group(2)} ({s1.group(1)})"
    return out


def upr11_composition(sid: str, n: int | None) -> str:
    """Состав HAR-J серии UPR11: регрессоры — `s4_spec.spec_of_series_id`, счёт по мерам ступени из `UPR11/decisions_HJ*.json`; не сошлось с n_inputs — пусто."""
    m = re.fullmatch(r"UPR11\.(HJ\d+)\.\w+", sid)
    if not m:
        return ""
    import json  # noqa: PLC0415

    from models_v2.gl3v.t1s4 import s4_spec  # noqa: PLC0415

    path = src.G / f"UPR11/decisions_{m[1]}.json"
    if not path.exists():
        return ""
    cx = next((s["cx"] for s in json.loads(path.read_text(encoding="utf-8"))["steps"] if s["id"] == sid), None)
    try:
        regs, het = s4_spec.spec_of_series_id(sid)
    except KeyError:
        return ""
    if cx is None or n is None or cx["params"] != n:
        return ""
    jump = [r for r in regs if r == "J0"]
    rv = [r for r in regs if r != "J0"]
    parts = [f"{len(rv)} наклон. RV ({', '.join(rv)})"]
    if jump:
        parts.append("1 наклон скачков (J0, признак скачков сохранён: это HAR-J, а не HAR-RV)")
    parts.append(f"{cx['per_ticker']} свободн. ({'общий' if het == 'pool' else 'по бумагам'})")
    if cx["sig"]:
        parts.append("1 σ̂²/2 внутри модели")
    if cx["kl"] != "KL0":
        parts.append("1 калибровка")
    return f"{n} коэффициентов: {' + '.join(parts)} (UPR11/{path.name}, t1s4/s4_spec)"


def _composition(v: dict, comp: dict) -> str:
    n = int(v["n_inputs"]) if v["n_inputs"] is not None else None
    if v["model"] == "HAR-J":
        u = upr11_composition(v.get("series_id", ""), n)
        if u:
            return u
        return f"{n} коэффициентов: {comp[n]} (T1/S/S_CARD.md)" if n in comp else f"нет источника: состав {n} коэффициентов (искали: T1/S/S_CARD.md)"
    if v["model"] == "HAR-C":
        ntk = len(src.literal(src.GL / "common/data.py", "TICKERS"))
        line = next((x for x in SPEC_HARC.read_text(encoding="utf-8").splitlines() if "общие наклоны" in x), "")
        return (f"{n} коэффициентов: общие наклоны + свободный член каждой из {ntk} бумаг; наклонов {n - ntk} (вывод из n_inputs); МНК, het=fe (T1/C3B/SPEC_HARC.md, строка «Оценка»)"
                if line and n else "нет источника: состав HAR-C (искали: T1/C3B/SPEC_HARC.md)")
    return ""


def t25_models(fx: dict, slo: list, ntot: int) -> list:
    rows = []
    comp = harj_composition()
    nn_orig = {lab: v for lab, v in src.ishodnye("Таблица 2.7")}["строка 14: Число признаков"]
    o = {"HAR-J": HARJ_ORIG, "XGBoost": ntot, "LightGBM": ntot, "LSTM": int(nn_orig["LSTM"]), "GRU": int(nn_orig["GRU"])}
    for h in src.HORIZONS:
        vs = fx[str(h)]["versions"]
        for v in vs:
            if not (v["role"] in ("exact", "simple") or v["recommended"] or v["role"].startswith(MIN_ROLE)):   # R14: «минимальная, коэффициенты фиксированы» (HAR-J h5, C1) — отдельной строкой
                continue
            ex = next((x for x in vs if x["model"] == v["model"] and x["role"] == "exact" and x["series_id"] != v["series_id"]), None)
            rows.append({"h": h, "model": v["model"], "series_id": v["series_id"], "role": v["role"].removeprefix("extra:") if v["role"].startswith(MIN_ROLE) else v["role"], "recommended": "да" if v["recommended"] else "нет",
                         "features_orig": o.get(v["model"], ""), "features_fact": int(v["n_inputs"]) if v["n_inputs"] is not None else "",
                         "reason": _reason(v, ex if ex and ex["role"] == "exact" else None, o.get(v["model"])), "source": src.rel(src.FIX[h]),
                         "composition": _composition(v, comp)})
    for r in slo:
        if r["model"] in ("LSTM", "GRU", "GJR-GARCH"):
            rows.append({"h": int(r["h"]), "model": r["model"], "series_id": r["version"], "role": r["role"], "recommended": "нет",
                         "features_orig": o.get(r["model"], ""), "features_fact": int(r["features"]) if r["features"] else "",
                         "reason": "набор из 21 как в таблице 2.9; не менялся" if r["features"] else "параметрическая модель без признаков",
                         "source": src.rel(src.SLOZHNOST)})
    return rows


def _own_or_ext(c: str, k: str, own_check: dict, pit: dict) -> tuple:
    """(формула, источник, сверка с данными, М0: было, М0: стало, доля строк) одного признака."""
    if k == "own":
        form, where = t_own.OWN[c]
        return form, f"moex_volatility/src/data/{where}", own_check.get(c, t_own.NO_BARS), "", "", ""
    form, source = SUFFIX.get(c.rsplit("_", 1)[-1], ("значение ряда (сырой столбец)", EXT))
    if k == "idx" and c.startswith(("rv_", "close_")):
        form, source = ("RV индекса (annualized) / цена закрытия индекса", EXT)
    p = pit.get(c, {})
    return form, source, "", p.get("было", "нет источника: признака нет в m0/pit_changes.csv"), p.get("стало", ""), p.get("доля_строк_изменено", "")


def t26(cols: list, own_check: dict | None = None) -> list:
    g = src.groups(cols)
    blk = {c: k for k in ("idx", "glob", "macro", "own") for c in g[k]}
    s = _sets(cols)
    pit, own_check = t_m0.pit(), own_check or {}
    rows = []
    for i, c in enumerate(cols, 1):
        k = blk[c]
        form, source, chk, was, now, share = _own_or_ext(c, k, own_check, pit)
        rows.append({"n": i, "feature": c, "block": BLOCK[k], "formula": form, "source": source, "check_on_data": chk,
                     "m0_was": was, "m0_now_pit": now, "m0_changed_share_rows": share,
                     "in_boosters_full": "да", "in_lgb_U5_own23": "да" if c in s["own23"] else "нет",
                     "in_xgb_simple_harj_d0": "да" if c in s["harj_d0"] else "нет", "in_lstm_gru_21": "да" if c in s["nn21"] else "нет"})
    return rows
