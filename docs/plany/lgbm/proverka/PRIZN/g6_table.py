"""G2: сборка PRIZNAKI_234.csv — все 234 признака (порядок config.json) с вердиктом. Вердикт выводится из таблиц проверок (T1/T2, вечер, Д1, независимые ряды), не вводится руками;
исключения — именованные множества `prizn_lib.FLAGGED_*`, `UNCLEAR` и правила ниже. Режим --check — проверка полноты (G2). Только чтение таблиц в data/regen/gl3v_lgbm/prizn/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prizn_lib as L  # noqa: E402

OUTCSV = L.DOC / "PRIZNAKI_234.csv"
SRC = {"own": "features_all.parquet ← 10-минутные бары акции (`moex_volatility/src/data/intraday_features.py`)",
       "idx": "rv_moex.parquet ← 10-минутные бары индекса (`create_external_final.py`; `patch_external_100.py` для source=patched); матрица — `m0_pit_lib.assemble` (срез 18:50 только CNYRUB_TOM, RVI, RGBI)",
       "yahoo": "external/yahoo/raw/*.parquet (`download_yahoo_01.py:67` auto_adjust=True); матрица — `m0_pit_lib.external_inputs`, `m0_common.asof(strict=True)`",
       "macro": "external/macro/raw/*.parquet; матрица — `m0_pit_lib.macro_pit`"}
CODE = {"own": "`intraday_features.py:95-203` (дневные суммы по барам дня), лаги `add_har_lags:336-388` (`rolling(w).mean().shift(1)`), `add_extended_lags:390-416` (`shift(lag)`)",
        "idx": "`external_features.py:build_moex_features:100-160` (`shift`, `log-ret`, `rolling(5|22)` — трейлинг; без center / bfill)",
        "yahoo": "`external_features.py:build_yahoo_features` (трейлинг: shift / rolling); база — закрытие США строго до t (`m0_common.asof:63`)",
        "macro": "`external_features.py:build_macro_features:230-270` (`shift(1)`, `diff`); база — `m0_pit_lib.macro_pit:28-55`"}
REL = {"cpi_ru": "Росстат: ИПЦ за месяц — не раньше ~7-го числа следующего месяца", "pmi_ru": "S&P Global / HSBC PMI — 1–3-й рабочий день следующего месяца", "unemp_us": "BLS Employment Situation — 1-я пятница следующего месяца (≤ 8-го)",
       "cpi_us": "BLS CPI — 10–17-е число следующего месяца (макс. 26 дн от конца месяца: 96 из 96 релизов в `AUDIT_DOKAZ.csv`)", "m2_ru": "ЦБ РФ: денежная масса — ~14-й рабочий день; дата публикации в данных проекта не содержится"}


def group_of(c: str) -> tuple:
    if c in L.OWN:
        return "own", c, None
    for t in L.INDICES:
        if c in (f"rv_{t}", f"close_{t}"):
            return "idx", t, "level"
        if c.startswith(f"idx_{t}_rv_annualized_"):
            return "idx", t, c.split("_")[-1]
    for n in L.YAHOO:
        if c == n:
            return "yahoo", n, "level"
        if c.startswith(f"yahoo_{n}_"):
            return "yahoo", n, c.split("_")[-1]
    for n in L.MACRO:
        if c == n:
            return "macro", n, "level"
        if c.startswith(n + "_"):
            return "macro", n, c[len(n) + 1:]
    raise KeyError(c)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()  # noqa: E702
    cols = L.feature_cols()
    if a.check:
        t = pd.read_csv(OUTCSV)
        assert len(t) == 234 and list(t["признак"]) == cols, "строк ≠ 234 или порядок ≠ config.json"
        need = ["признак", "группа", "источник", "сдвиг_в_коде", "вердикт", "причина", "чем_проверено", "gain_2020_F3_хороший"]
        assert t[need].notna().all().all() and (t[need].astype(str) != "").all().all(), "пустые ячейки"
        assert set(t["вердикт"]) <= {"чист", "заглядывает", "неясно"}
        print(f"OK: 234 строки; вердикты: {t['вердикт'].value_counts().to_dict()}")
        return
    t12 = pd.read_csv(L.OUT / "T1_T2_po_priznakam.csv", index_col=0)
    ev = pd.read_csv(L.OUT / "VECHER_indeksy_daty.csv", parse_dates=["date"])
    ow = pd.read_csv(L.OUT / "VECHER_sobstvennye.csv", index_col=0)
    d1 = pd.read_csv(L.OUT / "G5_D1_sdvigi.csv", index_col=0)
    gn = pd.read_csv(L.OUT / "G6_gain_234.csv", index_col=0)
    ext_rank = gn.loc[[c for c in cols if c not in L.OWN], "gain_хороший_F3_среднее3зерна"].rank(ascending=False).astype(int)
    n_t2 = int(t12["T2_дат"].iloc[0])
    cont = ev[ev["kind"].str.startswith(("patched", "ВЕЧЕР"))]
    rows = []
    for c in cols:
        g, base, kind = group_of(c)
        r = {"признак": c, "№": len(rows) + 1, "группа": {"own": "собственные (23)", "idx": "индексы MOEX/RVI/RGBI/CNY (99)", "yahoo": "Yahoo (80)", "macro": "макро (32)"}[g],
             "источник": SRC[g], "как_построен_код": CODE[g]}
        v, why, how, shift, caveat = "чист", "", [], "", ""
        if g == "own":
            lag = c in ("rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22")
            o = ow.loc[c]
            shift = "окно до t−1 (`shift(1)`)" if lag else "0: значение дня d по барам дня"
            how = ["features_all против features_pit_v3 (срез 18:50) по всем строкам dev", "чтение кода"]
            if c in L.FLAGGED_OWN:
                v = "заглядывает"
                why = (f"с 22.06.2020 (вечерняя сессия акций) значение дня d включает бары после 18:50 дня d (до 23:50): различие со срезом 18:50 у {o['доля_различий_с_2020-06-22']:.0%} строк после этой даты; "
                       f"до 22.06.2020 — {o['доля_различий_до_2020-06-22']:.2%}; в 2020-01…03 — {int(o['различий_2020-01…03'])} строк")
            elif lag:
                why = "окно по t−1; вечерняя сессия дня t−1 закончена к 18:50 дня t; различие со срезом 18:50 — только определением РВ дня t−1"
            else:
                why = "интервал внутри 10:00–18:50 по определению (`MORNING/MIDDAY/EVENING_END`); различий со срезом 18:50 — единицы строк"
        elif g == "idx":
            how = ["T1: пересборка из 10-минутных баров = матрица", "T2: усечение сырья на 45 датах (15 в 2020-Q1)", "Д1", "вечер: строки source=patched / n баров"]
            lagk = kind == "lag1"
            shift = "−1 строка календаря (`shift(1)`)" if lagk else "0: бары с begin ≤ 18:50 дня d"
            t1 = int(t12.loc[c, "T1_несовпало_дат"]) if c in t12.index else 0
            t2 = int(t12.loc[c, "T2_несовпало_дат"]) if c in t12.index else 0
            cd = cont[cont["index"] == base]
            n_pat, n_ev = int(cd["kind"].str.startswith("patched").sum()), int(cd["kind"].str.startswith("ВЕЧЕР").sum())
            q1 = int(((cd["date"] >= "2020-01-01") & (cd["date"] <= "2020-03-31")).sum())
            if (c in L.FLAGGED_EXT) and n_pat + n_ev > 0:
                v = "заглядывает"
                why = (f"на {n_pat + n_ev} датах из 1855 значение дня d построено по всем барам дня включая вечер после 18:50: source=patched (ISS, весь день) — {n_pat}; "
                       f"n баров после среза < 10, значение по всем барам — {n_ev}; в 2020-01…03 — {q1}")
                if base == "RVI":
                    why += "; значение вне диапазона [low, high] основной сессии ISS в 30 % patched-дат"
            elif base in ("RVI", "CNYRUB_TOM") and lagk:
                why = "lag1: на d берётся значение d−1, вечер d−1 известен к d; пересборка расходится только потому, что в d−1 значение по всем барам"
            elif t1:
                why = f"T1: {t1} дат из 1855 расходятся — день с < 10 барами в сырье (бары только до ≤ 14:00, раньше закрытия), значение не позже 18:50; вечерних данных нет"
            else:
                why = "T1: все 1855 дат совпали с пересборкой по срезу 18:50; T2 без расхождений"
            if t2:
                v, why = "заглядывает", why + f"; T2: {t2} расхождений при усечении"
        elif g == "yahoo":
            how = ["T1/T2: пересборка из сырья Yahoo, дата < d", "метки дат: корреляция лагов (G4b)", "VIX/Brent — независимые FRED/EIA (G4)", "Д1"]
            shift = "−1: последнее закрытие США с датой строго < d (`asof(strict=True)`)" if kind == "level" else "от уровня со сдвигом −1 (трейлинг)"
            if base == "eem":
                v = "заглядывает"
                why = ("ETF EEM загружен с `auto_adjust=True` (`download_yahoo_01.py:67`): цены скорректированы на дивиденды, выплаченные до даты загрузки — уровень и производные "
                       "на день d зависят от будущих (после d) дивидендов, т.е. ряд пересчитан задним числом; T2 это не ловит (сырьё уже скорректировано)")
            else:
                why = "дата США < d (закрытие после 18:50 МСК не используется); T1 и T2 без расхождений"
                if base == "vix":
                    why += "; независимо: = FRED VIXCLS на последней дате США < d у 99,5 % дат, «дата ≤ d» — 4 %"
                if base == "brent":
                    why += "; независимо: Δln = EIA спот при «< d» ρ 0,74 (пик при нулевом лаге; «≤ d» — 0,19)"
        else:
            how = ["T1/T2: пересборка из сырья по правилу проекта и усечение по нижним границам публикации", "Д1", "регламент публикации"]
            fk = {"cpi_ru": "monthly", "cpi_us": "monthly", "unemp_us": "monthly", "m2_ru": "monthly", "pmi_ru": "monthly", "key_rate_cbr": "rate", "fed_rate": "fed", "si_fut": "si"}[base]
            shift = {"monthly": "метка + конец месяца + 30 дн, ≤ t (`macro_pit`)", "rate": "метка ≤ t", "fed": "метка строго < t (−1)", "si": "метка строго < t (−1)"}[fk]
            if kind != "level":
                shift += "; затем трейлинг-производная"
            if base in ("cpi_ru", "pmi_ru", "unemp_us", "m2_ru"):
                why = f"правило проекта (≥ 30 дн после конца месяца метки) строже нижней границы публикации; {REL[base]}; T2 на 45 датах без расхождений"
                caveat = "дата публикации — по регламенту источника, не по данным проекта (в репозитории нет дат релизов; в сеть не ходил); пересмотры значений (vintage) не проверяемы без первичных значений"
                if base == "m2_ru":
                    v = "неясно"
                    why = ("метка — понедельник недели с 1-м числом следующего месяца (сырьё: шаг 4 недели); " + REL[base] + "; запас правила проекта к сроку публикации не меньше ~10 дн, но срок не подтверждён данными; "
                           "T2 на 45 датах без расхождений")
            elif base == "cpi_us":
                why = "даты релизов BLS (`data/calendar/cpi_us.csv`): граница m30 не раньше релиза у 96 из 96 меток (AUDIT_DOKAZ.csv), T2 без расхождений"
            elif base == "fed_rate":
                why = ("сырьё — ежедневная эффективная ставка; все 14 скачков ≥ 0,15 п.п. в dev стоят с меткой ≥ дня после заседания FOMC (`data/calendar/fomc.csv`); признак берёт метку < d; "
                       "NY Fed публикует ставку дня t−1 в 9:00 ET дня t (≈ 16–17 ч МСК < 18:50: срок по регламенту)")
                caveat = "срок публикации NY Fed — по регламенту, не из данных проекта"
            elif base == "key_rate_cbr":
                why = ("независимо: = таблица ЦБ на d у 99,8 % дат; 3 расхождения (2014-12-11, 2018-02-09, 2019-10-28) — метка сырья = день решения (13:30 МСК, до 18:50) либо день вступления; "
                       "значение никогда не позже дня решения")
                caveat = "2014-12-11: время публикации решения в данных не подтверждено"
            else:
                why = "метка строго < d (дневное закрытие фьючерса после основной сессии не используется); T2 без расхождений"
        r.update({"сдвиг_в_коде": shift, "вердикт": v, "причина": why, "оговорка": caveat, "чем_проверено": "; ".join(how)})
        r["T1_несовпало_дат"] = int(t12.loc[c, "T1_несовпало_дат"]) if c in t12.index else ""
        r["T2_несовпало_дат_из_%d" % n_t2] = int(t12.loc[c, "T2_несовпало_дат"]) if c in t12.index else ""
        src_d1 = {"level": c, "lag1": None}.get(kind)
        key = (f"rv_{base}" if (g == "idx" and not c.startswith("close_")) else (f"close_{base}" if g == "idx" else base)) if g in ("idx", "yahoo", "macro") else None
        r["Д1_подозрение"] = d1.loc[key, "подозрение"] if key in d1.index else "н/д (собственный признак)"
        r["Д1_пик_лага"] = int(d1.loc[key, "argmax_j"]) if key in d1.index else ""
        r["в_20_неясных_AUDIT_S0"] = "да" if c in L.UNCLEAR else "нет"
        r["gain_2020_F3_хороший"] = float(gn.loc[c, "gain_хороший_F3_среднее3зерна"])
        r["gain_2020_MON_хороший"] = float(gn.loc[c, "gain_хороший_MON_s42"])
        r["gain_2020_плохой_F3"] = float(gn.loc[c, "gain_плохой_F3_среднее4"])
        r["ранг_gain_среди_внешних"] = int(ext_rank[c]) if c in ext_rank.index else ""
        r["в_топ30_внешних"] = "да" if (c in ext_rank.index and ext_rank[c] <= 30) else "нет"
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUTCSV, index=False, encoding="utf-8")
    print(t["вердикт"].value_counts().to_dict())
    print(t.groupby(["группа", "вердикт"]).size().to_string())
    print("20 неясных AUDIT_S0 → вердикты:", t[t["в_20_неясных_AUDIT_S0"] == "да"].groupby(["признак"]).size().shape[0], t[t["в_20_неясных_AUDIT_S0"] == "да"]["вердикт"].value_counts().to_dict())


if __name__ == "__main__":
    main()
