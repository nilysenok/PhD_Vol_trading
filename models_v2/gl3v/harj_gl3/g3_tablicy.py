"""HARJ-GLAVA3: таблицы главы 3 (строки HAR-J версии K11.Jl15) из рядов `harj_itog2` и якоря 2026. Входы: ряды full (`Zf`: {h: кадр}), отдельный прогон 2019 (`Zt`), прогнозы 2026 (`Z26`). Формат — по найденным таблицам (см. GLAVA3.md, раздел 1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_itog2 import i2_period as P

from . import g3_konst as K, g3_metriki as M, g3_vklad as V

PERIOD_2026 = P.PER_26  # подпись строки янв–фев 2026 в `harj_itog2` (из неё берутся даты и замены)
LBL_2026 = "январь–февраль 2026 (данные до 03.02.2026)"
LBL_M17 = "среднее 2017–2025: М17 full (по бумагам)"
LBL_NINE = "среднее 2017–2025: девять годовых"


def pct(x: float, goal: float) -> float:
    return 100.0 * (x / goal - 1.0)


def goda_ref() -> pd.DataFrame:
    """Годовые числа ITOG2 (`GODA.csv`) — эталон для сверки таблицы 3.2."""
    return pd.read_csv(K.GODA_ITOG2, comment="#")


LBL_B = "до 03.02.2026 (М17 по бумагам)"
COLS32 = ["h", "строка", "qlike_m17", "qlike_pul", "n_строк", "цель_проекта", "откл_m17_%", "откл_pul_%", "оригинал", "изм_к_оригиналу_m17_%", "изм_к_оригиналу_pul_%", "предыдущая_версия", "изм_к_предыдущей_%",
          "вклад_года", "доля_вклада_%", "вклад_в_откл_от_цели", "замен_фильтром", "дат_прогноза", "строк_ряда", "доля_замен_%", "примечание"]


def repl_cols(yt: pd.DataFrame, h: int, label: str) -> dict:
    """Дат прогноза, строк ряда (все, включая rv ≤ 0), замен и их доля (замены / все строки ряда) строки `label` таблицы `i2_period.years_table`; единое определение с `harj_itog2`."""
    if yt is None:  # в ряду full нет признака замены — NaN, не 0 (как у `g3_metriki.row_2026`)
        return {"замен_фильтром": np.nan, "дат_прогноза": np.nan, "строк_ряда": np.nan, "доля_замен_%": np.nan}
    r = yt[(yt["h"] == h) & (yt["строка"] == label)].iloc[0]
    return {"замен_фильтром": float(r["замен"]), "дат_прогноза": float(r["дат"]), "строк_ряда": float(r["строк"]), "доля_замен_%": float(r["доля_замен_%"])}


def row32(h: int, label: str, **kw) -> dict:
    """Строка таблицы 3.2: все столбцы COLS32, не названные — NaN (пусто)."""
    return {c: kw.get(c, "" if c == "примечание" else np.nan) for c in COLS32} | {"h": h, "строка": label}


def t32(Zf: dict, Z26: dict, prev: dict) -> pd.DataFrame:
    """Таблица 3.2: по h — девять лет (по дате прогноза), два средних, строка 2026 (в средние не входит). `prev` — предыдущая принятая версия HAR-J (`g3_obshie.prev_version`).
    Оригинал — число таблицы 3.2 диссертации; «цель проекта» — отдельно; вклад года — аддитивное разложение М17 full (`g3_vklad.contrib`)."""
    rows = []
    yt = P.years_table(Zf, Z26) if all("repl" in Zf[h].columns for h in K.HORIZONS) else None  # замены, даты и строки ряда по единому определению (все строки ряда); те же числа в `ITOG2/PERIOD_GODA.csv`
    for h in K.HORIZONS:
        t = M.year_table(Zf[h], h)
        g, m17f, m9, d1, o, pv = K.FULL_GOAL[h], t.attrs["M17_window"], M.nine_mean(t, "qlike_m17"), t.attrs["D1"], K.ORIG_FULL[h], prev[h]
        cb = V.contrib(Zf[h], g)
        for i, r in enumerate(t.itertuples()):
            y, orig, c = str(r.год), K.ORIG_YEAR[h][i], cb.loc[r.год]
            rows.append(row32(h, y, qlike_m17=r.qlike_m17, qlike_pul=r.qlike_pul, n_строк=r.n_строк, цель_проекта=r.цель, **{"откл_m17_%": pct(r.qlike_m17, r.цель), "откл_pul_%": pct(r.qlike_pul, r.цель)},
                              оригинал=orig, **{"изм_к_оригиналу_m17_%": pct(r.qlike_m17, orig), "изм_к_оригиналу_pul_%": pct(r.qlike_pul, orig)}, предыдущая_версия=pv[y], **{"изм_к_предыдущей_%": pct(r.qlike_m17, pv[y])},
                              вклад_года=c["c"], **{"доля_вклада_%": c["доля_%"]}, вклад_в_откл_от_цели=c["вклад_в_откл"], **repl_cols(yt, h, y)))
        rows.append(row32(h, LBL_M17, qlike_m17=m17f, n_строк=t.attrs["n_rows"], цель_проекта=g, **{"откл_m17_%": pct(m17f, g)}, оригинал=o, **{"изм_к_оригиналу_m17_%": pct(m17f, o)}, предыдущая_версия=pv["avg"],
                          **{"изм_к_предыдущей_%": pct(m17f, pv["avg"]), "доля_вклада_%": cb["доля_%"].sum()}, вклад_года=cb["c"].sum(), вклад_в_откл_от_цели=cb["вклад_в_откл"].sum(), **repl_cols(yt, h, "до 2025 (М17)"),
                          примечание="итог проекта (М17 full); вклады лет суммируются сюда"))
        p9 = float(np.mean([pv[str(y)] for y in K.YEARS]))
        rows.append(row32(h, LBL_NINE, qlike_m17=m9, qlike_pul=d1, n_строк=t.attrs["n_rows"], цель_проекта=g, **{"откл_m17_%": pct(m9, g), "откл_pul_%": pct(d1, g)}, оригинал=o, **repl_cols(yt, h, "среднее по годам (9)"),
                          **{"изм_к_оригиналу_m17_%": pct(m9, o), "изм_к_оригиналу_pul_%": pct(d1, o)}, предыдущая_версия=p9, **{"изм_к_предыдущей_%": pct(m9, p9)}, примечание="пул: D1, как в таблице 3.2 диссертации; 2026 не входит; предыдущая — среднее девяти её годовых"))
        r26 = M.row_2026(Z26[h])
        if pd.isna(r26["n_замен"]):
            raise ValueError("строка 2026: нет признака замены в ряде якоря")
        o26 = K.ORIG_2026[h]
        g26 = P.rows26(Z26[h])  # строка 2026: замены, даты и строки считаются по рядам 2026 (все строки ряда), не зависят от признака в ряду full
        rows.append(row32(h, LBL_2026, qlike_m17=r26["qlike_m17"], qlike_pul=r26["qlike_pul"], n_строк=r26["n_строк"], оригинал=o26,
                          замен_фильтром=float(g26["repl"].sum()), дат_прогноза=float(g26["date"].nunique()), строк_ряда=float(len(g26)), **{"доля_замен_%": 100.0 * float(g26["repl"].mean())},
                          **{"изм_к_оригиналу_m17_%": pct(r26["qlike_m17"], o26), "изм_к_оригиналу_pul_%": pct(r26["qlike_pul"], o26)}, примечание=f"бумаг {r26['n_бумаг']}; цели проекта на 2026 нет; оригинал — 2026*; предыдущая версия 2026 не считала; в средние не входит"))
        rows.append(row_b(Zf[h], Z26[h], yt, h))
    return pd.DataFrame(rows, columns=COLS32)


def row_b(full: pd.DataFrame, z26: pd.DataFrame, yt: pd.DataFrame, h: int) -> dict:
    """Строка периода 2017 — 03.02.2026 (девять лет и янв–фев 2026 вместе; чтение А): М17 по бумагам, пул строк, строк с rv > 0, дат, замен, доля; цели и оригинала нет."""
    b = P.frame_b(full, z26)
    L = P.M.loss_table(b, years=P.YEARS_B)
    return row32(h, LBL_B, qlike_m17=P.m17_or_nan(b, P.YEARS_B), qlike_pul=float(L["a"].mean()), n_строк=int((b["rv"] > 0).sum()), **repl_cols(yt, h, "до 03.02.2026 (М17)"),
                 примечание="период 2017 — 03.02.2026: даты прогноза 2017–2025 и янв–фев 2026 (дата цели ≤ 03.02.2026); цели и оригинала для периода нет; 2026 в «среднее по годам» не входит")


def check_goda(df: pd.DataFrame, tol: float = 1e-12) -> dict:
    """Сверка таблицы 3.2 с `ITOG2/GODA.csv`: девять лет (М17 и пул), М17 full, D1, среднее девяти М17-лет. Возвращает {'макс_расхождение', 'ячеек'}; расхождение больше tol — ValueError."""
    ref, worst, n = goda_ref(), 0.0, 0
    for h in K.HORIZONS:
        g, a = ref[ref["h"] == h].set_index("год"), df[df["h"] == h].set_index("строка")
        pairs = [(str(y), g.loc[str(y)] if str(y) in g.index else g.loc[y]) for y in K.YEARS]
        pairs += [(LBL_M17, g.loc["итог"]), (LBL_NINE, g.loc["среднее девяти годовых"])]
        for key, r in pairs:
            exp_m, exp_p = float(r["по_бумагам_М17_года"]), float(r["по_годам_пул_года"])
            if key == LBL_M17:
                exp_p = None
            if key == LBL_NINE:
                exp_p = float(g.loc["итог"]["по_годам_пул_года"])
            for got, exp in ((a.loc[key, "qlike_m17"], exp_m), (a.loc[key, "qlike_pul"], exp_p)):
                if exp is None:
                    continue
                worst, n = max(worst, abs(got - exp)), n + 1
    if worst > tol:
        raise ValueError(f"таблица 3.2 расходится с ITOG2/GODA.csv: {worst:.3e} > {tol:.0e}")
    return {"макс_расхождение": worst, "ячеек": n}


def t135(Zt: dict, Zf: dict) -> pd.DataFrame:
    """Строка HAR-J таблиц 3.1, 3.3, 3.5: тест 2019 отдельным прогоном (все метрики этих таблиц — QLIKE М17), рядом валидация 2018, срез общего ряда (справочно), оригинал и цель."""
    T = {h: M.test2019(Zt[h], h) for h in K.HORIZONS}
    rows = []
    for tab in ("3.1", "3.3", "3.5"):
        rows.append({"таблица": tab, "строка": "HAR-J", "показатель": "QLIKE М17, тест 2019 (отдельный прогон)", **{f"h{h}": T[h]["qlike_2019"] for h in K.HORIZONS}})
    extra = [("3.1, 3.3, 3.5", "строк теста 2019 (rv > 0)", {h: T[h]["n_2019"] for h in K.HORIZONS}),
             ("3.1, 3.3, 3.5", "валидация 2018 (той же оценкой), QLIKE М17", {h: T[h]["qlike_2018"] for h in K.HORIZONS}),
             ("3.1, 3.3, 3.5", "строк валидации 2018 (rv > 0)", {h: T[h]["n_2018"] for h in K.HORIZONS}),
             ("3.1, 3.3, 3.5", "справочно: 2019 как срез общего ряда full (другая оценка)", {h: M.m17_years(Zf[h], [2019]) for h in K.HORIZONS}),
             ("3.1, 3.3, 3.5", "оригинал диссертации (HAR-J)", K.ORIG_T2019), ("3.1, 3.3, 3.5", "цель теста 2019", K.TEST_GOAL),
             ("3.1, 3.3, 3.5", "отклонение от цели, %", {h: pct(T[h]["qlike_2019"], K.TEST_GOAL[h]) for h in K.HORIZONS}),
             ("3.1, 3.3, 3.5", "отклонение от оригинала, %", {h: pct(T[h]["qlike_2019"], K.ORIG_T2019[h]) for h in K.HORIZONS})]
    rows += [{"таблица": a, "строка": "HAR-J", "показатель": b, **{f"h{h}": v[h] for h in K.HORIZONS}} for a, b, v in extra]
    return pd.DataFrame(rows)


def period_b(Zf: dict, Z26: dict) -> dict:
    """{h: кадр периода 2017 — 03.02.2026 (даты прогноза 2017–2025 и янв–фев 2026, дата цели ≤ 03.02.2026)}."""
    return {h: P.frame_b(Zf[h], Z26[h]) for h in K.HORIZONS}


def t36(Zf: dict, Z26: dict = None) -> pd.DataFrame:
    """Строка HAR-J таблицы 3.6 (скользящая валидация, 2017–2025): итог М17 full, рядом D1 (исходная агрегация «было»), оригинал, цель. Если заданы ряды 2026 `Z26` — те же числа в периоде до 03.02.2026 (М17 по бумагам и среднее девяти годовых)."""
    L = {h: M.year_table(Zf[h], h) for h in K.HORIZONS}
    spec = [("QLIKE М17 full (итог, по бумагам)", {h: L[h].attrs["M17_window"] for h in K.HORIZONS}),
            ("QLIKE D1: среднее девяти годовых пулов (исходная агрегация)", {h: L[h].attrs["D1"] for h in K.HORIZONS}),
            ("было (оригинал диссертации)", K.ORIG_FULL), ("цель", K.FULL_GOAL),
            ("отклонение М17 full от цели, %", {h: pct(L[h].attrs["M17_window"], K.FULL_GOAL[h]) for h in K.HORIZONS}),
            ("отклонение D1 от цели, %", {h: pct(L[h].attrs["D1"], K.FULL_GOAL[h]) for h in K.HORIZONS}),
            ("строк (rv > 0)", {h: L[h].attrs["n_rows"] for h in K.HORIZONS})]
    if Z26 is not None:
        B = period_b(Zf, Z26)
        spec += [("период до 03.02.2026: QLIKE М17 (по бумагам)", {h: P.m17_or_nan(B[h], P.YEARS_B) for h in K.HORIZONS}),
                 ("период до 03.02.2026: отклонение от цели full, %", {h: pct(P.m17_or_nan(B[h], P.YEARS_B), K.FULL_GOAL[h]) for h in K.HORIZONS}),
                 ("среднее по годам (девять лет): QLIKE М17", {h: M.nine_mean(L[h], "qlike_m17") for h in K.HORIZONS}),
                 ("период до 03.02.2026: строк (rv > 0)", {h: int((B[h]["rv"] > 0).sum()) for h in K.HORIZONS})]
    return pd.DataFrame([{"таблица": "3.6", "строка": "HAR-J", "показатель": a, **{f"h{h}": v[h] for h in K.HORIZONS}} for a, v in spec])


def t38(Zf: dict, CK: dict, Z26: dict = None) -> pd.DataFrame:
    """Строка HAR-J таблицы 3.8 на ОБЩИХ ключах семи моделей `CK` ({h: MultiIndex (date, ticker)}; MET_SPEC.md п. 3): QLIKE М17 full, RMSE и MAE × 10⁴ (уровни RV, пул строк 2017–2025 по дате прогноза).
    Рядом: D1 (оригинал диссертации — D1), оригинал, справочно собственные ключи HAR-J, выбросы 2022 года, агрегации по бумагам, диагностика."""
    X = {h: V.metrics_on_keys(Zf[h], CK[h], h) for h in K.HORIZONS}
    W ={h: V.own_metrics(Zf[h], h) for h in K.HORIZONS}
    hs = K.HORIZONS
    spec = [("QLIKE (М17 full)", "б/р", {h: X[h]["qlike_m17"] for h in hs}), ("RMSE × 10⁴", "RV × 10⁴, пул строк", {h: X[h]["rmse_e4"] for h in hs}),
            ("MAE × 10⁴", "RV × 10⁴, пул строк", {h: X[h]["mae_e4"] for h in hs}), ("строк (общие ключи семи моделей, rv > 0)", "шт.", {h: X[h]["n"] for h in hs}),
            ("QLIKE D1 (среднее девяти годовых пулов), общие ключи", "б/р", {h: X[h]["D1"] for h in hs}),
            ("оригинал: QLIKE (D1)", "б/р", K.ORIG_FULL), ("оригинал: RMSE × 10⁴", "RV × 10⁴", K.ORIG_RMSE), ("оригинал: MAE × 10⁴", "RV × 10⁴", K.ORIG_MAE),
            ("справочно, собственные ключи HAR-J: QLIKE (М17 full)", "б/р", {h: W[h]["qlike_m17"] for h in hs}), ("справочно, собственные ключи HAR-J: QLIKE D1", "б/р", {h: W[h]["D1"] for h in hs}),
            ("справочно, собственные ключи HAR-J: RMSE × 10⁴", "RV × 10⁴, пул строк", {h: W[h]["rmse_e4"] for h in hs}), ("справочно, собственные ключи HAR-J: MAE × 10⁴", "RV × 10⁴, пул строк", {h: W[h]["mae_e4"] for h in hs}),
            ("строк, собственные ключи HAR-J (rv > 0)", "шт.", {h: W[h]["n"] for h in hs}),
            ("справочно: доля 2022 года в сумме квадратов ошибок, %", "%", {h: X[h]["доля_2022_%"] for h in hs}), ("справочно: RMSE × 10⁴ без 2022 года", "RV × 10⁴, пул строк", {h: X[h]["rmse_без_2022"] for h in hs}),
            ("справочно: RMSE × 10⁴, среднее по 17 бумагам", "RV × 10⁴, по бумагам", {h: X[h]["rmse_e4_bumaga"] for h in hs}),
            ("справочно: MAE × 10⁴, среднее по 17 бумагам", "RV × 10⁴, по бумагам", {h: X[h]["mae_e4_bumaga"] for h in hs}),
            ("диагностика (не таблица): RMSE на ln RV", "ln RV", {h: X[h]["rmse_ln_diag"] for h in hs})]
    if Z26 is not None:  # период до 03.02.2026: общих ключей семи моделей на 2026 нет — только собственные ключи HAR-J, справочно
        B = period_b(Zf, Z26)
        Wb = {h: M.level_metrics(B[h], P.YEARS_B) for h in hs}
        spec += [("период до 03.02.2026, собственные ключи HAR-J: QLIKE (М17)", "б/р", {h: Wb[h]["qlike_m17"] for h in hs}),
                 ("период до 03.02.2026, собственные ключи HAR-J: RMSE × 10⁴", "RV × 10⁴, пул строк", {h: Wb[h]["rmse_e4"] for h in hs}),
                 ("период до 03.02.2026, собственные ключи HAR-J: MAE × 10⁴", "RV × 10⁴, пул строк", {h: Wb[h]["mae_e4"] for h in hs}),
                 ("период до 03.02.2026, собственные ключи HAR-J: строк (rv > 0)", "шт.", {h: Wb[h]["n"] for h in hs})]
    return pd.DataFrame([{"таблица": "3.8", "строка": "HAR-J", "показатель": a, "единицы": u, **{f"h{h}": v[h] for h in K.HORIZONS}} for a, u, v in spec])


def control_numbers(Zf: dict, Zt: dict) -> dict:
    """Шесть контрольных чисел (М17 full и тест 2019, округление до 6 знаков) — совпасть обязаны, иначе ValueError."""
    got = {("full", h): round(M.m17_years(Zf[h], K.YEARS), 6) for h in K.HORIZONS} | {("test", h): round(M.m17_years(Zt[h], [2019]), 6) for h in K.HORIZONS}
    exp = {("full", h): K.CONTROL_FULL[h] for h in K.HORIZONS} | {("test", h): K.CONTROL_TEST[h] for h in K.HORIZONS}
    if got != exp:
        raise ValueError(f"контрольные числа не совпали: {got} ≠ {exp}")
    return {f"{a}.h{h}": v for (a, h), v in got.items()}
