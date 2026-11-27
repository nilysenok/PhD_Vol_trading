"""IRAO в GJR (Ж-313 п. 2, лист Р3-GJR): сверка списка 17 бумаг по источникам и механизм влияния одного бара 2015-01-20 на М17.

Только чтение: файлы списков, сохранённые ряды, подгонка `arch` по барам IRAO (воспроизведение печатной постановки; сеть не нужна).
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data as D
from models_v2.gl3v.common import m17

from . import gjr3_data as GD
from . import gjr_close_diag as DG
from ..m7 import gjr, spec

ROOT = spec.ROOT
BLOCK309 = ROOT / "docs/zadaniya/2026-11-26_gl3_vosproizvedenie_blok.md"
AUDIT = ROOT / "moex_volatility/results/DISSERTATION_AUDIT_REPORT.md"
PRES = ROOT / "moex_volatility/scripts/create_presentation_v8.py"
FEAT = ROOT / "moex_volatility/data/features/features_all.parquet"
WF_HAR = ROOT / "moex_volatility/results/final/data/predictions_walkforward/har_h5_annual.parquet"
SRC = ("код (data.TICKERS)", "данные диссертации (features_all)", "печатный ряд GJR (v2b)", "печатные прогнозы WF (har_h5)", "10-мин бары в проекте",
       "аудит диссертации (DISSERTATION_AUDIT_REPORT)", "презентация v8 (скрипт)", "список Ж-309", "Ж-313", "текст главы 3")
TOK = re.compile(r"\b[A-Z]{4}\b")


def _tok(lines) -> set:
    return {t for ln in lines for t in TOK.findall(ln)}


def lists() -> dict:
    """Множества бумаг по источникам (из файлов; пустое множество — источника нет)."""
    t309 = [ln for ln in BLOCK309.read_text(encoding="utf-8").splitlines() if ln.startswith("SBER, GAZP")]
    aud = [ln for ln in AUDIT.read_text(encoding="utf-8").splitlines() if ln.startswith("| Tickers |")]
    pl = PRES.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, ln in enumerate(pl) if ln.strip().startswith("('17 тикеров:"))
    pres = [re.match(r"\s*\('([^']*)'", ln).group(1) for ln in pl[i0:i0 + 2]]  # две строки списка в слайде
    return {SRC[0]: set(D.TICKERS), SRC[1]: set(pd.read_parquet(FEAT, columns=["ticker"])["ticker"]),
            SRC[2]: set(pd.read_parquet(str(GD.V2B).format(h=5), columns=["ticker"])["ticker"]), SRC[3]: set(pd.read_parquet(WF_HAR, columns=["ticker"])["ticker"]),
            SRC[4]: {p.stem for p in spec.BARS.glob("*.parquet")}, SRC[5]: _tok(aud), SRC[6]: _tok(pres), SRC[7]: _tok(t309)}


def sources_table() -> pd.DataFrame:
    """Строки — бумаги из объединения списков; ячейки — «да»/«нет»; Ж-313 называет только IRAO («отсутствует»), текст главы 3 в проекте не найден (н/д)."""
    ls = lists()
    names = sorted(set().union(*[v for k, v in ls.items() if k in (SRC[0], SRC[5], SRC[6], SRC[7])]))
    rows = []
    for t in names:
        r = {"ticker": t, **{k: ("да" if t in v else "нет") for k, v in ls.items()}}
        r[SRC[8]] = "нет («отсутствует в окончательном списке 17»)" if t == "IRAO" else "не названа"
        r[SRC[9]] = "н/д (файла текста нет)"
        rows.append(r)
    return pd.DataFrame(rows)


def _q(L, names, years) -> pd.DataFrame:
    return m17.per_ticker(L, list(names), years)


def decomposition() -> pd.DataFrame:
    """Тест 2019 и full: М17 печати, без IRAO (16), с исправленным IRAO, вклад IRAO и остальных 16 бумаг в разность печать − исправленная."""
    out = []
    for win in ("тест 2019", "full 2017–2025"):
        scope, years = GD.WINDOWS[win]
        for h in spec.HORIZONS:
            nm = ("printed", "print", "noirao", "gjrz") if win == "тест 2019" else ("print", "noirao", "gjrz")  # печатный файл — только 2019
            L, _, _ = GD.common_L(nm, scope, h, years)
            T = _q(L, nm, years)
            d = T["print"] - T["noirao"]
            oth = d.drop(index="IRAO")
            out.append({"window": win, "h": h, "m17_printed": T["printed"].mean() if "printed" in nm else np.nan, "m17_print": T["print"].mean(), "m17_print_ex_irao16": T["print"].drop(index="IRAO").mean(),
                        "m17_noirao": T["noirao"].mean(), "m17_gjrz": T["gjrz"].mean(), "irao_q_print": T.loc["IRAO", "print"], "irao_q_noirao": T.loc["IRAO", "noirao"],
                        "irao_q_gjrz": T.loc["IRAO", "gjrz"], "diff_total": d.mean(), "diff_irao_part": d["IRAO"] / 17.0, "diff_others_part": oth.sum() / 17.0,
                        "others_max_abs_q_diff": float(oth.abs().max())})
    return pd.DataFrame(out)


def forecast_equality() -> dict:
    """Прогнозы print и noirao у 16 бумаг без IRAO совпадают побитно (подгонка не общая) и прогноз одинаков по h: макс. разность по бумагам."""
    a, b = GD.load("print", "full", 5)[0], GD.load("noirao", "full", 5)[0]
    m = a.merge(b, on=["date", "ticker"], suffixes=("_p", "_n"))
    o = m[m["ticker"] != "IRAO"]
    h1 = GD.load("print", "full", 1)[0].merge(a, on=["date", "ticker"], suffixes=("_1", "_5"))
    return {"others_max_abs": float((o["f_p"] - o["f_n"]).abs().max()), "irao_median_ratio_print": float((m.loc[m["ticker"] == "IRAO", "f_p"] / m.loc[m["ticker"] == "IRAO", "rv_p"]).median()),
            "irao_median_ratio_noirao": float((m.loc[m["ticker"] == "IRAO", "f_n"] / m.loc[m["ticker"] == "IRAO", "rv_p"]).median()),
            "print_same_f_for_h1_h5": bool(np.array_equal(h1["f_1"].to_numpy(), h1["f_5"].to_numpy()))}


def params_by_step() -> pd.DataFrame:
    """IRAO: параметры подгонки печатной постановки (умолчания `arch`) по шагам Y с баром и без бара |r| > 20 000 б.п.; доля бара в Σr² обучения."""
    d = DG.load("IRAO")
    out = []
    for Y in range(2017, 2026):
        fit = d.loc[d["date"] <= pd.Timestamp(Y - 1, 12, 31), "r"].to_numpy()
        bad = np.abs(fit) > gjr.ARTEFACT
        row = {"step": Y, "share_bar_r2": float((fit[bad] ** 2).sum() / (fit ** 2).sum()), "var_with": float(np.var(fit)), "var_without": float(np.var(fit[~bad]))}
        for tag, r in (("print", fit), ("noirao", fit[~bad])):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = gjr._model(r).fit(disp="off").params
            pi = gjr.persistence(p)
            row.update({f"omega_{tag}": float(p["omega"]), f"pi_{tag}": pi, f"v_{tag}": float(p["omega"] / (1 - pi)) if pi < 1 else np.inf})
        out.append(row)
    return pd.DataFrame(out)
