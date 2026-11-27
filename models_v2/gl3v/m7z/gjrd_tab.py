"""Таблицы и текст отчёта дневного GJR (Р2-M7): М17 и D1 против основной строки и HAR-J К0, устойчивость, DM, сходимость, смещение уровня.

Только чтение сохранённых рядов `M7-GJRD-*`, `M7-GJRZ-*`, `T1-FULL-K0_h*`. Агрегация — `common/m17.py`, `evalq.py`, `stats.py` (одно определение метрики, Д7).
Все числа отчёта берутся из таблиц `build()`; вручную не вписываются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats

from ..m7 import spec

K0 = spec.ROOT / "data/regen/gl3v/T1/T1-FULL-K0_h{h}.parquet"
NAMES = ("gjrd", "main", "harj_k0")
LABEL = {"gjrd": "дневной GJR", "main": "основная: 10-минутный GJR, сезонность", "harj_k0": "HAR-J К0 (база)"}
WINDOWS = {"тест 2019": ("full", (2019,)), "dev 2017–2021": ("dev", tuple(range(2017, 2022))), "full 2017–2025": ("full", tuple(range(2017, 2026)))}
HS = spec.HORIZONS
ALPHA, MIN_H = 0.05, 2    # правило вывода карточки: p1 (NW) против основной < 0,05 хотя бы на MIN_H горизонтах и М17 ниже на всех трёх


def _rd(path, rv: str, f: str) -> pd.DataFrame:
    d = pd.read_parquet(path).rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]]
    d["date"] = pd.to_datetime(d["date"])
    return d


def load_frames(scope: str, h: int) -> dict:
    return {"gjrd": _rd(spec.OUT / f"M7-GJRD-{scope}_h{h}.parquet", "y", "f"), "main": _rd(spec.OUT / f"M7-GJRZ-{scope}_h{h}.parquet", "y", "f"),
            "harj_k0": _rd(str(K0).format(h=h), "y", "f")}


def common_frames(fr: dict, years: tuple) -> dict:
    """Строки лет окна на ключах, общих для всех рядов; RV <= 0 исключается у всех одинаково (как `align`)."""
    sel = {n: fr[n][fr[n]["date"].dt.year.isin(years) & (fr[n]["rv"] > 0)].set_index(["date", "ticker"]) for n in NAMES}
    ix = sel[NAMES[0]].index
    for d in sel.values():
        ix = ix.intersection(d.index)
    return {n: d.loc[ix].reset_index() for n, d in sel.items()}


def window_rows(win: str, h: int):
    scope, years = WINDOWS[win]
    fr = common_frames(load_frames(scope, h), years)
    L = evalq.align(fr)
    rb = m17.robust(L, list(NAMES), years, base="harj_k0", tol=1e-9)
    d1 = evalq.d1(L, list(NAMES), years)
    rows = [{"window": win, "h": h, "series": n, "n_keys": len(L), "m17": rb[n]["m17"], "d1": float(d1[n]), "median": rb[n]["median"], "min": rb[n]["min"],
             "min_ticker": rb[n]["min_ticker"], "max": rb[n]["max"], "max_ticker": rb[n]["max_ticker"], "std": rb[n]["std"], "n_impr": rb[n]["n_impr"],
             "n_worse": rb[n]["n_worse"], "n_eq": rb[n]["n_eq"], "loto_min": rb[n]["loto"]["min"], "loto_max": rb[n]["loto"]["max"],
             "bias_mean_rv_over_mean_f": float(fr[n]["rv"].mean() / fr[n]["f"].mean())} for n in NAMES]
    tick = m17.per_ticker(L, list(NAMES), years).reset_index().melt(id_vars="ticker", var_name="series", value_name="qlike").assign(window=win, h=h)
    dm = []
    for base in ("harj_k0", "main"):
        d = stats.dm(L, base, "gjrd", h)
        dm.append({"window": win, "h": h, "base": base, "n": d["n"], "T": d["T"], "mean_diff_base_minus_gjrd": d["mean_diff"], "t_nw": d["nw"]["t"], "lag_nw": d["nw"]["lag"],
                   "p1_nw": d["nw"]["p1"], "p2_nw": d["nw"]["p2"], "t_dk": d["dk"]["t"], "p1_dk": d["dk"]["p1"]})
    return rows, tick, dm


def build() -> dict:
    allr, tick, dm = [], [], []
    for win in WINDOWS:
        for h in HS:
            r, t, d = window_rows(win, h)
            allr += r
            tick.append(t)
            dm += d
    steps = {s: pd.read_csv(spec.OUT / f"M7-GJRD-{s}_steps.csv") for s in ("dev", "full")}
    return {"all": pd.DataFrame(allr), "tick": pd.concat(tick, ignore_index=True), "dm": pd.DataFrame(dm), "steps": steps}


def verdict(res: dict) -> tuple:
    """(улучшение подтверждено?, строка с числами). Правило объявлено в карточке до счёта: full, М17 ниже основной на всех h и p1 NW против основной < ALPHA не менее чем на MIN_H h."""
    A, M = res["all"], res["dm"]
    A = A[A["window"] == "full 2017–2025"]
    m = {(r.series, r.h): r.m17 for r in A.itertuples()}
    p = {r.h: r.p1_nw for r in M[(M["window"] == "full 2017–2025") & (M["base"] == "main")].itertuples()}
    lower = all(m[("gjrd", h)] < m[("main", h)] for h in HS)
    sig = sum(p[h] < ALPHA for h in HS)
    ok = lower and sig >= MIN_H
    txt = "; ".join(f"h = {h}: М17 {m[('gjrd', h)]:.4f} против {m[('main', h)]:.4f} (основная), p NW {p[h]:.4f}" for h in HS)
    return ok, f"{txt}. М17 ниже на всех горизонтах: {'да' if lower else 'нет'}; p < {ALPHA} на {sig} из {len(HS)} горизонтов (нужно не менее {MIN_H})"


def f4(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.4f}"


def md(rows: list, head: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main_tables(A: pd.DataFrame) -> str:
    out = []
    for win, g in A.groupby("window", sort=False):
        rows = [[LABEL[s]] + [f4(g[(g["series"] == s) & (g["h"] == h)].iloc[0][c]) for h in HS for c in ("m17", "d1")] for s in NAMES]
        keys = "; ".join(f"h={h}: {int(g[g['h'] == h].iloc[0]['n_keys'])}" for h in HS)
        out.append(f"### {win}\nОбщих ключей (дата, бумага): {keys}.\n\n" + md(rows, ["Ряд"] + [f"{k} h={h}" for h in HS for k in ("М17", "D1")]))
    return "\n\n".join(out)


def robust_table(A: pd.DataFrame) -> str:
    rows = [[x.window, x.h, LABEL[x.series], f4(x.median), f"{f4(x.min)} ({x.min_ticker})", f"{f4(x.max)} ({x.max_ticker})", f4(x.std), f"{int(x.n_impr)}/{int(x.n_worse)}/{int(x.n_eq)}",
             f"{f4(x.loto_min)}…{f4(x.loto_max)}", f4(x.bias_mean_rv_over_mean_f)] for x in A.itertuples() if x.series != "harj_k0"]
    return md(rows, ["Окно", "h", "Ряд", "Медиана 17", "Минимум", "Максимум", "СКО (ddof 1)", "лучше/хуже/равно К0", "М17 без одной бумаги", "среднее RV / среднее F"])


def dm_table(M: pd.DataFrame) -> str:
    rows = [[x.window, x.h, LABEL[x.base], x.n, x.T, f"{x.mean_diff_base_minus_gjrd:+.4f}", f"{x.t_nw:+.2f} (лаг {x.lag_nw})", f"{x.p1_nw:.4f}", f"{x.p2_nw:.4f}", f"{x.t_dk:+.2f}", f"{x.p1_dk:.4f}"]
            for x in M.itertuples()]
    return md(rows, ["Окно", "h", "База (первый ряд)", "строк", "дней", "QLIKE база − дневной GJR", "t NW", "p (дневной лучше)", "p двусторонний", "t Дрисколл–Край", "p Дрисколл–Край"])


def steps_table(steps: dict) -> str:
    out = []
    for sc, d in steps.items():
        c = d["status"].value_counts()
        out.append(f"- {sc}: ячеек (бумага × шаг) {len(d)}; допустимо {int(c.get('ok', 0))}; отказ и продолжение прежними параметрами {int(c.get('fallback', 0))}; отказ без прогноза "
                   f"{int(c.get('none', 0))}; допустимых со второй и дальнейшей попыткой {int((d['attempt'] > 0).sum())}; максимум π среди допустимых {f4(d[d['status'] == 'ok']['pi'].max())}.")
    bad = steps["full"][steps["full"]["status"] != "ok"]
    return "\n".join(out) + "\n\nОтказные ячейки full:\n\n" + md([[x.ticker, x.step, x.status, f4(getattr(x, 'pi', np.nan)), x.retries] for x in bad.itertuples()],
                                                                  ["Бумага", "Шаг", "Статус", "π применённых параметров", "Причины отказа"])


def tick_table(T: pd.DataFrame) -> str:
    g = T[T["window"] == "full 2017–2025"]
    tk = sorted(g["ticker"].unique())
    rows = [[t] + [f4(g[(g["ticker"] == t) & (g["series"] == s) & (g["h"] == h)]["qlike"].iloc[0]) for h in HS for s in NAMES] for t in tk]
    return md(rows, ["Бумага"] + [f"{h}: {s}" for h in HS for s in ("дневной", "основная", "К0")])


def render(res: dict) -> str:
    ok, vt = verdict(res)
    return "\n\n".join([
        "# GJR_DAILY_REPORT — дневной GJR(1,1): проверка улучшения основной строки (Ж-312, круг 2, лист Р2-M7)",
        "Статус: исследовательский результат; разработка (dev 2017–2021) и full 2017–2025, спецификация объявлена до счёта (`GJR_DAILY.md`, `M7z.GJRD.*`); все числа пересобираются "
        "`python3 -m models_v2.gl3v.m7z.gjr_daily --check` из рядов `data/regen/gl3v/M7/M7-GJRD-*`, `M7-GJRZ-*` и HAR-J К0. Основная агрегация — М17; D1 — отдельным столбцом, не смешивается. "
        "Меньше QLIKE — лучше. Ряд — проверка улучшения, в `M17_ALL.csv` и SVOD не входит (вопрос А5 владельца).",
        "## 1. Вывод по правилу карточки\n" + f"**{'Улучшение основной строки подтверждено' if ok else 'Улучшение основной строки не подтверждено'}** (правило: full, М17 дневного GJR ниже основной "
        f"на всех h и односторонний p NW против основной < {ALPHA} не менее чем на {MIN_H} горизонтах). {vt}.",
        "## 2. М17 и D1 по окнам (дневной GJR, основная, HAR-J К0 на общих ключах)\n" + main_tables(res["all"]),
        "## 3. Устойчивость (против HAR-J К0; «среднее RV / среднее F» — смещение уровня прогноза, 1 — без смещения; калибровки нет)\n" + robust_table(res["all"]),
        "## 4. DM (положительное t — дневной GJR лучше базы)\nОсновной — Ньюи–Уэст по дневному ряду средней разности, лаг max(h−1, 1); рядом Дрисколл–Край. Без поправки на множественность "
        "(два сравнения на окно и горизонт; Холм — в сводке волны 2b).\n\n" + dm_table(res["dm"]),
        "## 5. Проверка сходимости: отказы и продолжение\n" + steps_table(res["steps"]),
        "## 6. QLIKE по бумагам, full 2017–2025\n" + tick_table(res["tick"]),
        "## 7. Что не сделано и ограничения\n"
        "- Калибровки уровня нет (толкование (7)); смещение — в разд. 3.\n"
        "- Холм и MCS по семейству не считались; независимая проверка листа — Р2-V (ряды `M7-GJRD-*` — отдельно от проверки основной строки).\n"
        "- Аналитик круга 2 видел разведочный результат дневного GJR (2019, arch по умолчанию) до регистрации; спецификация от него не зависела (`GJR_DAILY.md`, разд. 5).\n"
        "- Сессии выходного дня 2025 остаются в оценке (толкование (8)).\n",
    ]) + "\n"
