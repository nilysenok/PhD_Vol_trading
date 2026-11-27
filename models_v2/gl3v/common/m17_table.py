"""Сводка М17 (Ж-312, лист L0-M17 и Р2-B) по всем сохранённым итоговым и печатным рядам: docs/otchety/gl3v/M17/.

CLI: `python3 -m models_v2.gl3v.common.m17_table --write | --check | --check-known`. Любой другой аргумент и запуск без аргумента — отказ (rc 2),
ничего не пишется. `--check` пересобирает всё из рядов и сверяет с файлами, ничего не пишет. Расчёт — только чтение рядов, без выбора.
М17 модели — на её собственных ключах (`align` одной модели; T2/T3 — среднее потерь трёх зёрен, как в их отчётах); сравнения пар
(против HAR-J К0 и против печатного ряда своей модели) — на пересечении ключей пары через `align`. Окно dev — строго t⁺ ≤ 31.12.2021 (толкование (18)).
Перечень рядов — `m17_series.py`; строгий dev, кризис по протоколу, «без выходных» — `m17_extra.py`; семь моделей на общем наборе — `m17_seven.py`.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import evalq, m17, m17_extra, m17_seven
from . import m17_series as ms
from .data import ROOT
from .m17 import check_known
from .m17_series import HS, NoSeries, Ser, _saved, series  # noqa: F401 — часть из них нужна соседним модулям (`t3c3.report`, тесты)

OUT = ROOT / "docs/otchety/gl3v/M17"
FILES = ("M17_ALL.csv", "M17_TICK.csv", "M17_YEAR.csv", "M17.md")
D1_OWNER = {1: 0.524, 5: 0.796, 22: 0.961}  # печатный HAR-J full (блок владельца, Таблица 1)
WINDOWS = {"full": tuple(range(2017, 2026)), "dev": tuple(range(2017, 2022)), "y2019": (2019,), "y2026": (2026,), "test2019": (2019,)}
BASE_K0 = "t1_k0"
TOL_EQ = 1e-9  # «равно» в счёте бумаг: |разность QLIKE бумаги| ≤ 1e-9 (K0 и печатный HAR-J различаются шумом ~1e-13)


def _own_L(frames: list) -> pd.DataFrame:
    names = [f"a{i}" for i in range(len(frames))]
    L = evalq.align(dict(zip(names, frames)))
    L["a"] = L[names].mean(axis=1)  # T2/T3: среднее потерь по зёрнам (как в их отчётах)
    return L.drop(columns=names)


def _pair_L(fa: list, fb: list) -> pd.DataFrame:
    """Пара на общих ключах (пересечение по всем кадрам пары) через `align`; a — модель, b — база."""
    def idx(d):
        d = d[d["rv"] > 0]
        return pd.MultiIndex.from_frame(d[["date", "ticker"]])
    common = None
    for d in fa + fb:
        common = idx(d) if common is None else common.intersection(idx(d))
    cut = lambda d: d.set_index(["date", "ticker"]).loc[lambda x: x.index.isin(common)].reset_index()  # noqa: E731
    fr = {f"a{i}": cut(d) for i, d in enumerate(fa)} | {f"b{i}": cut(d) for i, d in enumerate(fb)}
    L = evalq.align(fr)
    L["a"] = L[[f"a{i}" for i in range(len(fa))]].mean(axis=1)
    L["b"] = L[[f"b{i}" for i in range(len(fb))]].mean(axis=1)
    return L[["date", "ticker", "rv", "year", "a", "b"]]


def _cover(L: pd.DataFrame, years) -> str | None:
    miss = [y for y in years if y not in set(L["year"].unique())]
    return f"нет строк за годы {miss}" if miss else None


def _pair_stats(Lp, years) -> dict:
    """Показатели пары a против b на окне: М17 обеих на общих ключах и счёт бумаг."""
    bad = _cover(Lp, years)
    if bad:
        return {"status": f"нет сравнения: {bad}"}
    try:
        r = m17.robust(Lp, ["a", "b"], years, base="b", tol=TOL_EQ)
    except m17.M17Refusal as e:
        return {"status": f"нет сравнения: {e}"}
    a = r["a"]
    return {"status": "ок", "n": int(Lp["year"].isin(years).sum()), "m17_a": a["m17"], "m17_b": r["b"]["m17"],
            "n_impr": a["n_impr"], "n_worse": a["n_worse"], "n_eq": a["n_eq"]}


def _row(s: Ser, h: int, w: str, L, err, pairs: dict) -> dict:
    years = WINDOWS[w]
    row = {"model": s.key, "label": s.label, "h": h, "window": w}
    bad = err or _cover(L, years)
    if bad:
        return row | {"status": f"нет ряда: {bad}"}
    r = m17.robust(L, ["a"], years)["a"]
    row |= {"status": "ок", "n_rows": int(L["year"].isin(years).sum()), "n_tickers": r["n_tickers"], "M17": r["m17"],
            "D1": float(evalq.d1(L, ["a"], years)["a"]), "D2": float(evalq.d2(L, ["a"], years)["a"]), "median": r["median"],
            "min": r["min"], "min_ticker": r["min_ticker"], "max": r["max"], "max_ticker": r["max_ticker"], "std": r["std"]}
    for tag, key, ok in (("K0", BASE_K0, True), ("own", s.own, w in s.own_wins)):
        if key is None or s.key == key or not ok:
            row[f"{tag}_status"] = "—" if key is None or s.key == key else "нет печатного ряда на этом окне"
            continue
        p = pairs[key]
        st = {"status": p} if isinstance(p, str) else _pair_stats(p, years)
        row |= {f"{tag}_{k}": v for k, v in st.items()}
    row |= {"loto_min": r["loto"]["min"], "loto_min_ticker": r["loto"]["min_ticker"], "loto_max": r["loto"]["max"],
            "loto_max_ticker": r["loto"]["max_ticker"], "loto_range": r["loto"]["range"]}
    row |= {f"crisis_{k}": v for k, v in r["crisis"].items()}
    return row | m17_extra.extra_cols(L, years)


def _frames(ser: list) -> tuple[dict, list]:
    fr, paths = {}, []
    for s in ser:
        for h in s.hs:
            try:
                f, p = s.load(h)
                fr[(s.key, h)] = f
                paths += p
            except NoSeries as e:
                fr[(s.key, h)] = str(e)
    return fr, paths


def _inputs_sha(paths: list) -> str:
    lines = sorted(f"{p.relative_to(ROOT)}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in set(paths))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _pairs_of(s: Ser, h: int, f: list, fr: dict) -> dict:
    pairs = {}
    for key in (BASE_K0, s.own):
        if key is None or key == s.key:
            continue
        fb = fr[(key, h)]
        try:
            pairs[key] = fb if isinstance(fb, str) else _pair_L(f, fb)
        except (evalq.KeyMismatch, m17.M17Refusal) as e:
            pairs[key] = f"нет сравнения: {e}"
        if isinstance(pairs[key], str) and not pairs[key].startswith("нет"):
            pairs[key] = f"нет сравнения: {pairs[key]}"
    return pairs


def build() -> dict:
    ser = series()
    fr, paths = _frames(ser)
    rows, tick, year, Ls = [], [], [], {}
    for s in ser:
        for h in s.hs:
            f = fr[(s.key, h)]
            L, err = None, None
            if isinstance(f, str):
                err = f
            else:
                try:
                    L = _own_L(f)
                except evalq.KeyMismatch as e:
                    err = f"align: {e}"
            pairs = _pairs_of(s, h, f, fr) if L is not None else {}
            if L is not None:
                Ls[(s.key, h)] = L
            for w in s.wins:
                Lw, pw = L, pairs
                if w == "dev" and L is not None:  # строгий dev: t⁺ ≤ 31.12.2021 (толкование (18)); по годам даты прогноза — таблица M17_YEAR
                    Lw = m17_extra.strict(L, h)
                    pw = {k: v if isinstance(v, str) else m17_extra.strict(v, h) for k, v in pairs.items()}
                rows.append(_row(s, h, w, Lw, err, pw))
                if Lw is not None and rows[-1]["status"] == "ок":
                    T = m17.per_ticker(Lw, ["a"], WINDOWS[w])
                    n = Lw[Lw["year"].isin(WINDOWS[w])].groupby("ticker").size()
                    tick += [{"model": s.key, "h": h, "window": w, "ticker": t, "n_rows": int(n[t]), "qlike": float(T.loc[t, "a"])} for t in T.index]
            if L is not None and s.wins[0] != "test2019":
                yr, ny = m17.m17_by_year(L, ["a"], sorted(L["year"].unique()))
                pooled = evalq.by_year(L, ["a"])["a"]
                cnt = L.groupby("year").size()
                year += [{"model": s.key, "h": h, "year": int(y), "n_rows": int(cnt[y]), "n_tickers": int(ny[y]), "M17": float(yr.loc[y, "a"]),
                          "pooled_year": float(pooled[y])} for y in yr.index]
    return {"all": pd.DataFrame(rows), "tick": pd.DataFrame(tick), "year": pd.DataFrame(year), "inputs_sha": _inputs_sha(paths),
            "n_inputs": len(set(paths)), "series": ser, "frames": fr, "L": Ls}


def selfchecks(res: dict) -> list:
    """Внутренние сверки: D1/D2 печатных рядов = `evalq.table` на совместном `align` (12 ячеек); D1 печатного HAR-J = 0,524 / 0,796 / 0,961."""
    fails, A = [], res["all"]
    for h in HS:
        names = {k: res["frames"][(k, h)][0] for k in ("har_pr", "xgb_pr", "lgb_pr", "hyb_pr")}
        t = evalq.table(evalq.align(names), list(names))
        for k in names:
            r = A[(A.model == k) & (A.h == h) & (A.window == "full")].iloc[0]
            for c, tc in (("D1", "D1"), ("D2", "D2")):
                if abs(r[c] - t.loc[k, tc]) > 1e-12:
                    fails.append(f"{k} h={h} {c}: {r[c]} ≠ evalq.table {t.loc[k, tc]}")
        d = float(A[(A.model == "har_pr") & (A.h == h) & (A.window == "full")]["D1"].iloc[0])
        if round(d, 3) != D1_OWNER[h]:
            fails.append(f"D1 печатного HAR-J h={h}: {d:.4f} ≠ {D1_OWNER[h]}")
    return fails


TARGET = {"HAR": (0.480, 0.740, 0.900), "XGB": (0.390, 0.930, 1.100), "LGB": (0.370, 0.800, 0.850), "HYB": (0.300, 0.600, 0.700)}  # Ж-312, разд. 1
GROUPS = (("full", "full 2017–2025 (исследовательский результат, не подтверждение)", ("full",)),
          ("dev", "dev 2017–2021, строго t⁺ ≤ 31.12.2021 (для выбора)", ("dev",)),
          ("2019", "2019 (тест 2019 «как в первоначальной постановке» и 2019-й год walk-forward)", ("y2019", "test2019")), ("y2026", "2026 отдельно (неполный год)", ("y2026",)))


def _f(x, nd: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _cnt(r, tag: str) -> str:
    st = r.get(f"{tag}_status", "—")
    if st == "ок":
        return f"{int(r[f'{tag}_n_impr'])}/{int(r[f'{tag}_n_worse'])}/{int(r[f'{tag}_n_eq'])} (n={int(r[f'{tag}_n'])}; М17 {_f(r[f'{tag}_m17_a'])} против {_f(r[f'{tag}_m17_b'])})"
    return str(st)


def _rows(res: dict, h: int, wins: tuple):
    A = res["all"]
    for s in res["series"]:
        for w in wins:
            r = A[(A.model == s.key) & (A.h == h) & (A.window == w)]
            if len(r):
                yield s, w, r.iloc[0]


def _main_tables(res: dict, wins: tuple, with_target: bool) -> list:
    out = []
    for h in HS:
        out += [f"**h = {h}**", "", "| ряд | окно | цель Ж-312 (только с М17) | **М17** (основная) | D1 (исходная, диссертация) | D2 (справочно) | М17 − цель | n строк |",
                "|---|---|---|---|---|---|---|---|"]
        for s, w, r in _rows(res, h, wins):
            if r["status"] != "ок":
                out.append(f"| {s.label} | {w} | — | {r['status']} | — | — | — | — |")
                continue
            tg = TARGET.get(s.fam, (None,) * 3)[HS.index(h)] if with_target else None
            out.append(f"| {s.label} | {w} | {_f(tg, 3)} | **{_f(r['M17'])}** | {_f(r['D1'])} | {_f(r['D2'])} | {_f(r['M17'] - tg, 4) if tg else '—'} | {int(r['n_rows'])} |")
        out.append("")
    return out


def _changed(res: dict) -> list:
    out = ["| модель | h | окно | D1 (диссертация) | М17 (основная) | М17 − D1 | (М17/D1 − 1) % |", "|---|---|---|---|---|---|---|"]
    for h in HS:
        for s, w, r in _rows(res, h, ("full", "dev", "test2019")):
            if r["status"] == "ок" and not (s.key != "t4_f" and w == "dev" and "full" in s.wins):
                out.append(f"| {s.label} | {h} | {w} | {_f(r['D1'])} | {_f(r['M17'])} | {_f(r['M17'] - r['D1'])} | {_f((r['M17'] / r['D1'] - 1) * 100, 2)} |")
    return out


def _robust_tables(res: dict, wins: tuple) -> list:
    out = []
    for h in HS:
        out += [f"**h = {h}**", "", "| ряд | окно | М17 | медиана | мин. (бумага) | макс. (бумага) | std | против К0: улучш./ухудш./равно | против печатного своей модели | "
                "LOTO: мин–макс (размах) | без 2020 | без всего 2022 (доп.) | только 2020 | только весь 2022 (доп.) |", "|" + "---|" * 14]
        for s, w, r in _rows(res, h, wins):
            if r["status"] != "ок":
                continue
            out.append(f"| {s.label} | {w} | {_f(r['M17'])} | {_f(r['median'])} | {_f(r['min'])} ({r['min_ticker']}) | {_f(r['max'])} ({r['max_ticker']}) | {_f(r['std'])} | "
                       f"{_cnt(r, 'K0')} | {_cnt(r, 'own')} | {_f(r['loto_min'])}–{_f(r['loto_max'])} ({_f(r['loto_range'])}) | "
                       + " | ".join(_f(r[f"crisis_{c[0]}"]) for c in m17.CRISES) + " |")
        out.append("")
    return out


def _extra_tables(res: dict, wins: tuple) -> list:
    """Срезы по протоколу (окно 24.02–24.03.2022) и строка «без сессий выходного дня» (справочно, толкование (8))."""
    out = []
    for h in HS:
        rows = [(s.label, w, r) for s, w, r in _rows(res, h, wins) if r["status"] == "ок"]
        out += [f"**h = {h}**, кризис по протоколу и без выходных", ""] + m17_extra.extra_table(rows)
    return out


def _n_rows(A, key: str, h: int, w: str):
    r = A[(A.model == key) & (A.h == h) & (A.window == w) & (A.status == "ок")]
    return int(r["n_rows"].iloc[0]) if len(r) else None


def _keys_note(A) -> str:
    """Число строк рядов — из M17_ALL, не из текста: full по h и печатные ряды теста 2019 (для LSTM, GRU и основного GJR)."""
    full = "; ".join(f"h = {h}: " + ", ".join(f"{k} {_n_rows(A, k, h, 'full')}" for k in ("har_pr", "lstm", "gru", "gjrz")) for h in HS)
    t19 = ", ".join(f"{k} {_n_rows(A, k, 1, 'test2019')}" for k in ("har_t19", "lstm_t19", "gru_t19"))
    return (f"Число строк full — {full}. Печатные ряды теста 2019 (h = 1) — {t19}. Наборы ключей у моделей могут различаться: какие ключи выпадают — разд. 6, "
            "там же сравнение на общем наборе.")


def render_md(res: dict) -> str:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    A = res["all"]
    code = hashlib.sha256("".join(Path(p).read_text(encoding="utf-8") for p in (__file__, m17.__file__, m17_extra.__file__, m17_seven.__file__, ms.__file__)).encode()).hexdigest()[:12]
    d1 = A[(A.model == "har_pr") & (A.window == "full")].sort_values("h")
    conf = " / ".join(f"{_f(v)}" for v in d1["D1"]) + " → " + " / ".join(f"{v:.3f}" for v in d1["D1"])
    m17s = " / ".join(_f(v) for v in d1["M17"])
    absent = A[A["status"].str.startswith("нет ряда")]
    nocmp = A[A["K0_status"].astype(str).str.startswith("нет сравнения") | A["own_status"].astype(str).str.startswith("нет сравнения")]
    L = ["# М17 — основная агрегация «среднее по 17 инструментам» (Ж-312, листы L0-M17 и Р2-B)", "",
         f"Статус: **исследовательский результат**; full 2017–2025 открыт ранее (Ж-309), здесь только счёт сохранённых рядов, без выбора. Код `m17.py` + `m17_table.py` + "
         f"`m17_series.py` + `m17_extra.py` + `m17_seven.py` sha {code}; сводный sha {res['n_inputs']} входных файлов {res['inputs_sha'][:12]}.", "",
         "**Определения.** QLIKE = r − ln r − 1, r = RV/прогноз (шкала О). **М17** — QLIKE бумаги = среднее дневных потерь бумаги за период окна; М17 = среднее арифметическое "
         "17 таких чисел, веса равные; бумаг не 17 — отказ. **D1** — исходный способ диссертации: среднее годовых pooled QLIKE (внутри года — по всем наблюдениям). **D2** — пул всех "
         "наблюдений, справочно. М17 и D1 — разные показатели с разными подписями, в одной ячейке и в одном сравнении не смешиваются (Д7). Цели Ж-312 сравниваются только с М17. "
         "**Окно dev** — строго t⁺ ≤ 31.12.2021 (ключи пар dev-панели; строки 2021 года с целью 2022 года не входят). **Кризис** (протокол, толкование (19)) — весь 2020 год и окно "
         "24.02–24.03.2022; весь 2022 год — дополнительный срез. **Без сессий выходного дня** (толкование (8)) — только строка устойчивости: строки с датой прогноза в субботу и "
         "воскресенье исключены; основная оценка их оставляет.", "",
         "**Ключи.** М17 каждой модели — на её собственных ключах (дата, бумага; строки с RV ≤ 0 исключены, 2016 — прогрев — не входит); T2 и T3 — среднее потерь трёх зёрен "
         "(42, 43, 44), как в их отчётах; `T3c3.F3` — геометрическое среднее зёрен, один файл. Сравнения пар (против HAR-J К0 = `T1-FULL-K0`; против печатного ряда своей модели) — только на "
         "общем наборе ключей пары через `evalq.align`; в сравнении «М17 … против …» указаны М17 обеих сторон на этих общих ключах. " + _keys_note(A) + " "
         "Против печатного ряда своей модели: для T1 — печатный HAR-J, T2 — XGBoost, T3 — LightGBM, T4 — Гибрид V1 (walk-forward диссертации); для GJR, LSTM, GRU печатный ряд есть "
         "только для теста 2019 (`test_2019`, GJR — `garch_10min_v2b`), поэтому сравнение — только в окне «2019 walk-forward» (общие ключи с рядом теста 2019).", "",
         "## 1. Подтверждение исходного способа",
         f"Подтверждение D1: HAR-J печатный (диссертация), full 2017–2025, D1 = {conf} — совпало с блоком владельца 0,524 / 0,796 / 0,961, исходный способ подтверждён ок. "
         f"Тот же ряд в М17: {m17s}.", ""]
    for key, title, wins in GROUPS:
        L += [f"## 2.{[g[0] for g in GROUPS].index(key) + 1}. М17 и D1 рядом — {title}", ""]
        L += _main_tables(res, wins, key in ("full", "2019"))
    L += ["## 3. Что изменилось: D1 → М17 (по каждой модели и h)", "", *_changed(res), ""]
    for key, title, wins in GROUPS[:3]:
        L += [f"## 4.{[g[0] for g in GROUPS].index(key) + 1}. Устойчивость — {title}", "",
              f"Улучш./ухудш./равно — число бумаг, где QLIKE бумаги модели ниже / выше / равен базе (знак разности QLIKE бумаги; равенство отдельно: |разность| ≤ {TOL_EQ:g}, "
              "иначе шум float ~1e-13 между идентичными рядами (К0 и печатный HAR-J) даёт ложные «лучше/хуже»). В однолетних окнах D1 = D2 по определению.", ""]
        L += _robust_tables(res, wins) + _extra_tables(res, wins)
    L += ["## 5. Нет ряда и нет сравнения", "", f"Строк «нет ряда»: {len(absent)}; строк «нет сравнения»: {len(nocmp)}.", ""]
    L += [f"- {r['label']}, h={r['h']}, {r['window']}: {r['status']}" for _, r in absent.iterrows()]
    L += [f"- {r['label']}, h={r['h']}, {r['window']}: К0 — {r.get('K0_status')}; печатный — {r.get('own_status')}" for _, r in nocmp.iterrows()]
    L += ["", "Известные дефекты печатных рядов: LightGBM печатный h = 5 — А1 §1.1 (в сохранённом ряду нет исправленных прогнозов: D1 1,629 вместо печатных 0,821); "
          "Гибрид V1 печатный h = 5 и h = 1 расходятся с печатью по А1 §1.1–1.2. T4 — только dev (full-ряда гибрида T4 нет); шкала С (`*.C.*`) в сводку не входит. "
          "Ряды цикла 3 в сводке: HAR-C h = 5 (`T1-C3-HARC-F`, full; `T1-C3-HARC`, dev), ансамбль зёрен XGBoost h = 1 (`T2-C3-ENS.full`, full; `T2-C3-ENS`, dev), "
          "LightGBM h = 22 (`T3c3.F3`). Full этих рядов — просмотр, потолок (не независимое подтверждение).", "",
          "## 6. Семь моделей на общем наборе ключей (тест 2019 и full, М17)", ""]
    L += m17_seven.seven_lines(res)
    return "\n".join(L)


def outputs(res: dict) -> dict:
    csv = lambda d: d.to_csv(index=False, float_format="%.6f")  # noqa: E731
    return {"M17_ALL.csv": csv(res["all"]), "M17_TICK.csv": csv(res["tick"]), "M17_YEAR.csv": csv(res["year"]), "M17.md": render_md(res)}


def _report(res: dict) -> None:
    A = res["all"]
    nr = int(A["status"].str.startswith("нет ряда").sum())
    ns = sum(int(A[c].astype(str).str.startswith("нет сравнения").sum()) for c in ("K0_status", "own_status") if c in A)
    print(f"строк сводки {len(A)}; нет ряда: {nr}; нет сравнения: {ns}; входных файлов {res['n_inputs']}; sha входов {res['inputs_sha'][:12]}")


def cmd_write() -> int:
    res = build()
    bad = selfchecks(res)
    _report(res)
    if bad:
        print("ОТКАЗ записи: " + "; ".join(bad))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in outputs(res).items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"записан {name}")
    return 0


def cmd_check() -> int:
    res = build()
    bad = selfchecks(res)
    _report(res)
    for name, text in outputs(res).items():
        p = OUT / name
        if not p.exists():
            bad.append(f"нет файла {name}")
        elif p.read_text(encoding="utf-8") != text:
            bad.append(f"{name}: расходится с пересборкой из рядов")
    if bad:
        print("ОТКАЗ: " + "; ".join(bad))
        return 1
    print("сверка ок")
    return 0


def main(argv: list) -> int:
    cmds = {"--write": cmd_write, "--check": cmd_check, "--check-known": check_known}
    if len(argv) != 1 or argv[0] not in cmds:
        print(f"использование: python3 -m models_v2.gl3v.common.m17_table {' | '.join(cmds)} (неизвестный аргумент: {argv})", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
