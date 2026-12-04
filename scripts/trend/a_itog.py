#!/usr/bin/env python3
"""Л8: подход A, итоговые таблицы S3/S4 → docs/plany/trend/A_ITOG.md и docs/plany/trend/a_itog/*.csv.

  --write [--stavka ФАЙЛ.parquet]   пересчёт и запись
  --check [--stavka ФАЙЛ.parquet]   пересборка в памяти и сверка с A_ITOG.md и CSV (ничего не пишет); печатает OK, rc 0
Неизвестный флаг — отказ (rc 2). Формат --stavka — как KR_PATH в stage5c (столбцы date, key_rate; доля годовых);
по умолчанию, если есть, берётся docs/plany/trend/cbr_key_rate.parquet.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import a_itog_dop as D  # noqa: E402
import a_itog_lib as A  # noqa: E402
import a_itog_tab as T  # noqa: E402
import sharpe_pech_lib as L  # noqa: E402

DOC = A.ROOT / "docs/plany/trend/A_ITOG.md"
YEARS1, YEARS2 = (2022, 2023, 2024, 2025), (2022, 2023, 2024, 2025, 2026)
WARN = ("**ВНИМАНИЕ. Отбор параметров подхода A для года Y включает сам год Y** (`strategies_walkforward_v4.py:494`, коммит c22a4b367: "
        "`_, train_end = _year_bounds(dates, test_year)` — конец тестового года; подтверждено опытом Л9 и независимо П4). "
        "Все показатели A за 2022–2025 (в том числе напечатанные) — внутривыборочные; вне выборки — только строки 05.01–03.02.2026 "
        "(параметры 2025 обучены по 30.12.2025).")


def now_stamp():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M:%S %Z"], capture_output=True, text=True, check=True).stdout.strip()


def main_runs(p1, p2, kr, macro):
    """Расчёты главной таблицы: период 1 — на ряде диссертации; период 2 — ряд диссертации до 2025-12-30, дальше ряд репозитория."""
    res1, c1 = A.run_cells(p1, kr)
    kr2 = A.rate_for_period2(kr, macro, sorted(p2["date"].unique()))
    res2, c2 = A.run_cells(p2, kr2, YEARS2)
    return res1, c1, res2, c2, kr2


def compute(stavka):
    """Все расчёты (без записи). Возвращает (CSV-таблицы, контекст для текста)."""
    imp, nfiles, spread = A.implied_rate()
    kr = A.rate_series(imp)
    macro, vlad = L.kr_series("macro"), L.kr_series("vladelec")
    owner = A.read_owner_rate(stavka) if stavka and Path(stavka).exists() else None
    p1, p2 = A.load_a_positions(A.END1), A.load_a_positions(A.END2)
    res1, c1, res2, c2, kr2 = main_runs(p1, p2, kr, macro)
    runs = {"восстановленный ряд диссертации": res1, "ряд репозитория (макро, /100)": A.run_cells(p1, macro, light=True)[0],
            "решения ЦБ владельца (по дате вступления)": A.run_cells(p1, vlad, light=True)[0]}
    if owner is not None:
        runs["файл владельца cbr_key_rate.parquet"] = A.run_cells(p1, owner, light=True)[0]
    pt1, pt2 = A.per_ticker_table(p1), A.per_ticker_table(p2)
    agg1, agg2 = A.agg_indicators(pt1), A.agg_indicators(pt2)
    corr1, corr2 = A.corr_s3_s4(p1), A.corr_s3_s4(p2)
    params_f = A.SPRAV / "baza/params.csv"
    params = A.read_params(params_f) if params_f.exists() else None
    info = A.read_top10_info(params_f) if params_f.exists() else None
    ty = A.ticker_year_table(p2, kr2, YEARS2)
    yp = T.year_portfolio_table(c2, kr2, YEARS2)
    csv = {
        "stavka_dissertacii": imp.merge(pd.DataFrame({"date": macro.index, "repo_macro": macro.values}), on="date", how="left"),
        "stavka_rashozhdenie": A.rate_diff_periods(kr, macro).assign(repo_series="macro").pipe(
            lambda d: pd.concat([d, A.rate_diff_periods(kr, vlad).assign(repo_series="vladelec")], ignore_index=True)),
        "sharpe_po_stavkam": T.rate_sharpe_table(runs),
        "main_table": T.main_table(res1, agg1, corr1),
        "dva_perioda": T.periods_table([
            ("2022-01-03…2025-12-30", int(p1["date"].nunique()), res1, agg1, corr1, "ряд диссертации"),
            ("2022-01-03…2026-02-03", int(p2["date"].nunique()), res2, agg2, corr2,
             "ряд диссертации до 2025-12-30; 2026 — ряд репозитория (макро)")]),
        "per_ticker_p1": T.ticker_table(pt1, A.ticker_excess_whole(p1, kr), params, YEARS1, info),
        "per_ticker_p2": T.ticker_table(pt2, A.ticker_excess_whole(p2, kr2), params, YEARS2, info),
        "sharpe_po_godam_portfel": yp, "sharpe_po_godam_bumagi": ty,
        "sharpe_po_godam_chislo_polozhitelnyh": T.positive_counts(ty),
        "sprav_stroki": T.reference_rows(A.SPRAV, kr, agg1, res1, c1),
        "vne_vyborki_2026": T.oos_table(A.oos_period(p2), yp),
        "na_kalendarnyj_god": D.calendar_year_table(p1)}
    ts = L.trade_summary(L.trade_stats(p1))
    flips = int(sum(((g["position"].values[1:] * g["position"].values[:-1]) < 0).sum() for _, g in p1.groupby(["strategy", "ticker"])))
    chk = _check_saved(res1, c1)
    ctx = {"nfiles": nfiles, "spread": spread, "owner": owner is not None, "params": params is not None, "res1": res1,
           "agg1": agg1, "agg2": agg2, "ts": ts, "flips": flips, "chk": chk, "n1": p1["date"].nunique(), "n2": p2["date"].nunique(),
           "weekend": D.weekend_sessions(p2["date"]), "last_bar": D.last_bar(p2),
           "best": {s: A.best_by_rule(res1, s) for s in L.STRATS},
           "inputs": A.inputs_sha([("cbr_key_rate.parquet владельца", A.OWNER_RATE), ("a_sprav/baza/params.csv", params_f)] +
                                  [(f"a_sprav/{d}/daily_positions.parquet", A.SPRAV / d / "daily_positions.parquet") for d in A.SPRAV_DIRS.values()]),
           "stavka_path": str(stavka) if stavka else None}
    return csv, ctx


def _check_saved(res1, c1):
    """Пересчёт против сохранённого: extended_perstrat.csv (все ячейки S3/S4, A) и дневные ряды 60 вариантов."""
    old = pd.read_csv(L.EXT_CSV)
    cmp_ = L.compare_old(res1, old)
    cols = ["sharpe_trading", "sharpe_excess", "sharpe_excess_9pct", "ann_ret", "exposure"]
    mx = {c: float(cmp_[c + "_d"].abs().max()) for c in cols}
    dm = {"closed": 0.0, "slsqp": 0.0}                    # веса EW/IV/RP — формулы; MS/MaxDiv — оптимизатор SLSQP (допуск решателя)
    for (sid, app, sel, w, cl), df in c1.items():
        f = A.MSP / f"extended_daily_returns/perstrat_{sid}_{app}_{sel}_{w}_{cl}.csv"
        o = pd.read_csv(f, index_col=0, parse_dates=True)
        k = "slsqp" if w in ("MS", "MaxDiv") else "closed"
        dm[k] = max(dm[k], float((o["total_ret"] - df["total_ret"]).abs().max()), float((o["excess_ret"] - df["excess_ret"]).abs().max()))
    return {"n_rows": len(cmp_), "max_abs": mx, "n_series": len(c1), "series_max_abs": dm["closed"], "series_max_abs_slsqp": dm["slsqp"]}


# --------------------------------------------------------------------------- текст
def f(x, n=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def md(df, cols):
    """cols: [(заголовок, ключ, формат: int-знаков | None)]."""
    out = ["| " + " | ".join(h for h, _, _ in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[k]) if n is None else (("да" if r[k] else "нет") if n == "b" else f(float(r[k]), n))
                                     for _, k, n in cols) + " |")
    return out


def _sprav_block(csv):
    """Справочные строки рядом с главной таблицей: шесть показателей кода диссертации + Шарп избыточный ALL/EW (ставка диссертации),
    торговый после комиссии, просадка портфеля. В ±5 % не входят."""
    sp = csv["sprav_stroki"]
    sp = sp[sp["status"] == "посчитано"].copy()
    sp["dd_p"] = [f"{a:.2f} / {b:.2f}" for a, b in zip(sp["dd_portfolio_cumsum"], sp["dd_portfolio_compound"])]
    sp["pm5"] = "справочно"
    out = ["**Справочные строки (справочно; в «±5 %» не входят, под напечатанное не подбирались).** Шесть показателей — определениями кода диссертации "
           "(`compute_per_ticker_stats`); Шарп избыточный — портфель ALL/EW (все 17 бумаг с равными весами, без выбора варианта), ставка диссертации; "
           "торговый Шарп — после комиссии 0,05 %.", ""]
    out += md(sp, [("ref", "ref", None), ("вариант", "name", None), ("страт.", "strategy", None), ("Шарп избыточный ALL/EW", "sharpe_all_ew", 3),
                   ("Шарп торговый после ком. ALL/EW", "sharpe_trading_net", 3), ("доходн., %/год", "ret", 2), ("экспоз., %", "expo", 1),
                   ("сделок в год", "tpy", 2), ("просадка, % (среднее по 17 бумагам)", "dd", 2),
                   ("просадка портфеля, % (сумма / составная)", "dd_p", None), ("доля приб. дней, %", "wr", 1), ("в пределах ±5 %", "pm5", None)])
    out += ["", "(а) — те же позиции, что в главной таблице, без выбора варианта (шесть показателей не зависят от варианта портфеля — среднее по бумагам); "
            "(б) `do_goda_Y` — отбор по данным до 1 января года Y; (в) `kom_005` — комиссия отбора 0,05 % вместо 0,40 %; (г) оба изменения. "
            "(б)–(г): набор бумаг не переносится, считается заново. Торговый Шарп — по ряду Σw·net stage5c (комиссия 0,05 %, без процента на свободный капитал); "
            "`sharpe_trading` самого stage5c — Σw·gross, до комиссии (1,084 / 1,295 у (а)), поэтому он выше. Просадка портфеля — Σw·net после комиссии: "
            "по накопленной сумме (как :141-144) и по составной кривой Π(1+net) (пик не ниже 1).", ""]
    return out


def _oos_block(csv, ctx):
    """Вне выборки: строки 05.01–03.02.2026, параметры 2025 (обучены по 30.12.2025) — база."""
    out = ["**Вне выборки: 05.01–03.02.2026** (база; параметры 2025, обученные по 30.12.2025, к этим строкам не подгонялись). "
           "Доходность — Σ net после комиссии за период по бумаге, среднее по 17 бумагам (не годовая); экспозиция — mean|pos|, среднее по бумагам; "
           "торговый Шарп — портфель ALL/EW после комиссии.", ""]
    t = csv["vne_vyborki_2026"]
    n = "/".join(str(x) for x in sorted(set(t["sessions"])))
    out += md(t, [("стратегия", "strategy", None), ("сессий", "sessions", None), ("бумаг", "n_tickers", None),
                  ("доходность за период, %", "ret_period", 2), ("экспозиция, %", "expo", 1),
                  (f"Шарп торговый ALL/EW ({n} сессий — не статистика)", "sharpe_trading_net_all_ew", 3)])
    return out + [""] + D.notes_oos(int(t["sessions"].iloc[0]), ctx["last_bar"])


def _key_param(s, p):
    """Главный параметр сигнала из строки params_<год> (набор ранга 1): S3 — окно Дончиана, S4 — период ATR × множитель."""
    g = lambda k: (re.search(rf"sp_{k}=([0-9.e+-]+)", p) or [None, None])[1]  # noqa: E731
    if s == "S3":
        return f"DC{float(g('dc_window')):g}" if g("dc_window") else "—"
    return f"ATR{float(g('atr_period')):g}×{float(g('multiplier')):g}" if g("atr_period") and g("multiplier") else "—"


def _params_block(csv, ctx):
    """Параметры по бумагам: набор ранга 1 из ансамбля 10 (позиции — голосование большинства), число наборов из 10 с критерием
    ранга 1, проход отбора (о — основной фильтр, р — резерв «10 лучших по Шарпу»), счётчик резерва."""
    if not ctx["params"]:
        return ["Параметры по годам: ждут Л9 (`docs/plany/trend/a_sprav/baza/params.csv` не найден; `--write` подхватит при появлении).", ""]
    t = csv["per_ticker_p1"]
    out = ["Параметры по годам: `a_itog/per_ticker_p*.csv`, столбцы `params_<год>` (набор ранга 1), `same_crit_<год>` (сколько из 10 наборов имеют тот же критерий обучения, "
           "что ранг 1; точное равенство), `pass_<год>` (проход отбора). **«Выбранные параметры» — набор ранга 1 из ансамбля 10 наборов** (top-10 по критерию на обучении, "
           "Шарп при комиссии отбора 0,40 %); позиции A строятся не им одним, а голосованием большинства всех 10 наборов (`strategies_walkforward_v4.py:627-631`: позиция, "
           "если среднее |pos| по 10 наборам > 0,5; направление — знак суммы). Все 10 наборов с рангом и критерием — `a_sprav/baza/params.csv`.", ""] + D.PARAM_LEGEND
    res, same = {}, {}
    for s in L.STRATS:
        g = t[t["strategy"] == s]
        res[s] = sum(int((g[f"pass_{y}"] == "reserve").sum()) for y in YEARS1)
        same[s] = pd.concat([g[f"same_crit_{y}"] for y in YEARS1]).astype(int)
    n = len(t[t["strategy"] == "S3"]) * len(YEARS1)
    out += [f"**Резерв отбора (база):** основной фильтр (Шарп > 0, просадка > −30 %, экспозиция > 5 % на обучении) не пропустил ни одной комбинации, и сработал резерв "
            f"«10 лучших по Шарпу» (:542-545), в {res['S3']} из {n} пар (бумага, год) у S3 и в {res['S4']} из {n} у S4 (do_goda_Y, kom_005 — `A_SPRAV.md`, раздел 5). "
            "Из 10 наборов тот же критерий, что у ранга 1, имеют: " + "; ".join(
                f"{s} — в среднем {same[s].mean():.1f} (от {same[s].min()} до {same[s].max()}, все 10 — в {int((same[s] == 10).sum())} парах)" for s in L.STRATS) + ".", ""]
    for s in L.STRATS:
        g = t[t["strategy"] == s]
        out += [f"**{s}: ключевой параметр ранга 1 · наборов из 10 с критерием ранга 1 / проход (о — основной, р — резерв)**", "",
                "| бумага | " + " | ".join(str(y) for y in YEARS1) + " |", "|" + "---|" * (len(YEARS1) + 1)]
        for _, r in g.iterrows():
            out.append(f"| {r['ticker']} | " + " | ".join(
                f"{_key_param(s, r[f'params_{y}'])} · {int(r[f'same_crit_{y}'])}/10 {'р' if r[f'pass_{y}'] == 'reserve' else 'о'}" for y in YEARS1) + " |")
        out.append("")
    return out


def render(csv, ctx, stamp):
    m, d2, ag1, ag2 = csv["main_table"], csv["dva_perioda"], ctx["agg1"], ctx["agg2"]
    L_ = [WARN, "", "# A_ITOG — подход A, итоговые таблицы S3 и S4", "",
          "**Статус:** подход A, до проверки. B, C, D не считались.",
          f"**Время сборки:** {stamp}",
          "**Код:** `scripts/trend/a_itog.py`, `a_itog_lib.py`, `a_itog_tab.py`, `a_itog_dop.py`; тесты `tests/test_trend_a_itog.py`; CSV — `docs/plany/trend/a_itog/`.",
          "**Границы:** данные позже 27.02.2026 не читаются (обрезка при чтении); сохранённые позиции кончаются 2025-12-30 (файл 2022–2025) и "
          "2026-02-03 (файл 2026). `moex_volatility/**` не менялся: `stage5c_extended_portfolio.py` импортируется, записи уходят во временный каталог.",
          "Определения — из кода диссертации; под напечатанные числа ничего не подбиралось. Признак «в пределах ±5 %» — от напечатанного: |воспроизведено − напечатано| / |напечатано| ≤ 5 %.",
          "", "**sha256 входов:**", "", "| вход | sha256 |", "|---|---|"]
    L_ += [f"| {k} | {v} |" for k, v in ctx["inputs"].items()]
    L_ += ["", "## 1. Главная таблица (2022–2025, подход A, дневной ТФ, 17 бумаг, комиссия 0,05 %)", "",
           "**Все 13 строк — внутривыборочные:** год Y входит в отбор параметров для года Y (см. первую строку документа). "
           "«Просадка» — среднее по 17 бумагам максимальных просадок каждой бумаги отдельно, в накопленной сумме дневных доходностей после комиссии; "
           "это не просадка портфеля (просадка портфеля — в справочном блоке ниже).", ""]
    L_ += md(m, [("стратегия", "strategy", None), ("показатель", "label", None), ("напечатано", "printed", 2),
                 ("воспроизведено", "repro", 3), ("отклонение, %", "dev_pct", 1), ("в пределах ±5 %", "within5", "b"),
                 ("источник (код)", "source", None)])
    ok = int(m["within5"].sum())
    L_ += ["", f"В пределах ±5 %: {ok} из {len(m)} строк. Шарп воспроизведён по варианту, напечатанному (S3 POSITIVE/EW, S4 ALL/IV); "
           "вариант выбран по максимуму `sharpe_trading` (брутто, `stage5c:429-430`, `:508`) на тех же годах, по которым оценивается, — "
           f"Шарп потолок по выбору варианта. Выбор по правилу даёт: S3 {'/'.join(ctx['best']['S3'])}, S4 {'/'.join(ctx['best']['S4'])}.", ""]
    L_ += _sprav_block(csv) + _oos_block(csv, ctx)
    c = ctx["chk"]
    L_ += ["## 2. Ставка диссертации против ставки репозитория", "",
           f"Ряд «ставка × календарные дни» = `total_ret − excess_ret` (stage5c:460-461) из {ctx['nfiles']} сохранённых дневных рядов "
           "(`msp/perstrat_daily_returns`, `extended_daily_returns`, `bcd_extended_daily_returns`); ряд один во всех файлах, "
           f"максимальный разброс годовой ставки {ctx['spread']:.2e} (требование ≤ 1e-12). Годовая ставка = разность·365/cal_days, округлена до 1e-10. "
           "Файл: `a_itog/stavka_dissertacii.csv`.", ""]
    L_ += [f"Проверка восстановленного ряда: пересчёт stage5c с ним даёт те же значения, что сохранены: {c['n_rows']} ячеек "
           f"(S3/S4, A, inst и std) — максимум |Δ| по `sharpe_excess` {c['max_abs']['sharpe_excess']:.1e}, `sharpe_trading` "
           f"{c['max_abs']['sharpe_trading']:.1e}, `ann_ret` {c['max_abs']['ann_ret']:.1e}, `exposure` {c['max_abs']['exposure']:.1e}; "
           f"дневные ряды {c['n_series']} вариантов (total_ret, excess_ret) — максимум |Δ| {c['series_max_abs']:.1e} для весов EW/IV/RP и "
           f"{c['series_max_abs_slsqp']:.1e} для MS/MaxDiv (веса считает оптимизатор SLSQP — допуск решателя, на значения таблиц не влияет).", "",
           "Где ряд диссертации расходится с рядом репозитория (макро; решения ЦБ владельца — в `stavka_rashozhdenie.csv`):", ""]
    dd = csv["stavka_rashozhdenie"]
    dd = dd[dd["repo_series"] == "macro"]
    L_ += md(dd, [("с", "date_from", None), ("по", "date_to", None), ("дней", "n_days", None), ("диссертация", "dissertation", 3), ("репозиторий", "repo", 3)])
    L_ += ["", "Ставка диссертации после 28.10.2024 стоит 21 % до конца 2025 (ряд репозитория: 20 % с 09.06.2025, 18 % с 28.07, 17 % с 15.09, 16,5 % с 27.10, 16 % с 22.12). "
           "Ряд диссертации также не содержит 19 % с 16.09.2024 и 9,5 % с 14.02.2022 (8,5 % до 24.03.2022, дальше совпадает).", "",
           "Шарп избыточный по рядам ставки (inst):", ""]
    sr = csv["sharpe_po_stavkam"]
    L_ += md(sr, [("ставка", "rate", None)] + [(k, k, 3) for k in sr.columns[1:]])
    if ctx["owner"]:
        L_ += ["", f"Файл владельца получен и учтён (`{ctx['stavka_path'] or 'docs/plany/trend/cbr_key_rate.parquet'}`)."]
    else:
        L_ += ["", f"Файл владельца `docs/plany/trend/cbr_key_rate.parquet` не получен на {stamp}; расчёт с ним не делался, заглушки нет."]
    L_ += ["", "## 3. Определения сделок и доли прибыльных (`compute_per_ticker_stats`, `stage5_msp.py:104-170`)", "",
           "- **Сделок в год:** число входов (i ≥ 1: `|pos[i]|>0` при `|pos[i−1]|==0`, :137) по строкам бумаги за период, делённое на n/252 (n — число строк бумаги, :127,138), "
           "округлено до 0,1 по бумаге (:163), затем среднее по 17 бумагам; разворот без паузы и вход в первый день окна сделкой не считаются.",
           "- **Доля прибыльных:** доля **дней** с `|pos|>0`, в которые net = gross − |Δpos|·0,0005 > 0 (:147-148), округлено до 0,1 по бумаге (:165), среднее по 17 бумагам; "
           "это не доля сделок, день выхода (позиция 0, комиссия выхода) в знаменатель не входит.", "",
           f"Разворотов без паузы в позициях A (S3+S4, 2022–2025): {ctx['flips']}. Построчная сверка своего пересчёта с `per_ticker_stats.csv` "
           "(17 бумаг × 2 стратегии × 7 столбцов) — расхождений нет (тест `test_per_ticker_equals_saved_csv`). "
           "Тот же файл воспроизводит напечатанные `ret, exp, wr, mdd, tpy` и у S1, S2, S5, S6 (`fig_4_1_4_2.py:36-42`).", "",
           "Альтернативное определение (`METRIKI.md`, `calc_excess_sharpe`, `stage3b_reoptimize_b.py:228-268`, в коде здесь `sharpe_pech_lib.trade_stats`): сделка — серия ненулевой позиции "
           "внутри ячейки бумага×год (серия с первого дня окна считается; серия, перешедшая через границу года, разрезается на две; ячейка — от 20 строк), прибыльна при Σ(pos·lr − |Δpos|·c) > 0; "
           "сделок/год — среднее по ячейкам; доля прибыльных — среднее долей по ячейкам. Основное определение документа — первое в таблице (код диссертации, `compute_per_ticker_stats`); "
           "остальные строки — справочно, с точной подписью, по чему считан пул:", ""]
    ts = ctx["ts"].set_index("strategy")
    L_ += ["| показатель | S3 | S4 |", "|---|---|---|",
           f"| **сделок/год, основное: `compute_per_ticker_stats` (вход из нуля, со второй строки, округление 0,1 по бумаге, среднее по 17 бумагам; напечатано 4.0 / 2.8)** | {f(ag1['S3']['tpy'],2)} | {f(ag1['S4']['tpy'],2)} |",
           f"| сделок/год, второе определение: по сериям ненулевой позиции в ячейках бумага×год (среднее по ячейкам) | {f(ts.loc['S3','tpy_mean_cells'],2)} | {f(ts.loc['S4','tpy_mean_cells'],2)} |",
           f"| **доля прибыльных дней в позиции, основное (определение кода, печать 51.6 / 52.2), %** | {f(ag1['S3']['wr'],1)} | {f(ag1['S4']['wr'],1)} |",
           f"| доля прибыльных сделок, среднее по ячейкам бумага×год (серии), % | {f(ts.loc['S3','wr_mean_cells'],1)} | {f(ts.loc['S4','wr_mean_cells'],1)} |",
           f"| доля прибыльных сделок, пул по ячейкам бумага×год (все серии 68 ячеек вместе; {int(ts.loc['S3','n_trades'])} / {int(ts.loc['S4','n_trades'])} сделок), % | {f(ts.loc['S3','wr_pooled'],1)} | {f(ts.loc['S4','wr_pooled'],1)} |",
           f"| доля прибыльных сделок, пул по полному периоду (все сделки 17 бумаг вместе, вход→выход с комиссиями; {ag1['S3']['n_trades_sum']} / {ag1['S4']['n_trades_sum']} сделок), % | {f(ag1['S3']['wr_trades_pool'],1)} | {f(ag1['S4']['wr_trades_pool'],1)} |",
           f"| доля прибыльных сделок по бумагам (полный период, вход→выход с комиссиями), среднее по 17 бумагам, % | {f(ag1['S3']['wr_trades'],1)} | {f(ag1['S4']['wr_trades'],1)} |", "",
           "**Для текста диссертации:** «доля прибыльных» 51,6 % / 52,2 % — это доля прибыльных дней в позиции, а не сделок; доля прибыльных сделок в зависимости "
           "от определения (четыре строки про сделки выше) — " + "; ".join(
               f"{s}: {min(v):.1f}–{max(v):.1f} %" for s, v in (
                   (s, [ts.loc[s, "wr_mean_cells"], ts.loc[s, "wr_pooled"], ag1[s]["wr_trades_pool"], ag1[s]["wr_trades"]]) for s in L.STRATS)) +
           ". Подпись «доля прибыльных сделок» некорректна; верная — «доля прибыльных дней в позиции».", ""]
    L_ += ["## 4. Два периода (определения раздела 1; позиции 2026 — `walkforward_v4/daily_positions_2026.parquet`, параметры, выбранные для 2025: `run_v4_2026_fix.py:1-12`)", ""]
    L_ += md(d2, [("стратегия", "strategy", None), ("период", "period", None), ("сессий", "sessions", None), ("доходн., %", "ret", 2),
                  ("экспоз., %", "expo", 1), ("сделок/год", "tpy", 2), ("просадка, %", "dd", 2), ("доля приб., %", "wr", 1),
                  ("Шарп напеч. вариант", "sharpe_printed_variant", 3), ("Шарп ALL/EW", "sharpe_all_ew", 3),
                  ("вариант по правилу", "best_by_rule", None), ("корр. S3–S4", "corr_s3_s4", 3), ("ставка", "rate", None)])
    L_ += ["", f"Годовая шкала — n/252 по числу строк (сессий: {ctx['n1']} и {ctx['n2']}). В 2026 ряда ставки диссертации нет — взят ряд репозитория (макро). "
           "Шарп второго периода: тот же напечатанный вариант (не перевыбирался) и ALL/EW; годы теста 2022–2026, веса 2026 — по обучению до 2025.", ""]
    L_ += D.notes_oos(ctx["n2"] - ctx["n1"], ctx["last_bar"], "**Граница второго периода** (то же, что в блоке «Вне выборки», раздел 1).")
    L_ += ["## 5. По бумагам 17 × 2", "",
           "Таблицы: `a_itog/per_ticker_p1.csv` (2022–2025), `per_ticker_p2.csv` (2022–03.02.2026). Торговый Шарп — после комиссии, по строкам бумаги (как `sharpe_trading` в `per_ticker_stats.csv`); "
           "избыточный — формула stage5c для одной бумаги (календарь объединения дат, пропуски — нули, ставка диссертации); доли прибыльных: дней (код) и сделок (вход→выход с комиссиями). "
           + D.TICKER_NOTE + "«Доходность, %/год» — Σnet/(n/252) по шкале кода (см. раздел 6, «на календарный год»), «просадка» — по накопленной сумме одной бумаги.", ""]
    for s in L.STRATS:
        t = csv["per_ticker_p1"]
        L_ += [f"**{s}**", ""] + md(t[t["strategy"] == s], [("бумага", "ticker", None), ("Шарп торг.", "sharpe_trading", 3), ("Шарп изб.", "sharpe_excess", 3),
                                                           ("доходность, %/год", "ann_ret_pct", 2), ("экспоз., %", "exposure", 1), ("входов за период", "trades_total", None),
                                                           ("входов в год", "trades_per_year", 1), ("просадка, %", "max_dd_pct", 2), ("приб. дней, %", "win_rate_days", 1),
                                                           ("приб. сделок, %", "win_rate_trades", 1)]) + [""]
    L_ += _params_block(csv, ctx)
    L_ += ["## 6. Шарп по годам (портфель; избыточный — формула stage5c, торговый — Σw·net после комиссии)", ""]
    yp = csv["sharpe_po_godam_portfel"]
    L_ += md(yp, [("стратегия", "strategy", None), ("вариант", "variant", None), ("напеч.", "printed", "b"), ("год", "year", None), ("сессий", "n_sessions", None),
                  ("избыточный", "sharpe_excess", 3), ("торговый (после ком.)", "sharpe_trading_net", 3)])
    L_ += ["", "Число бумаг с положительным Шарпом по годам (по бумагам — `sharpe_po_godam_bumagi.csv`; 2026 — 27 сессий, неполный год):", ""]
    L_ += md(csv["sharpe_po_godam_chislo_polozhitelnyh"], [("стратегия", "strategy", None), ("год", "year", None), ("бумаг", "n_tickers", None),
                                                        ("торговый > 0", "positive_trading_net", None), ("избыточный > 0", "positive_excess", None)])
    L_ += [""] + D.notes_year_scale(ctx["weekend"], yp, csv["na_kalendarnyj_god"], ctx["n1"])
    L_ += ["## 7. Справочные строки: Шарп напечатанного варианта (в ±5 % не входят, не подгоняются)", "",
           "Основной справочный блок — в разделе 1. Здесь — избыточный Шарп варианта, напечатанного в диссертации (S3 POSITIVE/EW, S4 ALL/IV); в (б)–(г) набор POSITIVE "
           "определяется правилом stage5c по обучению на новых позициях, список бумаг не переносится.", ""]
    sp = csv["sprav_stroki"]
    s7 = sp[sp["status"] == "посчитано"].assign(name=lambda d: np.where(d["ref"] == "а", "база (позиции главной таблицы)", d["name"]))
    L_ += md(s7, [("ref", "ref", None), ("вариант", "name", None), ("стратегия", "strategy", None),
                  ("Шарп избыточный, напечатанный вариант", "sharpe_printed_variant", 3)])
    for _, r in sp[sp["status"] != "посчитано"].iterrows():
        L_ += [f"- ({r['ref']}) `{r['name']}`: ждёт Л9 (`docs/plany/trend/a_sprav/{r['name']}/daily_positions.parquet` не найден)."]
    L_ += ["", "## 8. Не сделано / ограничения", "",
           "- Шарп напечатанного варианта — потолок по выбору варианта (на тех же годах); все показатели A за 2022–2025 — внутривыборочные (первая строка документа).",
           "- Предупреждения numpy `RuntimeWarning … in matmul` (numpy 2.0.2, Accelerate) при счёте — ложные: входы конечны, результат умножения равен счёту циклом `math.fsum` "
           "до 1e-12 (тест `test_matmul_portfolio_equals_fsum_on_real_s3_a`); фильтром предупреждений не подавляются.",
           "- Исходного файла ставки нет; ряд восстановлен из сохранённых дневных рядов, а не из первоисточника.",
           "- Ждёт Л9: " + ("; ".join(x for x in [("параметры (`a_sprav/baza/params.csv`)" if not ctx["params"] else ""),
                                                  ("справочные строки " + ", ".join(sp.loc[sp["status"] != "посчитано", "ref"]) if (sp["status"] != "посчитано").any() else "")] if x)
                                  or "ничего: params.csv и каталоги (б)–(г) найдены на момент сборки; при дополнении Л9 — перезапустить `--write`"), ""]
    L_ += D.fix_list(ctx["agg1"])
    return "\n".join(L_)


def write_csv(csv):
    A.OUT.mkdir(parents=True, exist_ok=True)
    for k, d in csv.items():
        d.to_csv(A.OUT / f"{k}.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--stavka", default=None)
    a = ap.parse_args(argv)
    stavka = a.stavka or (str(A.OWNER_RATE) if A.OWNER_RATE.exists() else None)
    if a.write:
        csv, ctx = compute(stavka)
        write_csv(csv)
        DOC.write_text(render(csv, ctx, now_stamp()), encoding="utf-8")
        print("записано:", DOC)
        return 0
    if not DOC.exists():
        print("ОТКАЗ: нет", DOC)
        return 1
    old = DOC.read_text(encoding="utf-8")
    mt = re.search(r"\*\*Время сборки:\*\* (.+)", old)
    if not mt:
        print("ОТКАЗ: нет времени сборки в шапке")
        return 1
    csv, ctx = compute(stavka)
    bad = [] if render(csv, ctx, mt.group(1).strip()) == old else ["A_ITOG.md"]
    for k, d in csv.items():
        p = A.OUT / f"{k}.csv"
        if not p.exists() or p.read_text(encoding="utf-8") != d.to_csv(index=False):
            bad.append(f"{k}.csv")
    print("OK" if not bad else "ОТКАЗ: расходится с пересборкой: " + ", ".join(bad) + " (перезапустить --write)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
