"""Л12: тексты CHEST_RAZBOR.md и CHEST_KRUG1.md целиком из csv (chest/razbor/*, реестр, выходы вариантов). Чисел от руки нет."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import chest_lib as CL  # noqa: E402

TREND = CL.ROOT / "docs" / "plany" / "trend"
RZ = CL.OUT / "razbor"
IND_RU = {"sharpe": "Шарп", "ret": "доходность", "expo": "экспозиция", "tpy": "сделок/год", "dd": "просадка", "wr": "доля приб. дней"}
VNAME = {"baza": "база (как в коде)", "do_goda_Y": "do_goda_Y (отбор до 1 января Y, комиссия отбора 0,40 %)"}
VDIR = {"baza": "baza", "do_goda_Y": "R-040-zap"}


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def f(x, n=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def lit_defaults():
    """Значения «по умолчанию» для варианта 17 — из кода коммита (первые элементы сеток), печатаются из самого кода."""
    import chest_sel as CS
    import perezapusk_lib as PL
    swf, v4 = PL.load_modules(CS.code_dir())
    return v4.TREND_RM_GRID_V4[0], swf.expand_grid(v4.EXEC_GRID_DAILY)[0], swf.expand_grid(v4.EXEC_GRID_DAILY)


# ---------------------------------------------------------------- разбор
def razbor_md():
    g = pd.read_csv(RZ / "grid_ticker.csv")
    gp = pd.read_csv(RZ / "grid_portfolio.csv")
    pr = pd.read_csv(RZ / "pairs.csv")
    co = pd.read_csv(RZ / "corr.csv")
    dc = pd.read_csv(RZ / "decomp.csv")
    dg = {v: pd.read_csv(CL.OUT / d / "diag.csv") for v, d in VDIR.items()}
    L = ["# CHEST_RAZBOR — почему честный отбор параметров A проваливается (Л12, Т-003)", ""]
    L += ["Статус: разбор по коду коммита c22a4b367 и счёту на ценах до 27.02.2026 (последний бар — 03.02.2026); ничего не подбиралось, все числа — из "
          "`chest/razbor/*.csv`, `chest/baza/diag.csv`, `chest/R-040-zap/diag.csv` (сборка — `chest.py --report`, проверка — `chest.py --check`). "
          "«do_goda_Y» здесь — `chest/R-040-zap` (побитно равен `a_sprav/do_goda_Y`, `chest/sverka.json`).", ""]
    L += _sec1(dg)
    L += _sec2(g, gp, pr)
    L += _sec3(pr, dg)
    L += _sec4(dc, co, gp)
    return "\n".join(L) + "\n"


def _sec1(dg):
    b = dg["baza"]
    first = b.groupby("strategy")["first_train_date"].agg(["min", "max"])
    sz = b.groupby("strategy")[["n_sig", "n_rm", "n_coarse_rm", "n_coarse", "n_fine", "n_exec"]].mean()
    L = ["## 1. С какого года и по какому критерию идёт отбор в коде", ""]
    L += ["- **Начало окна.** `train_mask[WARMUP:train_end] = True` (`strategies_walkforward_v4.py:503`), `WARMUP = 200` баров (`strategies_walkforward.py:48`); "
          "данные бумаг начинаются в 2014 году, поэтому первый бар обучения — " + "; ".join(f"{s}: {r['min']} … {r['max']} (по бумагам)" for s, r in first.iterrows())
          + " (`baza/diag.csv`, `first_train_date`). Окно расширяющееся: каждый год Y обучается заново с того же начала.",
          "- **Конец окна.** `_, train_end = _year_bounds(dates, test_year)` (`:494`) — конец года Y, то есть год Y входит в обучение (Л9). В `do_goda_Y` — "
          "`train_end, _ = …` (1 января Y).",
          "- **Критерий каждой фазы** — чистый Шарп `calc_sharpe_v4` (`:359-372`): net-доходность позиции за вычетом комиссии 0,40 % за сторону "
          "(`COMM_DAILY = 0.0040`, `:115`), √252, ddof=1, по барам окна. Фаза 1 (`:522-546`): сигнал × каждая 3-я комбинация управления риском "
          "(`rm_grid[::3]`, 118 из 352), основной фильтр Шарп > 0, просадка (накопленная сумма) > −30 %, экспозиция > 5 % (`:542-543`); "
          "если не прошла ни одна — резерв: 10 лучших по Шарпу (`:544-545`); далее 50 лучших по Шарпу (`:546`). Фаза 2 (`:548-566`): соседи — "
          "позиции ±1, ±2 в СПИСКЕ сетки (`get_rm_neighbors`, `:444-464`, это не соседние значения параметров), тот же критерий; "
          "объединение, 20 лучших (`:577`, переменная названа top30). Фаза 3 (`:579-604`): 20 × 24 комбинации слоя исполнения "
          "(`EXEC_GRID_DAILY`, `:282-287`), Шарп после слоя; 10 лучших (`:607`). Ансамбль — голосование большинства (`:627-631`).",
          "- **Размеры сеток и сколько комбинаций реально просматривается** (среднее по бумагам и годам, `baza/diag.csv`):", ""]
    L += table(["стратегия", "сигналов", "управление риском (полная)", "грубая: комбинаций риска", "грубая: просмотрено", "тонкая: просмотрено",
                "исполнение: просмотрено", "всего комбинаций сетки сигнал × риск"],
               [(s, int(r["n_sig"]), int(r["n_rm"]), int(r["n_coarse_rm"]), int(r["n_coarse"]), f(r["n_fine"], 1), f(r["n_exec"], 1), int(r["n_sig"] * r["n_rm"]))
                for s, r in sz.iterrows()])
    L += ["", "Просматривается примерно треть сетки «сигнал × риск» (грубая + тонкая), а затем 480 комбинаций слоя исполнения у 20 лучших. Всё это — "
          "перебор по одной бумаге, одному окну, одному критерию (Шарп на обучении): число степеней свободы отбора велико по сравнению с числом независимых наблюдений.", ""]
    return L


def _sec2(g, gp, pr):  # xtask: длинная — текст раздела 2 с четырьмя таблицами, чисто из csv
    L = ["## 2. Вся сетка без отбора", ""]
    L += ["Метод: для каждой бумаги и стратегии — ВСЕ комбинации сигнал × полная сетка управления риском (S3: 4 × 352 = 1408; S4: 12 × 352 = 4224; полный перебор, "
          "а не грубая сетка: считается за секунды), исполнение — первый элемент сетки (слой исполнения нейтрален: проверено, позиции слоя совпадают с позициями бэктеста "
          "во всех барах, строка «несовпадение»), позиции 2022–2025, комиссия 0,05 %. Один бэктест до 1 января 2026 (причинный). Ниже — по бумагам (среднее по 17 бумагам "
          "значений, посчитанных по каждой бумаге отдельно по всей сетке).", ""]
    a = g.groupby("strategy")[["sh_mean", "sh_median", "sh_q10", "sh_q90", "sh_pos", "ret_mean", "ret_median", "ret_q10", "ret_q90", "expo_mean", "tpy_mean"]].mean()
    L += table(["стратегия", "Шарп торговый: среднее", "медиана", "кв. 10 %", "кв. 90 %", "доля комбинаций с Шарпом > 0", "доходность %/год: среднее", "медиана", "кв. 10 %",
                "кв. 90 %", "экспозиция %", "сделок/год"],
               [(s, f(r.sh_mean), f(r.sh_median), f(r.sh_q10), f(r.sh_q90), f(r.sh_pos, 3), f(r.ret_mean, 2), f(r.ret_median, 2), f(r.ret_q10, 2), f(r.ret_q90, 2),
                 f(r.expo_mean, 1), f(r.tpy_mean, 2)) for s, r in a.iterrows()])
    L += ["", "**Портфель ALL/EW «случайного набора».** Комбинация с одним и тем же номером берётся у всех 17 бумаг (общий индекс набора — всего 1408 / 4224 портфелей), "
          "равные веса, формула избыточного Шарпа stage5c (ставка диссертации; `chest_razbor.portfolio`, контроль — на позициях базы и do_goda_Y ниже):", ""]
    rows = []
    for s in CL.STRATS:
        for what in ("sharpe_excess", "sharpe_trading", "ret"):
            r = gp[(gp["strategy"] == s) & (gp["what"] == f"сетка: {what}")].iloc[0]
            rows.append((s, {"sharpe_excess": "Шарп избыточный", "sharpe_trading": "Шарп торговый (после комиссии 0,05 %)", "ret": "доходность, %/год"}[what],
                         f(r["mean"]), f(r["median"]), f(r["q10"]), f(r["q90"]), f(r["share_pos"], 3)))
    L += table(["стратегия", "показатель", "среднее по сетке", "медиана", "кв. 10 %", "кв. 90 %", "доля портфелей > 0"], rows)

    def one(s, w):
        return float(gp[(gp["strategy"] == s) & (gp["what"] == w)]["mean"].iloc[0])
    L += ["", "**Среднее по сетке против напечатанного (база) и честного (do_goda_Y):**", ""]
    rows = []
    for s in CL.STRATS:
        pe, pr_ = CL.PRINTED[s]["sharpe"], CL.PRINTED[s]["ret"]
        ge = float(gp[(gp["strategy"] == s) & (gp["what"] == "сетка: sharpe_excess")]["mean"].iloc[0])
        gr = float(gp[(gp["strategy"] == s) & (gp["what"] == "сетка: ret")]["mean"].iloc[0])
        gt = float(gp[(gp["strategy"] == s) & (gp["what"] == "сетка: sharpe_trading")]["mean"].iloc[0])
        rows.append((s, f"{pe:.2f} / {pr_:.1f}", f"{ge:.3f} / {gt:.3f} / {gr:.2f}", f"{one(s, 'do_goda_Y (те же формулы): sharpe_excess'):.3f} / "
                     f"{one(s, 'do_goda_Y (те же формулы): sharpe_trading'):.3f} / {one(s, 'do_goda_Y (те же формулы): ret'):.2f}",
                     f"{gr / pr_ * 100:.1f} %", "нет: среднее ниже нуля" if ge <= 0 else f"{ge / pe * 100:.1f} %"))
    L += table(["стратегия", "напечатано: Шарп избыточный / доходность %", "среднее по сетке: Шарп избыт. / торг. / доходность %", "do_goda_Y (контроль формул): избыт. / торг. / доходн.",
                "доля напечатанной доходности, остающаяся в среднем по сетке", "доля напечатанного Шарпа"], rows)
    avg = {s: (one(s, "усреднённые позиции сетки: sharpe_excess"), one(s, "усреднённые позиции сетки: sharpe_trading"), one(s, "усреднённые позиции сетки: ret")) for s in CL.STRATS}
    L += ["", "Портфель из усреднённых по сетке позиций (позиция бумаги — среднее позиций всех комбинаций, дробная): " +
          "; ".join(f"{s}: Шарп избыточный {a_[0]:.3f}, торговый {a_[1]:.3f}, доходность {a_[2]:.2f} %/год" for s, a_ in avg.items()) + ".",
          "Контроль формул (избыточный Шарп ALL/EW на файлах позиций; в скобках — `A_ITOG.md`, строки а и б): база " + "; ".join(
              f"{s} {one(s, 'baza (те же формулы): sharpe_excess'):.3f} ({'0.593' if s == 'S3' else '0.881'})" for s in CL.STRATS) + "; do_goda_Y " + "; ".join(
              f"{s} {one(s, 'do_goda_Y (те же формулы): sharpe_excess'):.3f} ({'-0.286' if s == 'S3' else '-0.175'})" for s in CL.STRATS)
          + " — расхождение до 0,001 в третьем знаке: здесь пропуски дат заполнены нулями без комиссии за «выход/вход» вокруг пропуска (A_SPRAV.md, раздел 6).", "",
          "**Где стоят наборы базы и do_goda_Y в распределении сетки.** Для каждой пары (бумага, год) — процентиль Шарпа ансамбля за год Y среди Шарпов года Y всех комбинаций "
          "сетки той же бумаги (0,5 — как медианный набор); среднее и медиана по 68 парам (17 бумаг × 4 года):", ""]
    p = pr.groupby(["variant", "strategy"])[["pct_sharpe", "pct_ret"]].agg(["mean", "median"])
    L += table(["вариант", "стратегия", "процентиль по Шарпу: среднее", "медиана", "процентиль по доходности: среднее", "медиана"],
               [(VNAME[v], s, f(r[("pct_sharpe", "mean")], 3), f(r[("pct_sharpe", "median")], 3), f(r[("pct_ret", "mean")], 3), f(r[("pct_ret", "median")], 3))
                for (v, s), r in p.iterrows()])
    L += [""]
    return L


def _sec3(pr, dg):
    L = ["## 3. Резерв «10 лучших по Шарпу»", ""]
    L += ["Какой проход сработал и какое условие основного фильтра отсекает (`diag.csv`: на обучении каждой пары (бумага, год) — сколько из грубой сетки комбинаций прошло условие). "
          "Доля непрошедших — среднее по парам с резервом.", ""]
    rows = []
    for v in VDIR:
        d = dg[v]
        for s in CL.STRATS:
            x = d[d["strategy"] == s]
            r = x[x["reserve"]]
            rows.append((VNAME[v], s, len(x), len(r), len(x) - len(r), f((1 - r["n_sh_pos"] / r["n_coarse"]).mean(), 3) if len(r) else "—",
                         f((1 - r["n_dd_ok"] / r["n_coarse"]).mean(), 3) if len(r) else "—", f((1 - r["n_expo_ok"] / r["n_coarse"]).mean(), 3) if len(r) else "—",
                         int((r["n_sh_pos"] == 0).sum()), int((r["n_dd_ok"] == 0).sum()), int((r["n_expo_ok"] == 0).sum())))
    L += table(["вариант", "страт.", "пар", "резерв", "основной фильтр", "не прошли Шарп > 0 (доля)", "не прошли просадка > −30 % (доля)", "не прошли экспозиция > 5 % (доля)",
                "пар, где Шарп > 0 не прошёл ни один", "пар, где ни один не прошёл просадку", "пар, где ни один не прошёл экспозицию"], rows)
    L += ["", "Показатели года Y по парам (net 0,05 %; доходность — сумма net за год, %; Шарп — торговый за год; входов — за год; среднее по парам; «сетка» — среднее по всем комбинациям "
          "сетки той же бумаги в том же году):", ""]
    rows = []
    for v in VDIR:
        d = dg[v][["strategy", "ticker", "test_year", "reserve"]].rename(columns={"test_year": "test_year"})
        m = pr[pr["variant"] == v].merge(d, on=["strategy", "ticker", "test_year"])
        for s in CL.STRATS:
            for res, lab in ((False, "основной фильтр"), (True, "резерв")):
                x = m[(m["strategy"] == s) & (m["reserve"] == res)]
                if len(x):
                    rows.append((VNAME[v], s, lab, len(x), f(x["ens_ret"].mean(), 2), f(x["grid_ret_mean"].mean(), 2), f(x["ens_ret"].mean() - x["grid_ret_mean"].mean(), 2),
                                 f(x["ens_sharpe"].mean()), f(x["grid_sharpe_mean"].mean()), f(x["ens_sharpe"].mean() - x["grid_sharpe_mean"].mean()),
                                 f(x["ens_entries"].mean(), 2), f(x["grid_entries_mean"].mean(), 2)))
    L += table(["вариант", "страт.", "проход", "пар", "доходность за год, %", "сетка", "разность", "Шарп за год", "сетка", "разность", "входов в год", "сетка"], rows)
    L += [""]
    return L


def _sec4(dc, co, gp):
    L = ["## 4. Почему честный вариант хуже базы", ""]
    L += ["**Разложение база → do_goda_Y.** Вклад пары (бумага, год) в доходность портфеля ALL/EW = (net базы − net do_goda_Y за год, %) / 17, net после комиссии 0,05 %. "
          "Таблица — сумма по бумагам, % в год (портфель):", ""]
    yr = dc.assign(b=dc["ret_baza"] / 17, d=dc["ret_dgy"] / 17).groupby(["strategy", "test_year"])[["b", "d", "delta_contrib"]].sum()
    rows = [(s, y, f(r["b"], 2), f(r["d"], 2), f(r["delta_contrib"], 2)) for (s, y), r in yr.iterrows()]
    L += table(["страт.", "год", "доходность портфеля, база, %", "do_goda_Y, %", "вклад разности, %"], rows)
    tk = dc.groupby(["strategy", "ticker"])["delta_contrib"].sum().div(4).reset_index()
    L += ["", "По бумагам (среднее за год вкладов разности, %; пять наибольших и две наименьшие):", ""]
    rows = []
    for s in CL.STRATS:
        t = tk[tk["strategy"] == s].sort_values("delta_contrib", ascending=False)
        top = pd.concat([t.head(5), t.tail(2)])
        rows.append((s, "; ".join(f"{r.ticker} {r.delta_contrib:.2f}" for r in top.itertuples()), f(t["delta_contrib"].sum(), 2)))
    L += table(["страт.", "бумаги", "сумма по бумагам (= разность портфелей в среднем за год)"], rows)
    L += ["", "**Несёт ли прошлое информацию о будущем.** По всей сетке (все комбинации, исполнение нейтральное): ранговая корреляция Спирмена между Шарпом набора на обучении "
          "(окно заканчивается за бар до 1 января Y) и Шарпом того же набора в году Y (комиссия 0,05 %), считается по каждой паре (бумага, год); ниже — среднее по 68 парам "
          "и доля пар с положительной корреляцией. Окна 2, 3, 5 лет — только диагностика связи, не выбор варианта. Шарп обучения — по причинному ряду net (Δпозиции "
          "считается по всей истории, не заново на срезе).", ""]
    rows = []
    for lab, name in (("exp", "с начала данных (как в коде)"), ("K2", "последние 2 года"), ("K3", "последние 3 года"), ("K5", "последние 5 лет")):
        for c in (0.004, 0.0005):
            r = []
            for s in CL.STRATS:
                x = co[(co["window"] == lab) & (co["comm"] == c) & (co["strategy"] == s)]["rho"].dropna()
                r += [f(x.mean(), 3), f((x > 0).mean(), 2), len(x)]
            rows.append((name, f"{c * 100:.2f} %", *r))
    L += table(["окно обучения", "комиссия обучения", "S3: среднее ρ", "доля > 0", "пар", "S4: среднее ρ", "доля > 0", "пар"], rows)
    L += [""]
    return L


# ---------------------------------------------------------------- круг 1
def krug1_md(reestr=None):
    r = CL.read_reestr() if reestr is None else reestr
    r = r[r["num"] <= 24]                                          # круг 1; варианты круга 2 — в CHEST_KRUG2.md
    rk, rz = r[~r["name"].str.endswith("-zap")], r[r["name"].str.endswith("-zap")]
    L = ["# CHEST_KRUG1 — круг 1: честный отбор параметров A (S3, S4), Т-003", ""]
    L += ["Статус: **потолок** — выбор лучшего варианта по мере на оцениваемых годах 2022–2025; числа лучшего варианта в диссертацию не идут, пока нет DSR с N, честной половины и "
          "контроля без отбора (`CHEST_KARTOCHKA.md`, правило). Правило, сетка круга 1 и цели — в карточке (не менялись). Параметры года Y выбираются по барам с датой "
          "< 1 января Y; бар с доходностью, использующей первое закрытие Y, из критерия исключён (варианты 3–24 и 1–2 «исключён»; строки «-zap» — как в заплате, для сверки). "
          "Данные позже 27.02.2026 не читались. Показатели — функции `a_itog_lib` (Шарп избыточный ALL/EW, ставка диссертации; пять остальных — `compute_per_ticker_stats`, "
          "среднее по 17 бумагам).", ""]
    L += ["## Вариант 17 (LIT): значения «по умолчанию» (записаны до счёта)", ""]
    rm0, ep0, grid = lit_defaults()
    L += [f"- Сигнал: S3 — канал 20 баров (`dc_window = 20`); S4 — `atr_period = 10`, `multiplier = 3.0` (значения есть в сетках кода: `strategies_walkforward.py:78-85`).",
          f"- Управление риском: первый элемент `TREND_RM_GRID_V4` (`strategies_walkforward_v4.py:320-352`, первая итерация циклов): `{rm0}`. "
          "Почему: в сетке нет значения «по умолчанию», кроме подстановок `.get` в `dispatch_bt_atr_v3` (`trail_n` 10, `trail_atr_mult` 2.5, "
          "`parabolic_*` 0,02 / 0,15, `cooldown_bars` 0, без безубытка); первый элемент сетки совпадает с ними во всём, кроме `trail_atr_mult` (2.0 против 2.5), а 2.5 в "
          "сетке `fixed_atr` отсутствует (значения 2, 3, 4, 5) — взято значение сетки, как требует карточка («первое/нейтральное значение сетки»).",
          f"- Исполнение: первый элемент `expand_grid(EXEC_GRID_DAILY)` (`:282-287`, ключи по алфавиту): `{ep0}` — слой исполнения нейтрален (нет подтверждения входа, "
          "минимального удержания, паузы, фильтра по силе сигнала). Позиции — одна комбинация без ансамбля.", ""]
    if not len(rk):
        return "\n".join(L + ["Варианты ещё не посчитаны.", ""]) + "\n"
    L += _tables(r, rk, rz)
    return "\n".join(L) + "\n"


def _tables(r, rk, rz):  # xtask: длинная — таблицы круга 1 одним текстом, чисто из реестра
    from chest_lib import IND, STRATS
    allc = CL.all_cfgs()
    L = ["## Таблица вариантов: показатели (12) и мера", ""]
    head = ["№", "имя"] + [f"{s} {IND_RU[k]}" for s in STRATS for k in IND] + ["мера, %", "планка", "задаёт меру"]
    rows = []
    for x in pd.concat([rk.sort_values("num"), rz.sort_values("num")]).itertuples():
        d = r[r["name"] == x.name].iloc[0]
        worst = max(((s, k) for s in STRATS for k in IND), key=lambda sk: abs(d[f"dev_{sk[0]}_{sk[1]}"]))
        rows.append((x.num, x.name) + tuple(f(d[f"{s}_{k}"], 3 if k == "sharpe" else 2 if k in ("ret", "dd") else 1) for s in STRATS for k in IND)
                    + (f(d["mera_pct"], 1), {5: "≤ 5 %", 10: "≤ 10 %", 20: "≤ 20 %", 0: "нет"}[int(d["planka"])], f"{worst[0]} {IND_RU[worst[1]]} ({d[f'dev_{worst[0]}_{worst[1]}']:+.1f} %)"))
    L += table(head, rows)
    L += ["", "Цели: S3 " + "; ".join(f"{IND_RU[k]} {CL.PRINTED['S3'][k]}" for k in IND) + ". S4 " + "; ".join(f"{IND_RU[k]} {CL.PRINTED['S4'][k]}" for k in IND) + ".", ""]
    L += ["## Отклонения от цели, % ((значение − цель) / |цель|), и Шарп с фактической ставкой (справочно)", ""]
    head = ["№", "имя"] + [f"{s} {IND_RU[k]}" for s in STRATS for k in IND] + ["S3 Шарп (факт. ставка)", "S4 Шарп (факт. ставка)", "время, с"]
    rows = [(x.num, x.name) + tuple(f(getattr(x, f"dev_{s}_{k}"), 1) for s in STRATS for k in IND) + (f(x.S3_sharpe_fact), f(x.S4_sharpe_fact), f(x.seconds, 1))
            for x in pd.concat([rk.sort_values("num"), rz.sort_values("num")]).itertuples()]
    L += table(head, rows)
    L += ["", "**Оговорка одного бара (разница режимов).** Исключение бара не требует правки примитива: критерий считается по маске окна, и последний бар обучения "
          "(`log_ret` которого использует первое закрытие Y) просто не входит в маску (`chest_sel.window`: конец маски = 1 января Y − 1 бар); тест — порча первого бара Y "
          "не меняет критерий в режиме «исключён» и меняет в режиме «как в заплате» (`test_boundary_bar_excluded_only_in_excl_mode`). Для вариантов 1, 2 (мера, Шарп S3 / S4):", ""]
    rows = []
    for n in ("R-040", "R-005"):
        for suf, lab in (("", "бар исключён"), ("-zap", "как в заплате")):
            x = r[r["name"] == n + suf]
            if len(x):
                x = x.iloc[0]
                rows.append((n, lab, f(x["mera_pct"], 1), f(x["S3_sharpe"]), f(x["S4_sharpe"]), f(x["S3_ret"], 2), f(x["S4_ret"], 2)))
    L += table(["вариант", "режим", "мера, %", "Шарп S3", "Шарп S4", "доходность S3", "доходность S4"], rows)
    g = {}
    for x in rk.itertuples():
        g.setdefault(allc[x.name].sel_key(), x.seconds)
    L += ["", "Время: стенное время группы вариантов с общим отбором, 2 процесса (варианты 1, 13, 15 и 2, 14, 16 делят отбор и считаются вместе); "
          f"групп {len(g)}, сумма {sum(g.values()):.0f} с ({sum(g.values()) / 60:.1f} мин), по группам {min(g.values()):.0f}–{max(g.values()):.0f} с."]
    b = CL.best(r)
    cfg = allc[b["name"]]
    L += ["", f"**Число попыток N = {int(rk['num'].nunique())}** (варианты круга 1; строки «-zap» — те же попытки 1, 2 в режиме «как в заплате», в счёт не входят второй раз).", "",
          f"**Лучший вариант: {b['name']} (№ {int(b['num'])})**, мера {b['mera_pct']:.1f} %, планка: "
          f"{ {5: '≤ 5 %', 10: '≤ 10 %', 20: '≤ 20 %', 0: 'ни одна' }[int(b['planka'])] }. Конфигурация: {cfg.describe()}. Остановка: мера ≤ 5 % "
          f"{'достигнута' if b['mera_pct'] <= 5 else 'не достигнута'}; кругов без улучшения подряд — 0 (круг 1).", ""]
    L += _best17(b["name"])
    return L


def _best17(name):
    pos = CL.read_pos(CL.OUT / name / "daily_positions.parquet")
    pt = AI.per_ticker_table(pos)
    par = AI.read_params(CL.OUT / name / "params.csv")
    L = [f"### {name}: 17 бумаг × 2 стратегии (период 2022–2025; торговый Шарп — по бумаге, после комиссии 0,05 %)", ""]
    rows = []
    for x in pt.itertuples():
        sp = []
        for y in CL.YEARS:
            s = par.get((x.strategy, x.ticker, y), "")
            sp.append(" ".join(p.split("=")[1] for p in s.split("; ") if p.split("=")[0].startswith("sp_")) if s else "—")
        rows.append((x.strategy, x.ticker, f(x.sharpe_trading), f(x.ann_ret_pct, 2), f(x.exposure, 1), x.n_trades, f(x.trades_yr, 1), f(-x.max_dd_pct, 2), f(x.win_rate, 1), *sp))
    L += table(["страт.", "бумага", "Шарп торговый", "доходность %/год", "экспозиция %", "входов за период", "сделок/год", "просадка %", "доля приб. дней %"]
               + [f"сигнал {y}" for y in CL.YEARS], rows)
    L += ["", f"Полные параметры (ранги 1–10 по годам) — `chest/{name}/params.csv`.", ""]
    return L


def write_all():
    (TREND / "CHEST_RAZBOR.md").write_text(razbor_md())
    (TREND / "CHEST_KRUG1.md").write_text(krug1_md())
    import chest_doc2 as D2
    import chest_doc3 as D3
    import chest_doc4 as D4
    import chest_itog_doc as ID
    import chest_krug as KR
    D2.write_all()
    D3.write_all()
    D4.write_all()
    KR.write_all()
    return ID.write_all()


if __name__ == "__main__":
    t = table(["a", "b"], [(1, 2)])
    assert t == ["| a | b |", "|---|---|", "| 1 | 2 |"] and f(float("nan")) == "—" and f(1.23456, 2) == "1.23"
    print("OK")
