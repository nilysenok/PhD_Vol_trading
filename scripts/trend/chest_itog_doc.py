"""Л15: текст CHEST_ITOG.md целиком из реестра, выходов вариантов и csv chest/itog/, chest/krug3/. Чисел от руки нет."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import chest_doc as CD  # noqa: E402
import chest_doc2 as D2  # noqa: E402
import chest_itog as IT  # noqa: E402
import chest_lib as CL  # noqa: E402

I = IT.DIR
F = CD.f


def _csv(name):
    return pd.read_csv(I / name, float_precision="round_trip")


def planka_of(dev):
    """Наименьшая планка, в пределах которой лежит |отклонение| одного показателя, или «вне 20 %»."""
    a = abs(dev)
    return next((f"≤ {p} %" for p in CL.PLANKI if a <= p), "вне 20 %")


def _sec_a(b):
    L = ["## (а) Шесть показателей S3 и S4: цель, значение, отклонение, планка", "",
         "Значения — из реестра (`chest/reestr.csv`): Шарп — избыточный, портфель ALL/EW по 17 бумагам, ставка диссертации; остальные пять — `compute_per_ticker_stats`, среднее по "
         "17 бумагам. Отклонение — (значение − цель) / |цель|. Планка — наименьшая из ≤ 5 / ≤ 10 / ≤ 20 %, в пределах которой лежит отклонение этого показателя; мера варианта — "
         "наибольшее |отклонение| из 12.", ""]
    rows = []
    for s in CL.STRATS:
        for k in CL.IND:
            d = b[f"dev_{s}_{k}"]
            rows.append((s, CD.IND_RU[k], CL.PRINTED[s][k], F(b[f"{s}_{k}"], D2.FMT[k]), f"{d:+.1f}", planka_of(d)))
        rows.append((s, "Шарп с фактической ставкой (справочно)", "—", F(b[f"{s}_sharpe_fact"]), "—", "—"))
    return L + CD.table(["страт.", "показатель", "цель", "значение", "отклонение, %", "в пределах планки"], rows) + [
        "", f"Мера варианта {b['mera_pct']:.1f} %, планка: {D2.PL[int(b['planka'])] if b['planka'] else 'ни одна'}; меру задаёт {D2.worst_txt(b)}.", ""]


def _sec_b(cfg):
    pos = CL.read_pos(CL.OUT / cfg.name / "daily_positions.parquet")
    pt, ex = AI.per_ticker_table(pos), AI.ticker_excess_whole(pos, CL.kr_diss())
    par = AI.read_params(CL.OUT / cfg.name / "params.csv") if not cfg.derived and not cfg.lit and not cfg.vse else {}
    L = [f"## (б) {cfg.name}: 17 бумаг × 2 стратегии (2022–2025)", "",
         "Торговый Шарп — по бумаге, после комиссии 0,05 %; избыточный — формула stage5c по бумаге, ставка диссертации; доходность, экспозиция, просадка, доля прибыльных дней — "
         "`compute_per_ticker_stats`; «входов» — за весь период. Сигнал по годам — параметры сигнала набора ранга 1 (S3: канал; S4: период ATR и множитель).", ""]
    rows = []
    for x in pt.itertuples():
        sp = []
        for y in CL.YEARS:
            s = par.get((x.strategy, x.ticker, y), "")
            sp.append(" ".join(p.split("=")[1] for p in s.split("; ") if p.split("=")[0].startswith("sp_")) if s else "—")
        rows.append((x.strategy, x.ticker, F(x.sharpe_trading), F(ex.get((x.strategy, x.ticker), float("nan"))), F(x.ann_ret_pct, 2), F(x.exposure, 1), x.n_trades,
                     F(-x.max_dd_pct, 2), F(x.win_rate, 1), *sp))
    L += CD.table(["страт.", "бумага", "Шарп торговый", "Шарп избыточный", "доходность %/год", "экспозиция %", "входов за период", "просадка %", "доля приб. дней %"]
                  + [f"сигнал {y}" for y in CL.YEARS], rows)
    return L + ["", f"Полные параметры (ранги 1–10 по годам) — `chest/{cfg.name}/params.csv`." + (
        "" if par else " «—» в столбцах сигнала: у варианта нет отбора параметров года или он собран из других."), ""]


def _range(x):
    return f"{x.min():.3f} … {x.max():.3f}"


def _sec_c(b):
    L = ["## (в) Устойчивость (п. 6 Т-003)", "", "Лучший выбран по мере на 2022–2025 — выбор на оцениваемых годах; всё ниже — проверка его числа, а не независимая оценка.", ""]
    L += ["### (в1) Шарп портфеля по годам 2022–2025", ""]
    y = _csv("po_godam.csv")
    L += CD.table(["страт.", "год", "сессий", "Шарп избыточный", "Шарп торговый (после комиссии)"], [(x.strategy, x.year, x.n_sessions, F(x.sharpe_excess), F(x.sharpe_trading)) for x in y.itertuples()])
    L += ["", "### (в2) Без каждой бумаги по очереди: портфель из 16 бумаг", ""]
    w = _csv("bez_bumagi.csv")
    ways = list(dict.fromkeys(w["way"]))
    L += ["Способ «портфель» — бумага исключена только из портфеля (позиции остальных те же). Способ «портфель и отбор» (для общих параметров) — бумага исключена ещё и из отбора общих "
          "наборов: пул — объединение пулов остальных 16 бумаг, ранги — по 16 бумагам, позиции остальных бумаг пересчитаны. Шарп — избыточный; доходность — mean(net) × 252, %/год "
          "(арифметическая, портфель).", ""]
    head = ["исключена"] + [f"{s} {k} ({wy})" for wy in ways for s in CL.STRATS for k in ("Шарп", "доходность")]
    rows = []
    for t in sorted(w["excluded"].unique()):
        r = [t]
        for wy in ways:
            for s in CL.STRATS:
                x = w[(w["excluded"] == t) & (w["way"] == wy) & (w["strategy"] == s)].iloc[0]
                r += [F(x["sharpe_excess"]), F(x["ret"], 2)]
        rows.append(tuple(r))
    L += CD.table(head, rows)
    L += ["", "Диапазоны по 17 значениям:", ""]
    rows = []
    for wy in ways:
        for s in CL.STRATS:
            x = w[(w["way"] == wy) & (w["strategy"] == s)]
            rows.append((wy, s, _range(x["sharpe_excess"]), f"{x['ret'].min():.2f} … {x['ret'].max():.2f}"))
    L += CD.table(["способ", "страт.", "Шарп: минимум … максимум", "доходность: минимум … максимум"], rows)
    if len(ways) == 1:
        L += ["", "Второй способ не применим: у варианта нет общих параметров, выбираемых по всем бумагам (или он собран из готовых выходов) — отбор каждой бумаги от остальных не зависит."]
    return L + _sec_shift(b) + _sec_boot()


def _sec_shift(b):
    L = ["", "### (в3) Сдвиг выбранных параметров сигнала на один шаг сетки", ""]
    p = I / "sdvig.csv"
    s = pd.read_csv(p, float_precision="round_trip") if p.exists() else pd.DataFrame()
    if not len(s):
        return L + ["Не считался: у лучшего нет выбранных наборов параметров, которые можно сдвинуть (без отбора или собран из готовых выходов)."]
    L += ["Каждый параметр сигнала всех наборов ансамбля всех бумаг и лет сдвигается на ±1 шаг по сортированным значениям сетки кода (S3: канал; S4: период ATR и множитель — "
          "по одному, при прочих равных); управление риском и исполнение — как были. У края сетки сдвига нет — такой набор остаётся на месте (колонка «сдвинуто»). "
          "Мера и Шарпы — те же 12 чисел, что в реестре: сдвинутая стратегия пересчитана, другая — базовая.", ""]
    rows = [("базовый", "—", F(b["S3_sharpe"]), F(b["S4_sharpe"]), F(b["mera_pct"], 1))]
    rows += [(x.scenario, f"{x.moved} из {x.total}", F(x.S3_sharpe), F(x.S4_sharpe), F(x.mera_pct, 1)) for x in s.itertuples()]
    L += CD.table(["сдвиг", "сдвинуто наборов", "S3 Шарп", "S4 Шарп", "мера, %"], rows)
    return L + ["", f"Диапазон при сдвиге на шаг: S3 Шарп {_range(s['S3_sharpe'])}; S4 Шарп {_range(s['S4_sharpe'])}; мера {s['mera_pct'].min():.1f} … {s['mera_pct'].max():.1f} %."]


def _sec_boot():
    bt = _csv("bootstrap.csv")
    x0 = bt.iloc[0]
    L = ["", "### (в4) Блочный бутстрап по дням", "",
         f"Скользящие блоки по {int(x0['block'])} сессий (начала блоков — равномерно, склейка до длины ряда {int(x0['T'])} дней), {int(x0['repeats'])} повторов, seed {int(x0['seed'])}; "
         "дни выбираются одинаково для рядов excess, total и net портфеля ALL/EW; у S3 и S4 один seed, поэтому наборы блоков совпадают (связь стратегий сохранена). Шарп — избыточный; доходность — mean(net) × 252, %/год. Интервал — 5-й … 95-й процентили.", ""]
    rows = [(x.strategy, F(x.sharpe), f"{x.sharpe_lo:.3f} … {x.sharpe_hi:.3f}", F(x.ret, 2), f"{x.ret_lo:.2f} … {x.ret_hi:.2f}", F(x.target, 2),
             F(x.share_above_target, 3), F(x.share_above_zero, 3)) for x in bt.itertuples()]
    return L + CD.table(["страт.", "Шарп (точка)", "90 %-й интервал Шарпа", "доходность (точка)", "90 %-й интервал доходности", "цель (Шарп)",
                         "доля повторов: Шарп > цели", "доля повторов: Шарп > 0"], rows) + [""]


def _sec_d(b, r):
    ds, hh = _csv("dsr.csv"), _csv(IT.hfile(len(r)))
    N = int(ds["N"].iloc[0])
    nz = int(r["name"].str.endswith("-zap").sum())
    L = [f"## (г) DSR с N = {N} и честная половина по всем {N}", "", f"### DSR избыточного Шарпа портфеля {b['name']} (N = {N})", "",
         f"Формула (Bailey, López de Prado 2014), шкала одного дня: SR = SR_год/√252; V = дисперсия (ddof = 1) годовых избыточных Шарпов всех {N} попыток той же стратегии, /252; "
         "SR0 = √V · ((1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))), γ = 0,5772; DSR = Φ((SR − SR0)·√(T − 1) / √(1 − g3·SR + (g4 − 1)/4·SR²)); g3, g4 — асимметрия и эксцесс (не избыточный) "
         f"дневного ряда `excess_ret` портфеля ALL/EW лучшего, T — число дней ряда. Попытки — {N - nz} нумерованных вариантов и {nz} строки «-zap» (R-040-zap, R-005-zap; попытки 37, 38).", ""]
    L += CD.table(["страт.", "Шарп (ряд)", "Шарп (реестр)", "T", "g3", "g4", "N", "дисперсия Шарпов", "минимум / максимум по попыткам", "SR0 (год)", "DSR"],
                  [(x.strategy, F(x.sharpe_series), F(x.sharpe_reestr), x.T, F(x.skew), F(x.kurt), x.N, F(x.var_trials_annual, 4), f"{x.trials_min:.3f} / {x.trials_max:.3f}",
                    F(x.sr0_annual), F(x.dsr, 4)) for x in ds.itertuples()])
    L += ["", "DSR ≥ 0,95 означало бы, что Шарп отличим от лучшего из N случайных; у малого или отрицательного Шарпа DSR близок к нулю.", "",
          f"### Честная половина по всем {N} (выбор по мере на одной половине — показатели на другой)", "",
          "Мера на подпериоде — тем же правилом (наибольшее |отклонение| из 12) и по тем же целям; **цели для подпериода не пересчитываются**. Шарп избыточный — stage5c на годах "
          "подпериода, остальные пять — по строкам подпериода. Выбор — среди всех попыток (с «-zap»), при равенстве — меньше свободных решений.", ""]
    head = ["выбор по", "оценка на", "вариант", "мера на выборе, %", "мера на оценке, %", f"место на оценке из {N}", "лучший на оценке (мера)"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND]
    rows = [(x.choose_on, x.evaluate_on, x.name, F(x.mera_choose, 1), F(x.mera_eval, 1), x.rank_on_eval, f"{x.best_on_eval} ({x.mera_best_on_eval:.1f})")
            + tuple(F(getattr(x, f"{s}_{k}"), D2.FMT[k]) for s in CL.STRATS for k in CL.IND) for x in hh.itertuples()]
    return L + CD.table(head, rows) + [""]


def _sec_e(b, r):
    gp, orc, bz = pd.read_csv(CD.RZ / "grid_portfolio.csv"), pd.read_csv(CL.OUT / "krug3" / "oracle.csv"), _csv("baza.csv")
    nm = {"S3": "S3", "S4": "S4"}
    rows = []
    for s in CL.STRATS:
        gm = lambda w: float(gp[(gp["strategy"] == s) & (gp["what"] == w)]["mean"].iloc[0])  # noqa: E731
        o = orc[orc["strategy"] == s].set_index("variant")
        lit, rr = r[r["name"] == "LIT"].iloc[0], r[r["name"] == "R-040"].iloc[0]
        bb = bz[bz["strategy"] == s].iloc[0]
        cols = [(CL.PRINTED[s]["sharpe"], CL.PRINTED[s]["ret"]), (bb["sharpe"], bb["ret"]), (gm("сетка: sharpe_excess"), gm("сетка: ret")), (lit[f"{s}_sharpe"], lit[f"{s}_ret"]),
                (rr[f"{s}_sharpe"], rr[f"{s}_ret"]), (b[f"{s}_sharpe"], b[f"{s}_ret"]), (o.loc["oracle", "sharpe_excess"], o.loc["oracle", "ret"]),
                (o.loc["q75", "sharpe_excess"], o.loc["q75", "ret"])]
        rows.append((nm[s], "Шарп избыточный") + tuple(F(c[0]) for c in cols))
        rows.append((nm[s], "доходность %/год") + tuple(F(c[1], 2) for c in cols))
    head = ["страт.", "показатель", "напечатано (цель)", "воспроизведено кодом (выбор с тестовым годом, baza)", "среднее по всей сетке", "литературная точка (LIT)",
            "честный по бумаге (R-040)", f"лучший честный из {len(r)} ({b['name']})", "оракул (лучший по году Y)", "набор на 75-м процентиле года Y"]
    return ["## (д) От напечатанного к честному", "", "Шарп — избыточный, портфель ALL/EW по 17 бумагам, ставка диссертации. Колонки «напечатано» и «воспроизведено» — выбор параметров с годом Y "
            "в обучении (код диссертации): «воспроизведено» — `a_sprav/baza`, посчитанная тем же расчётом, что варианты. «Среднее по всей сетке», «оракул» и «75-й процентиль» — из "
            "`CHEST_KRUG3.md` (`chest/razbor/grid_portfolio.csv`, `chest/krug3/oracle.csv`): их доходность — арифметическая, портфеля (среднее дневного net × 252); у вариантов реестра "
            "(LIT, R-040, лучший) — по определению `compute_per_ticker_stats`, среднее по бумагам; прямому сравнению по доходности подлежат строки «сетка» и «оракул» между собой.", ""] + \
        CD.table(head, rows) + [""]


CAVEATS = [
    "«Оракул» и «75-й процентиль сетки» в `CHEST_KRUG3.md` — выбор набора по каждой паре (бумага, год) задним числом: это не достижимый предел, а шкала. Убедительнее "
    "сравнение процентилей (проверка П7, `CHEST_KARTOCHKA.md`, «Уточнения 2»): наборы базы (с тестовым годом в обучении) стоят на процентиле 0,78 / 0,75 сетки (S3 / S4), честные "
    "по бумаге — 0,53 / 0,50. Текст `CHEST_KRUG3.md` — исторический, не менялся; оговорка дана только здесь.",
    "Вывод «честные варианты не дают Шарп выше ≈ 0,1» верен за 2022–2025 в целом; в отдельном 2023 году честные варианты дают до 1,76 (S3) и 1,34 (S4) (проверка П7, "
    "«Уточнения 2»; в (в1) — Шарп лучшего по годам). Выводы — за период в целом, 2023 год — отдельно.",
    "При отсечении 10 общих наборов ничьи режутся по порядку объединения пула; среди 10 выбранных реально различных наборов 3–9 («Уточнения 2»).",
    "Честная половина не вполне независима: сетки кругов 2 и далее придуманы после просмотра 2022–2025 (выбор варианта по половине периода — не независимая оценка).",
    "Сдвиг параметров на шаг у лучшего варианта может быть односторонним: выбранные наборы стоят в углу сетки (у лучшего круга 4 — канал 20–25; ATR 20 × 3,5), и сдвиг "
    "за край сетки невозможен — см. столбец «сдвинуто наборов» в (в3).",
]


def _sec_cav():
    return ["## Оговорки к выводам (Уточнения 2 карточки, 05.12.2026 01:15; правило не менялось)", ""] + [f"{i}. {t}" for i, t in enumerate(CAVEATS, 1)] + [""]


def _sec_expo(b):
    """Раздел (д2): экспозиция и ставка — таблица из csv `chest/itog/ekspoziciya_stavka.csv` и разрыв «база − вариант» по периоду в целом."""
    import chest_expo as XP
    p = I / XP.FILE
    L = ["## (д2) Экспозиция и ставка: какую часть разрыва даёт вычет ставки на занятый капитал", ""]
    if not p.exists():
        return L + ["Не считалась (`chest.py --itog`).", ""]
    t = _csv(XP.FILE)
    vs = list(dict.fromkeys(t["variant"]))
    nm = {XP.BASE: "напечатанная база (`a_sprav/baza`: выбор с годом Y в обучении)", XP.FAIR: "R-040 (честный по бумаге)"}
    L += ["Три варианта — база, R-040 и лучший из всех (" + b["name"] + "); портфель ALL/EW по 17 бумагам, ставка диссертации, комиссия 0,05 %. Экспозиция — среднее mean|позиции| по "
          "17 бумагам за дни периода, %. Торговый Шарп — по доходности после комиссии без процента на свободный капитал; избыточный — формула stage5c: доходность после комиссии минус ставка "
          "на занятую долю капитала (свободная доля приносит ставку), делённая на σ полной доходности. Разность «торговый − избыточный» — то, что отнимает ставка (Шарпы делятся на разные σ, поэтому разность не пропорциональна одной экспозиции).", "",
          "Варианты: " + "; ".join(f"**{v}** — {nm.get(v, 'лучший из всех попыток')}" for v in vs) + ".", ""]
    head = ["страт.", "период"] + [f"{v}: {k}" for v in vs for k in ("экспозиция %", "Шарп торговый", "Шарп избыточный")]
    rows = []
    for s in CL.STRATS:
        for per in dict.fromkeys(t[t["strategy"] == s]["period"]):
            r = [s, per]
            for v in vs:
                x = t[(t["strategy"] == s) & (t["period"] == per) & (t["variant"] == v)].iloc[0]
                r += [F(x["exposure_pct"], 1), F(x["sharpe_trading"]), F(x["sharpe_excess"])]
            rows.append(tuple(r))
    g = XP.gap_rows(t, b["name"])
    gh = ["страт.", "вариант", "экспозиция базы %", "экспозиция варианта %", "разрыв «база − вариант» по торговому Шарпу", "по избыточному Шарпу", "из них вычет ставки (избыточный − торговый)"]
    gr = [(x.strategy, x.variant, F(x.expo_base, 1), F(x.expo_variant, 1), F(x.gap_trading), F(x.gap_excess), F(x.gap_rate)) for x in g.itertuples()]
    L += CD.table(head, rows) + ["", "Разрыв за 2022–2025 в целом (положительный — у базы выше), в единицах Шарпа:", ""] + CD.table(gh, gr)
    return L + _expo_pct(t, b, vs) + [""]


def _share_words(sh):
    """Доля добавки от вычета ставки в разрыве по избыточной доходности: словами и числом (правило, не подбор)."""
    if sh != sh:
        return "разрыв нулевой"
    if sh < 0:
        return f"ставка разрыв не создаёт, а сужает его (доля {sh:.0f} %)"
    if sh < 10:
        return f"разрыв не от ставки (доля {sh:.0f} %)"
    return f"ставка даёт {sh:.0f} % разрыва" + (" — около пятой части" if 15 <= sh <= 25 else "")


def _expo_pct(t, b, vs):
    """Л18: те же варианты в % годовых — вычет ставки на занятый капитал, торговая и избыточная доходность портфеля; доля вычета в разрыве с базой; средняя ставка периода."""
    import chest_expo as XP
    w = t[t["period"] == XP.WHOLE]
    rows = [(s, v, F(float(x["exposure_pct"]), 1), F(float(x["rate_deduction_pct"]), 2), F(float(x["trading_ret_pct"]), 2), F(float(x["trading_ret_pct"] - x["rate_deduction_pct"]), 2))
            for s in CL.STRATS for v in vs for x in [w[(w["strategy"] == s) & (w["variant"] == v)].iloc[0]]]
    g = XP.gap_pct_rows(t, b["name"])
    kr = CL.kr_diss().loc["2022-01-01":"2025-12-31"]
    cd = AI.cal_days(kr.index)
    L = ["", "### В % годовых за 2022–2025 (портфель ALL/EW, доходность — mean(net) × 252, вычет — mean(net − excess) × 252)", ""]
    L += CD.table(["страт.", "вариант", "экспозиция %", "вычет ставки на занятый капитал, %/год", "торговая доходность, %/год", "избыточная доходность (торговая − вычет), %/год"], rows)
    L += ["", f"Средняя ставка диссертации за период: {float((kr * cd).sum() / cd.sum()) * 100:.2f} % (по календарным дням между строками), {float(kr.mean()) * 100:.2f} % (по сессиям).", ""]
    L += CD.table(["страт.", "вариант", "разрыв по торговой доходности, п.п.", "разрыв по избыточной доходности, п.п.", "разность вычетов (вариант − база), п.п.", "доля разности вычетов в разрыве по избыточной, %"],
                  [(x.strategy, x.variant, F(x.gap_trading_ret, 2), F(x.gap_excess_ret, 2), F(x.gap_rate_ret, 2), F(x.share_rate_pct, 1)) for x in g.itertuples()])
    L += ["", "Вывод (от чисел таблицы выше): " + "; ".join(f"{x.strategy} {x.variant} — {_share_words(x.share_rate_pct)}" for x in g.itertuples()) + ". Разность «избыточный − торговый» в единицах Шарпа (таблица "
          "выше) этой доли не показывает: Шарпы делятся на разные σ (σ торгового ряда и σ полного ряда), поэтому долю разрыва по ставке читать по таблице в процентах годовых."]
    return L


def _sec_f(r):
    t = r.sort_values(["mera_pct", "num"])
    rows = [(i, x.num, x.name, "круг 1, режим «как в заплате» (попытка 37 / 38)" if x.name.endswith("-zap") else f"круг {CL.circle_of(int(x.num))}", F(x.mera_pct, 1),
             D2.PL[int(x.planka)]) for i, x in enumerate(t.itertuples(), 1)]
    return [f"## (е) Полный реестр {len(r)} попыток по возрастанию меры", "",
            "Попытки 1 и 2 посчитаны в двух режимах стыка (строки «-zap» — попытки 37, 38); номер строки реестра у них 1 и 2. Реестр только дописывается — "
            "`chest/reestr.csv` (там же конфигурация каждой попытки).", ""] + CD.table(["место", "№", "имя", "круг", "мера, %", "планка"], rows) + [""]


def itog_md(reestr=None):
    r = CL.read_reestr() if reestr is None else reestr
    L = ["# CHEST_ITOG — итог по лучшему из всех попыток: честный отбор параметров A (S3, S4), Т-003", ""]
    if len(r) != CL.n_expected(r["name"]) or not (I / "manifest.json").exists() or json.loads((I / "manifest.json").read_text()).get("n_trials") != len(r):
        return "\n".join(L + ["Итог ещё не посчитан (`chest.py --run krugN`, затем `chest.py --itog`)."
                              + (" Итог в каталоге относится к другому числу попыток." if (I / "manifest.json").exists() else ""), ""]) + "\n"
    b = IT.best_of(r)
    cfg = CL.all_cfgs()[b["name"]]
    L += [f"Статус: **потолок** — лучший выбран по мере на оцениваемых годах 2022–2025 из {len(r)} попыток (N = {len(r)}); числа в диссертацию не идут. Правило, цели и сетки — "
          "`CHEST_KARTOCHKA.md` (не менялись). Только подход A, S3 и S4, дневной ТФ; параметры года Y — только по барам < 1 января Y; данные позже 27.02.2026 не читались.", "",
          f"**Лучший из {len(r)}: {b['name']} (№ {int(b['num'])}, круг {CL.circle_of(int(b['num']))})**, мера {b['mera_pct']:.1f} %, планка: {D2.PL[int(b['planka'])] if b['planka'] else 'ни одна'}; "
          f"меру задаёт {D2.worst_txt(b)}. Конфигурация: {cfg.describe()}.", ""]
    import chest_ogov as OG                                                       # Л18: (д3)–(д6) — зависимость от дня, лаг, точка отсчёта, различимость
    L += _sec_cav() + _sec_a(b) + _sec_b(cfg) + _sec_c(b) + _sec_d(b, r) + _sec_e(b, r) + _sec_expo(b) + OG.sections(r, b) + _sec_f(r)
    return "\n".join(L) + "\n"


def write_all():
    (CD.TREND / "CHEST_ITOG.md").write_text(itog_md())
    return 0


if __name__ == "__main__":
    assert planka_of(4.9) == "≤ 5 %" and planka_of(-10.0) == "≤ 10 %" and planka_of(20.1) == "вне 20 %"
    print("OK")
