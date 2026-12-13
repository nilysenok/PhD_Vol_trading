"""Л13: текст CHEST_KRUG2.md целиком из реестра, выходов вариантов и csv chest/krug2/, chest/razbor/. Чисел от руки нет."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import chest_doc as CD  # noqa: E402
import chest_lib as CL  # noqa: E402

K2 = CL.OUT / "krug2"
PL = {5: "≤ 5 %", 10: "≤ 10 %", 20: "≤ 20 %", 0: "нет"}
FMT = {"sharpe": 3, "ret": 2, "expo": 1, "tpy": 1, "dd": 2, "wr": 1}


def worst(d):
    return max(((s, k) for s in CL.STRATS for k in CL.IND), key=lambda sk: abs(d[f"dev_{sk[0]}_{sk[1]}"]))


def worst_txt(d):
    s, k = worst(d)
    return f"{s} {CD.IND_RU[k]} ({d[f'dev_{s}_{k}']:+.1f} %)"


def krug2_md(reestr=None):
    r = CL.read_reestr() if reestr is None else reestr
    rk = r[~r["name"].str.endswith("-zap") & (r["num"] > 0) & (r["num"] <= 36)]            # круг 3 (№ 39–48) — в CHEST_KRUG3.md
    r2 = rk[rk["num"] >= 25].sort_values("num")
    L = ["# CHEST_KRUG2 — круг 2: честный отбор параметров A (S3, S4), Т-003", ""]
    L += ["Статус: **потолок** — выбор лучшего варианта по мере на оцениваемых годах 2022–2025; числа в диссертацию не идут (см. блок «потолок и контроль»). "
          "Правило, цели и сетка круга 2 — `CHEST_KARTOCHKA.md` (не менялись; круг 2 объявлен 04.12.2026 22:58 до счёта). Параметры года Y — только по барам с датой "
          "< 1 января Y (бар на стыке исключён); данные позже 27.02.2026 не читались. Варианты 1–24 не пересчитывались (`CHEST_KRUG1.md`, sha выходов те же).", "",
          "**Толкования карточки (отступления нет, но выбор названо).** (1) «Грубая сетка» № 35–36 — фаза 1 кода: все комбинации сигнала × каждая 3-я комбинация "
          "управления риском (118 из 352), исполнение — первый элемент сетки (как в LIT); один бэктест до конца данных на комбинацию (бэктест причинный, тест "
          "`test_grid_backtest_is_causal`); S3 — 472, S4 — 1416 комбинаций. (2) Пул кандидатов общих параметров № 25–34 — объединение 30 лучших наборов каждой бумаги "
          "(как в круге 1). (3) Критерий № 31–32: сумма дневных net набора по 17 бумагам / 17 (день без бара у бумаги — ноль, как в stage5c), Шарп √252, ddof = 1. "
          "(4) № 33: ранг по сумме net за окно; № 34: ранг по (сумма net) / |максимальная просадка по накопленной сумме net| (`compute_max_dd`; знаменатель не меньше 1e-9). "
          "(5) № 28: одни параметры на 2022–2025 — окно до 1 января 2022. (6) Ранги — средний ранг по бумагам, ранг 1 — лучшее значение, NaN пропускается.", ""]
    if not len(r2):
        return "\n".join(L + ["Варианты круга 2 ещё не посчитаны.", ""]) + "\n"
    L += _tables(r2)
    L += _top5(rk)
    L += _best(r, rk)
    return "\n".join(L) + "\n"


def _tables(r2):
    L = ["## Таблица 12 вариантов круга 2: показатели (12) и мера", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["мера, %", "планка", "задаёт меру"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"{s}_{k}"], FMT[k]) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["mera_pct"], 1), PL[int(x["planka"])], worst_txt(x)) for _, x in r2.iterrows()]
    L += CD.table(head, rows)
    L += ["", "Цели: S3 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S3'][k]}" for k in CL.IND) + ". S4 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S4'][k]}" for k in CL.IND) + ".", ""]
    L += ["## Отклонения от цели, % ((значение − цель) / |цель|), Шарп с фактической ставкой (справочно), время", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["S3 Шарп (факт. ставка)", "S4 Шарп (факт. ставка)", "время, с"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"dev_{s}_{k}"], 1) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["S3_sharpe_fact"]), CD.f(x["S4_sharpe_fact"]), CD.f(x["seconds"], 1)) for _, x in r2.iterrows()]
    L += CD.table(head, rows)
    allc = CL.all_cfgs()
    g = {}
    for _, x in r2.iterrows():
        g.setdefault(allc[x["name"]].sel_key(), x["seconds"])
    L += ["", f"Время: стенное время группы вариантов с общим отбором по бумагам, 2 процесса (№ 25–27 и № 28–34 — свои группы; № 29–34 делят отбор пула "
          f"и считаются вместе, № 35–36 вместе); групп {len(g)}, сумма {sum(g.values()):.0f} с ({sum(g.values()) / 60:.1f} мин).", ""]
    return L


def _top5(rk):
    t = rk.sort_values(["mera_pct", "num"]).head(5)
    L = ["## Сквозная таблица: лучшие 5 из 36", ""]
    head = ["место", "№", "имя", "мера, %", "планка", "задаёт меру", "S3 Шарп / доходн. / экспозиция", "S4 Шарп / доходн. / экспозиция"]
    rows = [(i, x["num"], x["name"], CD.f(x["mera_pct"], 1), PL[int(x["planka"])], worst_txt(x),
             " / ".join(CD.f(x[f"S3_{k}"], FMT[k]) for k in ("sharpe", "ret", "expo")), " / ".join(CD.f(x[f"S4_{k}"], FMT[k]) for k in ("sharpe", "ret", "expo")))
            for i, (_, x) in enumerate(t.iterrows(), 1)]
    return L + CD.table(head, rows) + [""]


def _best(r, rk):
    b = CL.best(rk)
    old = rk[rk["num"] <= 24]
    b1 = CL.best(old)
    allc = CL.all_cfgs()
    d = b
    L = [f"**Число попыток N = {int(rk['num'].nunique())}** (круг 1: 24; круг 2: 12; строки «-zap» в счёт не входят).", "",
         f"**Лучший из 36: {b['name']} (№ {int(b['num'])})**, мера {b['mera_pct']:.1f} %, планка: {PL[int(b['planka'])] if b['planka'] else 'ни одна'}; меру задаёт "
         f"{worst_txt(d)}. Конфигурация: {allc[b['name']].describe()}. Лучшая мера круга 1: {b1['name']} {b1['mera_pct']:.1f} %; "
         f"{'круг 2 улучшил лучшую меру' if b['mera_pct'] < b1['mera_pct'] - 1e-9 else 'круг 2 не улучшил лучшую меру'} "
         f"(остановка: мера ≤ 5 % {'достигнута' if b['mera_pct'] <= 5 else 'не достигнута'}; кругов подряд без улучшения лучшей меры — "
         f"{0 if b['mera_pct'] < b1['mera_pct'] - 1e-9 else 1}, из трёх нужных для остановки).", ""]
    L += _best17(b["name"])
    L += _ceiling(b, rk, r)
    return L


def _best17(name):
    pos = CL.read_pos(CL.OUT / name / "daily_positions.parquet")
    pt = AI.per_ticker_table(pos)
    ex = AI.ticker_excess_whole(pos, CL.kr_diss())
    par = AI.read_params(CL.OUT / name / "params.csv")
    L = [f"### {name}: 17 бумаг × 2 стратегии (2022–2025; торговый Шарп — после комиссии 0,05 %; избыточный — формула stage5c по бумаге, ставка диссертации)", ""]
    rows = []
    for x in pt.itertuples():
        sp = []
        for y in CL.YEARS:
            s = par.get((x.strategy, x.ticker, y), "")
            sp.append(" ".join(p.split("=")[1] for p in s.split("; ") if p.split("=")[0].startswith("sp_")) if s else "—")
        rows.append((x.strategy, x.ticker, CD.f(x.sharpe_trading), CD.f(ex.get((x.strategy, x.ticker), float("nan"))), CD.f(x.ann_ret_pct, 2),
                     CD.f(x.exposure, 1), x.n_trades, *sp))
    L += CD.table(["страт.", "бумага", "Шарп торговый", "Шарп избыточный", "доходность %/год", "экспозиция %", "входов за период"] + [f"сигнал {y}" for y in CL.YEARS], rows)
    L += ["", "«—» в столбцах сигнала: у варианта без отбора параметров года нет (вся грубая сетка). Полные параметры — `chest/" + name + "/params.csv`.", ""]
    return L


def _ceiling(b, rk, r):
    ds = pd.read_csv(K2 / "dsr.csv")
    hh = pd.read_csv(K2 / "chestnaya_polovina.csv")
    gp, gt = pd.read_csv(CD.RZ / "grid_portfolio.csv"), pd.read_csv(CD.RZ / "grid_ticker.csv")
    L = [f"## Потолок и контроль для {b['name']} (лучший из 36)", "",
         "Выбор лучшего по мере на оцениваемых годах 2022–2025 — выбор на тех же годах, где он оценивается: **числа лучшего — потолок**.", "",
         "### (а) DSR избыточного Шарпа портфеля (N = 36)", "",
         "Формула (Bailey, López de Prado 2014), шкала одного дня: SR = SR_год/√252; V = дисперсия (ddof = 1) годовых избыточных Шарпов 36 вариантов той же стратегии, /252; "
         "SR0 = √V · ((1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))), γ = 0,5772; DSR = Φ((SR − SR0)·√(T − 1) / √(1 − g3·SR + (g4 − 1)/4·SR²)), g3, g4 — асимметрия и "
         "эксцесс (не избыточный) дневного ряда `excess_ret` портфеля ALL/EW лучшего варианта, T — число дней ряда. Шарп — тот же, что в реестре (проверка совпадения — столбец).", ""]
    L += CD.table(["страт.", "Шарп (ряд)", "Шарп (реестр)", "T", "g3", "g4", "N", "дисперсия Шарпов 36", "минимум / максимум по 36", "SR0 (год)", "DSR"],
                  [(x.strategy, CD.f(x.sharpe_series), CD.f(x.sharpe_reestr), x.T, CD.f(x.skew), CD.f(x.kurt), x.N, CD.f(x.var_trials_annual, 4),
                    f"{x.trials_min:.3f} / {x.trials_max:.3f}", CD.f(x.sr0_annual), CD.f(x.dsr, 4)) for x in ds.itertuples()])
    L += ["", "DSR ≥ 0,95 означало бы, что Шарп отличим от лучшего из 36 случайных; у отрицательного или малого Шарпа DSR близок к нулю. Вероятность — не доходность: "
          "это порог значимости при N = 36, не прогноз.", "", "### (б) Честная половина (выбор по мере на одной половине — показатели на другой)", "",
          "Мера на подпериоде — тем же правилом (макс. |отклонение| по 12 числам) и по тем же годовым целям; **цели для подпериода не пересчитываются** "
          "(цели — показатели за 2022–2025, поэтому мера на половине включает разницу периодов). Шарп избыточный — stage5c на годах подпериода (Δпозиции по всей истории), "
          "остальные пять — по строкам подпериода (Δпозиции первого дня подпериода — от нуля). Выбор — среди 36 вариантов, при равенстве — меньше свободных решений.", ""]
    head = ["выбор по", "оценка на", "вариант", "мера на выборе, %", "мера на оценке, %", "место на оценке из 36", "лучший на оценке (мера)"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND]
    rows = [(x.choose_on, x.evaluate_on, x.name, CD.f(x.mera_choose, 1), CD.f(x.mera_eval, 1), x.rank_on_eval, f"{x.best_on_eval} ({x.mera_best_on_eval:.1f})")
            + tuple(CD.f(getattr(x, f"{s}_{k}"), FMT[k]) for s in CL.STRATS for k in CL.IND) for x in hh.itertuples()]
    L += CD.table(head, rows) + [""]
    L += ["### (в) Рядом: среднее по сетке и LIT (`CHEST_RAZBOR.md`, № 17)", ""]
    lit = r[r["name"] == "LIT"].iloc[0]
    rows = []
    for s in CL.STRATS:
        gm = lambda w: float(gp[(gp["strategy"] == s) & (gp["what"] == w)]["mean"].iloc[0])  # noqa: E731
        rows += [(s, f"лучший из 36 ({b['name']})", CD.f(b[f"{s}_sharpe"]), CD.f(b[f"{s}_ret"], 2), CD.f(b[f"{s}_expo"], 1)),
                 (s, "среднее по всей сетке без отбора (портфель ALL/EW, 352 комбинации риска)", CD.f(gm("сетка: sharpe_excess")), CD.f(gm("сетка: ret"), 2),
                  CD.f(float(gt[gt["strategy"] == s]["expo_mean"].mean()), 1)),
                 (s, "LIT (№ 17)", CD.f(lit[f"{s}_sharpe"]), CD.f(lit[f"{s}_ret"], 2), CD.f(lit[f"{s}_expo"], 1)),
                 (s, "цель (напечатано)", CD.f(CL.PRINTED[s]["sharpe"]), CD.f(CL.PRINTED[s]["ret"], 2), CD.f(CL.PRINTED[s]["expo"], 1))]
    L += CD.table(["страт.", "что", "Шарп избыточный", "доходность %/год", "экспозиция %"], rows)
    L += ["", "Среднее по сетке — по полной сетке управления риском (RAZBOR, раздел 2), а не по грубой сетке № 35–36; они в таблице вариантов выше.", ""]
    return L


def write_all():
    (CD.TREND / "CHEST_KRUG2.md").write_text(krug2_md())
    return 0


if __name__ == "__main__":
    assert PL[0] == "нет" and FMT["sharpe"] == 3
    print("OK")
