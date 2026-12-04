"""Л14: текст CHEST_KRUG3.md целиком из реестра, выходов вариантов и csv chest/krug3/, chest/razbor/. Чисел от руки нет."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chest_doc as CD  # noqa: E402
import chest_doc2 as D2  # noqa: E402
import chest_lib as CL  # noqa: E402

K3 = CL.OUT / "krug3"
CIRCLES = (("круг 1", 1, 24), ("круг 2", 25, 36), ("круг 3", 39, 48))


def krug3_md(reestr=None):
    r = CL.read_reestr() if reestr is None else reestr
    r = r[r["num"] <= 48]                                                                  # круг 4 (№ 49–56) — в CHEST_KRUG4.md; этот текст не меняется
    rk = r[~r["name"].str.endswith("-zap") & (r["num"] > 0)]
    r3 = rk[rk["num"] >= 39].sort_values("num")
    L = ["# CHEST_KRUG3 — круг 3: честный отбор параметров A (S3, S4), Т-003", ""]
    L += ["Статус: **потолок** — выбор лучшего варианта по мере на оцениваемых годах 2022–2025; числа в диссертацию не идут. Правило, цели и сетка круга 3 — "
          "`CHEST_KARTOCHKA.md` (не менялись; круг 3 объявлен 04.12.2026 23:33 до счёта). Только подход A, S3 и S4, дневной ТФ. Параметры года Y — только по барам с датой "
          "< 1 января Y (бар на стыке исключён), ставка в критерии — тоже только даты < 1 января Y; данные позже 27.02.2026 не читались. Варианты 1–36 не "
          "пересчитывались (sha выходов те же), реестр дописан строками № 39–48.", "",
          "**Толкования карточки (отступления нет, но выбор назван).** (1) Избыточный Шарп критерия — формула `stage5c` для одной бумаги (вес 1): total = net + (1−E)⁺·ставка/365·"
          "дни − (E−1)⁺·(ставка+0,02)/365; excess = total − ставка/365·дни; Шарп = mean(excess)·√252 / std(total, ddof = 1); дни — календарные между сессиями окна обучения "
          "(первая строка 1). Ставка — `moex_discovery/data/external/macro/raw/key_rate_cbr.parquet` (путь `sharpe_pech_lib.KR_MACRO`; «macro/key_rate_cbr.parquet» карточки), "
          "обрезана датами < 1 января Y и протянута вперёд на даты торгов. (2) № 39: основной фильтр кода (Шарп > 0, просадка, экспозиция) применяется к избыточному Шарпу как "
          "к ключу критерия. (3) № 40–41: пул кандидатов — как в кругах 1–2 (30 лучших по Шарпу на обучении каждой бумаги, объединение); избыточный Шарп работает при выборе общих "
          "наборов. (4) № 42 — зеркало UST-OB-005 с комиссией 0,40 %; пара — (бумага, календарный год обучения). (5) № 43: ячейка — Шарп бумаги за календарный год обучения (неполные "
          "годы входят, ячейка с < 2 днями пропущена); ранг считается внутри ячейки по всем наборам пула, усредняется по всем ячейкам. (6) № 44, 45: ранг 1 — лучший; медиана и "
          "80-й процентиль (линейная интерполяция) по бумагам, у которых есть окно. (7) № 46: пул — объединение пулов всех 17 бумаг; ранги и средний ранг — внутри группы; "
          "10 наборов у каждой группы и года. (8) № 47: вес дня j окна из T дней = 0,5^((T−1−j)/504) (последний день — 1); взвешенная дисперсия с поправкой V1 − V2/V1 "
          "(при равных весах = ddof 1). (9) № 48: те же ранги, что у OB-040, но первые 100 наборов в голосовании большинства.", ""]
    if not len(r3):
        return "\n".join(L + ["Варианты круга 3 ещё не посчитаны.", ""]) + "\n"
    L += _tables(r3)
    L += _top5(rk)
    L += _best(r, rk)
    L += _diag()
    return "\n".join(L) + "\n"


def _tables(r3):
    L = ["## Таблица 10 вариантов круга 3: показатели (12) и мера", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["мера, %", "планка", "задаёт меру"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"{s}_{k}"], D2.FMT[k]) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["mera_pct"], 1), D2.PL[int(x["planka"])], D2.worst_txt(x)) for _, x in r3.iterrows()]
    L += CD.table(head, rows)
    L += ["", "Цели: S3 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S3'][k]}" for k in CL.IND) + ". S4 " + "; ".join(f"{CD.IND_RU[k]} {CL.PRINTED['S4'][k]}" for k in CL.IND) + ".", ""]
    L += ["## Отклонения от цели, % ((значение − цель) / |цель|), Шарп с фактической ставкой (справочно), время", ""]
    head = ["№", "имя"] + [f"{s} {CD.IND_RU[k]}" for s in CL.STRATS for k in CL.IND] + ["S3 Шарп (факт. ставка)", "S4 Шарп (факт. ставка)", "время, с"]
    rows = [(x["num"], x["name"]) + tuple(CD.f(x[f"dev_{s}_{k}"], 1) for s in CL.STRATS for k in CL.IND)
            + (CD.f(x["S3_sharpe_fact"]), CD.f(x["S4_sharpe_fact"]), CD.f(x["seconds"], 1)) for _, x in r3.iterrows()]
    L += CD.table(head, rows)
    allc = CL.all_cfgs()
    g = {}
    for _, x in r3.iterrows():
        g.setdefault(allc[x["name"]].sel_key(), x["seconds"])
    L += ["", f"Время: стенное время группы вариантов с общим отбором по бумагам, 2 процесса (№ 40, 43–48 делят отбор пула с OB-040; № 41 — свой; № 39 и № 42 — свои); групп {len(g)}, "
          f"сумма {sum(g.values()):.0f} с ({sum(g.values()) / 60:.1f} мин).", ""]
    return L


def _top5(rk):
    t = rk.sort_values(["mera_pct", "num"]).head(5)
    L = ["## Сквозная таблица: лучшие 5 из 48", ""]
    head = ["место", "№", "имя", "круг", "мера, %", "планка", "задаёт меру", "S3 Шарп / доходн. / экспозиция", "S4 Шарп / доходн. / экспозиция"]
    rows = [(i, x["num"], x["name"], _circle(x["num"]), CD.f(x["mera_pct"], 1), D2.PL[int(x["planka"])], D2.worst_txt(x),
             " / ".join(CD.f(x[f"S3_{k}"], D2.FMT[k]) for k in ("sharpe", "ret", "expo")), " / ".join(CD.f(x[f"S4_{k}"], D2.FMT[k]) for k in ("sharpe", "ret", "expo")))
            for i, (_, x) in enumerate(t.iterrows(), 1)]
    return L + CD.table(head, rows) + [""]


def _circle(num):
    return next(n for n, a, b in CIRCLES if a <= num <= b)


def counter(rk):
    """(лучшая мера до круга 3, лучшая мера круга 3, число кругов подряд без улучшения лучшей меры на конец круга 3). Улучшение — строго меньшая мера (> 1e-9)."""
    run, cnt = None, 0
    for _, a, b in CIRCLES:
        m = rk[(rk["num"] >= a) & (rk["num"] <= b)]["mera_pct"]
        if not len(m):
            continue
        best = float(m.min())
        if run is None or best < run - 1e-9:
            if run is not None:
                cnt = 0
            run = best
        else:
            cnt += 1
        last = best
        if a < 39:
            before = run
    return before, last, cnt


def _best(r, rk):
    b = CL.best(rk)
    before, last, cnt = counter(rk)
    zap = r[r["name"].str.endswith("-zap")]
    n_all = len(r)
    allc = CL.all_cfgs()
    L = [f"**Число попыток N = {n_all}**: нумерованные варианты № 1–36 и 39–48 ({int(rk['num'].nunique())} строк реестра) и строки «-zap» круга 1 "
         f"({', '.join(zap['name'])}), которые считаются попытками 37 и 38 (в реестре они остались под номерами 1 и 2, не перенумерованы). Счёт: 24 + 12 + 2 + 10 = 48.", "",
         f"**Лучший из 48: {b['name']} (№ {int(b['num'])}, {_circle(int(b['num']))})**, мера {b['mera_pct']:.1f} %, планка: {D2.PL[int(b['planka'])] if b['planka'] else 'ни одна'}; "
         f"меру задаёт {D2.worst_txt(b)}. Конфигурация: {allc[b['name']].describe()}. Лучшая мера до круга 3: {before:.1f} %; лучшая мера круга 3: {last:.1f} %; "
         f"{'круг 3 улучшил лучшую меру' if last < before - 1e-9 else 'круг 3 не улучшил лучшую меру'}. Остановка: мера ≤ 5 % "
         f"{'достигнута' if b['mera_pct'] <= 5 else 'не достигнута'}; **кругов подряд без улучшения лучшей меры — {cnt}** (круг 1 — первый результат; из трёх нужных для остановки).", ""]
    return L + D2._best17(b["name"])


def _diag():
    p, o = K3 / "pct_top10.csv", K3 / "oracle.csv"
    L = ["## Диагностика к разбору (замечание проверяющего)", ""]
    if not (p.exists() and o.exists()):
        return L + ["Не посчитана (`chest.py --krug3`).", ""]
    pc, orc = pd.read_csv(p), pd.read_csv(o)
    gp = pd.read_csv(CD.RZ / "grid_portfolio.csv")
    L += ["**Метод.** Вся сетка бумаги — как в `CHEST_RAZBOR.md`: сигнал × вся сетка управления риском (S3 — 1408, S4 — 4224 набора), исполнение — первый элемент сетки, позиции "
          "2022–2025. Обучение — с начала данных до 1 января Y (бар на стыке исключён), Шарп после комиссии 0,40 % (критерий R-040 / OB-040). Год Y — Шарп набора за год Y, комиссия 0,05 %. "
          "Процентиль набора = доля наборов сетки той же бумаги с меньшим Шарпом года Y плюс половина равных (0,5 — как медианный набор; отбор без навыка даёт 0,5). "
          "«10 лучших по обучению» — 10 наборов сетки с наибольшим Шарпом обучения этой бумаги; «общие» — 10 наборов сетки с наименьшим средним рангом Шарпа обучения по 17 бумагам "
          "(аналог OB-040 на всей сетке; отличие от OB-040: пул — вся сетка, а не объединение пулов, и нет слоя исполнения). Показано среднее по 10 наборам, затем по парам (бумага, год).", ""]
    a = pc.groupby(["strategy", "variant"])["pct_mean"].agg(["mean", "median", "count"]).reset_index()
    L += ["### Процентиль Шарпа года Y у 10 лучших по обучению наборов: среднее по парам (бумага, год)", ""]
    L += CD.table(["стратегия", "наборы", "среднее по парам", "медиана по парам", "пар"], [(x.strategy, x.variant, CD.f(x["mean"], 3), CD.f(x["median"], 3), int(x["count"])) for _, x in a.iterrows()])
    y = pc.pivot_table(index=["strategy", "variant"], columns="test_year", values="pct_mean", aggfunc="mean")
    L += ["", "По годам Y (среднее по бумагам):", ""]
    L += CD.table(["стратегия", "наборы"] + [str(c) for c in y.columns], [(s, v) + tuple(CD.f(x, 3) for x in row) for (s, v), row in y.iterrows()])
    t = pc.pivot_table(index="ticker", columns=["strategy", "variant"], values="pct_mean", aggfunc="mean")
    cols = list(t.columns)
    L += ["", "По бумагам (среднее по четырём годам):", ""]
    L += CD.table(["бумага"] + [f"{s} {v}" for s, v in cols], [(tk,) + tuple(CD.f(row[c], 3) for c in cols) for tk, row in t.iterrows()])
    L += ["", "### «Оракул сверху» и 75-й процентиль года Y: портфель ALL/EW (17 бумаг, комиссия 0,05 %, ставка диссертации)", "",
          "Оракул — для каждой бумаги и года Y набор с наибольшим Шарпом самого года Y (предел заглядывания; смена набора на стыке лет платит комиссию). 75-й процентиль — набор, чей "
          "Шарп года Y ближе всего к 75-му процентилю сетки этой бумаги в году Y. Для сравнения — сетка без отбора (портфель из набора с одним номером у всех бумаг, `CHEST_RAZBOR.md`, раздел 2) "
          "и лучший вариант из 48.", ""]
    rows = []
    r = CL.read_reestr()
    b = CL.best(r[~r["name"].str.endswith("-zap") & (r["num"] > 0) & (r["num"] <= 48)])
    for s in CL.STRATS:
        for x in orc[orc["strategy"] == s].itertuples():
            rows.append((s, {"oracle": "оракул (лучший по году Y)", "q75": "набор на 75-м процентиле года Y"}[x.variant], CD.f(x.sharpe_excess), CD.f(x.ret, 2), CD.f(x.expo, 1)))
        gm = lambda w: gp[(gp["strategy"] == s) & (gp["what"] == w)].iloc[0]  # noqa: E731
        for lab, w in (("сетка: среднее", "mean"), ("сетка: медиана", "median"), ("сетка: 90-й процентиль", "q90")):
            rows.append((s, lab, CD.f(gm("сетка: sharpe_excess")[w]), CD.f(gm("сетка: ret")[w], 2), "—"))
        rows += [(s, f"лучший из 48 ({b['name']})", CD.f(b[f"{s}_sharpe"]), CD.f(b[f"{s}_ret"], 2), CD.f(b[f"{s}_expo"], 1)),
                 (s, "цель (напечатано)", CD.f(CL.PRINTED[s]["sharpe"]), CD.f(CL.PRINTED[s]["ret"], 2), CD.f(CL.PRINTED[s]["expo"], 1))]
    L += CD.table(["страт.", "что", "Шарп избыточный", "доходность %/год", "экспозиция %"], rows)
    L += ["", "Шарп и доходность оракула и 75-го процентиля — формулы портфеля разбора (`chest_razbor.portfolio`: доходность = среднее дневного net × 252; те же формулы дают "
          "строки «сетка» и контрольные строки базы и do_goda_Y в `CHEST_RAZBOR.md`), поэтому доходность здесь — арифметическая, а в таблице вариантов — по определению "
          "`compute_per_ticker_stats` (среднее по бумагам); прямому сравнению по доходности подлежат строки «сетка» и «оракул» между собой.", ""]
    return L


def write_all():
    (CD.TREND / "CHEST_KRUG3.md").write_text(krug3_md())
    return 0


if __name__ == "__main__":
    rows = pd.DataFrame({"num": [1, 25, 39, 40], "mera_pct": [100.0, 100.0, 90.0, 95.0]})
    assert counter(rows) == (100.0, 90.0, 0)
    assert counter(rows.assign(mera_pct=[100.0, 100.0, 100.0, 105.0])) == (100.0, 100.0, 2)
    print("OK")
