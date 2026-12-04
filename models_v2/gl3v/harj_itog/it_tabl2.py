"""HARJ-ITOG: таблицы пунктов 3, 4, 5 (тест 2019 отдельным прогоном, фильтр, устойчивость)."""
from __future__ import annotations

import pandas as pd

from . import it_filtr as F, it_metr as M, it_spec as S, it_t2019 as T, it_ustojch as U

SPECS = {"sel": S.SELECTED, "f26": S.FORMULA26}
REL_TOL = 0.01  # гипотеза до счёта: отличие М17 2019 от общего ряда не более 1 %


def t2019(p: pd.DataFrame, Z: dict) -> tuple:
    """(таблица, {(имя, h): {test, val}}, таблица разности обучающих выборок, {(имя, h): кадр отдельного прогона}). Строки готовых версий — только срез 2019 года их рядов full."""
    rows, res, diffs, frames = [], {}, [], {}
    for name in ("sel", "f26", "ex"):
        for h in S.HORIZONS:
            com = M.m17_of(Z[(name, h, "full")], "full", years=[S.TEST_YEAR])
            com18 = M.m17_of(Z[(name, h, "full")], "full", years=[S.VAL_YEAR])
            r = {"версия": {"sel": "выбранная", "f26": "формула 2.6 по тикерам", "ex": "точная версия"}[name], "h": h, "цель_2019": S.GOAL_2019[h], "коридор_2019": "{:.3f}–{:.3f}".format(*S.CORRIDOR_2019[h]),
                 "М17_2019_общий_ряд_справочно": com, "общий_ряд_в_коридоре": S.in_corridor(com, h, True), "М17_2018_общий_ряд": com18}
            if name in SPECS:
                fr, info = T.run(p, SPECS[name], h)
                frames[(name, h)] = fr
                tst, val = M.m17_of(fr, years=[S.TEST_YEAR]), M.m17_of(fr, years=[S.VAL_YEAR])
                res[(name, h)] = {"test": tst, "val": val}
                d = T.train_difference(p, SPECS[name], h).assign(версия=r["версия"], h=h)
                diffs.append(d)
                rel = 100.0 * (tst / com - 1.0)
                r.update({"М17_2019_отдельный_прогон": tst, "отдельный_в_коридоре": S.in_corridor(tst, h, True), "отклонение_от_цели_%": 100.0 * (tst / S.GOAL_2019[h] - 1.0),
                          "М17_2018_валидация_отдельный": val, "разность_с_общим_рядом_%": rel, "гипотеза_в_пределах_1%": bool(abs(rel) <= 100 * REL_TOL),
                          "обучение_до": info["_train"]["max_date"], "цель_обучения_до": info["_train"]["max_tp"]})
            rows.append(r)
    return pd.DataFrame(rows), res, pd.concat(diffs, ignore_index=True), frames


def t2019_summary(diff: pd.DataFrame) -> pd.DataFrame:
    """Среднее по 17 бумагам: пар в общем ряду и в отдельном прогоне, и чем они различаются."""
    cols = ["общий", "отдельный", "только_в_общем_цель_2018", "только_в_общем_дата_до_2014", "отдельный_не_входит_в_общий"]
    return diff.groupby(["версия", "h"], sort=False)[cols].mean().reset_index()


def filtr(p_full: pd.DataFrame, p_dev: pd.DataFrame) -> dict:
    """Пункт 4 для выбранной: {'m17': таблица, 'zameny': таблица, 'goda': таблица, 'top': строки, 'yhat0': число строк ŷ ≤ 0}."""
    m, z, g, top, y0 = [], [], [], [], []
    for h in S.HORIZONS:
        raw = {"dev": F.raw_forecast(p_dev, S.SELECTED, h, "dev"), "full": F.raw_forecast(p_full, S.SELECTED, h, "full")}
        for w, d in raw.items():
            v = F.m17s(d, w)
            m.append({"h": h, "окно": w, "М17_с_фильтром": v["с"], "М17_без_фильтра_А_ŷ≤0_среднее": v["А"], "М17_без_фильтра_Б_без_замен": v["Б"], "замен": int(d["repl"].sum()), "строк_ŷ≤0": int((d["cat"] == F.CATS[3]).sum()),
                      "строк_не_конечных": int((d["cat"] == F.CATS[4]).sum())})
        c = F.counts(raw["full"]).reset_index().rename(columns={"date": "год"})
        z.append(c.assign(h=h))
        vs = {k: M.year_rows(v, h) for k, v in F.variants(raw["full"]).items()}
        for i, y in enumerate(S.YEARS):
            g.append({"h": h, "год": y, **{f"М17_года_{k}": vs[k]["по_бумагам_М17_года"].iloc[i] for k in vs}, **{f"пул_года_{k}": vs[k]["по_годам_пул_года"].iloc[i] for k in vs}})
        if h == 22:
            top = [F.worst_rows(raw["full"], v) for v in ("Б", "А")]
    return {"m17": pd.DataFrame(m), "zameny": pd.concat(z, ignore_index=True), "goda": pd.DataFrame(g), "top": pd.concat(top, ignore_index=True)}


def ustojch(Z: dict) -> dict:
    """Пункт 5 для выбранной: бутстрап, «без года», «без бумаги» по трём горизонтам."""
    b, wy, wt = [], [], []
    for h in S.HORIZONS:
        fr = Z[("sel", h, "full")]
        L = M.loss_table(fr)
        b.append({**U.boot_summary(U.boot_values(L), M.m17_of(fr), h)})
        y, t = U.jackknife(L, h)
        wy.append(y.assign(выходов_из_коридора=y.attrs["выходов"]))
        wt.append(t.assign(выходов_из_коридора=t.attrs["выходов"]))
    return {"boot": pd.DataFrame(b), "year": pd.concat(wy, ignore_index=True), "ticker": pd.concat(wt, ignore_index=True)}
