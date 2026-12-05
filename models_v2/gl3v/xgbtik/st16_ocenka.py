"""Dev-оценка ступеней круга 7, лист Л2 (образец — `st14_ocenka`):

  python3 -m models_v2.gl3v.xgbtik.st16_ocenka [--stupen T19p,T19s,...]

Окно dev — как у `ocenka.DEV`: даты прогноза 2017–2021, дата цели t⁺ ≤ 31.12.2021 (фильтр parquet при чтении; ячейки якорей ≥ 2022 не открываются; годовая строка 2019 не выдаётся).
Формы — одиннадцать, столбцы f_<форма> ячейки (`st16_cell`); метрики — М17, М16 без IRAO, D1 (функции проекта `common/{m17,evalq}`). Пишет `docs/plany/xgb/tik/krug_7/OCENKA_dev_L2.csv`
(ступень, h, форма, метрика, значение; ступени и справки). Форма T2v есть только там, где у источника есть остатки.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

import pandas as pd

from models_v2.gl3v.common import data, evalq, m17

from . import ocenka, st9_ocenka, st14_forms, store, st16_stages as S
from .consts import CELLS, DOC

OUT = DOC / "krug_7" / "OCENKA_dev_L2.csv"
DEV = ocenka.DEV


def read_dev(stage: str, root=CELLS) -> pd.DataFrame | None:
    """Строки ячеек ступени за якоря 2017–2021 с t⁺ ≤ 31.12.2021 (фильтр при чтении); None — ячейки не готовы."""
    flt, parts = [("tdate", "<=", DEV["tmax"])], []
    for y in DEV["years"]:
        for t in data.TICKERS:
            pq, js = store.paths(stage, t, S.H, y, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(pd.read_parquet(pq, filters=flt))
    return pd.concat(parts, ignore_index=True)


def metrics(rows: pd.DataFrame, forms: list) -> list:
    """(форма, метрика, значение): М17, М16 без IRAO, D1 по формам, у которых в ячейках есть столбец."""
    names = [f for f in forms if f"f_{f}" in rows and rows[f"f_{f}"].notna().all()]
    fr = {n: pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": rows[f"f_{n}"]}) for n in names}
    L = evalq.align(fr)
    years = list(DEV["years"])
    T = m17.per_ticker(L, names, years)
    out = [(f, "M17", float(v)) for f, v in m17.m17(T).items()]
    out += [(f, "M16_bez_IRAO", float(T.drop(index="IRAO")[f].mean())) for f in names]
    out += [(f, "D1", float(v)) for f, v in evalq.d1(L, names, years).items()]
    return out


def evaluate(stages: list, forms: list, root=CELLS) -> list:
    res = []
    for st in stages:
        rows = read_dev(st, root)
        if rows is None:
            print(f"{st}: ячейки не готовы, пропуск")
            continue
        res += [(st, S.H) + r for r in metrics(rows, forms)]
    return res


def source_rows(root=CELLS) -> list:
    """Строки источников (T12_18gp12, T18gp_0) h22 теми же функциями dev-оценки (`st9_ocenka.evaluate`, окно dev) — для сравнения «до слоя» в том же файле."""
    keep = ("M17", "M16_bez_IRAO", "D1")
    return [r for r in st9_ocenka.evaluate([S.SRC, S.SRC0], root) if r[1] == S.H and r[3] in keep]


def main(argv=None) -> None:
    S.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    res = evaluate(a.stupen.split(",") if a.stupen else list(S.ORDER), list(ocenka.FORMS))
    if not a.stupen:
        res += source_rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "metrika", "znachenie"])
        w.writerows(res)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(res)} строк в {OUT}")
    for st, h, form, met, v in res:
        if met == "M17":
            print(f"{st:8s} h{h:<2d} {form:6s} {met:5s} {v:.4f}")


if __name__ == "__main__":
    main()
