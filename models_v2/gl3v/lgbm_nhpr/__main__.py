"""`python3 -m models_v2.gl3v.lgbm_nhpr --write | --check`: материалы приложения из готовых рядов (обучений нет).

--write: считает, сверяет числа с записанными (отказ до записи), пишет `.md` и `.csv` в `docs/plany/lgbm/nh/prilozhenie/` и README.
--check: пересчитывает и сверяет с записанными числами и с файлами на диске (`.md` и `.csv` без README).
"""
from __future__ import annotations

import sys

import pandas as pd

from . import data, popytki, readme, render, render_pop, spec, tables


def build() -> dict:
    """имя файла -> текст (md) или DataFrame (csv); числа сверены с записанными до сборки."""
    M = data.load()
    g, b, d = tables.godam(M), tables.bumagam(M), tables.dva(M)
    tables.refuse_if_bad(d, M)
    V, L, O, R = popytki.vorota(), popytki.locks(), popytki.openings(), popytki.repeats()
    F, T, S, C = popytki.full_table(V, L), popytki.test_table(L, O), popytki.steps(), popytki.counts()
    nums = render_pop.full_numbers(M)
    if nums["S0-1.CLEAN.h22"] != "0,903371":
        raise ValueError(f"S0 full: {nums['S0-1.CLEAN.h22']} ≠ 0,903371")
    F = F.assign(m17_A=F["version"].map(nums))
    return {"PO_GODAM.md": render.godam_md(g), "PO_GODAM.csv": g, "PO_BUMAGAM.md": render.bumagam_md(b), "PO_BUMAGAM.csv": b,
            "DVA_PERIODA_DVA_CHTENIYA.md": render.dva_md(d), "DVA_PERIODA_DVA_CHTENIYA.csv": d,
            "POPYTKI.md": render_pop.popytki_md(V, L, O, R, F, T, S, C, nums, popytki.EXPECT),
            "POPYTKI_OTKRYTIYA_FULL.csv": F, "POPYTKI_OTKRYTIYA_TEST2019.csv": T, "POPYTKI_ZAMKI.csv": L, "POPYTKI_VOROTA.csv": V, "POPYTKI_STUPENI.csv": S, "POPYTKI_POVTORY.csv": R}


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def write() -> None:
    spec.DOC.mkdir(parents=True, exist_ok=True)
    for name, x in build().items():
        (spec.DOC / name).write_text(x if isinstance(x, str) else _csv(x), encoding="utf-8")
    (spec.DOC / "README.md").write_text(readme.text(), encoding="utf-8")
    print("записано:", spec.DOC)


def check() -> None:
    bad = []
    for name, x in build().items():
        p = spec.DOC / name
        if not p.exists() or p.read_text(encoding="utf-8") != (x if isinstance(x, str) else _csv(x)):
            bad.append(name)
    if bad:
        raise SystemExit("файлы не равны пересчёту: " + ", ".join(bad))
    print("ок: числа равны записанным (шесть знаков); файлы равны пересчёту")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
    elif "--check" in sys.argv:
        check()
    else:
        raise SystemExit(__doc__)
