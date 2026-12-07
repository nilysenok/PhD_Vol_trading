"""`python3 -m models_v2.gl3v.lgbm_nhsr [--write | --check]` — таблицы SRAV.md / SRAV*.csv (обучений нет).

--write: сверка М17 рядов с записанными (отказ при расхождении) → запись; повторный запуск подхватывает ряд h1 теста 2019 из `nh/ryady/`.
--check: пересчёт в памяти и сверка с файлами на диске, ширина строк ≤ 60 знаков, М17 = записанным (6 знаков).
"""
from __future__ import annotations

import sys

import pandas as pd

from . import render, run, spec


def _csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.9f")


def write() -> int:
    res = run.build()
    spec.DOC.mkdir(parents=True, exist_ok=True)
    spec.DATA.mkdir(parents=True, exist_ok=True)
    sv = render.csvs(res)["SRAV_SVERKA.csv"]
    (spec.DOC / "SRAV_SVERKA.csv").write_text(_csv_text(sv), encoding="utf-8")
    run.refuse_if_bad(res)
    text = render.md(res)
    if render.width_ok(text) > render.WIDTH:
        raise spec.SravError(f"ширина SRAV.md {render.width_ok(text)} > {render.WIDTH}")
    (spec.DOC / "SRAV.md").write_text(text, encoding="utf-8")
    for name, df in render.csvs(res).items():
        (spec.DOC / name).write_text(_csv_text(df), encoding="utf-8")
    pd.DataFrame(res["files"], columns=["ряд", "путь", "sha256"]).to_csv(spec.DATA / "VHODY.csv", index=False)
    print(f"записаны: SRAV.md (ширина ≤ {render.width_ok(text)}), SRAV.csv {len(res['rows'])} строк, SRAV_GODA.csv, SRAV_SVERKA.csv, VHODY.csv; нет ряда: {res['t19_missing']}")
    return 0


def check() -> int:
    res = run.build()
    run.refuse_if_bad(res)
    text = render.md(res)
    bad = []
    if render.width_ok(text) > render.WIDTH:
        bad.append(f"ширина SRAV.md {render.width_ok(text)}")
    if not (spec.DOC / "SRAV.md").exists() or (spec.DOC / "SRAV.md").read_text(encoding="utf-8") != text:
        bad.append("SRAV.md не равен пересчёту")
    for name, df in render.csvs(res).items():
        if not (spec.DOC / name).exists() or (spec.DOC / name).read_text(encoding="utf-8") != _csv_text(df):
            bad.append(f"{name} не равен пересчёту")
    for b in bad:
        print("НЕТ:", b)
    print(f"{'OK' if not bad else 'ОШИБКА'}: М17 {len(res['sverka'])} рядов равны записанным (≤ 5e-7); ширина ≤ {render.width_ok(text)}; sha проверены до чтения")
    return 1 if bad else 0


def main(argv: list) -> int:
    if "--write" in argv:
        return write()
    if "--check" in argv:
        return check()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
