"""Отчёт и проверка дневного GJR (Ж-312 Р2-M7): таблицы М17 / D1 против основной строки и HAR-J К0, DM — только чтение сохранённых рядов.

python3 -m models_v2.gl3v.m7z.gjr_daily --write        # GJR_DAILY_REPORT.md, GJR_DAILY_ALL.csv, GJR_DAILY_DM.csv, GJR_DAILY_TICK.csv
python3 -m models_v2.gl3v.m7z.gjr_daily --check        # пересобирает из рядов и сверяет с файлами; sha рядов — с GJRD_FREEZE.json; params_sha — с реестром; ничего не пишет
python3 -m models_v2.gl3v.m7z.gjr_daily --freeze REF   # записывает GJRD_FREEZE.json (коммит REF, sha кода и рядов); существующий файл не перезаписывается
Красный `--check` — только расхождение рядов или чисел, пересчитанных из рядов, и params_sha реестра; изменённый код — предупреждение (толкование (14)).
Любой другой аргумент и запуск без аргумента — отказ (rc 2), ничего не пишется.
"""
from __future__ import annotations

import sys

from models_v2.gl3v.common import reestr

from . import frz
from . import gjrd_run as DR
from . import gjrd_tab as T
from ..m7 import spec

DOC = DR.DOC
FREEZE = DOC / "GJRD_FREEZE.json"
OUTS = ("GJR_DAILY_REPORT.md", "GJR_DAILY_ALL.csv", "GJR_DAILY_TICK.csv", "GJR_DAILY_DM.csv")


def outputs(res: dict) -> dict:
    csv = {"GJR_DAILY_ALL.csv": res["all"], "GJR_DAILY_TICK.csv": res["tick"], "GJR_DAILY_DM.csv": res["dm"]}
    out = {k: v.to_csv(index=False, float_format="%.12g") for k, v in csv.items()}
    out["GJR_DAILY_REPORT.md"] = T.render(res)
    return out


def series_now() -> dict:
    return {f.name: DR.R.file_sha(f) for f in sorted(spec.OUT.glob("M7-GJRD-*"))}


def inputs_now() -> dict:
    """Входы отчёта вне ряда: основная строка GJR и HAR-J К0 (их менять — дело владельцев; здесь — только предупреждение)."""
    files = sorted(spec.OUT.glob("M7-GJRZ-*_h*.parquet")) + [T.K0.parent / T.K0.name.format(h=h) for h in spec.HORIZONS]
    return {frz.rel(f): DR.R.file_sha(f) for f in files}


def registry_problems() -> tuple:
    """`params_sha` строк `M7z.GJRD.*` = текущему (карточка не правилась после регистрации) — красное; `code_sha` — предупреждение."""
    red, warn, rows = [], [], reestr.read()
    for scope, sid in DR.IDS.items():
        reg = [r for r in rows if r["kind"] == "reg" and r["id"] == sid]
        if {r["h"] for r in reg} != {str(h) for h in spec.HORIZONS}:
            red.append(f"{sid}: нет регистрации на все h")
        if any(r["params_sha"] != DR.params_sha(scope) for r in reg):
            red.append(f"{sid}: params_sha реестра != текущему (карточка GJR_DAILY.md правилась после регистрации)")
        if any(r["code_sha"] != DR.calc_sha() for r in reg):
            warn.append(f"{sid}: code_sha реестра != sha кода счёта сейчас (код счёта или общий код изменён после регистрации)")
    return red, warn


def cmd_write() -> int:
    for k, v in outputs(T.build()).items():
        (DOC / k).write_text(v, encoding="utf-8")
    print("записано:", ", ".join(OUTS))
    return 0


def cmd_check() -> int:
    bad = [f"{k}: не совпал с пересборкой из рядов" for k, v in outputs(T.build()).items() if not (DOC / k).exists() or (DOC / k).read_text(encoding="utf-8") != v]
    fz = frz.load(FREEZE)
    red, warn = frz.verify(fz, series_now(), inputs_now()) if fz else (["нет GJRD_FREEZE.json"], [])
    rr, rw = registry_problems()
    return frz.report(bad + red + rr, warn + rw, "OK: отчёт совпал с пересборкой, ряды заморожены, params_sha реестра совпал")


def cmd_freeze(ref: str) -> int:
    import arch
    import numpy
    code = DR.R.closure([DR.HERE.parent / n for n in DR.CALC_FILES] + [DR.HERE.parent / "gjrd_tab.py", DR.Path(__file__)])
    extra = {"calc_sha": DR.calc_sha(), "card_sha": DR.R.file_sha(DR.CARD), "arch": arch.__version__, "numpy": numpy.__version__, "ids": sorted(DR.IDS.values())}
    frz.write(FREEZE, frz.build(ref, code, series_now(), inputs_now(), extra))
    print("записано:", FREEZE.name)
    return 0


def main(argv: list) -> int:
    if argv == ["--write"]:
        return cmd_write()
    if argv == ["--check"]:
        return cmd_check()
    if len(argv) == 2 and argv[0] == "--freeze":
        return cmd_freeze(argv[1])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
