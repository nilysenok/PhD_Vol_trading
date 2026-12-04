"""Лист Р: запись и проверка файлов разложения. `--write` собирает таблицы из рядов, пишет csv и RAZLOZHENIE_H5.md (md — из прочитанных csv);
`--check` пересобирает всё в памяти, сверяет с файлами и НИЧЕГО не пишет (№ 123); код возврата 1 при расхождении.

Запуск: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.xgbfix.razl_run --write|--check
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from . import razl_build as B, razl_doc as DOC, razl_sha as SHA

OUT = Path(__file__).resolve().parents[3] / "docs/plany/xgb/razl"
FILES = {"UZLY": "RAZL_UZLY.csv", "M17": "RAZL_M17.csv", "VKLAD": "RAZL_VKLAD.csv", "VOSPR": "RAZL_VOSPR.csv", "CEL": "RAZL_CEL.csv", "ZAPIS": "RAZL_ZAPIS.csv",
         "ZERNA": "RAZL_ZERNA.csv", "SPRAV": "RAZL_SPRAV.csv", "SHAG1": "RAZL_SHAG1.csv", "ZAGLYAD": "RAZL_ZAGLYAD.csv", "VHODY": "VHODY_SHA.csv"}  # три последних — дополнение 04.12 (круг 2)
MD = "RAZLOZHENIE_H5.md"


def read_all(out: Path) -> dict:
    return {k: pd.read_csv(out / f, encoding="utf-8", dtype={"входов": str}) for k, f in FILES.items()}


def unreproduced(T: dict) -> list:
    """Записанные числа, которые не воспроизвелись (`сошлось` = «нет»): запись файлов с таким расхождением запрещена (дополнение 04.12, круг 2)."""
    v = T["VOSPR"]
    return [f"{r['ряд']} / {r['вариант']} / {r['окно']} / {r['метрика']}: записано {r['записано']:.6f}, пересчитано {r['пересчитано']:.6f} ({r['источник записи']})" for _, r in v[v["сошлось"] == "нет"].iterrows()]


def write(out: Path = OUT) -> dict:
    T = B.build()
    bad = unreproduced(T)
    if bad:  # отказ до создания каталога и записи любого файла
        raise SystemExit("ОТКАЗ без записи: записанное число не воспроизвелось из рядов:\n" + "\n".join(bad))
    out.mkdir(parents=True, exist_ok=True)
    for k, f in FILES.items():
        T[k].to_csv(out / f, index=False, encoding="utf-8")
    (out / MD).write_text(DOC.build_md(read_all(out)) + "\n", encoding="utf-8")
    return T


def check(out: Path = OUT) -> list:
    """Расхождения файлов с пересборкой (пусто — совпало). Файлов не пишет."""
    T, bad = B.build(), []
    if (out / FILES["VHODY"]).exists():
        bad += SHA.changed(pd.read_csv(out / FILES["VHODY"], encoding="utf-8"), T["VHODY"])  # изменившийся вход называется по имени
    for k, f in FILES.items():
        p = out / f
        if not p.exists():
            bad.append(f"нет файла {f}")
            continue
        old = pd.read_csv(p, encoding="utf-8", dtype={"входов": str})
        new = pd.read_csv(pd.io.common.StringIO(T[k].to_csv(index=False)), dtype={"входов": str})  # как после записи и чтения csv
        if not B.tables_equal(old, new):
            bad.append(f"{f}: расходится с пересборкой из рядов")
    md = out / MD
    if not md.exists():
        bad.append(f"нет файла {MD}")
    elif not bad:
        if md.read_text(encoding="utf-8") != DOC.build_md(read_all(out)) + "\n":
            bad.append(f"{MD}: не равен сборке из csv")
    return bad


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("использование: razl_run --write | --check")  # неизвестный флаг — отказ без записи
        return 2
    if argv[0] == "--check":
        bad = check()
        print("РАЗЛОЖЕНИЕ: файлы совпадают с пересборкой" if not bad else "РАЗЛОЖЕНИЕ: РАСХОЖДЕНИЯ\n" + "\n".join(bad))
        return 1 if bad else 0
    T = write()
    print(f"записано: {', '.join(FILES.values())}, {MD}; узлы с рядами: {T['present']}; общих строк по окнам: {T['n_common']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
