"""`--check-known`: известный ответ на синтетическом корне (`known_root`) и пойманные подмены файлов."""

from __future__ import annotations

import csv
import hashlib
import io
import tempfile
from pathlib import Path

from . import build, known_root

# (модель, h) -> столбец -> ожидаемая ячейка таблицы 1 (числа заданы в known_root вручную)
EXPECT_T1 = {
    ("HAR-J", "1"): {"Диссертация": "0,31 (full D1, табл. 3.7; печать воспроизведена)", "Текущая М17": "0,3200 (HJ-S; KL1; без КЛ 0,4100)",
                     "Лучшая версия": "HJ-EX: 0,3100 (KL1, входов 25)", "Простая версия": "HJ-S: 0,3200 (KL1, входов 5)", "Цель": "0,480",
                     "Статус": "статус HAR-J 1"},
    ("XGBoost", "1"): {"Простая версия": "— (не принята: XG-REJ: 0,3400 (KL1, входов 8))"},
    ("LSTM", "5"): {"Текущая М17": "без КЛ 0,9000; с KL1 0,5500", "Цель": "—", "Статус": "фиксация (статус LSTM 5)"},
    ("Гибрид", "1"): {"Текущая М17": "0,3606 (T4C8H1.F; HH½)", "Лучшая версия": "T4C8H1.F: HH½: D1 над B0", "Статус": "статус Гибрид 1"},
    ("Гибрид", "5"): {"Текущая М17": "0,6168 (T4C8H5.F; P5½)", "Лучшая версия": "T4C8H5.F: P5½: ANC (ядро)"},
    ("Гибрид", "22"): {"Текущая М17": "0,9433 (T4C8H22.F; M22)", "Лучшая версия": "T4C8H22.F: M22: калибровка", "Статус": "статус Гибрид 22"},
}
EXPECT_HARJ = {  # (версия, h) -> (скачки, признаков, параметров)
    ("OLD-RV", "1"): ("нет (HAR-RV)", "3", "4"), ("HJ-S", "1"): ("да", "4", "5"), ("HJ-EX", "5"): ("да", "8", "25")}
EXPECT_ABL = {("Ad (S3)", "1"): ("без дневного члена d", "3,00"), ("C1 (S4)", "5"): ("без КЛ h5", "5,00")}


def read(text: str) -> tuple:
    r = list(csv.reader(io.StringIO(text)))
    return r[0], r[1:]


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode() + p.read_bytes())
    return h.hexdigest()


def check_answers(outs: dict) -> list:
    """Сверка выходов с известным ответом: список расхождений (пуст — ответ верный)."""
    bad = []
    cols, rows = read(outs["OTD_T1.csv"])
    if len(rows) != 21:
        bad.append(f"T1: строк {len(rows)}, нужно 21")
    for (m, h), want in EXPECT_T1.items():
        r = next((x for x in rows if x[0] == m and x[1] == h), None)
        if r is None:
            bad.append(f"T1: нет строки {m} h={h}")
            continue
        bad += [f"T1 {m} h={h} «{c}»: {r[cols.index(c)]!r} != {v!r}" for c, v in want.items() if r[cols.index(c)] != v]
    cols, rows = read(outs["OTD_HARJ.csv"])
    for (v, h), (jump, f, p) in EXPECT_HARJ.items():
        r = next((x for x in rows if x[1] == v and x[2] == h), None)
        got = (r[cols.index("Компонента скачков")], r[cols.index("Признаков")], r[cols.index("Параметров модели (без слоя КЛ)")]) if r else None
        if got != (jump, f, p):
            bad.append(f"HARJ {v} h={h}: {got} != {(jump, f, p)}")
    for (v, h), (what, loss) in EXPECT_ABL.items():
        r = next((x for x in rows if x[1] == v and x[2] == h), None)
        if r is None or (r[cols.index("Что убрано")], r[cols.index("Потеря на dev, %")]) != (what, loss):
            bad.append(f"HARJ абляция {v} h={h}: {r}")
    _, rows = read(outs["OTD_HYB.csv"])
    got = {(r[0], r[1], r[2]): r[3] for r in rows}
    for k, v in {("(б) ANC и LIN", "ANC | 5", "Δ full, % (плюс — лучше)"): "-0,988",
                 ("(б) ANC и LIN", "LIN | 1", "М17 full ступени"): "не считалось (ступень не принята, full — только принятое на dev)",
                 ("(б) ANC и LIN", "ANC | 5", "Доля отказов θ = 0"): "25,0 % (47 активных месяцев из 60)",
                 ("(а) циклы", "C1 | 1 | C", "F dev после"): "0,2300", ("(а) циклы", "C7 | 1 | О", "Что принято"): "ничего",
                 ("(а) циклы", "C8 | 5 | О", "Что принято"): "P5½", ("(а) циклы", "C8 | 5 | О", "F dev после"): "0,3600",
                 ("(а) циклы", "C8 | 22 | О", "F dev до"): "0,5265",
                 ("(г1) перенос в C7", "V7 (cfg8) | якорь w·ℓ (REK1 1.5)", "Статус переноса"): "перенесён в C7",
                 ("(г1) перенос в C7", "X1 | доверие (REK1 2)", "Статус переноса"): "не перенесён",
                 ("(г2) карта SBER", "K02", "Перенос и проверка"): "не перенесён"}.items():
        if got.get(k) != v:
            bad.append(f"HYB {k}: {got.get(k)!r} != {v!r}")
    return bad


def run() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        known_root.make(root)
        bad = check_answers(build.outputs(root))
        if bad:
            print("ОТКАЗ: известный ответ не сошёлся: " + "; ".join(bad))
            return 1
        if build.cmd_write(root) or build.cmd_check(root):
            print("ОТКАЗ: запись или сверка на синтетике")
            return 1
        out = root / build.OUT_REL
        before = tree_hash(root)
        build.cmd_check(root)
        if tree_hash(root) != before:
            print("ОТКАЗ: --check изменил файлы")
            return 1
        caught = 0
        for name, old, new in (("OTD_T1.csv", "0,3100", "0,3101"), ("OTD_T1.md", "T4C8H5.F", "T4C7H5.F"),
                               ("OTD_HARJ.csv", "нет (HAR-RV)", "да")):
            p = out / name
            orig = p.read_text(encoding="utf-8")
            if old not in orig:
                print(f"ОТКАЗ: в {name} нет {old!r}")
                return 1
            p.write_text(orig.replace(old, new, 1), encoding="utf-8")
            caught += build.cmd_check(root) == 1
            p.write_text(orig, encoding="utf-8")
        if caught != 3 or build.cmd_check(root) != 0:
            print(f"ОТКАЗ: подмен поймано {caught} из 3")
            return 1
    print("известный ответ ок: таблицы 1–3 на синтетике, подмен файлов поймано 3 из 3, --check не пишет")
    return 0
