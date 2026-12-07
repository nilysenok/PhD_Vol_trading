"""dev-оценка ступеней К9-Л2: окно dev — даты прогноза 2017–2021, цель ≤ 31.12.2021 (файлы якорей ≥ 2022 не открываются; фильтр parquet по дате цели).

  python3 -m models_v2.gl3v.xgbtik.st29_ocenka [--stupen A,B]

Пишет `docs/plany/xgb/tik/krug_9/OCENKA_dev_L2.csv` (ступень, h, форма, М17 dev, источник). У ступеней со связью c и у T26s_0 — одиннадцать форм (штатная `st9_ocenka.evaluate`); у q — одна форма G0
(`st29_forms`; М17 по определению проекта: `common.m17`). Рядом: HAR-J K14 (форма exp), dev круга 8 на опоре k (из `krug_8/OCENKA_dev_L3.csv`) и прообразы на старой опоре (`st27_ocenka.old_rows`).
Ступень без готовых ячеек пропускается с сообщением. Ничего позже 2021 не считается и не печатается.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from models_v2.gl3v.common import evalq, m17

from . import ocenka, st9_ocenka, st14_forms, st29_forms as F, st29_stages as S
from .consts import CELLS, DOC
from .st27_ocenka import OLD, harj_rows, old_rows

OUT = DOC / "krug_9" / "OCENKA_dev_L2.csv"
K8 = DOC / "krug_8" / "OCENKA_dev_L3.csv"


def q_dev(stage: str, root=CELLS) -> list:
    """(ступень, h, "G0", М17 dev, источник) по готовым ячейкам ступени со связью q; неготовое h — пропуск с сообщением."""
    out = []
    for h in S.ST29[stage]["hs"]:
        rows = ocenka.read_stage(stage, h, ocenka.DEV["years"], ocenka.DEV["tmax"], root, strict=False)
        if rows is None:
            print(f"{stage} h{h}: ячейки не готовы, пропуск")
            continue
        L = evalq.align(F.form_frames(stage, rows))
        out.append((stage, h, F.G0, float(m17.m17(m17.per_ticker(L, [F.G0], list(ocenka.DEV["years"])))[F.G0]), "К9-Л2"))
    return out


def stage_rows(stages: list) -> list:
    out = []
    for st in stages:
        if S.ST29[st]["z"] == "q":
            out += q_dev(st)
        else:
            out += [(s, h, form, v, "К9-Л2") for s, h, form, met, v in st9_ocenka.evaluate([st]) if met == "M17"]
    return out


def k8_rows() -> list:
    """Строки круга 8 на опоре k (T25k*, T12_25k*; без kp) из его файла оценки."""
    with open(K8, newline="") as f:
        return [(r["stupen"] + "_K8", int(r["h"]), r["forma"], float(r["M17_dev"]), "krug_8/OCENKA_dev_L3.csv") for r in csv.DictReader(f)
                if r["stupen"].startswith(("T25k", "T12_25k")) and not r["stupen"].startswith(("T25kp", "T12_25kp")) and r["istochnik"] == "К8-Л3"]


def main(argv=None) -> None:
    S.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    names = a.stupen.split(",") if a.stupen else list(S.ST29)
    rows = stage_rows(names) + harj_rows() + k8_rows() + [r for st, p in OLD.items() for r in old_rows(st, p)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "M17_dev", "istochnik"])
        w.writerows((st, h, form, f"{v:.6f}", src) for st, h, form, v, src in rows)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(rows)} строк в {OUT}")
    best: dict = {}
    for st, h, form, v, *_ in rows:
        if (st, h) not in best or v < best[(st, h)][1]:
            best[(st, h)] = (form, v)
    for (st, h), (form, v) in sorted(best.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"{st:22s} h{h:<2d} {form:6s} {v:.4f}")


if __name__ == "__main__":
    main()
