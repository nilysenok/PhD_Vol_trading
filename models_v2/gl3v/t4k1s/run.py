"""Р8d-K1S: запуск счёта K1s. `python3 -W ignore -m models_v2.gl3v.t4k1s.run --dev` (все h) или `--full` (только принятые на dev по R1; повторного выбора по full нет).

Сторож: все 30 пар dev зарегистрированы до счёта (`reg`); отказ — до первой записи. Full: пары `T4K1SH{h}.K1.full` и `T4K1SH{h}.X.<сильнейшая точная, выбрана на dev>.full` (scope full) регистрируются при запуске full, до расчёта full,
только для h, принятых R1 на dev; N dev они не меняют. Неизвестный флаг — отказ без записи. Прежние ряды K1 (`T4K1H*`) не пишутся."""
from __future__ import annotations

import sys

import numpy as np

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import inp
from models_v2.gl3v.t4k1s import calc as CA, dec, io as IO, ladder as LD, reg as RG

FLAGS = {"--dev", "--full"}


class Refusal(Exception):
    pass


def guard(path=reestr.REESTR) -> None:
    got = RG.own_pairs(path)
    want = {(i, str(h)) for i, h in LD.all_registered()}
    if got != want:
        raise Refusal(f"регистрация K1s не полна: нет {sorted(want - got)[:3]}, лишнее {sorted(got - want)[:3]}")


def accepted(h: int) -> bool:
    u = IO.load_dev(h)
    return dec.r1(h, u["key"], u["ser"], int((u["g2"]["K1"] > 0).sum()))["pass_card"]


def strongest_dev(h: int) -> str:
    """Сильнейшая точная самостоятельная по М17 dev (без K1s), выбор — только по dev."""
    u = IO.load_dev(h)
    return min(u["refs"], key=lambda n: inp.seed_m17(u["key"], [np.exp(f) for f in u["refs"][n]["lnf0"]]))


def full_ids(h: int, name: str) -> list:
    return [f"{LD.PREFIX[h]}K1.full", f"{LD.PREFIX[h]}X.{name}.full"]


def run_dev(hs=LD.HS, path=reestr.REESTR) -> dict:
    guard(path)
    out = {}
    for h in hs:
        u = CA.compute(h, "dev")
        IO.write_dev(u)
        IO.record_all(u, path)
        out[h] = u
    return out


def run_full(path=reestr.REESTR) -> dict:
    guard(path)
    todo = {}
    for h in LD.HS:
        if accepted(h):
            todo[h] = strongest_dev(h)
        else:
            print(f"h{h}: не принято R1 на dev — full не считается")
    done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["scope"] == "full" and r["id"].startswith(RG.PREFIX)}
    for h, name in todo.items():                                    # все отказы и вся регистрация — до расчёта full
        if any((i, str(h)) in done for i in full_ids(h, name)):
            raise Refusal(f"h{h}: full уже зарегистрирован")
    sc, sp = RG.code_sha(), RG.params_sha()
    for h, name in todo.items():
        for i in full_ids(h, name):
            reestr.register(i, "T4", "K1S", "full", sc, sp, f"S-K1s (замена K1, (133)) h{h}, full 2017-2025, просмотр: ступень принята R1 на dev; повторного выбора по full нет; {LD.DISCLOSE}", path, h=h)
    out = {}
    for h, name in todo.items():
        u = CA.compute_full(h, name)
        IO.write_full(u)
        IO.record_full(u, path)
        out[h] = u
    return out


def main(a: list):
    if len(a) != 1 or a[0] not in FLAGS:
        raise SystemExit(f"нужен ровно один из {sorted(FLAGS)}; иное — отказ без записи")
    return run_dev() if a[0] == "--dev" else run_full()


if __name__ == "__main__":
    main(sys.argv[1:])
