"""Р5-T4C6R: ворота старта, счёт dev и full цикла 6 (шкала О). CLI (из корня, 1 поток):

  python3 -W ignore -m models_v2.gl3v.t4c6.run gate <h>      ворота dev (ничего не считает и не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c6.run unit <h>      счёт dev: ворота → лестница R1 (p = 0,10) → F, к1, к2, абляции -> `T4C6H<h>.unit_h<h>_O.pkl` → результаты в реестр
  python3 -W ignore -m models_v2.gl3v.t4c6.run record <h>    дописать в реестр результаты dev из готового файла (уже записанные пары пропускаются)
  python3 -W ignore -m models_v2.gl3v.t4c6.run full <h>      счёт full принятого (цепочка — из единицы dev; пары `reg full` зарегистрированы до расчёта) -> `T4C6H<h>.full_h<h>_O.pkl`

Ворота: файлы B0 цикла 5 есть; все пары h зарегистрированы; `params_sha` и `code_sha` совпали с регистрацией (код счёта — модули `run_*`, не этот файл). FIX в воротах не участвует (переиздаётся параллельно).
Запускать через журнал: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task T4C6-h<h>-dev ... -- python3 -W ignore -m models_v2.gl3v.t4c6.run unit <h>`. Неизвестный аргумент — отказ.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c6 import ladder as LD, reg, run_full as RF, run_in as RI, run_steps as ST, run_unit as RU

OUT = RI.OUT


def unit_path(h: int) -> Path:
    return OUT / f"T4C6H{h}.unit_h{h}_O.pkl"


def full_path(h: int) -> Path:
    return OUT / f"T4C6H{h}.full_h{h}_O.pkl"


def gate_ids(h: int, wanted: list, path: Path = reestr.REESTR) -> None:
    """Ворота: ряды B0 цикла 5 на месте, все `wanted` (полные id) зарегистрированы, sha параметров и кода — те же, что при регистрации."""
    if not (RI.c5_unit(h).exists() and RI.c5_snap(h).exists()):
        raise C2.NotFrozen(f"нет единицы dev или снимка full цикла 5 для h{h}: B0 не определён")
    done = {(r["id"], r["h"]): r for r in reestr.read(path) if r["kind"] == "reg"}
    miss = [i for i in wanted if (i, str(h)) not in done]
    if miss:
        raise C2.NotFrozen(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")
    sp, sc = reg.params_sha(), reg.code_sha()
    if any(done[(i, str(h))]["params_sha"] != sp or done[(i, str(h))]["code_sha"] != sc for i in wanted):
        raise C2.NotFrozen("карточка, ряды B0, склады или код изменены после регистрации")


def gate(h: int, path: Path = reestr.REESTR) -> None:
    gate_ids(h, LD.registered(h), path)


def record(pairs: dict, h: int, prefix: str, suffix: str = "", path: Path = reestr.REESTR) -> int:
    """Пишет D1 в реестр для пар (prefix + id + suffix, h), у которых результата ещё нет; -> число записанных."""
    have = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "res"}
    n = 0
    for i, v in pairs.items():
        if (prefix + i + suffix, str(h)) not in have:
            reestr.record(prefix + i + suffix, float(v), path, h=h)
            n += 1
    return n


def run_unit(h: int, path: Path = reestr.REESTR) -> dict:
    gate(h, path)
    if unit_path(h).exists():
        raise FileExistsError(f"{unit_path(h).name} уже есть: перезапись отказана")
    u = RU.compute(RI.load(h), ref=ST.kl1_ref if h == 22 else None)
    with open(unit_path(h), "xb") as f:
        pickle.dump(u, f)
    record(RU.record_values(u), h, LD.PREFIX[h], path=path)
    return u


def run_full(h: int, path: Path = reestr.REESTR) -> dict:
    with open(unit_path(h), "rb") as f:
        d = pickle.load(f)
    want = LD.full_ids(h, d["chain"])
    if not want:
        raise C2.NotFrozen(f"h{h}: на dev ничего не принято (цепочка пуста): full-пар нет, F ≡ B0 (резерв, толкование (47))")
    gate_ids(h, want, path)
    if full_path(h).exists():
        raise FileExistsError(f"{full_path(h).name} уже есть: перезапись отказана")
    u = RF.compute(RI.load(h, "full"), d["chain"])
    with open(full_path(h), "xb") as f:
        pickle.dump(u, f)
    ok = {w[len(LD.PREFIX[h]):-len(".full")] for w in want}
    record({i: v for i, v in RF.record_values(u).items() if i in ok}, h, LD.PREFIX[h], ".full", path)
    return u


def main(a: list) -> None:
    if len(a) != 2 or a[0] not in ("gate", "unit", "record", "full") or not a[1].isdigit() or int(a[1]) not in LD.HS:
        raise SystemExit(__doc__)
    h = int(a[1])
    if a[0] == "gate":
        gate(h)
        print(f"ворота старта h{h}: ок")
    elif a[0] == "unit":
        u = run_unit(h)
        print("chain", u["chain"], "F m17", u["f_score"]["m17"], "B0 m17", u["scores"]["B0"]["m17"], "rows", u["n_rows"])
    elif a[0] == "record":
        with open(unit_path(h), "rb") as f:
            print("записано пар:", record(RU.record_values(pickle.load(f)), h, LD.PREFIX[h]))
    else:
        u = run_full(h)
        print("full chain", u["chain"], "F m17", u["scores"]["F"]["m17"], "rows", u["n_rows"])


if __name__ == "__main__":
    main(sys.argv[1:])
