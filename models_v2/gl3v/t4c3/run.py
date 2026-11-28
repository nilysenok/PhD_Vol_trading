"""Р4-T4C3: ворота старта и счёт dev цикла 3 (шкала О). CLI (из корня, 1 поток):

  python3 -W ignore -m models_v2.gl3v.t4c3.run gate <h>    ворота (ничего не считает и не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c3.run unit <h>    счёт dev: ворота → лестница → F, контроли, абляции -> `T4C3H<h>.unit_h<h>_O.pkl`

Ворота: FIX_h<h>.json с коммитом, манифест с совпавшими sha, все 19 пар (id, h<h>) зарегистрированы, параметры регистрации совпали с текущей карточкой и манифестами.
Запускать через журнал: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task T4C3-h<h>-dev ... -- python3 -W ignore -m models_v2.gl3v.t4c3.run unit <h>`.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4 import c1_m10 as M, c1_stage as S1
from models_v2.gl3v.t4c2 import chan, hchan, hrun
from models_v2.gl3v.t4c3 import final, frame as FR, reg

OUT = chan.ROOT / "data/regen/gl3v/T4"


def unit_path(h: int) -> Path:
    return OUT / f"T4C3H{h}.unit_h{h}_O.pkl"


def gate(h: int, path: Path = reestr.REESTR) -> None:
    if not hrun.fixed(h):
        raise chan.NotFrozen(f"нет FIX_h{h}.json с коммитом: горизонт h{h} не зафиксирован")
    chan.load_manifest(5) if h == 5 else hchan.load_manifest(h)
    rows = [r for r in reestr.read(path) if r["kind"] == "reg"]
    done = {(r["id"], r["h"]): r for r in rows}
    miss = [i for i in reg.ids(h) if (i, str(h)) not in done]
    if miss:
        raise chan.NotFrozen(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")
    if any(done[(i, str(h))]["params_sha"] != reg.params_sha() or done[(i, str(h))]["code_sha"] != reg.code_sha() for i in reg.ids(h)):
        raise chan.NotFrozen("карточка, манифест или код изменены после регистрации")


def prepare(h: int):
    m10 = M.build()
    fr = FR.with_state(FR.dev_frame(h), m10)
    return fr, S1.steps_of(fr), FR.channels(fr), FR.hist_of(m10)


def compute(h: int) -> dict:
    fr, steps, ch, hist = prepare(h)
    return final.compute(fr, steps, ch, h, hist, fr["r"].to_numpy(float))


def record(u: dict, h: int) -> None:
    ids = set(reg.ids(h))
    for nm, sc in u["scores"].items():
        if reg.prefix(h) + nm in ids:
            reestr.record(reg.prefix(h) + nm, sc["d1"], h=h)
    if u["c2"] is not None:
        reestr.record(reg.prefix(h) + "C2k", float(np.mean(u["c2"]["d1_perm"])), h=h)
    for k, a in enumerate(u["abl"], 1):
        reestr.record(f"{reg.prefix(h)}F.abl{k}", a["d1"], h=h)


def run_unit(h: int) -> dict:
    gate(h)
    if unit_path(h).exists():
        raise FileExistsError(f"{unit_path(h).name} уже есть: перезапись отказана")
    u = compute(h)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(unit_path(h), "xb") as f:
        pickle.dump(u, f)
    record(u, h)
    return u


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] in ("gate", "unit") and int(a[1]) in reg.HS:
        h = int(a[1])
        if a[0] == "gate":
            gate(h)
            print(f"ворота старта h{h}: ок")
        else:
            u = run_unit(h)
            print("b0", u["b0"], "chain", u["chain"], "F m17", u["f_score"], "rows", u["n_rows"])
    else:
        raise SystemExit(__doc__)
