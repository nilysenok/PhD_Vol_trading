"""Цикл 2 гибрида, h = 1 и 22: ворота старта и сборка единицы на боевых данных (код h5 — `run.py`, не меняется). CLI (из корня, 1 поток):

  python3 -W ignore -m models_v2.gl3v.t4c2.hrun gate <h>    проверка условий старта (ничего не считает и не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c2.hrun unit <h>    счёт dev: ворота → лестница → F, контроли, абляции -> `T4C2H<h>.unit_h<h>_C.pkl`

Ворота (карточка `C2H<h>_CARD.md`, разд. 1; ↺ 5): `FIX_h<h>.json` с полем commit вместо строки STATUS, манифест с совпавшими sha, все 25 пар зарегистрированы.
Запускать через журнал: `python3 -W ignore -m models_v2.gl3v.common.zapusk start --task T4C2-h<h>-dev ... -- python3 -W ignore -m models_v2.gl3v.t4c2.hrun unit <h>`.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4 import c1_ladder as LD1, c1_m10 as M, c1_stage as S1
from models_v2.gl3v.t4c2 import chan, final, frame2, hchan, hreg

OUT = chan.ROOT / "data/regen/gl3v/T4"
SCALE = "C"


def fixed(h: int) -> bool:
    p = hchan.fix_path(h)
    return p.exists() and bool(json.loads(p.read_text(encoding="utf-8")).get("commit"))


def gate(h: int, path: Path = reestr.REESTR) -> None:
    """Условия старта или `NotFrozen`. Ничего не пишет."""
    if not fixed(h):
        raise chan.NotFrozen(f"нет FIX_h{h}.json с коммитом: горизонт h{h} не зафиксирован (толкование (28))")
    hchan.load_manifest(h)
    done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    miss = [i for i in hreg.ids(h) if (i, str(h)) not in done]
    if miss:
        raise chan.NotFrozen(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")


def run_unit(h: int) -> dict:
    gate(h)
    path = OUT / f"T4C2H{h}.unit_h{h}_C.pkl"
    if path.exists():
        raise FileExistsError(f"{path.name} уже есть: перезапись отказана")
    m10df = M.build()
    fr = frame2.with_states(hchan.frame(h), SCALE, m10df)
    steps = S1.steps_of(fr)
    ch = LD1.make_channels(fr, steps, SCALE)
    top = S1.top_tercile(fr, M.rvc_map(m10df))
    hist = {t: g.set_index("date")["rvc"] for t, g in m10df.groupby("ticker")}
    u = final.compute(fr, steps, ch, h, SCALE, top, hist)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        pickle.dump(u, f)
    ids = set(hreg.ids(h))
    for nm, sc in u["scores"].items():
        if hreg.prefix(h) + nm in ids:
            reestr.record(hreg.prefix(h) + nm, sc["d1"], h=h)
    if u["c2"] is not None:
        reestr.record(hreg.prefix(h) + "C2k", float(np.mean(u["c2"]["d1_perm"])), h=h)
    for k, a in enumerate(u["abl"], 1):
        reestr.record(f"{hreg.prefix(h)}F.abl{k}", a["d1"], h=h)
    return u


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] in ("gate", "unit") and int(a[1]) in hchan.HS:
        if a[0] == "gate":
            gate(int(a[1]))
            print(f"ворота старта h{a[1]}: ок")
        else:
            u = run_unit(int(a[1]))
            print("b0", u["b0"], "chain", u["chain"], "F m17", u["f_score"])
    else:
        raise SystemExit(__doc__)
