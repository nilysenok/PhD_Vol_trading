"""Р4-T4C4: ворота старта и счёт dev цикла 4 (шкала О). CLI (из корня, 1 поток):

  python3 -W ignore -m models_v2.gl3v.t4c4.run gate <h>    ворота (ничего не считает и не пишет)
  python3 -W ignore -m models_v2.gl3v.t4c4.run unit <h>    счёт dev: ворота → лестница → F, контроли, абляции -> `T4C4H<h>.unit_h<h>_O.pkl`   (лист Р4-T4C4b, не Р4-T4C4a)

Ворота: FIX_h<h>.json с коммитом; объявленные версии каналов — наиболее точные по М17 dev, sha рядов совпали с FIX; id манифеста == объявленному; все пары (id, h<h>) зарегистрированы;
параметры регистрации (карточка, каналы, FIX) и код совпали с текущими. Запускать через журнал `common.zapusk start --task T4C4-h<h>-dev ... -- python3 -W ignore -m models_v2.gl3v.t4c4.run unit <h>`.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t4 import c1_m10 as M, c1_stage as S1
from models_v2.gl3v.t4c2 import chan as C2, hrun, m10full as MF
from models_v2.gl3v.t4c3 import frame as FR3
from models_v2.gl3v.t4c4 import final, fixarch as CH, frame as FR4, reg

OUT = C2.ROOT / "data/regen/gl3v/T4"


def unit_path(h: int) -> Path:
    return OUT / f"T4C4H{h}.unit_h{h}_O.pkl"


def gate(h: int, path: Path = reestr.REESTR) -> None:
    if not hrun.fixed(h):
        raise C2.NotFrozen(f"нет FIX_h{h}.json с коммитом: горизонт h{h} не зафиксирован")
    CH.check_versions(h)
    CH.check_manifest_ids(h)
    done = {(r["id"], r["h"]): r for r in reestr.read(path) if r["kind"] == "reg"}
    miss = [i for i in reg.ids(h) if (i, str(h)) not in done]
    if miss:
        raise C2.NotFrozen(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")
    sp, sc = reg.params_sha(), reg.code_sha()
    if any(done[(i, str(h))]["params_sha"] != sp or done[(i, str(h))]["code_sha"] != sc for i in reg.ids(h)):
        raise C2.NotFrozen("карточка, каналы, FIX или код изменены после регистрации")


def prepare(h: int, scope: str = "dev"):
    """Кадр шкалы О со столбцами lr, ls, xD, xDr, r; шаги месячного прогона; каналы (ln); история rvc для к1. Цель сверяется с фактом ряда H (шкала С в цели — отказ)."""
    cut, tpc = FR4.scope_cuts(scope)
    m10 = M.build() if scope == "dev" else MF.load()
    fr = FR3.with_state(FR4.with_aux(FR4.base_frame(h, scope), h, cut, tpc), m10)
    FR4.check_target(fr, FR4.target_ref(h, cut, tpc))
    steps = S1.steps_of(fr) if scope == "dev" else list(wf.walk(fr, "full", freq="M"))
    return fr, steps, FR3.channels(fr), FR3.hist_of(m10)


def compute(h: int) -> dict:
    fr, steps, ch, hist = prepare(h)
    return final.compute(fr, steps, ch, h, hist, FR4.aux_of(fr))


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
