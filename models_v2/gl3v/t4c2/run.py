"""Цикл 2 гибрида, h5: ворота старта и сборка единицы на боевых данных. CLI (из корня, 1 поток):

  python3 -W ignore -m models_v2.gl3v.t4c2.run gate      проверка условий старта (ничего не считает и не пишет)

Счёт dev с выбором (`run_unit`) начинается ТОЛЬКО после трёх условий карточки (разд. 6): (1) запись дирижёра «h5 зафиксирован» в `STATUS.md`,
(2) манифест каналов `CHANNELS_h5.json` с совпавшими sha и основной спецификацией КЛ, (3) все 25 пар (id, h5) зарегистрированы в реестре.
Любое невыполненное — отказ до чтения рядов и до записи (`NotFrozen`). Выходы — новые файлы `data/regen/gl3v/T4/T4C2.*` (перезапись отказана).
"""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t4 import c1_ladder as LD1, c1_m10 as M, c1_stage as S1
from models_v2.gl3v.t4c2 import chan, final, frame2, reg

STATUS = chan.ROOT / "STATUS.md"
OUT = chan.ROOT / "data/regen/gl3v/T4"
H = reg.H
SCALE = "C"  # ↺ 4 карточки: основная лестница — шкала С, единые id без суффикса шкалы


def status_frozen(h: int = H, status: Path = STATUS) -> bool:
    """В STATUS.md есть запись «h<h> зафиксирован» (одна строка, регистр не важен)."""
    return bool(re.search(rf"\bh\s?{h}\b[^\n]*зафиксирован", Path(status).read_text(encoding="utf-8"), re.IGNORECASE))


def gate(manifest: Path | None = None, status: Path = STATUS, path: Path = reestr.REESTR) -> dict:
    """Условия старта; возвращает каналы манифеста или бросает `NotFrozen`. Ничего не пишет."""
    if not status_frozen(H, status):
        raise chan.NotFrozen(f"нет записи «h{H} зафиксирован» в {Path(status).name}: счёт гибрида dev не начинается (толкование (28))")
    chans = chan.load_manifest(H, manifest)
    done = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}
    miss = [i for i in reg.ids() if (i, str(H)) not in done]
    if miss:
        raise chan.NotFrozen(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")
    return chans


def run_unit(manifest: Path | None = None, status: Path = STATUS) -> dict:
    """Единица h5 (шкала С): ворота → кадр → лестница → F, контроли, абляции -> pickle (новый файл) и результаты в реестр."""
    chans = gate(manifest, status)
    path = OUT / "T4C2.unit_h5_C.pkl"
    if path.exists():
        raise FileExistsError(f"{path.name} уже есть: перезапись отказана")
    m10df = M.build()
    fr = frame2.with_states(chan.frame(chans), SCALE, m10df)
    steps = S1.steps_of(fr)
    ch = LD1.make_channels(fr, steps, SCALE)
    top = S1.top_tercile(fr, M.rvc_map(m10df))
    hist = {t: g.set_index("date")["rvc"] for t, g in m10df.groupby("ticker")}
    u = final.compute(fr, steps, ch, H, SCALE, top, hist)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        pickle.dump(u, f)
    for nm, sc in u["scores"].items():
        i = reg.PREFIX + nm
        if i in reg.ids():
            reestr.record(i, sc["d1"], h=H)
    if u["c2"] is not None:
        reestr.record(reg.PREFIX + "C2k", float(np.mean(u["c2"]["d1_perm"])), h=H)
    for k, a in enumerate(u["abl"], 1):
        reestr.record(f"{reg.PREFIX}F.abl{k}", a["d1"], h=H)
    return u


if __name__ == "__main__":
    if sys.argv[1:] == ["gate"]:
        gate()
        print("ворота старта h5: ок")
    else:
        raise SystemExit(__doc__)
