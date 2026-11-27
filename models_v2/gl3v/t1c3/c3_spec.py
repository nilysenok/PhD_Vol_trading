"""T1, цикл 3: HAR-C на h = 5 и 22 (карточка C3_CARD). Закрытый перечень: HAR-C и его контроль. Расширений нет."""
from __future__ import annotations

from models_v2.gl3v.t1c2 import c2_spec

PFX = "T1-C3-"
H2 = (5, 22)
SHIFT = 22  # сдвиг контроля, строк внутри бумаги (как C-K6-сдвиг цикла 2)
HARC = {**c2_spec.B0, "jump": "harc"}  # B0 = К1 + К5a; регрессоры — только ln C_d, ln C_w, ln C_m
CTRL = {**c2_spec.B0, "jump": "harc_sh"}  # ln RV + сдвинутая поправка (ln C − ln RV)
ITEMS = {"HARC": (HARC, "select"), "C-HARC-sh": (CTRL, "control")}  # суффикс id -> (cfg, role)
FULL_ID = "HARC-F"  # full — только для принятых h (карточка разд. 5)
REFS = {"B0": "T1-C2-B0", "K0": "T1-C2-K0", "K6x0": "T1-C2-K6x0", "K6d": "T1-C2-K6d", "C-K6d-sh": "T1-C2-C-K6d-sh"}  # закрытый цикл 2, только чтение
