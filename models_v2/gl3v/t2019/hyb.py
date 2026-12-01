"""Гибрид теста 2019 (лист Р4-T2019H): строка h1 — D1 над B0 = L (считается), строки h5, h22 — резерв (побитная копия ряда модели теста 2019, без счёта)."""
from __future__ import annotations

from . import calc, spec


def l_unit(units: list) -> dict:
    """Канал B0 = L: наиболее точная LightGBM h1 (`both`/`exact`); версия обязана быть `T3c5.F2f` (как в t4c4.chan.DECLARED[1]['L'])."""
    from ..t4c4 import t2019h
    c = [u for u in units if u["src"] == "fix" and u["model"] == "LightGBM" and u["h"] == 1 and u["tag"] in ("both", "exact")]
    if len(c) != 1 or c[0]["series_id"] != t2019h.B0_SERIES:
        raise ValueError(f"канал B0 = L гибрида h1: найдено {[u['series_id'] for u in c]}, ожидается {t2019h.B0_SERIES}")
    return c[0]


def hyb_row(u: dict, units: list, frames: dict) -> tuple:
    """(строка, [кадр 2019]) гибрида h1; вход — кадр ряда L (уже посчитанный), состояния и t⁺ — с обрезкой на 2019-12-31."""
    from ..t4c4 import t2019h
    lu = l_unit(units)
    tp, m10 = t2019h.load_inputs()
    fr = [t2019h.hybrid_frame(frames[(lu["id"], 1)][0], tp, m10)]
    return calc.row_of(u, fr), fr


def res_row(u: dict, rows: dict, frames: dict, fix_dir=spec.FIX_DIR) -> tuple:
    """(строка, кадры) резерва: те же кадры и числа, что у модели-источника (побитно); id, подпись и тег — гибрида."""
    from ..t4c4 import t2019h
    if t2019h.RESERVE[u["h"]][1] != spec.RES_SRC[u["h"]][1] or (u["res_id"], u["res_name"]) != spec.res_src(fix_dir)[u["h"]]:  # R13: модель резерва — по (63), id точной версии — по манифесту выпуска (`spec.res_src`)
        raise ValueError(f"резерв h={u['h']}: единица не совпала с (63)")
    key = (u["res_id"], u["h"])
    if key not in rows:
        raise ValueError(f"резерв h={u['h']}: нет ряда-источника {u['res_id']}")
    return {**rows[key], "id": u["id"], "model": u["model"], "tag": u["tag"], "kl": u["kl"], "series_id": u["series_id"], "n_inputs": None, "res_id": u["res_id"]}, frames[key]
