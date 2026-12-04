"""Лист H22, G4: сверка происхождения прежних утверждений — к какой версии относились «38 %», «1,0755», «без HYDR 1,1031» и т.д. и что получается для L6 и точной `T2S4.Kc`.

Прежние числа — цитаты с источником (не вычисляются здесь); пересчитываются все ряды, что есть в текущем входе (`data/regen/gl3v`). Нет ряда — строка «ряда нет в копии», число не восстанавливается.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..stat import series as S
from . import h22_boot as B
from . import h22_core as C
from . import h22_data as D

K2 = "docs/cikly/k2_n1.md:79–82"
HY = "docs/otchety/gl3v/T2/HYDR/HYDR.md §2"
DX = "docs/otchety/gl3v/T2/S6/S6_DX.md:81; docs/resheniya/tolkovaniya.md:1446"
B_DX = 2000  # B бутстрапа листа DX6
TOL = 5e-5  # прежние числа записаны с 4 знаками
QTY = {"point": "М17 full, точка", "hydr": "М17 full без HYDR", "nowk": "М17 full без выходных"} | {f"seed{s}": f"М17 full, зерно {s}" for s in (42, 43, 44)}
BOOT_Q = "бутстрап по датам, блок 44, seed 2811, доля М17* ≥ 1,100, B = "
# (id, утверждение, источник, относилось к, ключ версии, величина, прежнее число); для версий без прежнего числа prior = None
VALUE_ROWS = (
    ("S5", "без HYDR 1,1031", K2 + "; " + HY, "T2-FULL", "T2FULL", "hydr", 1.1031), ("S6", "без HYDR 1,1028", HY, "T2U.Kv", "T2UKv", "hydr", 1.1028),
    ("S7", "без HYDR 1,1031", K2, "T2-FULL", "Kc", "hydr", None), ("S8", "без HYDR 1,1031", K2, "T2-FULL", "L6", "hydr", None),
    ("S9", "зерно 43 само по себе — 1,1063", K2, "T2-FULL", "T2FULL", "seed43", 1.1063), ("S10", "зерно 43 само по себе — 1,1063", K2, "T2-FULL", "L6", "seed43", None),
    ("S11", "без выходных — 1,0959", K2, "T2-FULL", "T2FULL", "nowk", 1.0959), ("S12", "без выходных — 1,0959", K2, "T2-FULL", "Kc", "nowk", None),
    ("S13", "без выходных — 1,0959", K2, "T2-FULL", "L6", "nowk", None),
    ("S14", "XGBoost h22 T2 FULL: 1,0755 ≤ 1,100", K2 + "; " + HY, "T2-FULL", "T2FULL", "point", 1.0755), ("S15", "простая T2U.Kv: 1,0750", HY, "T2U.Kv", "T2UKv", "point", 1.0750),
    ("S16", "XGBoost h22 T2 FULL: 1,0755 ≤ 1,100", K2, "T2-FULL", "L6", "point", None),
    ("S17", "зёрна 42 и 44 — 1,0479 и 1,0724", K2, "T2-FULL", "T2FULL", "seed42", 1.0479), ("S18", "зёрна 42 и 44 — 1,0479 и 1,0724", K2, "T2-FULL", "T2FULL", "seed44", 1.0724),
    ("S19", "зёрна 42 и 44 — 1,0479 и 1,0724", K2, "T2-FULL", "L6", "seed42", None), ("S20", "зёрна 42 и 44 — 1,0479 и 1,0724", K2, "T2-FULL", "L6", "seed44", None),
)


def _row(rid, claim, source, applies, version, qty, prior, comp, status, note="") -> dict:
    diff = comp - prior if prior is not None and comp is not None and not np.isnan(comp) else float("nan")
    return {"id": rid, "claim": claim, "source": source, "applies_to": applies, "version": version, "quantity": qty,
            "prior": float("nan") if prior is None else prior, "computed": float("nan") if comp is None else comp, "diff": diff, "status": status, "note": note}


def values(key: str):
    """Величины версии на full (основное окно) из рядов функциями проекта или None, если ряда нет в копии (`S.NoSeries`)."""
    try:
        fr = D.frames_of(key)
    except S.NoSeries:
        return None
    L = D.windows(fr)
    v = {"point": C.m17_of(L["osn"]), "hydr": C.subset_m17(C.q_ticker(L["osn"]), ("HYDR",)), "nowk": C.m17_of(L["nowk"])}
    return v | {f"seed{s}": C.m17_of(t) for s, t in zip(D.seed_ids(key), D.seed_tables(fr))}


def status(prior, comp) -> str:
    """Статус строки: нет прежнего числа / нет ряда / воспроизведено (в пределах округления прежнего числа) / не совпало."""
    if prior is None:
        return "прежнего числа для этой версии нет"
    if comp is None:
        return "ряда нет в копии"
    return "воспроизведено" if abs(comp - prior) < TOL else "не совпало"


def boot_rows(ctx: dict) -> list:
    """S1–S4: «38 %» — бутстрап листа DX6 (B = 2000) и основной метод листа (B = 9999) для Kc и L6."""
    rows = []
    for rid, ver, key, Bn, prior in (("S1", "T2S4.Kc", "Kc", B_DX, 0.3795), ("S2", "UPR8.XG22.L6", "L6", B_DX, None), ("S3", "T2S4.Kc", "Kc", B.B_MAIN, None), ("S4", "UPR8.XG22.L6", "L6", B.B_MAIN, None)):
        c = B.share_ge(B.dates(ctx[key]["osn"], B.BLOCK_MAIN, Bn))
        rows.append(_row(rid, "в 38 % выборок ≥ 1,100", DX, "T2S4.Kc, зерно 42", ver, f"{BOOT_Q}{Bn}", prior, c, status(prior, c)))
    return rows


def build(ctx: dict) -> pd.DataFrame:
    """Строки сверки: S1–S4 «38 %» (Kc, L6); S5–S20 — величины T2-FULL / T2U.Kv (из рядов, если есть), Kc и L6 для той же величины."""
    vals = {k: values(k) for k in D.VERSIONS}
    rows = boot_rows(ctx)
    for rid, claim, src, applies, key, qty, prior in VALUE_ROWS:
        c = None if vals[key] is None else vals[key][qty]
        rows.append(_row(rid, claim, src, applies, D.VERSIONS[key][0], QTY[qty], prior, c, status(prior, c)))
    return pd.DataFrame(sorted(rows, key=lambda r: int(r["id"][1:])))
