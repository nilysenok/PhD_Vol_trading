"""HARJ H5: контроли воспроизведения. Движок этого пакета, поданный на спецификации УЖЕ записанных рядов, даёт их побитно (|Δf| ≤ 1e-9); метрика даёт записанные числа.
До выбора считаются контроли на рядах вне лестницы (L2 «общий наклон d + w + m, σ̂²/2», S1 «d, w + m, σ̂²/2», точная без КЛ1 на dev, K1 при k = 1) — результатов ступеней они не создают.
Число готовой точной версии на full (0,6334) читается ПОСЛЕ записи выбора (`post`): это full ступени 6. Расхождение — стоп и доклад (`failed`)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.t1s import s_calc as C1

from . import engine as E, ladder as LD, metrics, spec as S

TOL_METRIC = 1e-9
LEST_L2 = {w: S.R / f"LEST/HJ5/UPR12.HJ5.L2.{w}.parquet" for w in ("dev", "full")}
UPR11_S1 = {w: S.R / f"UPR11/UPR11.HJ5.S1.{w}.parquet" for w in ("dev", "full")}
T1C10_K1_DEV = S.R / "T1/T1c10.K1.KL0.dev.h5.parquet"


def fix_number(series_id: str, key: str) -> float:
    ver = next(v for v in json.loads(S.FIX_H5.read_text())["versions"] if v.get("series_id") == series_id)
    return float(ver[key])


def max_diff(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Максимум |f_a − f_b| на общих ключах (date, ticker); NaN — если множества ключей разные."""
    m = a[["date", "ticker", "f"]].merge(b[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        return float("nan")
    return float(np.abs(m["f"] - m["f_b"]).max())


def mine(lad: LD.Ladder, window: str, forma: str, het: str, rv: str, sig: bool, k: int) -> pd.DataFrame:
    return E.frame(E.forecast(lad.panel(window), forma, het, rv, sig, k, list(wf.STEPS[window])), forma, sig)


def _same(name: str, lad, spec: tuple, files: dict, windows=("dev", "full")) -> tuple:
    err = max(max_diff(mine(lad, w, *spec), E.guard_dates(sser.read_frame(files[w]))) for w in windows)
    return bool(err <= S.TOL_SERIES), f"{name}: макс. |Δf| {err:.2e} (допуск {S.TOL_SERIES:g}) на {'+'.join(windows)}"


def metric() -> tuple:
    s1_full = metrics.m17_of(sser.read_frame(UPR11_S1["full"]), "full")
    e1_dev = metrics.m17_of(sser.read_frame(S.EXACT_FILES["dev"]), "dev")
    err = max(abs(s1_full - fix_number("UPR11.HJ5.S1", "m17_full_raw")), abs(e1_dev - fix_number(S.EXACT_ID, "m17_dev")))
    return bool(err <= TOL_METRIC), f"метрика на записанных рядах: S1 full {s1_full:.7f}, точная dev {e1_dev:.7f}; макс. расхождение с FIX {err:.2e} (допуск {TOL_METRIC:g})"


def exact_kl1(lad: LD.Ladder) -> tuple:
    """Точная без КЛ1 (d, w + m общий, ln J, α бумаг, k = 1) движком пакета на dev = записанный сырой ряд; слой КЛ1 над ним = записанный ряд с КЛ1."""
    raw = mine(lad, "dev", "ln", "fe", "d_wm", False, 1)
    e_raw = max_diff(raw, E.guard_dates(sser.read_frame(S.EXACT_FILES["dev_raw"])))
    e_kl = max_diff(C1.calibrate(raw, S.H, "KL1"), LD.exact_frame("dev"))
    return bool(max(e_raw, e_kl) <= S.TOL_SERIES), f"точная E1 dev: сырой ряд |Δf| {e_raw:.2e}; слой КЛ1 над ним |Δf| {e_kl:.2e} (допуск {S.TOL_SERIES:g})"


def run_pre(lad: LD.Ladder) -> dict:
    out = {"К1 метрика": metric(),
           "К2 L2 (ln, пул, d + w + m, σ̂²/2, k = 2)": _same("L2", lad, ("ln", "pool", "sum", True, 2), LEST_L2),
           "К3 S1 (ln, пул, d + (w + m), σ̂²/2, k = 2)": _same("S1", lad, ("ln", "pool", "d_wm", True, 2), UPR11_S1),
           "К4 точная E1 без КЛ1 и с КЛ1 (dev)": exact_kl1(lad),
           "К5 K1 (ln, α бумаг, σ̂²/2 с p = 4 + 17, k = 1; dev)": _same("K1", lad, ("ln", "fe", "dwm", True, 1), {"dev": T1C10_K1_DEV}, ("dev",))}
    return {k: ("ok: " if ok else "РАСХОЖДЕНИЕ: ") + t for k, (ok, t) in out.items()}


def run_post() -> dict:
    """После записи выбора: М17 full готового ряда точной версии = записанное 0,6334 (FIX: 0,6333796)."""
    q, want = metrics.m17_of(LD.exact_frame("full"), "full"), fix_number(S.EXACT_ID, "m17_full_cal")
    ok = abs(q - want) <= TOL_METRIC and round(q, 4) == 0.6334
    return {"К6 готовая точная full (после выбора)": ("ok: " if ok else "РАСХОЖДЕНИЕ: ") + f"М17 full {q:.7f}; FIX {want:.7f}; округление {round(q, 4)} (ожидается 0,6334)"}


def failed(ctrl: dict) -> list:
    return [k for k, v in ctrl.items() if not v.startswith("ok")]
