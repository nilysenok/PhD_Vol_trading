"""Ц17г: вес позиции по прошлому ATR бумаги `ves_atr` (C_KONTRAKT_DOP5.md, раздел 3; шаг 4а порядка `c_posle`).

a_i(D) = среднее TR последних `dnej` дней бумаги строго раньше D / закрытие последнего из них (нужно ≥ dnej+1 дней; TR — по
дневным барам `c_urovni.dnevnye`); u = 1/a; w_i(D) = u_i / среднее u по бумагам с определённым a; не определено (мало истории,
a ≤ 0, NaN) → w = 1,0 (нейтральный). `predel`: w = min(w, predel) после нормировки. Бумага без бара в день D — её последнее значение.

vesa(rynok, ves_atr) -> DataFrame день K × бумага;
primenit(rynok, poz, ves_atr, razmer) -> {бумага: poz}: каждый отрезок (подряд ненулевые бары) × w(день первого бара отрезка);
затем нормировка плеча: G(τ) = Σ|poz_i(τ)|/razmer (последняя позиция бумаги без бара в τ), G > 17 → позиции баров момента τ × 17/G.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

N_BUMAG = 17
TOL = 1e-9   # допуск шума float при сравнении G с 17 (как в `c_dvizhok._plecho`)


def _mod(imya: str):
    return importlib.import_module(imya)


def _a_po_dnyam(bary, dnej: int):
    """Series a по дням бумаги: значение в день d_m — по дням до d_m включительно (применяется к дням строго позже)."""
    dn = _mod("c_urovni").dnevnye(bary)
    h, lo, c = dn["high"], dn["low"], dn["close"]
    pc = c.shift(1)
    tr = np.fmax(np.fmax(h - lo, (h - pc).abs()), (lo - pc).abs()).where(pc.notna())
    a = tr.rolling(dnej).mean() / c      # rolling(dnej) по TR: первое значение TR — на 2-м дне → a с дня dnej+1
    return a.where(a > 0)                # NaN и a ≤ 0 → не определено


def vesa(rynok: dict, ves_atr: dict):
    """Веса w_i(D) для дней K = rynok["dni"] (D знает бары строго раньше D)."""
    dni = pd.DatetimeIndex(rynok["dni"])
    u = {}
    for t in rynok["bumagi"]:
        a = _a_po_dnyam(rynok["bary"][t], ves_atr["dnej"])
        pos = np.searchsorted(a.index.values, dni.values, side="left") - 1   # последний день бумаги строго раньше D
        znach = np.where(pos >= 0, a.to_numpy()[np.maximum(pos, 0)], np.nan)
        u[t] = 1.0 / znach
    u = pd.DataFrame(u, index=dni)
    w = u.div(u.mean(axis=1, skipna=True), axis=0)   # среднее — только по определённым
    w = w.fillna(1.0)
    if ves_atr.get("predel") is not None:
        w = w.clip(upper=float(ves_atr["predel"]))
    return w


def _vzvesit(rynok, poz, w):
    out = {}
    for t in rynok["bumagi"]:
        p = np.array(poz[t], dtype=np.float64)
        idn = rynok["bary"][t]["i_dnya"].to_numpy()
        for s, L in zip(*_mod("c_posle").otrezki(p)):
            p[s:L + 1] *= w[t].to_numpy()[idn[s]]
        out[t] = p
    return out


def primenit(rynok: dict, poz: dict, ves_atr: dict, razmer: float):
    """Шаг 4а: вес отрезков и нормировка плеча (только уменьшает)."""
    out = _vzvesit(rynok, poz, vesa(rynok, ves_atr))
    izm = np.zeros(len(rynok["setka"]))
    for t in rynok["bumagi"]:
        izm += np.bincount(rynok["bary"][t]["i_setki"].to_numpy(), weights=np.diff(np.abs(out[t]), prepend=0.0), minlength=len(izm))
    G = np.cumsum(izm) / razmer
    s = np.where(G > N_BUMAG * (1.0 + TOL), N_BUMAG / np.where(G > 0, G, 1.0), 1.0)
    if (s < 1.0).any():
        for t in rynok["bumagi"]:
            out[t] = out[t] * s[rynok["bary"][t]["i_setki"].to_numpy()]
    return out


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    vr = pd.date_range("2021-03-01 10:00", periods=5, freq="D")
    def lenta(c):
        c = np.asarray(c, float)
        return pd.DataFrame({"vremya": vr, "den": vr, "open": c, "high": c + 1, "low": c - 1, "close": c,
                             "volume": 1.0, "i_setki": range(5), "i_dnya": range(5)})
    r = {"bumagi": ["A", "B"], "bary": {"A": lenta([100.0] * 5), "B": lenta([100.0] * 5)}, "setka": vr, "dni": vr}
    w = vesa(r, {"dnej": 2, "predel": None})
    assert list(w.iloc[:3]["A"]) == [1.0, 1.0, 1.0] and np.allclose(w.iloc[3:], 1.0), w
    print("ok")
