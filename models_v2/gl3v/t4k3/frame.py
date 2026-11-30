"""K3-0: кадр full h22 (ключ C9, 39 488 строк), HS22′ full и контроли «тот же уровень» F3L, HS22L (Г-пара, dev).

HS22′ = HS22 с каналом MON вместо L: ln F = ⅔(½ ln X + ½ ln MON) + ⅓ ln P5½ (веса — литералы карточки, не подбираются). Каналы дня d (X, P5½, L) — `T4C8H22`/`T4C9H22` full;
F3 — `T3c3.F3.full` (геом. среднее зёрен NOES). Контроль уровня: m̄_d — среднее (ln MON − ln F3) по 252 ПРОШЛЫМ строкам бумаги (даты < d, сдвиг на строку без переноса), первая строка — 0;
F3L = F3 + m̄, HS22L = HS22 + m̄/3 — только dev. Ничего не пишет без регистрации; готовые файлы не перезаписываются.
python3 -W ignore -m models_v2.gl3v.t4k3.frame --write
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t4k3 import mon_full, reg as R

W_OUTER, W_P5 = 2 / 3, 1 / 3      # веса уровня гибрида (HS22 = M22^⅔ · P5½^⅓)
W_X, W_L = 0.5, 0.5               # внутри M22
WIN = 252


def hs22p(lx, mon, p5):
    """ln HS22′ = ⅔(½ ln X + ½ ln MON) + ⅓ ln P5½ (дневные каналы строки d)."""
    return W_OUTER * (W_X * np.asarray(lx, float) + W_L * np.asarray(mon, float)) + W_P5 * np.asarray(p5, float)


def mbar(df: pd.DataFrame, col: str = "dmon") -> np.ndarray:
    """m̄_d бумаги: среднее `col` по ≤ 252 строкам бумаги с датами СТРОГО раньше d (сдвиг на строку внутри бумаги, без переноса); первая строка бумаги — 0.
    Строки внутри бумаги идут по возрастанию даты (проверяется)."""
    d = df.reset_index(drop=True)
    out = np.zeros(len(d))
    for _, idx in d.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        if not d["date"].iloc[idx].is_monotonic_increasing:
            raise R.Refusal("строки бумаги не по возрастанию даты")
        v = pd.Series(d[col].to_numpy()[idx])
        out[idx] = v.shift(1).rolling(WIN, min_periods=1).mean().fillna(0.0).to_numpy()
    return out


def load_key(t3: Path = R.T3, t4: Path = R.T4) -> pd.DataFrame:
    """Ключ C9 full: date, ticker, tp, y, HS22 (lnf), M22 (lb0), P5 (lp5), lx, ll (C8), F3 (ln). Строки с d или t⁺ ≥ 2026-03-02 — отказ до чтения y."""
    h = R.read_guarded(t4 / "T4C9H22.F.full_h22.parquet")
    h = h.rename(columns={"lnf": "HS22", "lb0": "M22", "lp5": "P5"})
    c8 = R.read_guarded(t4 / "T4C8H22.F.full_h22.parquet", columns=["date", "ticker", "lx", "ll"])
    h = h.merge(c8, on=["date", "ticker"], how="left", validate="one_to_one")
    f3 = R.read_guarded(t3 / "T3c3.F3.full.h22.s0.parquet")
    f3["F3"] = np.log(f3["f"])
    h = h.merge(f3[["date", "ticker", "F3", "rv"]], on=["date", "ticker"], how="left", validate="one_to_one")
    if h[["lx", "ll", "F3"]].isna().any().any() or not np.array_equal(h["rv"].to_numpy(), h["y"].to_numpy()):
        raise R.Refusal("ключ C9: нет каналов C8 или F3, либо y ≠ rv F3")
    h = h.drop(columns="rv").sort_values(["date", "ticker"]).reset_index(drop=True)
    h["dev"] = (h["tp"] <= R.DEV_END).to_numpy()
    return h


def build(key: pd.DataFrame, mon: pd.Series, controls: bool = True) -> pd.DataFrame:
    """Кадр сравнения: MON и HS22′ на всех строках ключа, F3L, HS22L — только dev."""
    h = key.copy()
    h = h.merge(mon.rename("MON").reset_index(), on=["date", "ticker"], how="left", validate="one_to_one")
    if h["MON"].isna().any():
        raise R.Refusal(f"MON отсутствует в {int(h['MON'].isna().sum())} строках ключа C9")
    h["HS22p"] = hs22p(h["lx"], h["MON"], h["P5"])
    for c in ("F3L", "HS22L", "mbar"):
        h[c] = np.nan
    if controls:
        d = h[h["dev"]].copy()
        d["dmon"] = d["MON"] - d["F3"]
        d["mbar"] = mbar(d)
        h.loc[d.index, "mbar"] = d["mbar"]
        h.loc[d.index, "F3L"] = d["F3"] + d["mbar"]
        h.loc[d.index, "HS22L"] = d["HS22"] + d["mbar"] / 3
    return h


def write(reg: R.Reg | None = None, out: Path = R.T4, key: pd.DataFrame | None = None, mon: pd.Series | None = None) -> list:
    """Запись HS22′ full и Г-пары dev; регистрация обязана быть (M8), файлы не перезаписываются (M13); сверки известного ответа — до записи."""
    reg = reg or R.Reg()
    reg.registered(R.HSP)
    reg.registered(R.G)
    paths = [R.hsp_file(out), R.g_file(out)]
    exist = [str(p) for p in paths if p.exists()]
    if exist:
        raise R.Refusal(f"ряд уже записан, перезапись отказана: {exist}")
    key = load_key() if key is None else key
    mon = mon_full.mon_ln(out) if mon is None else mon
    h = build(key, mon)
    # известный ответ: при MON := F3 HS22′ ≡ HS22 (канал L = F3, `ll` ≡ F3 строки) — до 1e-12
    alt = hs22p(h["lx"], h["F3"], h["P5"])
    err = float(np.max(np.abs(alt - h["HS22"].to_numpy())))
    if err > 1e-12:
        raise R.Refusal(f"известный ответ: при MON := F3 HS22′ ≠ HS22, max|Δ| = {err}")
    k = ["date", "ticker", "tp", "y"]
    hp = h[k].assign(lnf=h["HS22p"].to_numpy())
    g = h.loc[h["dev"], k].assign(mbar=h.loc[h["dev"], "mbar"], F3L=h.loc[h["dev"], "F3L"], HS22L=h.loc[h["dev"], "HS22L"])
    R.guard_frame(hp, "HS22p")
    for p, d in zip(paths, (hp, g)):
        tmp = p.with_suffix(".tmp")
        d.to_parquet(tmp)
        os.replace(tmp, p)
    return paths


def main(a: list) -> int:
    if a == ["--write"]:
        print("записано:", [p.name for p in write()])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
