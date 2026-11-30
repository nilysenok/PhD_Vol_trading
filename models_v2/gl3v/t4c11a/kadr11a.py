"""Р7-K11A, K11A-0: кадры цикла 11, направление А (гибрид h1; карточка `T4/C11/A/C11_CARD_h1.md`, разд. 1) — замороженные входы с PIN sha256.

Входы (классы № 146, 222 (б): живой FIX не читается):
- HH½, B0c8 (цепочка D1 над LightGBM), LIN (C7 LIN над ядром) — единица C8 (dev, `t4c9.kadr9.unit`, столбцы `lb0`, `llin`) и ряд full C8 (`T4C8H1.F.full_h1.parquet`, столбцы `lnf`, `lb0`, `llin`), PIN — `kadr9.PIN`;
- HG (F цикла 10) — единица `T4C10H1.unit_h1_O.pkl` (dev) и `T4C10H1.F.full_h1.parquet` (full), PIN — ниже; база B0 = HG (вердикт Р7-VC10 «воспроизведено», `VERIFY_C10.md`);
- ядро K (ln F HAR-J FINAL + КЛ1), каналы ℓ_L, ℓ_X, 13 признаков HG и 23 признака INT — `t4c10.kadr10.frame` (PIN входов — `kadr10.PIN`; только чтение).
На full кодер сверяет тождество ln HH½ = ½ ln B0c8 + ½ ln LIN до 1e-12 (на dev — тоже). Кадр dev: даты и t⁺ ≤ 2021-12-31; full — ключи FIX = снимок C8, даты ≤ 2025-12-31, ≥ 2026-03-02 не читаются. Ничего не пишет."""
from __future__ import annotations

import argparse
import hashlib
import io
import pickle

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import kadr10 as K
from models_v2.gl3v.t4c9 import kadr9 as K9

ROOT = reestr.ROOT
T4 = ROOT / "data/regen/gl3v/T4"
STOP = K.STOP
IDENT_TOL = 1e-12
PIN = {  # sha256 файлов рабочей копии (ссылки на основную: перезаписывать нельзя)
    "T4C10H1.unit_h1_O.pkl": "94cd0e2dcba301693bd0bdc718c583cb600327f2acaf1e968e6bb9762c69fae8",
    "T4C10H1.F.full_h1.parquet": "bd9ab1a136411e68b14c80c7209caabb09b9aa5d953074f083ef0e48fff01879",
}
EXPECT = {"HG": 0.26337, "HH": 0.26955}   # ARH11_A разд. 2: М17 dev, 5 знаков


class NotFrozen(Exception):
    """sha256 входа не совпал с PIN."""


class SpecMismatch(Exception):
    """Ключи, y, t⁺, границы окна или тождество HH½ не сошлись."""


def pinned(name: str) -> bytes:
    raw = (T4 / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN[name]:
        raise NotFrozen(f"{name}: sha256 {got} не совпал с PIN {PIN[name]}: файл подменён или пересчитан; счёт отказан")
    return raw


def all_pins() -> dict:
    """Все PIN входов цикла: свои, C8 (`kadr9.PIN`) и кадра C10 (`kadr10.PIN`) — для `params_sha` и сторожа."""
    return {**{f"c11a/{k}": v for k, v in PIN.items()}, **{f"c8/{k}": v for k, v in K9.PIN.items()}, **{f"c10/{k}": v for k, v in K.PIN.items()}}


def pin_check() -> None:
    for name in PIN:
        pinned(name)
    for name in K9.PIN:
        K9.pinned(name)
    for rel in K.PIN:
        K.pinned(rel)


def _on_key(key: pd.DataFrame, other: pd.DataFrame, cols: list, what: str) -> pd.DataFrame:
    o = other.assign(date=pd.to_datetime(other["date"]))
    m = key[["date", "ticker"]].merge(o[["date", "ticker"] + cols], on=["date", "ticker"], how="left", validate="one_to_one")
    if m[cols[0]].isna().any():
        raise SpecMismatch(f"{what}: нет строк у {int(m[cols[0]].isna().sum())} из {len(key)} строк ключа")
    return m


def _same_y_tp(key: pd.DataFrame, m: pd.DataFrame, what: str) -> None:
    if not np.allclose(m["y"], key["y"], rtol=1e-9, atol=0) or not (pd.to_datetime(m["tp"]).to_numpy() == key["tp"].to_numpy()).all():
        raise SpecMismatch(f"{what}: факт или t⁺ не совпали с ключом кадра")


def _hg_dev(key: pd.DataFrame) -> np.ndarray:
    u = pickle.loads(pinned("T4C10H1.unit_h1_O.pkl"))["u"]
    k = u["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True).copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    if u["f_name"] != "HG":
        raise SpecMismatch(f"единица C10: F = {u['f_name']}, ожидалась HG")
    m = _on_key(key, k.assign(hg=np.asarray(u["series"]["HG"], float)), ["y", "tp", "hg"], "HG dev")
    _same_y_tp(key, m, "HG dev")
    return m["hg"].to_numpy(float)


def _full_parquet(name: str, raw: bytes) -> pd.DataFrame:
    d = pq.read_table(io.BytesIO(raw)).to_pandas()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d


def frame(scope: str = "dev") -> dict:
    """Кадр цикла 11А h1: key, tk, d, tp, y, `hh` = ln HH½, `b0c8`, `lin`, `hg` = ln HG (база B0), `lk` = ln F ядра, X (n × 23, порядок `feat10.INT_COLS`), cols, c1k (dev), nan_share, n_in."""
    fr = dict(K.frame(1, scope))
    key = fr["key"]
    if key["date"].max() > K.END[scope] or key["tp"].max() >= STOP or (scope == "dev" and key["tp"].max() > K.DEV_END):
        raise SpecMismatch(f"h1 {scope}: строки за границей окна")
    fr["hh"] = np.asarray(fr.pop("b0"), float)
    if scope == "dev":
        u8 = K9.unit(1)
        m = _on_key(key, u8["key"].assign(b0c8=u8["col"]["lb0"], lin=u8["col"]["llin"]), ["y", "tp", "b0c8", "lin"], "единица C8 dev")
        _same_y_tp(key, m, "единица C8 dev")
        fr["b0c8"], fr["lin"], fr["hg"] = m["b0c8"].to_numpy(float), m["lin"].to_numpy(float), _hg_dev(key)
    else:
        c8 = _full_parquet("C8", K9.pinned("T4C8H1.F.full_h1.parquet"))
        m = _on_key(key, c8, ["y", "tp", "lnf", "lb0", "llin"], "ряд full C8")
        _same_y_tp(key, m, "ряд full C8")
        if np.abs(m["lnf"].to_numpy(float) - fr["hh"]).max() > 0:
            raise SpecMismatch("full: ln HH½ кадра ≠ ряду F full C8")
        g = _full_parquet("C10", pinned("T4C10H1.F.full_h1.parquet"))
        mg = _on_key(key, g, ["y", "tp", "lnf"], "ряд full C10")
        _same_y_tp(key, mg, "ряд full C10")
        fr["b0c8"], fr["lin"], fr["hg"] = m["lb0"].to_numpy(float), m["llin"].to_numpy(float), mg["lnf"].to_numpy(float)
    ident = float(np.abs(fr["hh"] - 0.5 * (fr["b0c8"] + fr["lin"])).max())
    if not ident <= IDENT_TOL:
        raise SpecMismatch(f"тождество ln HH½ = ½ ln B0c8 + ½ ln LIN нарушено: max |Δ| {ident:.2e}")
    fr["ident"] = ident
    return fr


def check() -> int:
    pin_check()
    for n, v in all_pins().items():
        print(f"PIN {n} {v[:12]}")
    bad = 0
    for sc in ("dev", "full"):
        fr = frame(sc)
        key = fr["key"]
        print(f"h1 {sc}: строк {len(key)}, бумаг {key['ticker'].nunique()}, date {key['date'].min().date()}…{key['date'].max().date()}, tp ≤ {key['tp'].max().date()}, тождество HH½ max |Δ| {fr['ident']:.1e}")
        if sc != "dev":
            continue
        for nm, v in (("HG", fr["hg"]), ("HH", fr["hh"])):
            m, exp = K.m17_of(fr, v), EXPECT[nm]
            ok = abs(round(m, 5) - exp) < 1.5e-5
            bad += not ok
            print(f"  {nm}: М17 dev {m:.5f} (ARH11_A {exp:.5f}) " + ("совпало" if ok else "РАСХОЖДЕНИЕ"))
    print("OK" if not bad else f"расхождений: {bad}")
    return int(bad > 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="только чтение: sha входов против PIN, кадры, тождество HH½, М17 HG и HH½")
    if not ap.parse_args(argv).check:
        ap.error("нужен --check (модуль ничего не записывает)")
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
