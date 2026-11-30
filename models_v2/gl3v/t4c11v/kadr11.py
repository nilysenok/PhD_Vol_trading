"""Р7-K11V, K11V1-0: кадр h22 цикла C11 (угол В1): HS22 (база B0), M22, P5½ дня d и очищенная цель подгонки ȳ₁₀ (карточка `C11_CARD_h22_V1.md`, разд. 1).

Входы — только замороженные ряды C8 (PIN `t4c9.kadr9`, = `hybrid.series` манифестов FIX R8) и сверка HS22 с рядом единицы / full C9 (свой PIN ниже). Живой FIX не читается (классы № 146, 222 (б)).
- M22 — ряд F единицы `T4C8H22` (full: `T4C8H22.F.full_h22.parquet`); P5½ — ряд F единицы `T4C8H5`, соединение по (date, ticker), строка ТОГО ЖЕ d (не по t⁺, О1);
  HS22 = ⅔ ln M22 + ⅓ ln P5½(d) (`t4c9.stupeni.hs22`; равен ряду HS22 единицы C9 — `--check`); ℓ5 = ln P5½ − ln M22 (прогнозы, выпущенные в день d; цель y не входит).
- ȳ₁₀(t⁺) — среднее RV строк бумаги [t⁺ − 10, t⁺ + 10] (включая t⁺), не меньше 11 значений, RV ≤ 0 → NaN (панель `common.data.load(scope, "mix")`, столбец `rv`, даты ≤ 2025-12-31);
  `close` — дата строки t⁺ + 10 той же бумаги (NaT — строки нет: пара вне пула подгонки).
Кадр dev: даты и t⁺ ≤ 2021-12-31 (иначе отказ), 21 097 строк; full — ключи FIX = снимок C8 (39 488), даты ≤ 2025-12-31; даты ≥ 2026-03-02 не читаются. Ничего не пишет."""
from __future__ import annotations

import argparse
import hashlib
import io
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.common import data, reestr
from models_v2.gl3v.t4c9 import kadr9 as K9, stupeni as ST

ROOT = reestr.ROOT
T4 = K9.T4
DEV_END, FULL_END, STOP = pd.Timestamp("2021-12-31"), pd.Timestamp("2025-12-31"), pd.Timestamp("2026-03-02")
END = {"dev": DEV_END, "full": FULL_END}
K = 10
PIN9 = {  # sha256 файлов C9 h22 (сверка HS22); файлы рабочей копии — ссылки на основную: перезаписывать нельзя
    "T4C9H22.unit_h22_O.pkl": "fe31c178d6b756ce3a4aad67ada118728f2641d6054d50ea688c1dcf445fb40d",
    "T4C9H22.F.full_h22.parquet": "02d5d0d6d0682428a5480d9d375f16e8bfb3d0089cd5098de7474eba81b35864",
}
PIN = {n: K9.PIN[n] for n in ("T4C8H5.unit_h5_O.pkl", "T4C8H22.unit_h22_O.pkl", "T4C8H5.F.full_h5.parquet", "T4C8H22.F.full_h22.parquet")} | PIN9
EXPECT = {"HS22": 0.49577, "M22": 0.51090}                              # просмотр ARH11_V1 (VERIFY_C9): М17 dev, 5 знаков


class NotFrozen(Exception):
    """sha256 входа не совпал с PIN."""


class SpecMismatch(Exception):
    """Ключи, длины или границы окна не сошлись."""


def pinned(name: str) -> bytes:
    if name in K9.PIN:
        try:
            return K9.pinned(name)
        except K9.NotFrozen as e:
            raise NotFrozen(str(e)) from e
    if name not in PIN9:
        raise NotFrozen(f"{name}: нет в PIN")
    raw = (T4 / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN9[name]:
        raise NotFrozen(f"{name}: sha256 {got} не совпал с PIN {PIN9[name]}: файл подменён или пересчитан; счёт отказан")
    return raw


def inputs_sha() -> str:
    return hashlib.sha256("".join(f"{k}:{v}" for k, v in sorted(PIN.items())).encode()).hexdigest()


@lru_cache(maxsize=2)
def panel(scope: str) -> pd.DataFrame:
    """Дневная RV панели (date, ticker, rv), даты ≤ границы окна, по бумаге и дате; RV ≤ 0 → NaN."""
    p = data.load(scope, features="mix")[["date", "ticker", "rv"]]
    p = p[p["date"] <= END[scope]].sort_values(["ticker", "date"]).reset_index(drop=True)
    if p["date"].max() > END[scope]:
        raise SpecMismatch(f"панель {scope}: дата за границей окна")
    p["rv"] = p["rv"].where(p["rv"] > 0)
    return p


def cleaned_target(p: pd.DataFrame, key: pd.DataFrame, k: int = K) -> tuple:
    """-> (ȳ_k по строкам ключа, дата строки t⁺ + k). Окно [t⁺ − k, t⁺ + k] по строкам бумаги, не меньше k + 1 значений; нет строки t⁺ или t⁺ + k — NaN / NaT."""
    q = p.copy()
    g = q.groupby("ticker", sort=False)
    q["s"] = g["rv"].transform(lambda s: s.rolling(2 * k + 1, center=True, min_periods=k + 1).mean())
    q["e"] = g["date"].shift(-k)
    m = pd.DataFrame({"date": key["tp"].to_numpy(), "ticker": key["ticker"].to_numpy()}).merge(q[["date", "ticker", "s", "e"]], on=["date", "ticker"], how="left", validate="many_to_one")
    return m["s"].to_numpy(float), m["e"].to_numpy("datetime64[ns]")


def frame(scope: str = "dev", k: int = K) -> dict:
    """Кадр: key (date, ticker, y, tp), tk, d, tp, y, m22 (ln M22), p5 (ln P5½ дня d), b0 = ln HS22, l5 = p5 − m22, yb = ȳ_k, close (t⁺ + k), n_in — строк с входом P5½."""
    if scope not in END:
        raise ValueError(f"scope = {scope!r}: допустимы {tuple(END)}")
    try:
        base = K9.frame_dev(22) if scope == "dev" else K9.frame_full(22)
    except K9.NotFrozen as e:
        raise NotFrozen(str(e)) from e
    key = base["key"].reset_index(drop=True)
    if key["date"].max() > END[scope] or key["tp"].max() >= STOP or (scope == "dev" and key["tp"].max() > DEV_END):
        raise SpecMismatch(f"h22 {scope}: строки за границей окна")
    m22, p5 = np.asarray(base["b0"], float), np.asarray(base["p5"], float)
    fr = dict(h=22, scope=scope, key=key, tk=base["tk"], d=base["d"], tp=base["tp"], y=base["y"], m22=m22, p5=p5, n_in=base["n_in"])
    fr["b0"] = ST.hs22({"b0": m22, "p5": p5})
    fr["l5"] = p5 - m22
    fr["yb"], fr["close"] = cleaned_target(panel(scope), key, k)
    cl = fr["close"][~np.isnat(fr["close"])]
    if len(cl) and (cl.max() >= np.datetime64(STOP) or (scope == "dev" and cl.max() > np.datetime64(DEV_END))):
        raise SpecMismatch(f"h22 {scope}: окно ȳ за границей")
    return fr


def m17_of(fr: dict, lnf) -> float:
    return ST.m17_of(fr["tk"], fr["y"], np.asarray(lnf, float))


def c9_series(scope: str) -> pd.DataFrame:
    """HS22 цикла 9 (date, ticker, ln F) из PIN-файла единицы (dev) или full."""
    if scope == "dev":
        o = pickle.loads(pinned("T4C9H22.unit_h22_O.pkl"))
        u = o["u"] if "u" in o else o
        d = u["key"][["date", "ticker"]].copy()
        d["v"] = np.asarray(u["series"]["HS22"], float)
    else:
        d = pq.read_table(io.BytesIO(pinned("T4C9H22.F.full_h22.parquet"))).to_pandas()[["date", "ticker", "lnf"]].rename(columns={"lnf": "v"})
    d["date"] = pd.to_datetime(d["date"])
    return d


def hs22_vs_c9(fr: dict) -> float:
    """max |ln HS22 кадра − ln HS22 C9| на строках кадра (нет строки в C9 — отказ)."""
    c9 = c9_series(fr["scope"])
    m = fr["key"][["date", "ticker"]].merge(c9, on=["date", "ticker"], how="left", validate="one_to_one")
    if m["v"].isna().any():
        raise SpecMismatch(f"HS22 C9: нет строк у {int(m['v'].isna().sum())} из {len(m)}")
    return float(np.abs(m["v"].to_numpy(float) - fr["b0"]).max())


def check() -> int:
    for n in PIN:
        pinned(n)
        print(f"PIN {n} {PIN[n][:12]}")
    bad = 0
    for sc in ("dev", "full"):
        fr = frame(sc)
        cl = fr["close"]
        print(f"h22 {sc}: строк {len(fr['key'])}, бумаг {fr['key']['ticker'].nunique()}, date {fr['key']['date'].min().date()}…{fr['key']['date'].max().date()}, tp ≤ {fr['key']['tp'].max().date()}, "
              f"вход P5½ {fr['n_in']} из {len(fr['key'])} (без входа {len(fr['key']) - fr['n_in']}: HS22 ≡ M22)")
        print(f"  ȳ₁₀: есть у {int(np.isfinite(fr['yb']).sum())}, пара вне пула (нет строки t⁺ + 10) у {int(np.isnat(cl).sum())}; close ≤ {pd.Timestamp(cl[~np.isnat(cl)].max()).date()}")
        dd = hs22_vs_c9(fr)
        ok = dd < 1e-12
        bad += not ok
        print(f"  HS22 ≡ единица/full C9: max |Δ ln F| {dd:.2e} " + ("совпало" if ok else "РАСХОЖДЕНИЕ"))
        if sc == "dev":
            for nm, v in (("HS22", fr["b0"]), ("M22", fr["m22"])):
                m = m17_of(fr, v)
                ok = abs(round(m, 5) - EXPECT[nm]) < 1.5e-5
                bad += not ok
                print(f"  {nm}: М17 dev {m:.5f} (просмотр {EXPECT[nm]:.5f}) " + ("совпало" if ok else "РАСХОЖДЕНИЕ"))
    print("OK" if not bad else f"расхождений: {bad}")
    return int(bad > 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="только чтение: sha входов против PIN, кадры dev и full, HS22 против C9, просмотренные точки")
    if not ap.parse_args(argv).check:
        ap.error("нужен --check (модуль ничего не записывает)")
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
