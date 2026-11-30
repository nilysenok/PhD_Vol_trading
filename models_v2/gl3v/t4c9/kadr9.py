"""Р7-K9, K9-0: кадры цикла 9 (C9) по h = 1, 5, 22 — только замороженные ряды C8 (единицы dev и full-ряды) с PIN sha256 (= `hybrid.series` манифестов FIX R8).

Входы (толкование (114), классы № 146, 222 (б); живой FIX здесь НЕ читается — sha зашиты ниже, тест сверяет их с манифестами):
- h1: HH½ = ряд F единицы `T4C8H1` (прогноз RV дня d + 1, выданный в день d); пул ядер h1 P₁ = ½(ln F⁰₁ + ln L₁) = ½(`col.lf0` + `col.ll`) — только для абляций A1, A2;
- h5: P5½ = ряд F единицы `T4C8H5`; HH½ соединяется по (date, ticker) — строка того же d, не по t⁺ (О1);
- h22: M22 = ряд F единицы `T4C8H22` (= `series.M22`); P5½ соединяется по (date, ticker).
Full — `T4C8H{h}.F.full_h{h}.parquet` (date, ticker, tp, y, lnf); строк без входа другого горизонта на full — ln F ступени ≡ базе, число печатается.
Кадр dev: даты и t⁺ ≤ 2021-12-31 (иначе отказ); строки в порядке ключа единицы. Ничего не пишет."""
from __future__ import annotations

import argparse
import hashlib
import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr

ROOT = reestr.ROOT
T4 = ROOT / "data/regen/gl3v/T4"
DEV_END = pd.Timestamp("2021-12-31")
FULL_LAST_YEAR = 2025
HS = (1, 5, 22)
UNIT = {h: f"T4C8H{h}.unit_h{h}_O.pkl" for h in HS}
FULLF = {h: f"T4C8H{h}.F.full_h{h}.parquet" for h in HS}
PIN = {  # sha256 файлов C8 (`FIX_h{h}.json`, `hybrid.series`; файлы рабочей копии — ссылки на основную: перезаписывать нельзя)
    "T4C8H1.unit_h1_O.pkl": "922a6c1e7fc82d02ea92fe9b99ccc675b17d5fcc46b4f93e902f027b2259ead6",
    "T4C8H5.unit_h5_O.pkl": "8d2f125378ca315ba7e3a1703392e64d87e34f602c7c7c82484d8884da057834",
    "T4C8H22.unit_h22_O.pkl": "4d3d7bb1407b999da52f75c661adec9f13d5ccc8484adafb8c21eb680c5a3a75",
    "T4C8H1.F.full_h1.parquet": "fdc425f90202a87af1bced624fcbd7e780f5b9dfc53a1a6b87216a1ab12055f3",
    "T4C8H5.F.full_h5.parquet": "f705a838f887b5279fdcee86fdc05360986367c87dbf7a121a16657a57d74a45",
    "T4C8H22.F.full_h22.parquet": "825b3fcb112302eab116e05139f6f0720d55da6b057e93a5e4dd7ec877a1243f",
}


class NotFrozen(Exception):
    """sha256 файла C8 не совпал с PIN."""


class SpecMismatch(Exception):
    """Ключи, длина, границы dev или соединение горизонтов не сошлись."""


def pinned(name: str, base=T4) -> bytes:
    """Байты файла с проверкой sha256 по PIN (те же байты затем распаковываются, без окна между проверкой и чтением)."""
    if name not in PIN:
        raise NotFrozen(f"{name}: нет в PIN")
    raw = (base / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PIN[name]:
        raise NotFrozen(f"{name}: sha256 {got} не совпал с PIN {PIN[name]} — файл подменён или пересчитан; счёт отказан")
    return raw


def ln_of(v, name: str) -> np.ndarray:
    v = np.asarray(v, float)
    if not np.nanmedian(v) < 0:
        raise SpecMismatch(f"{name}: не ln-ряд (медиана ≥ 0)")
    return v


def unit(h: int, base=T4) -> dict:
    o = pickle.loads(pinned(UNIT[h], base))
    u = o["u"] if "u" in o else o
    k = u["key"][["date", "ticker", "y", "tp"]].reset_index(drop=True).copy()
    k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
    if k["date"].max() > DEV_END or k["tp"].max() > DEV_END:
        raise SpecMismatch(f"{UNIT[h]}: строки за границей dev 2021-12-31")
    n = len(k)
    ser = {s: ln_of(v, f"{UNIT[h]}[{s}]") for s, v in u["series"].items()}
    col = {s: ln_of(v, f"{UNIT[h]}.col[{s}]") for s, v in u["col"].items()}
    for s, v in {**ser, **col}.items():
        if len(v) != n:
            raise SpecMismatch(f"{UNIT[h]}[{s}]: длина {len(v)} ≠ {n}")
    return dict(key=k, series=ser, col=col, f_name=u["f_name"])


def full_frame(h: int, base=T4) -> pd.DataFrame:
    """Ряд full C8: date, ticker, tp, y, lnf; даты прогноза 2017–2025 (позже — не читаются)."""
    import io

    import pyarrow.parquet as pq
    d = pq.read_table(io.BytesIO(pinned(FULLF[h], base))).to_pandas()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d = d[d["date"].dt.year <= FULL_LAST_YEAR].sort_values(["date", "ticker"]).reset_index(drop=True)
    if d.duplicated(["date", "ticker"]).any() or not (d["tp"] > d["date"]).all() or d["tp"].max() >= pd.Timestamp("2026-03-02"):
        raise SpecMismatch(f"{FULLF[h]}: дубли ключа, t⁺ ≤ d или дата ≥ 2026-03-02")
    return d[["date", "ticker", "tp", "y", "lnf"]]


def join_key(key: pd.DataFrame, other_key: pd.DataFrame, v, fill, by: str = "date") -> tuple:
    """Значения `v` другого горизонта на строках `key` по (date, ticker) — строка ТОГО ЖЕ d (О1: не по t⁺). -> (значения, маска «вход есть»).
    Нет входа — `fill` (число или массив). Дубли ключа другого горизонта — отказ. `by="tp"` — запрещённый мутант (проверяется тестом)."""
    o = pd.DataFrame({"date": other_key[by].to_numpy(), "ticker": other_key["ticker"].to_numpy(), "v": np.asarray(v, float)})
    if o.duplicated(["date", "ticker"]).any():
        raise SpecMismatch("join_key: дубли (date, ticker) у входа другого горизонта")
    m = key[["date", "ticker"]].merge(o, on=["date", "ticker"], how="left", validate="one_to_one")
    ok = ~m["v"].isna().to_numpy()
    return np.where(ok, m["v"].to_numpy(), fill), ok


def _cls(key: pd.DataFrame) -> np.ndarray:
    """Класс перерыва перед t⁺ (известен на d: календарь сессий): 0 — 1 календарный день; 1 — 3 (выходные); 2 — иначе."""
    gap = (key["tp"] - key["date"]).dt.days.to_numpy()
    return np.where(gap == 1, 0, np.where(gap == 3, 1, 2)).astype(int)


def frame_dev(h: int, base=T4) -> dict:
    """Кадр dev: key, tk (коды бумаг), d, tp, y, ln-ряды `b0` (база цикла = F C8), `c1k`, + входы: h1 — `cls`; h5 — `hh`, `p1`; h22 — `p5`. Отказ, если входа нет."""
    u = unit(h, base)
    k, ser = u["key"], u["series"]
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=h, key=k, tk=pd.factorize(k["ticker"], sort=True)[0], d=ns(k["date"]), tp=ns(k["tp"]), y=k["y"].to_numpy(float), b0=ser["F"], c1k=ser["C1k"], n_in=len(k))
    if h == 1:
        fr["cls"] = _cls(k)
    elif h == 5:
        u1 = unit(1, base)
        fr["hh"], ok = join_key(k, u1["key"], u1["series"]["F"], fr["b0"])
        c1 = 0.5 * (u1["col"]["lf0"] + u1["col"]["ll"])
        fr["p1"], ok1 = join_key(k, u1["key"], c1, fr["b0"])
        if not (ok.all() and ok1.all()):
            raise SpecMismatch(f"h5: HH½ есть у {int(ok.sum())} из {len(ok)} строк dev")
        fr["n_in"] = int(ok.sum())
    else:
        if not np.array_equal(ser["F"], ser["M22"]):
            raise SpecMismatch("h22: F единицы C8 ≠ M22")
        u5 = unit(5, base)
        fr["p5"], ok = join_key(k, u5["key"], u5["series"]["F"], fr["b0"])
        if not ok.all():
            raise SpecMismatch(f"h22: P5½ есть у {int(ok.sum())} из {len(ok)} строк dev")
        fr["n_in"] = int(ok.sum())
    return fr


def frame_full(h: int, base=T4) -> dict:
    """Кадр full: как dev, но строки без входа другого горизонта получают базу (ступень ≡ базе); `n_in` — число строк со входом."""
    d = full_frame(h, base)
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=h, key=d[["date", "ticker", "y", "tp"]].reset_index(drop=True), tk=pd.factorize(d["ticker"], sort=True)[0], d=ns(d["date"]), tp=ns(d["tp"]),
              y=d["y"].to_numpy(float), b0=d["lnf"].to_numpy(float), n_in=len(d))
    if h == 1:
        fr["cls"] = _cls(d)
    elif h == 5:
        d1 = full_frame(1, base)
        fr["hh"], ok = join_key(d, d1, d1["lnf"], fr["b0"])
        fr["n_in"] = int(ok.sum())
    else:
        d5 = full_frame(5, base)
        fr["p5"], ok = join_key(d, d5, d5["lnf"], fr["b0"])
        fr["n_in"] = int(ok.sum())
    return fr


def check() -> int:
    for name in PIN:
        pinned(name)
        print(f"PIN {name} {PIN[name][:12]}")
    for h in HS:
        fr = frame_dev(h)
        print(f"h{h}: строк {len(fr['key'])}, бумаг {fr['key']['ticker'].nunique()}, date {fr['key']['date'].min().date()}…{fr['key']['date'].max().date()}, tp ≤ {fr['key']['tp'].max().date()}, "
              f"вход другого горизонта {fr['n_in']} из {len(fr['key'])}")
        ff = frame_full(h)
        print(f"h{h} full: строк {len(ff['key'])}, вход {ff['n_in']} из {len(ff['key'])}, date ≤ {ff['key']['date'].max().date()}, tp ≤ {ff['key']['tp'].max().date()}")
    print("OK: sha C8 и ключи совпали")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="только чтение: sha C8 против PIN и сверка кадров")
    if not ap.parse_args(argv).check:
        ap.error("нужен --check (модуль ничего не записывает)")
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
