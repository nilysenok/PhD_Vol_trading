"""Р5-C7R, K7-13: full (шкала О, 2017–2025, ключи FIX, толкование (60)) — только для принятого на dev; цепочка берётся из единицы dev, ничего не подбирается (Ж-315, (70)).

  python3 -W ignore -m models_v2.gl3v.t4c7.run_full reg <h>    регистрация пары `T4C7H<h>.F.full` (scope full) до счёта; пустая цепочка — отказ
  python3 -W ignore -m models_v2.gl3v.t4c7.run_full calc <h>   счёт full принятой ступени -> `T4C7H<h>.full_h<h>_O.pkl` -> результат в реестр

Принятая ступень — ANC (поправка уровня ℓ без блоков x, `ladder.recipe`); LIN и GBM на full требуют склада блоков full — на dev не приняты, код full для них не пишется (отказ).
↺ — к1 (C1k) на full не считается и не регистрируется: для ANC контролей R1 нет (`ladder.RULES`), к1 цикла 5 — справка dev · откат: `full_c1k` по образцу C6.
Входы: ключ и B0 — снимок цикла 5 `T4C5H<h>.full_in_h<h>.pkl` (не живой FIX); кадр C7 full — `inputs.frame(h, "full")`; ключ кадра обязан совпасть со снимком."""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c7 import inputs as I, ladder as LD, reg, run, run_in as RI, run_unit as RU
from models_v2.gl3v.t4c7.lin import Rows

PAIR = "{}F.full"


def full_path(h: int):
    return RI.OUT / f"T4C7H{h}.full_h{h}_O.pkl"


def chain_of(h: int) -> list:
    with open(run.unit_path(h), "rb") as f:
        return pickle.load(f)["chain"]


def unit_accepted(h: int) -> bool:
    """Принято = ступень прошла R1 и ворота замены (иначе F ≡ B0, ступень лишь справочная `F_c7`)."""
    with open(run.unit_path(h), "rb") as f:
        return bool(pickle.load(f)["accepted"])


def want(h: int) -> str:
    ch = chain_of(h)
    if not ch or not unit_accepted(h):
        raise C2.NotFrozen(f"h{h}: на dev ничего не принято: full-пар нет, F ≡ B0 (резерв, толкование (47))")
    if ch != ["ANC"]:
        raise C2.NotFrozen(f"h{h}: full для ступени {ch} не реализован (склад блоков full не строился)")
    return PAIR.format(LD.PREFIX[h])


def register(h: int, path=reestr.REESTR) -> str:
    i = want(h)
    reestr.register(i, "T4", "C7", "full", reg.code_sha(), reg.params_sha(), f"гибрид цикл 7 h{h}, full 2017–2025 (шкала О), принятая ступень ANC", path, h=h)
    return i


def load(h: int) -> dict:
    """Контекст full: кадр C7 full, B0 и ключ из снимка цикла 5; блоки x не нужны ANC — столбцы X пусты (NaN)."""
    fr = I.frame(h, "full")
    with open(RI.c5_snap(h), "rb") as f:
        key, s = pickle.load(f)
    key = key[["date", "ticker", "y", "tp"]].reset_index(drop=True)
    RI.check_key(fr, key)
    b0 = np.asarray(s["B0"], float)
    f0 = fr["lk"].to_numpy(float)
    if h == 5 and not np.array_equal(f0, b0):
        raise C2.SpecMismatch("h5: F⁰ full ≠ B0 снимка цикла 5")
    ns = lambda c: fr[c].to_numpy("datetime64[ns]")  # noqa: E731
    rows = Rows(pd.factorize(fr["ticker"], sort=True)[0], fr["ell"].to_numpy(float), np.full((len(fr), len(RI.COLS[h])), np.nan), f0, fr["y"].to_numpy(float), ns("date"), ns("tp"))
    return dict(h=h, scope="full", key=key, rows=rows, f0=f0, b0=b0, fr=fr, n_rows=len(key))


def compute(ctx: dict, strict: bool = True) -> dict:
    h = ctx["h"]
    f, snaps = RU.lnf(ctx, "ANC", "ANC", LD.recipe(h, "ANC"))
    ser = {"B0": ctx["b0"], "F0": ctx["f0"], "F": f}
    sc = {k: RU.sc_of(ctx, v, strict) for k, v in ser.items()}
    return dict(h=h, scale="O", window="full", chain=["ANC"], series=ser, scores=sc, rfit=pd.DataFrame(snaps), grid=RU.grid(ctx, "ANC", f, strict), n_rows=ctx["n_rows"],
                key=ctx["key"].copy())


def calc(h: int, path=reestr.REESTR) -> dict:
    i = want(h)
    if (i, str(h)) not in {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg"}:
        raise C2.NotFrozen(f"{i}: не зарегистрировано до расчёта")
    if full_path(h).exists():
        raise FileExistsError(f"{full_path(h).name} уже есть: перезапись отказана")
    u = compute(load(h))
    with open(full_path(h), "xb") as f:
        pickle.dump(u, f)
    reestr.record(i, float(u["scores"]["F"]["d1"]), path, h=h)
    return u


def main(a: list) -> None:
    if len(a) != 2 or a[0] not in ("reg", "calc") or not a[1].isdigit() or int(a[1]) not in LD.HS:
        raise SystemExit(__doc__)
    h = int(a[1])
    if a[0] == "reg":
        print("зарегистрировано:", register(h))
    else:
        u = calc(h)
        print("full ANC F m17", u["scores"]["F"]["m17"], "B0", u["scores"]["B0"]["m17"], "rows", u["n_rows"])


if __name__ == "__main__":
    main(sys.argv[1:])
