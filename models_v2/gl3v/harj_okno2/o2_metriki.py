"""HARJ-OKNO2: показатели карточки из рядов окон. Определения — функции `harj_okno.ok_metriki` (QLIKE через `common.evalq.align`, М17 через `common.m17`, год — по дате прогноза, замены — по всем строкам ряда); они зависят только от
рядов, кроме списка окон и базового, которые берут из `ok_spec` старого пакета: на время сборки таблиц эти две константы подменяются окнами карточки OKNO2 (`based`; подмена снимается всегда). Старый пакет не правится."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_okno import ok_metriki as MK, ok_spec as OS

from . import o2_spec as S


def based():
    """Контекст: `ok_spec.BASE` и `ok_spec.IDS` — окна OKNO2 (O2.W62 — базовая)."""
    return mock.patch.multiple(OS, BASE=S.BASE, IDS=S.IDS)


def tables(R: dict) -> dict:
    """OKNO2_M17, _GODA, _TIKERY, _T2019, _PARY_ZAMENY и _RAS (окно 62 месяца против расширяющегося по годам)."""
    with based():
        T = {"m17": MK.m17_table(R), "goda": MK.goda_table(R), "tikery": MK.tickers_table(R), "t2019": MK.test_table(R), "pary": MK.pary_zameny_table(R)}
    T["ras"] = ras_table(R)
    return T


def year_frame(r: dict, h: int, y: int) -> pd.DataFrame:
    """Строки ряда окна за год даты прогноза: 2017–2025 — full, 2026 — якорь."""
    d = r["y2026"][h] if y == S.K.YEAR_2026 else r["full"][h]
    d = d[pd.to_datetime(d["date"]).dt.year == y]
    return d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def ras_table(R: dict) -> pd.DataFrame:
    """Год × h: пар на регрессию у окна 62 месяца и у расширяющегося (медиана по бумагам; равны ли по каждой бумаге) и равны ли ряды прогнозов года (те же строки, `f` и признак замены побитно)."""
    rows = []
    for y in S.YEARS_B:
        for h in S.HORIZONS:
            a, b = year_frame(R[S.BASE], h, y), year_frame(R[S.RAS], h, y)
            na, nb = a.drop_duplicates("ticker").set_index("ticker")["n_train"], b.drop_duplicates("ticker").set_index("ticker")["n_train"]
            same = len(a) == len(b) and bool((a["ticker"].to_numpy() == b["ticker"].to_numpy()).all() and (a["date"].to_numpy() == b["date"].to_numpy()).all()
                                             and np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()) and np.array_equal(a["repl"].to_numpy(), b["repl"].to_numpy()))
            rows.append({"god": y, "h": h, "n_par_med_okno62": float(na.median()), "n_par_med_rasshir": float(nb.median()), "pary_ravny_po_bumagam": bool(na.equals(nb)), "ryady_ravny": same, "n_strok": len(a)})
    return pd.DataFrame(rows)
