"""Ставка 2015 – 03.02.2026 для правил К-017 (K12): `stavka(daty) -> (rf_cd, kr_ann)`.

Правило то же, что в `kontr/stavka.py`: kr_ann — годовая ключевая ставка (доля), последнее известное значение на дату;
rf_cd = kr_ann / 365 · календарные дни от предыдущей торговой даты ряда `daty` (для первой даты — 1).

Источники ряда kr_ann:
- 2022-01-03 … 2025-12-30 — прежний ряд «потолок» К-004 (`sverka.stavka_iz_csv`, произведение из сохранённого
  total_ret − excess_ret): значения побитно те же, что в прежнем коде, включая rf_cd на 2022-01-03 (там 1 день);
- после 2025-12-30 (до 2026-02-03) — последнее значение «потолка» (21 %), без нового источника (см. DANNYE.md);
- до 2022-01-03 — ключевая ставка ЦБ по датам вступления в силу: до 2017-12-17 `moex_discovery/.../key_rate_cbr.parquet`
  (кандидат `discovery_parquet` из `kontr/stavka.py`), с 2017-12-18 ряд владельца `fastbt/rates/key_rate_cbr_vladelec.csv`.
"""
import numpy as np
import pandas as pd

from .. import dannye, sverka, stavka as _st

NACHALO_VLADELCA = pd.Timestamp("2017-12-18")
NACHALO_VOROT = pd.Timestamp("2022-01-03")
KONEC_POTOLKA = pd.Timestamp("2025-12-30")
PERVAYA_DATA = pd.Timestamp("2014-06-01")
POSLEDNYAYA_DATA = pd.Timestamp("2026-02-03")


def ryad_do_2022():
    """Ключевая ставка (доля) по датам вступления в силу, до 2021-12-31: два источника, стык 2017-12-18."""
    disc = _st.KANDIDATY["discovery_parquet"]()
    vlad = _st.KANDIDATY["fastbt_vladelec"]()
    s = pd.concat([disc[disc.index < NACHALO_VLADELCA], vlad[vlad.index < NACHALO_VOROT]]).sort_index()
    assert s.index.is_unique
    return s


def potolok():
    """(rf_cd, kr_ann) прежнего ряда «потолок» К-004 по датам 2022-01-03 … 2025-12-30 (обрезка по границе дат)."""
    rf, kr = sverka.stavka_iz_csv()
    ok = rf.index < dannye.GRANITSA
    return rf[ok], kr[ok]


def stavka(daty, ryad="osnovnoj"):
    """(rf_cd, kr_ann). K32a: по умолчанию основной ряд — ключевая ставка по датам вступления (`stavka_klyuchevaya`);
    `ryad="prezhnij"` — прежний ряд (потолок К-004 с 2022, значения побитно прежние)."""
    if ryad == "osnovnoj":
        from . import stavka_klyuchevaya
        return stavka_klyuchevaya.stavka(daty)
    if ryad != "prezhnij":
        raise ValueError(f"ryad = {ryad!r}; допустимо 'osnovnoj', 'prezhnij'")
    return stavka_prezhnyaya(daty)


def stavka_prezhnyaya(daty):
    """(rf_cd, kr_ann) прежнего ряда — две Series с индексом `daty` (возрастающие уникальные даты 2014-06-01 … 2026-02-03)."""
    idx = pd.DatetimeIndex(daty)
    if len(idx) and (not idx.is_monotonic_increasing or idx.has_duplicates):
        raise ValueError("daty: нужны возрастающие уникальные даты")
    if len(idx) and (idx.min() < PERVAYA_DATA or idx.max() > POSLEDNYAYA_DATA):
        raise _st.StavkaOtkaz(f"даты вне {PERVAYA_DATA.date()} … {POSLEDNYAYA_DATA.date()}")
    rf_p, kr_p = potolok()
    kr = pd.Series(np.nan, index=idx)
    rf = pd.Series(np.nan, index=idx)
    ranee = idx < NACHALO_VOROT
    if ranee.any():
        kr[ranee] = _st.stavka_na_daty(ryad_do_2022(), idx[ranee])
    kr_p_ff = kr_p.reindex(kr_p.index.union(idx[~ranee])).ffill()        # после 2025-12-30 — последнее значение
    pozdnee = ~ranee
    if pozdnee.any():
        kr[pozdnee] = kr_p_ff.reindex(idx[pozdnee]).values
    cd = _st.kalendarnye_dni(idx) if len(idx) else np.array([])
    rf[:] = kr.values / 365.0 * cd
    est = idx.isin(rf_p.index)                                           # даты «потолка»: значения прежнего ряда как есть
    if est.any():
        rf[est] = rf_p.reindex(idx[est]).values
        kr[est] = kr_p.reindex(idx[est]).values
    if kr.isna().any() or rf.isna().any():
        raise _st.StavkaOtkaz("ставка не определена на части дат")
    return rf, kr
