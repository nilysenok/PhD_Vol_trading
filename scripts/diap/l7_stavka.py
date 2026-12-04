"""L7: ряд ставки для оценки вариантов.

По умолчанию: до 30.12.2025 — `rf_daily·365` из msp_positions.parquet (ряд печати), дальше — по датам вступления
в силу из csv проекта. `--stavka <файл>` (csv или parquet) заменяет ряд на ВСЁМ периоде расчёта; файл, который не
начинается не позже первой даты позиций, — отказ (ничего не заполняется задним числом).
Строки файла после 03.02.2026 не применяются: это справочник дат вступления (число таких строк возвращается).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_yadro as Y  # noqa: E402
import l3_proverka as pr  # noqa: E402

STAVKA_HVOST = Y.ROOT / "docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv"
MSP_POZICII = Y.STR / "msp/msp_positions.parquet"
STOLBCY_DATY = ("data_vstupleniya", "date", "data")
STOLBCY_STAVKI = ("stavka_pct", "stavka", "rate", "key_rate")  # проценты годовых


def chitat_fajl(path):
    """(дневной ряд, доля годовых, по 03.02.2026; число строк файла позже 03.02.2026 — они не применяются)."""
    p = Path(path)
    try:
        f = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, comment="#")
    except (OSError, ValueError) as e:
        raise pr.OtkazVhoda(f"ставка: файл {p} не читается ({type(e).__name__})") from e
    f = f.reset_index() if f.index.name else f
    dc = next((c for c in STOLBCY_DATY if c in f.columns), None)
    rc = next((c for c in STOLBCY_STAVKI if c in f.columns), None)
    if dc is None or rc is None:
        raise pr.OtkazVhoda(f"ставка: в {p.name} нет столбцов даты {STOLBCY_DATY} и ставки {STOLBCY_STAVKI}")
    if f[rc].isna().any() or f[dc].isna().any():
        raise pr.OtkazVhoda(f"ставка: в {p.name} есть пустые значения")
    s = pd.Series(f[rc].astype(float).values / 100.0, index=pd.to_datetime(f[dc])).sort_index()
    pozdnie = int((s.index > Y.LAST).sum())
    s = s[s.index <= Y.LAST]
    if s.empty:
        raise pr.OtkazVhoda(f"ставка: в {p.name} нет строк до {Y.LAST.date()}")
    return s.reindex(pd.date_range(s.index[0], Y.LAST)).ffill(), pozdnie


def proverit_pokrytie(ryad, dni, imya):
    """Ряд должен покрывать каждый день расчёта; заполнения назад (bfill в l2_yadro.finish) не допускается."""
    nachalo = pd.Timestamp(dni.min())
    if ryad.index.min() > nachalo:
        raise pr.OtkazVhoda(f"ставка: {imya} начинается {ryad.index.min().date()}, период расчёта — с "
                            f"{nachalo.date()}; ряд не покрывает период, заполнение не делается")
    if ryad.reindex(dni).isna().any():
        raise pr.OtkazVhoda(f"ставка: {imya} не покрывает все даты расчёта")


def stavka(fajl, dni):
    """(ряд ставки, строк файла позже 03.02.2026) для дат расчёта `dni` (DatetimeIndex)."""
    if fajl is not None:
        ryad, pozdnie = chitat_fajl(fajl)
        proverit_pokrytie(ryad, dni, f"файл {Path(fajl).name}")
        return ryad, pozdnie
    st = Y.load_rf_stored()
    hv, pozdnie = chitat_fajl(STAVKA_HVOST)
    ryad = pd.concat([st, hv[hv.index > st.index.max()]])
    proverit_pokrytie(ryad, dni, "ряд по умолчанию")
    return ryad, pozdnie


def hashi_stavki(fajl):
    """SHA-256 входов ставки для раздела оценки манифеста."""
    if fajl is not None:
        return {"stavka_fajl_sha256": pr.sha256(fajl)}
    return {"stavka_p1_sha256": pr.sha256(MSP_POZICII), "stavka_hvost_sha256": pr.sha256(STAVKA_HVOST)}
