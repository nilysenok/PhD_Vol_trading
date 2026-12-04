"""Ключевая ставка: проверка кандидатов против сохранённого total_ret − excess_ret (K1, шаг 6).

Молчаливого умолчания (16 %) нет: нет ряда или ряд не покрывает даты — отказ.
Проверка: python3 -m moex_volatility.kontr.stavka
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye

KOREN = dannye.KOREN
ETALON_CSV = dannye.DATA / "msp" / "perstrat_daily_returns" / "S1_A_W1_EW_inst.csv"
DOPUSK = 1e-9


class StavkaOtkaz(Exception):
    pass


def kalendarnye_dni(daty):
    """Календарных дней от предыдущей торговой даты; для первой — 1 (как в stage5b)."""
    d = pd.DatetimeIndex(daty)
    cd = np.ones(len(d))
    if len(d) > 1:
        cd[1:] = np.diff(d.values).astype("timedelta64[D]").astype(float)
    return cd


def _vladelec():
    df = pd.read_csv(KOREN / "fastbt" / "rates" / "key_rate_cbr_vladelec.csv", comment="#")
    s = pd.Series(df["stavka_pct"].values / 100.0, index=pd.to_datetime(df["data_vstupleniya"]))
    return s.sort_index()


def _fig40():
    df = pd.read_csv(KOREN / "figures" / "final" / "fig_4_0_key_rate.csv")
    return pd.Series(df["key_rate_pct"].values / 100.0, index=pd.to_datetime(df["date"])).sort_index()


def _discovery():
    df = pd.read_parquet(KOREN / "moex_discovery" / "data" / "external" / "macro" / "raw"
                         / "key_rate_cbr.parquet")
    return pd.Series(df["value"].values / 100.0, index=pd.to_datetime(df["date"])).sort_index()


KANDIDATY = {"fastbt_vladelec": _vladelec, "fig_4_0": _fig40, "discovery_parquet": _discovery}


def stavka_na_daty(ryad, daty):
    """Годовая ставка (доля) на даты: последнее известное значение; до начала ряда — отказ."""
    r = ryad.reindex(pd.DatetimeIndex(daty).union(ryad.index)).ffill().reindex(pd.DatetimeIndex(daty))
    if r.isna().any():
        raise StavkaOtkaz(f"ряд не покрывает {int(r.isna().sum())} дат, первая {r[r.isna()].index[0].date()}")
    return r.values.astype(float)


def rf_za_den(ryad, daty):
    """Ставка · календарные дни / 365 за каждый торговый день (то, что вычитается из total)."""
    return stavka_na_daty(ryad, daty) / 365.0 * kalendarnye_dni(daty)


def etalon_rf(path=ETALON_CSV):
    """Сохранённая разность total_ret − excess_ret по дням."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return (df["total_ret"] - df["excess_ret"]).astype(float)


def proverit(ryad, etalon):
    """Максимум модуля разности по дням между rf_za_den(ряд) и эталоном."""
    return float(np.max(np.abs(rf_za_den(ryad, etalon.index) - etalon.values)))


def vybrat(path=ETALON_CSV):
    """Вернуть (имя, ряд_ставки | None, таблица проверки, статус)."""
    et = etalon_rf(path)
    tab = []
    for name, f in KANDIDATY.items():
        try:
            tab.append((name, proverit(f(), et)))
        except StavkaOtkaz as e:
            tab.append((name, float("inf")))
            print(f"  {name}: {e}")
    luchshij = min(tab, key=lambda t: t[1])
    if luchshij[1] <= DOPUSK:
        return luchshij[0], KANDIDATY[luchshij[0]](), tab, "воспроизводит"
    return "proizvedenie_iz_csv", None, tab, "потолок"


if __name__ == "__main__":
    name, ryad, tab, status = vybrat()
    for n, m in tab:
        print(f"{n}: max|rf_cd - (total-excess)| = {m:.3e}")
    print(f"выбран: {name}; статус: {status}")
