"""L6: ключевая ставка по датам вступления в силу и отрезки, где ряд печати ей не равен.

Источники (проценты годовых, ступенчато): ряд владельца `fastbt/rates/key_rate_cbr_vladelec.csv` — до его последней даты;
после неё — `docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv`. На пересечении файлы обязаны совпадать, иначе отказ.
Строки с датой после 03.02.2026 не применяются (chitat_stavku). Исходного cbr_key_rate.parquet в ветке нет.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_yadro as Y  # noqa: E402
import l6_vhod as I  # noqa: E402
from a_obshchee import F_STAVKA, Otkaz, chitat_stavku  # noqa: E402

F_VLADELEC = Y.RATE_VLADELEC
TOL = 1e-9
RASH_COLS = ["data_nachala", "data_konca", "stavka_pechati_pct", "klyuchevaya_stavka_pct", "raznost_pp", "chislo_dat"]


def klyuchevaya_stavka(vladelec=F_VLADELEC, vtoroj=F_STAVKA):
    """Дневной ряд ключевой ставки по датам вступления в силу, % годовых, до 03.02.2026: файл владельца до его последней даты,
    далее второй файл. Нет общих дат или значения на общих датах различаются — Otkaz (молчаливой склейки нет)."""
    a, b = (chitat_stavku(p)[0] * 100 for p in (vladelec, vtoroj))
    konec_a = pd.to_datetime(pd.read_csv(vladelec, comment="#")["data_vstupleniya"]).max()
    obshchie = b.index.intersection(a.index)
    obshchie = obshchie[obshchie <= konec_a]
    if not len(obshchie):
        raise Otkaz(f"ключевая ставка: у {Path(vladelec).name} (до {konec_a.date()}) и {Path(vtoroj).name} нет общих дат — сверить нельзя")
    razn = (a[obshchie] - b[obshchie]).abs()
    if (razn > TOL).any():
        d = razn[razn > TOL].index[0]
        raise Otkaz(f"ключевая ставка: файлы расходятся на {int((razn > TOL).sum())} датах из {len(obshchie)}; первая {d.date()}: "
                    f"{a[d]:.2f} % ≠ {b[d]:.2f} % — расчёт отказан")
    return pd.concat([a[a.index <= konec_a], b[b.index > konec_a]])


def ryad_rascheta(rf, dni=None):
    """Ряд rf на датах расчёта периода 2 (START … LAST); dni — торговые даты позиций (без них — все даты ряда)."""
    r = rf[(rf.index >= I.START) & (rf.index <= I.LAST)].sort_index()
    return r[r.index.isin(dni)] if dni is not None else r


def otrezki_rashozhdeniya(r, kl):
    """Отрезки подряд идущих дат ряда r (доля годовых), на которых он не равен ключевой ставке kl (% годовых): даты, ставка ряда,
    ключевая, разность в п. п., число дат. Даты без ключевой ставки — Otkaz (пропуск не считается «равно»)."""
    pct, k = (r * 100).round(6), kl.reindex(r.index).round(6)
    if k.isna().any():
        raise Otkaz(f"ключевая ставка: нет значения на {int(k.isna().sum())} датах расчёта (первая {k[k.isna()].index[0].date()})")
    ne = (pct - k).abs() > TOL
    kluch = ((ne != ne.shift()) | (pct != pct.shift()) | (k != k.shift())).cumsum()
    rows = [{"data_nachala": g.index[0].date().isoformat(), "data_konca": g.index[-1].date().isoformat(),
             "stavka_pechati_pct": float(pct[g.index[0]]), "klyuchevaya_stavka_pct": float(k[g.index[0]]),
             "raznost_pp": float(pct[g.index[0]] - k[g.index[0]]), "chislo_dat": len(g)}
            for _, g in r.groupby(kluch) if ne[g.index[0]]]
    return pd.DataFrame(rows, columns=RASH_COLS)
