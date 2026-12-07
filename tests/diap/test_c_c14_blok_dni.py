"""Ц21б: объём 30-минутного блока не берёт бары других дней (c_blok.obem_bloka). Синтетика из трёх дней с дырами на стыках.

Модуль загружается из ТЕКСТА файла (каталог C_DIAP_SKRIPTY или репозиторий) без sys.path: тест не зависит от порядка файлов в прогоне
(другие тесты ставят путь репозитория первым, и подмена копии через sys.path молча не работает — отчёт c14_ocenka_kod.md п. 2).
Мутация аналитика: ключ блока `_minuty(bary) // 30` без дня — сумма по всем дням. Должна ронять проверку.
"""
import os
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SK = Path(os.environ.get("C_DIAP_SKRIPTY") or Path(__file__).resolve().parents[2] / "scripts/diap")
STROKA_KLYUCHA = 'klyuch = vr.dt.normalize().astype("int64").to_numpy() * 1000 + _minuty(bary) // 30'
OP = {"vwap": "den", "otkl_atr": 1.0, "rezhim": "otskok"}


def zagruzit(zamena=None):
    src = (SK / "c_blok.py").read_text(encoding="utf-8")
    if zamena:
        assert zamena[0] in src
        src = src.replace(*zamena)
    m = types.ModuleType("c_blok_dni")
    exec(compile(src, "c_blok_dni", "exec"), m.__dict__)
    return m


def den(data, a, n, v, zakr=()):
    t = pd.date_range(f"{data} {a}", periods=n, freq="10min")
    c = np.full(n, 100.0)
    c[list(zakr)] = 97.0
    return pd.DataFrame({"vremya": t, "open": 100.0, "high": 101.0, "low": 96.0, "close": c, "volume": float(v),
                         "atr": 2.0, "vwap_den": 100.0, "obem_sr": 1.0})


def tri_dnya(v2=100, v3=10000):
    """День 1: 10:00–11:10 (кончается раньше, блок 11:00 из двух баров), закрытия 10:20 вне зоны, 10:50 в зоне.
    День 2: 11:20–11:50 (начинается позже, блок 11:00 — один бар 11:20). День 3: 10:00–12:00."""
    d1 = den("2021-03-01", "10:00", 8, 1, zakr=(2,))
    d2 = den("2021-03-02", "11:20", 4, v2)
    d3 = den("2021-03-03", "10:00", 13, v3)
    return pd.concat([d1, d2, d3], ignore_index=True)


def ozhidaemoe(b):
    """Независимо от модуля: сумма по (календарный день, ⌊минуты/30⌋)."""
    vr = b["vremya"]
    g = [vr.dt.date, (vr.dt.hour * 60 + vr.dt.minute) // 30]
    return b.groupby(g)["volume"].transform("sum").to_numpy(dtype=float)


def proverki(M):
    b = tri_dnya()
    v = M.obem_bloka(b)
    assert list(v) == list(ozhidaemoe(b))
    # руками: день 1 — блок 10:00 (3 бара), 10:30 (3), 11:00 (2); день 2 — блок 11:00: один бар 11:20 → 100, блок 11:30: 3 бара → 300
    assert list(v[:8]) == [3.0] * 6 + [2.0] * 2
    assert list(v[8:12]) == [100.0] + [300.0] * 3
    assert list(v[12:15]) == [30000.0] * 3
    # порча объёма и цен будущих дней не меняет объём и события предыдущих
    rng = np.random.default_rng(5)
    isporch = tri_dnya()
    isporch.loc[8:, ["volume", "close", "vwap_den", "atr"]] = rng.uniform(1, 500, size=(len(b) - 8, 4))
    assert list(M.obem_bloka(isporch)[:8]) == list(v[:8])
    assert list(M.sobytiya_m30(isporch, OP)[0][:8]) == list(M.sobytiya_m30(b, OP)[0][:8])
    # порог фильтра: блок 11:00 дня 2 — один бар (100 при пороге 3), чужие дни его не поднимают
    m1 = M.maska_obema_bloka(tri_dnya(v2=2.0, v3=1.0), 1.0)
    assert not m1[8]  # 2 < 3, хотя 1 + 1 + 2 из дня 1 дали бы 4


def test_obem_bloka_tolko_svoego_dnya_na_nastoyashchem_kode():
    proverki(zagruzit())


def test_mutaciya_kluch_bez_dnya_lovitsya():
    # мутация аналитика: ключ блока без дня — объём всех дней
    with pytest.raises(AssertionError):
        proverki(zagruzit((STROKA_KLYUCHA, "klyuch = _minuty(bary) // 30")))


def test_mutaciya_kluch_na_nastoyashchem_tekste_sovpadaet():
    # без подмены (заменяем строку на себя) проверка проходит: тест не ловит ложно
    proverki(zagruzit((STROKA_KLYUCHA, STROKA_KLYUCHA)))
