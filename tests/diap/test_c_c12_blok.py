"""Ц17в: сигнал по 30-минутному блоку `c_blok` (C_KONTRAKT_DOP5.md, раздел 4). Синтетика: W = 100, ATR = 2, зона «низ» — close <= 98.

Бары одного дня 10:00 … 12:00 (индекс i — начало 10:00 + 10·i минут): закрытия блоков — 10:20 (2), 10:50 (5), 11:20 (8), 11:50 (11).
Мутации (подмена текста модуля в памяти; каждая обязана ронять `proverki`): закрытие на :10/:40, блоки с :10, объём одного бара,
сравнение с предыдущим 10-минутным баром, порог без множителя 3.
"""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SK = os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap")
sys.path.insert(0, SK)
import c_blok as B  # noqa: E402

OP = {"vwap": "den", "otkl_atr": 1.0, "rezhim": "otskok"}


def bary(zakr=(), den="2021-03-01", ubrat=(), obem=None, a="10:00", n=13):
    """close = 100, кроме индексов из `zakr` (= 97); `ubrat` — индексы без бара; `obem` — {i: volume}."""
    t = pd.date_range(f"{den} {a}", periods=n, freq="10min")
    c = np.full(n, 100.0)
    c[list(zakr)] = 97.0
    v = np.ones(n)
    for i, x in (obem or {}).items():
        v[i] = x
    b = pd.DataFrame({"vremya": t, "open": 100.0, "high": 101.0, "low": 96.0, "close": c, "volume": v, "atr": 2.0, "vwap_den": 100.0, "obem_sr": 1.0})
    return b.drop(index=list(ubrat)).reset_index(drop=True)


def napr(b, op=OP):
    return list(B.sobytiya_m30(b, op)[0])


def proverki(M):
    n = lambda b, op=OP: list(M.sobytiya_m30(b, op)[0])  # noqa: E731
    # 11:00, 11:10, 11:20: событие только на 11:20 (i = 8); на 10-минутных барах 11:00, 11:10 — нет
    b = bary(zakr=(6, 7, 8))
    assert n(b) == [0] * 8 + [1] + [0] * 4
    napr_, sila, iur = M.sobytiya_m30(b, OP)
    assert sila[8] == 1.5 and sila.sum() == 1.5 and set(iur) == {-1}
    # нет бара 11:10 — событие всё равно на 11:20; объём — сумма имеющихся
    b = bary(zakr=(8,), ubrat=(7,), obem={6: 1.0, 8: 4.0})
    assert n(b) == [0] * 7 + [1] + [0] * 4 and list(M.obem_bloka(b))[7] == 5.0
    # нет бара 11:20 — события нет; 11:50 сравнивается с 10:50, а не с блоком без закрытия
    assert n(bary(zakr=(8,), ubrat=(8,))) == [0] * 12
    assert n(bary(zakr=(11,), ubrat=(8,))) == [0] * 10 + [1, 0]
    assert n(bary(zakr=(5, 8, 11), ubrat=(8,))) == [0] * 5 + [1] + [0] * 6  # 10:50 — событие (10:20 вне зоны), 11:50 — зона уже была
    # зона была на 10:50 — на 11:20 события нет (на 10:50 само событие); зона на 10-минутном 11:10, но не на 10:50 — событие есть
    assert n(bary(zakr=(5, 8))) == [0] * 5 + [1] + [0] * 7
    assert n(bary(zakr=(7, 8))) == [0] * 8 + [1] + [0] * 4
    assert n(bary(zakr=(7, 8), ubrat=())) == n(bary(zakr=(7, 8)))
    # у первого закрытия «до» нет (10:20, i = 2) — события нет
    assert n(bary(zakr=(2,)))[2] == 0
    # короткая сторона: выше W + ATR
    b = bary()
    b.loc[8, "close"] = 103.0
    assert n(b)[8] == -1
    # объём блока: сумма трёх баров 11:00 + 11:10 + 11:20 = 1 + 2 + 4; 11:30 … 11:50 = 8 + 16 + 32
    v = M.obem_bloka(bary(obem={6: 1.0, 7: 2.0, 8: 4.0, 9: 8.0, 10: 16.0, 11: 32.0}))
    assert list(v[6:12]) == [7.0] * 3 + [56.0] * 3 and list(v[:6]) == [3.0] * 6
    # событие через границу дня: закрытие 18:50 вчера (не зона) → 10:20 сегодня (зона) — событие
    vch = bary(den="2021-03-01", a="18:00", n=6)
    sg = bary(zakr=(2,), den="2021-03-02")
    b = pd.concat([vch, sg], ignore_index=True)
    assert n(b)[6 + 2] == 1


def test_proverki_na_nastoyashchem_kode():
    proverki(B)


@pytest.mark.parametrize("staroe,novoe", [
    ("% 30 == 20)", "% 30 == 10)"),
    ("_minuty(bary) // 30", "(_minuty(bary) - 10) // 30"),
    ("summa[k] = summa.get(k, 0.0) + x", "summa[k] = x"),
    ("t, p = zakr[1:], zakr[:-1]", "t, p = np.arange(1, n), np.arange(0, n - 1)"),
])
def test_mutaciya_bloka_lovitsya(staroe, novoe):
    src = (Path(SK) / "c_blok.py").read_text(encoding="utf-8")
    assert staroe in src
    m = types.ModuleType("c_blok_mut")
    exec(compile(src.replace(staroe, novoe), "c_blok_mut", "exec"), m.__dict__)
    with pytest.raises(AssertionError):
        proverki(m)


def test_porcha_barov_posle_t_ne_menyaet_sobytiya_do_t():
    rng = np.random.default_rng(3)
    b = bary(zakr=(7, 8, 11))
    x = napr(b)
    isporch = b.copy()
    isporch.loc[9:, ["close", "volume", "vwap_den", "atr"]] = rng.uniform(1, 500, size=(len(b) - 9, 4))
    assert napr(isporch)[:9] == x[:9] and list(B.obem_bloka(isporch))[:9][:8] == list(B.obem_bloka(b))[:9][:8]


def test_filtr_obema_bloka_porog_s_mnozhitelem_3():
    # V_blok >= k · 3 · obem_sr; k = 1: сумма 3 проходит ровно по равенству, 2.9 — нет; отсутствующий бар порог не уменьшает
    def proshel(M, v6, v7, v8, ubrat=()):
        b = bary(obem={6: v6, 7: v7, 8: v8}, ubrat=ubrat)
        i = int(np.flatnonzero(b["vremya"] == pd.Timestamp("2021-03-01 11:20"))[0])
        return bool(M.maska_obema_bloka(b, 1.0)[i])
    assert proshel(B, 1.0, 1.0, 1.0) and not proshel(B, 1.0, 1.0, 0.9) and not proshel(B, 1.0, 1.0, 1.0, ubrat=(7,))
    src = (Path(SK) / "c_blok.py").read_text(encoding="utf-8")
    m = types.ModuleType("c_blok_mut")
    exec(compile(src.replace("k * 3.0 * ", "k * "), "c_blok_mut", "exec"), m.__dict__)
    assert not proshel(m, 1.0, 1.0, 1.0) or proshel(m, 1.0, 1.0, 0.9)  # мутация (порог без 3) меняет ответ
