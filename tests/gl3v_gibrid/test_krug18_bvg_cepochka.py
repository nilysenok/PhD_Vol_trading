"""Круг 18, части Б, В, Г (Z37, К21): место слоёв в цепочке на настоящих рядах. Г17д этого модуля = `krug17_a.baza17` побитно и ряды `krug_17/G17d_*` (т2019, три горизонта; М17 0,225328 / 0,330673 / 0,395381);
нейтральные параметры (β = 0, p = 0) дают Г17д побитно; Нк на h1 пуст; слагаемое g² не масштабируется (в строках гэпа f = m·Э⁰ + c·g², `primenit`), мутация (е) — множитель после дивидендного слагаемого — ловится."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug16_a as G, krug17_a as A17, krug18_bvg as K, metr, pravila_nk as PN

NEJTR = dict(Nk=0.0, Zn=0.0, Es=0.0)


@functools.lru_cache(maxsize=1)
def ktx():
    return K.kontekst18()


@functools.lru_cache(maxsize=4)
def okno18(h):
    return K.srez(h, "2018-01-02", "2018-12-31")


@pytest.mark.parametrize("h,m17", [(1, 0.225328), (5, 0.330673), (22, 0.395381)])
def test_g17d_modulya_ravno_ryadam_kruga_17_i_chislam_t2019(h, m17):
    df, cols = G.dannye(h, "T2019")
    r = K.schitat_h(h, df, cols, ktx())
    old = pd.read_parquet(K.K17_D / f"G17d_T2019_h{h}.parquet")
    P = G.panel(r)
    P = P[P["date"].dt.year == 2019]
    assert len(old) == len(P) and (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() and (old["date"].to_numpy() == P["date"].to_numpy()).all()
    np.testing.assert_allclose(r["F"]["G17d"][(df["date"].dt.year == 2019).to_numpy()], old["f"].to_numpy(), rtol=1e-9)
    assert metr.m17(P.assign(f=r["F"]["G17d"][(df["date"].dt.year == 2019).to_numpy()]), "f", (2019, 2019)) == pytest.approx(m17, abs=5e-7)


def test_osnova_ravna_baza17_pobitovo():
    df, cols = okno18(5)
    b = K.osnova(df, cols, ktx())
    assert (b["f"] == A17.baza17(df, cols, ktx(), "b", {})["f"]).all()


def test_nejtralnye_parametry_dayut_g17d_pobitovo_i_nk_na_h1_pust():
    for h in (5, 22):
        df, cols = okno18(h)
        F = K.schitat_h(h, df, cols, ktx(), prinud=NEJTR)["F"]
        for v in ("G18_Nk", "G18_Zn", "G18_Es", "G18_Nk_k", "G18_Zn_k", "G18_Es_k"):
            assert (F[v] == F["G17d"]).all(), (h, v)
    df, cols = okno18(1)
    F = K.schitat_h(1, df, cols, ktx(), prinud=dict(Nk=0.7, Zn=0.0, Es=0.0))["F"]
    assert (F["G18_Nk"] == F["G17d"]).all()  # на h1 нет более короткого горизонта — слой пуст при любом β


def test_g2_ne_masshtabiruetsya_i_mutaciya_e_lovitsya(monkeypatch):
    df, cols = okno18(5)
    b = K.osnova(df, cols, ktx())
    c, gap = b["c"], b["c"]["gap"] == 1
    assert gap.sum() > 5
    m = np.exp(0.4 * np.sin(np.arange(len(df)) / 7.0))  # непостоянный множитель слоя
    f, e = PN.primenit(b["E"], b["E0"], c, m)
    np.testing.assert_allclose(f[gap], e["v_m"][gap] * (b["E0"] * m)[gap] + e["dk_c"][gap] * c["g2"][gap], rtol=1e-12)  # g² не масштабируется: c·g² — без множителя слоя
    f2, e2 = PN.primenit_posle(b["E"], b["E0"], c, m)
    assert np.abs(f2[gap] / (e2["v_m"][gap] * (b["E0"] * m)[gap] + e2["dk_c"][gap] * c["g2"][gap]) - 1).max() > 1e-3  # мутация: слагаемое масштабировано
    with monkeypatch.context() as mp:  # и на выходе цепочки модуля
        a = K.schitat_h(5, df, cols, ktx(), prinud=dict(Nk=0.5, Zn=0.0, Es=0.0))["F"]["G18_Nk"]
        mp.setattr(PN, "primenit", PN.primenit_posle)
        b2 = K.schitat_h(5, df, cols, ktx(), prinud=dict(Nk=0.5, Zn=0.0, Es=0.0))["F"]["G18_Nk"]
    assert np.abs(b2[gap] / a[gap] - 1).max() > 1e-3
