"""Круг 22 (Z49, К25): вторая часть — пустой состав на настоящих рядах периода т2019 (лента 2017–2019): `krug22.cepochki_sostava` и `zadacha2` дают K = Г21, Kr = Г21р и Sr = С21р побитно, как записанные ряды круга 21 (`G21`, `G21r`, `S21r`; год 2019). Каждый горизонт — отдельный тест (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug22 as K, puti

K21_D = puti.REPO / "data/regen/gl3v_gibrid/krug_21"
PER = "T2019"


def cepochki(h: int, sostavy) -> dict:
    """`zadacha2` на ленте т2019: h5 первым (c слоя ДК по месяцам), затем горизонт h."""
    r5 = K.zadacha2((5, PER, sostavy, None))
    return r5 if h == 5 else K.zadacha2((h, PER, sostavy, r5["ctab"]))


def v_god_2019(r: dict, imya: str) -> pd.DataFrame:
    return r["idx"].assign(f=r["F"][imya])[lambda x: x["date"].dt.year == 2019].reset_index(drop=True)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_pustoj_sostav_raven_g21_g21r_s21r_zapisannym_ryadam_kruga_21(h):
    r = cepochki(h, [()])
    for imya, zap in (("K_osnova", "G21"), ("Kr_osnova", "G21r"), ("Sr_osnova", "S21r")):
        old, new = pd.read_parquet(K21_D / f"{zap}_{PER}_h{h}.parquet"), v_god_2019(r, imya)
        assert len(old) == len(new) > 0 and (old["ticker"].to_numpy() == new["ticker"].to_numpy()).all() and (old["date"].to_numpy() == new["date"].to_numpy()).all()
        np.testing.assert_array_equal(new["f"].to_numpy(), old["f"].to_numpy(), err_msg=f"{imya} против {zap}")
