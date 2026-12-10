"""Пакет Z50: таблица слоя Ог-ш по годам на ленте full h5 против `krug_21/SHIROTA.csv` (см. `test_paket_k21_real_shirota.py`; в 2019 году на h5 слой не срабатывает, в 2022 — 12 дат широты, 152 строки). Пустой слой на h1 — в `test_paket_k21_real_g21.py`."""
from __future__ import annotations

import pytest

from tests.gl3v_gibrid.test_paket_k21_real import est
from tests.gl3v_gibrid.test_paket_k21_real_shirota import proverit

pytestmark = pytest.mark.skipif(not est, reason="нет рядов круга 21 или круга 19 в копии")


def test_chisla_dat_i_strok_h5_ravny_shirota_csv_kruga_21():
    proverit(5)
