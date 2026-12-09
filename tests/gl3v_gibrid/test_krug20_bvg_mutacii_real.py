"""Круг 20, части Б–Г (Z46, К23): мутации (а)–(г) на настоящих рядах — проверка утечки `krug20_bvg.utechka_data` на немутированном коде даёт 0, на мутированном — больше 0.
(а) внеплановые заседания входят в ячейку (`pravila_cb.vhodit`; 26.05.2022 после d = 20.05.2022); (б) дата публикации календаря не проверяется (`izvestno_publikaciya`; фиктивное событие с публикацией d на 10-й сессии после d видно строкам h22 с датой ≤ d);
(в) множитель со строками tp > d (`pravila_ps.data_ocenki`: заседание 14.06.2019 после d = 10.06.2019, экспирация 16.06.2022 после d = 15.06.2022); (г) Сг2 берёт g² гэпа текущего года (`pravila_sg.vybrat_gap_g2`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import krug20_bvg as B, pravila_cb as PC, pravila_ps as PPS, pravila_sg as SG

OKNO_2019, OKNO_2022 = ("2017-01-03", "2019-12-31"), ("2020-01-02", "2023-03-31")
ODNO = lambda mp, d, h, okno: B.utechka_data(d, gor=(h,), okno=okno)[f"utechka_h{h}_{d[:4]}"]
MES_KON = lambda D: pd.Series(np.asarray(D, "datetime64[ns]")).groupby(np.asarray(D, "datetime64[ns]").astype("datetime64[M]")).transform("last").to_numpy("datetime64[ns]")


def test_mutaciya_a_vneplanovye_v_yachejke_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    assert ODNO(monkeypatch, "2022-05-20", 5, OKNO_2022) == 0.0
    monkeypatch.setattr(PC, "vhodit", lambda vid: True)
    assert ODNO(monkeypatch, "2022-05-20", 5, OKNO_2022) > 0


def test_mutaciya_b_data_publikacii_ne_proveryaetsya_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    assert ODNO(monkeypatch, "2019-05-10", 22, OKNO_2019) == 0.0
    monkeypatch.setattr(PC, "izvestno_publikaciya", lambda izv_s, d: True)
    assert ODNO(monkeypatch, "2019-05-10", 22, OKNO_2019) > 0


def test_mutaciya_v_mnozhitel_so_strokami_tp_bolshe_d_lovitsya_dlya_tsb_2019(monkeypatch):
    assert ODNO(monkeypatch, "2019-06-10", 5, OKNO_2019) == 0.0
    monkeypatch.setattr(PPS, "data_ocenki", MES_KON)
    assert ODNO(monkeypatch, "2019-06-10", 5, OKNO_2019) > 0


def test_mutaciya_v_mnozhitel_so_strokami_tp_bolshe_d_lovitsya_dlya_ek_2022(monkeypatch):
    assert ODNO(monkeypatch, "2022-06-15", 5, OKNO_2022) == 0.0
    monkeypatch.setattr(PPS, "data_ocenki", MES_KON)
    assert ODNO(monkeypatch, "2022-06-15", 5, OKNO_2022) > 0


def test_mutaciya_g_g2_tekushchego_a_ne_proshlogodnego_gapa_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    monkeypatch.setattr(SG, "vybrat_gap_g2", lambda Gp, Gc: Gc)
    assert ODNO(monkeypatch, "2022-06-15", 5, OKNO_2022) > 0
