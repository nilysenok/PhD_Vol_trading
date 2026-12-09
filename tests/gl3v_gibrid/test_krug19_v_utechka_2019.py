"""Круг 19, часть В (Z40, К22): утечка на настоящих рядах, дата 13.09.2019 (окно 2017-01-03…2019-12-31), горизонты h1, h5, h22. «Прогноз на d не меняется при подмене rv со строк tp > d, признаков, рядов пула, закрытий, событий, фактов, ряда h1 (скачки) и объёма с датой > d»
для Г7д, Г18д и слоёв Псо, Осо, Обо; слои действуют на проверяемых строках, подмена меняет прогноз слоя после d. Мутация (в) — в `test_krug19_v_mutaciya_v.py`."""
from __future__ import annotations

from models_v2.gl3v.gibrid import krug19_v as K

D = "2019-09-13"


def test_utechka_2019_prognoz_na_d_ne_menyaetsya():
    r = K.utechka_data(D)
    assert {k: v for k, v in r.items() if k.startswith("utechka")} == {f"utechka_h{h}_2019": 0.0 for h in (1, 5, 22)}
    assert len([k for k in r if k.startswith("aktiven")]) == 18 and all(v == 1.0 for k, v in r.items() if k.startswith("aktiven"))  # три слоя × (действует, подмена меняет) × три горизонта
