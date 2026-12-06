# GATES Ц11д «Стресс и срез» (круг 10, волна 1) — 06.12.2026

Владение: `c_pokazateli.py`, `c_stress.py`, `c_vorota.py`, `c_vorota_sverka.py`, `luchshij_c.py`, `luchshij_c_tablicy.py`, `tests/diap/test_c_c10_stress.py`.

- G1: все Т строки Ц11д проходят.
  CHECK: `python3 -m pytest tests/diap/test_c_c10_stress.py -q`
  EXPECT: 0 failed
  EVIDENCE: 24 passed in 0.91s
- G2: каждая М поймана (ceil; порог-константа; cal первой даты 1; сверх контракта — налог 1,0 у длинной, ночная доля без дивиденда, замок «@» не проверяется).
  CHECK: мутанты внутри `test_c_c10_stress.py` (monkeypatch): `test_vklad_sdelok_k1_po_odnomu_opredeleniyu_i_mutaciya_ceil`, `test_mutaciya_porog_konstanta_lovitsya`, `test_mutaciya_cal_pervoj_daty_1_lovitsya`, `test_mutaciya_nalog_1_u_dlinnoj_lovitsya`, `test_mutaciya_nochnaya_dolya_bez_dividenda_lovitsya`, `test_mutaciya_zamok_at_ne_zakryvaetsya_lovitsya` — каждый проходит, только если на мутанте `pytest.raises(AssertionError)` сработал
  EXPECT: 0 failed
  EVIDENCE: входят в те же 24 passed (на мутанте проверка падает, на коде проходит)
- G3: `python3 -m pytest tests/diap -q -k test_c_` — упавшие перечислены с причиной.
  EVIDENCE: 13 failed, 777 passed, 3 errors; два падения — прежние тесты против объявленного контрактом снятия окна V26 (`test_c_vorota.py::test_stroka_vorota_csv_okna_sverka_ryad_dissertacii`, `test_c_vorota_sverka.py::test_ispravlennoe_chislo_lovit_tolko_pereschet[V26_n_dnej-99]`); остальные — чужие листы (дивиденды `test_c_dividendy`, `test_c_dannye`, `test_c_integr`, `test_c_dvojniki`; поля `test_c_variant`, `test_c_vtoroe`, `test_c_luchshij::test_kazhdoe_nepustoe_pole_opisaniya_daet_frazu`)
- G4: хэши описаний всех строк `cel/reestr.csv` равны записанным.
  CHECK: пересчёт `hash_opisaniya(normalizovat(opisanie))` по каждой строке (в памяти, бары не читаются)
  EXPECT: не равных нет
  EVIDENCE: 365 строк; не равны: []
