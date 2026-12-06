# GATES Ц11е «Отчёт» (круг 10, волна 2) — 06.12.2026

Владение: `c_otchet.py`, `c_otchet_dop.py`, `c.py`, `luchshij_c_tekst.py`, `luchshij_c_ustoj.py`, `tests/diap/test_c_c10_otchet.py`.

- G1: свои Т проходят (колонки кр.8 / отбор; отказ без пересчёта и код 2; таблица В; без 1 % сделок; срез 2026; сдвиг выхода; ширина ≤ 60 в записанном файле; фразы новых полей; соседи новых полей).
  CHECK: `python3 -m pytest tests/diap/test_c_c10_otchet.py -q`
  EXPECT: 0 failed
  EVIDENCE: 22 passed
- G2: каждая М поймана (строка в 61 знак; пара отбора по строкам открытия; сверх задания — поле без фразы, соседи окна не строятся).
  CHECK: мутанты в `test_c_c10_otchet.py` через monkeypatch и `pytest.raises(AssertionError)`: `test_shirina_61_znak_otkaz_i_mutaciya_lovitsya`, `test_mutaciya_otbor_po_stroke_otkrytiya_lovitsya`, `test_mutaciya_pole_bez_frazy_lovitsya`, `test_mutaciya_okno_sosedi_ne_stroyatsya_lovitsya`
  EXPECT: 0 failed
  EVIDENCE: входят в те же 22 passed
- G3: `python3 -m pytest tests/diap/test_c_c10_otchet.py tests/diap/test_c_luchshij.py -q` (плюс `test_c_luchshij_ustoj.py`).
  EXPECT: 0 failed
  EVIDENCE: 69 passed (три файла)
- G4: прежние тесты файлов листа: падают только из-за объявленной контрактом смены раскладки (не правились).
  CHECK: `python3 -m pytest tests/diap/test_c_otchet.py tests/diap/test_c_otchet_dop.py -q`
  EVIDENCE: 8 failed (перечень — в ответе листа: раздел 6 ДОП3 меняет колонки и убирает второй способ января–февраля; отбор без пересчёта отказывает)
- G5: `--otchet` на настоящих данных не запускался; `zagruzit("proverka")` не вызывался; бары после 30.12.2021 не читались.
  EVIDENCE: только тесты на синтетике и временных каталогах
