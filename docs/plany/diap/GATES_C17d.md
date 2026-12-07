# GATES Ц17д — стресс-допуск и отчёт круга 12 (07.12.2026)

Владение: `c_stress.py`, `c.py`, `c_otchet.py`, `c_otchet_dop.py`, `tests/diap/test_c_c12_otchet.py`, этот файл. Основание: `C_KONTRAKT_DOP5.md` разделы 6, 7, 9 (строка Ц17д).
`c_otchet_dop.py` правки не потребовал (N и строка «Без 24.02–31.03» не меняются).

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 годовые Шарпы S5 при `stress` (шкала года, срез ряда R), `sh_god_min` | `python3 -m pytest tests/diap/test_c_c12_otchet.py -q -k godov` | passed | см. «Итог» |
| G2 граница `sh_god_min > 0`; без `stress` у S5 столбцы пусты | `... -k "granica or bez_stress"` | passed | см. «Итог» |
| G3 раздел умолчаний: перенос, ≤ 60, нет файла — строка, слово > 58 — отказ | `... -k umolch` | passed | см. «Итог» |
| G4 N разработки растёт на строки `prosmotry_c12_<S>.csv`, открытие — в N проверки | `... -k "prosmotry or n_"` | passed | см. «Итог» |
| G5 прежние тесты `-k test_c_` | `python3 -m pytest tests/diap -q -k test_c_` | 0 failed (или названные в ответе) | см. «Итог» |
| G6 мутации пойманы | подложить, прогнать, вернуть | 4 из 4 (+ доп.) | см. «Итог» |

## Итог (EVIDENCE, 07.12.2026)
- G1–G4: `python3 -m pytest tests/diap/test_c_c12_otchet.py -q` → 20 passed.
- G5: `python3 -m pytest tests/diap -q -k test_c_` → 1254 passed, 0 failed (166,97 с).
- G6 мутации (в тесте, через monkeypatch; каждый обёрнут `pytest.raises(AssertionError)` — тест мутант поймал):
  1. строка 61 знак (`SHIRINA = 61`) → `test_mutaciya_stroka_61_znak_lovitsya`;
  2. N без просмотров c12 → `test_mutaciya_n_bez_prosmotrov_c12_lovitsya`;
  3. `sh_god_min` S5 всегда пуст → `test_mutaciya_sh_god_min_s5_vsegda_pust_lovitsya`;
  4. раздел пропущен при отсутствии файла → `test_mutaciya_razdel_propushchen_pri_otsutstvii_faila_lovitsya`.
  Пойманы 4 из 4.
- `c_otchet_dop.py` не менялся (N считается прежним кодом `RE.chitat_prosmotry`, тест закрепляет).
