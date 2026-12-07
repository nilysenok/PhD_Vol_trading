# GATES Ц17ж «Описания вариантов карточки C12» — 07.12.2026

Файлы: `docs/plany/diap/kartochki/C12_varianty.json` (нов.), `tests/diap/test_c_c12_varianty.py` (нов.).

G1. Все 15 вариантов проходят `c_variant.normalizovat`; 15 разных хэшей.
CHECK: `python3 -m pytest tests/diap/test_c_c12_varianty.py -q -k "normalizuyutsya or nomera"`
EXPECT: 0 failed
EVIDENCE: 9 passed (весь файл теста); хэши 15 различны (проверено отдельным расчётом)

G2. Ни один хэш не совпадает с реестром, кроме 1008 и 1106.
CHECK: тесты `test_kontrol_hesh_ravny_prezhnim`, `test_ostalnye_ne_sovpadayut_s_prezhnim_reestrom`
EXPECT: passed
EVIDENCE: 1008 = 642157f1519af23a (C11 № 803; строки реестра 624, 727); 1106 = 252b2a891a8141e7 (C10 № 708; строки 385, 449, 513, 577, 680); остальные 13 — нет в реестре. Сравнение исключает строки карточек C12*, тест не зависит от `--run`.

G3. Контроли 1008, 1106, 1107 — `"kontrol": true`; `stress` полон; `bez_korr` нет.
CHECK: `test_kontroli_pomecheny_tolko_oni`, `test_stress_polon`
EXPECT: passed
EVIDENCE: passed

G4. Поля вариантов — по таблице ДОП5 раздела 8; отличия 1004 и 1105 — в `primechanie`.
CHECK: `test_polya_po_tablice_dop5`, `test_primechanie_dvuh_otlichij`
EXPECT: passed
EVIDENCE: passed

G5. Мутация: потеря или смена поля в записи меняет хэш; несовместимые `porog`+`top_k` — отказ.
CHECK: `test_mutaciya_pole_menyaet_hesh`
EXPECT: passed
EVIDENCE: passed

G6. Прежние тесты не сломаны.
CHECK: `python3 -m pytest tests/diap -q -k test_c_`
EXPECT: 0 failed
EVIDENCE: 1333 passed, 1088 deselected in 108.33s
