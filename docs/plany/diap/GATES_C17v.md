# GATES Ц17в — до ядра: отбор бумаг и 30-минутный блок (07.12.2026)

Файлы: `scripts/diap/c_otbor_bumag.py`, `scripts/diap/c_blok.py`, `tests/diap/test_c_c12_otbor.py`, `tests/diap/test_c_c12_blok.py`.

## G1 — тесты отбора зелёные
CHECK: `python3 -m pytest tests/diap/test_c_c12_otbor.py -q`
EXPECT: 0 failed
EVIDENCE: 10 passed (вместе с блоком — 17 passed, 0 failed)

## G2 — тесты блока зелёные
CHECK: `python3 -m pytest tests/diap/test_c_c12_blok.py -q`
EXPECT: 0 failed
EVIDENCE: входит в 17 passed выше

## G3 — прежние и свои тесты
CHECK: `python3 -m pytest tests/diap -q -k test_c_`
EXPECT: 0 failed
EVIDENCE: 1324 passed, 1088 deselected, 0 failed (165 с, 07.12)

## G4 — мутации ловятся (подмена текста модуля в памяти внутри теста; `pytest.raises(AssertionError)`)
CHECK: тесты `test_mutaciya_*` в обоих файлах
EXPECT: каждая мутация роняет `proverki`
EVIDENCE: пойманы 10 из 10 (все `test_mutaciya_*` и `test_filtr_obema_bloka_porog_s_mnozhitelem_3` зелёные):
- окно включает первый день периода (`side="right"`) → `proverki` (otbor)
- окно по концу периода → `proverki` (otbor)
- равенство — обратный алфавит → `proverki` (otbor)
- `>=` вместо `>` → `proverki` (otbor)
- `top_n` остаётся в бумажном описании (база; второе правило) → `test_mutaciya_top_n_ostayotsya_lovitsya` ×2
- закрытие на :10 → `proverki` (blok)
- блоки с :10 → `proverki` (blok)
- объём одного бара вместо суммы → `proverki` (blok)
- сравнение с предыдущим 10-минутным баром → `proverki` (blok)
- порог без множителя 3 → `test_filtr_obema_bloka_porog_s_mnozhitelem_3`

## G5 — причинность
CHECK: `test_porcha_net_ot_P0_ne_menyaet_dopusk`, `test_porcha_barov_posle_t_ne_menyaet_sobytiya_do_t`
EXPECT: passed
EVIDENCE: passed
