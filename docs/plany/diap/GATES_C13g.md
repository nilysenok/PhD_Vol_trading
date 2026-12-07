# GATES — Ц13г «Предел дня» (C_KONTRAKT_DOP4.md, раздел 4; лист кода), kodir, 07.12.2026

Владение: `scripts/diap/c_predel_dnya.py` (новый), `scripts/diap/c_posle.py`, `tests/diap/test_c_c11_predel.py`, этот файл.
Стык с листом в: имя поля `predel_ubytka_dnya_pct`; код причины 8 — константа `c_predel_dnya.PREDEL_DNYA` (в `c_ispolnenie.PRICHINY` девятая уже есть в рабочей копии — тест `test_kod_prichiny_8_…` сверяет). Тесты зовут `primenit` напрямую, сквозные — `c_posle.schitat` с канон-ключом, дописанным руками, и один — через `poschitat` с полем в описании (пропускается, если `c_variant` поле не принимает).
Отступление (мелкое): равенство «порог ровно» сравнивается с допуском 1e-12 капитала (`EPS`), чтобы шум float не отменял срабатывание.

## G1 — новые тесты листа зелёные
CHECK: python3 -m pytest tests/diap/test_c_c11_predel.py -q
EXPECT: 0 failed
EVIDENCE: 17 passed in 0.88s

## G2 — модуль самопроверяется
CHECK: python3 scripts/diap/c_predel_dnya.py
EXPECT: ok
EVIDENCE: ok

## G3 — прежние и чужие тесты `test_c_` не сломаны
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: 1093 passed, 1088 deselected in 67.63s (до добавления сквозного теста через `poschitat`; в нём 17 passed в G1)

## G4 — мутация M1: без деления на `razmer` — тест падает
CHECK: C_DIAP_SKRIPTY=<копия каталога с мутацией> python3 -m pytest tests/diap/test_c_c11_predel.py -q
EXPECT: failed ≥ 1
EVIDENCE: 2 failed (test_razmer_polovina_…, test_skvoznoj_razmer_polovina_…)

## G5 — мутация M2: без ночного разрыва — тест падает
CHECK: то же
EXPECT: failed ≥ 1
EVIDENCE: 3 failed (test_nochnoj_razryv_…, test_bumaga_bez_bara_…, test_skvoznoj_nochnaya_poziciya_…)

## G6 — мутация M3: закрытие на баре t (side="left") — тест падает
CHECK: то же
EXPECT: failed ≥ 1
EVIDENCE: 9 failed

## G7 — мутация M4: входы после срабатывания остаются — тест падает
CHECK: то же
EXPECT: failed ≥ 1
EVIDENCE: 4 failed (test_vhod_pozzhe_…, test_skvoznoj_vhod_pozzhe_…, test_skvoznoj_nochnaya_…, test_skvoznoj_cherez_poschitat_…)

## G8 — мутация M5: доля от вложенного (делитель — число открытых бумаг) — тест падает
CHECK: то же
EXPECT: failed ≥ 1
EVIDENCE: 3 failed (test_komissiya_vhoda_…, test_nochnoj_dividend_…, test_maly_ubytok_…)

## G9 — мутация M6 (граница): строго `<` без допуска вместо `≤ … + EPS` — тест падает
CHECK: то же
EXPECT: failed ≥ 1
EVIDENCE: 1 failed (test_nochnoj_dividend_vhodit_v_rezultat_dnya_i_porog_rovno_srabatyvaet: −0,17/17 = −0,01 ровно)

## G10 — рабочая копия без мутаций (мутации — в копиях каталога вне репозитория), тесты зелёные
CHECK: python3 -m pytest tests/diap/test_c_c11_predel.py -q
EXPECT: 0 failed
EVIDENCE: 17 passed in 0.88s (после прогона мутаций)

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
