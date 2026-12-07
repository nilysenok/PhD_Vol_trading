# GATES Ц17е — проводка полей круга 12 и сквозные тесты (волна 2, 07.12.2026)

Контракт: `C_KONTRAKT_DOP5.md` разделы 2–5, 9 (строка Ц17е). Владение: `scripts/diap/c_dvizhok.py`, `c_posle.py`, `c_signaly.py`,
`tests/diap/test_c_c12_skvoz.py`, этот файл. Проводка: `poschitat` при `otbor_bumag` считает B(op) тем же путём, маску передаёт в
`_Raschet(..., zapret_dop)` и `c_posle.schitat(..., zapret)`; `c_posle`: шаги 3а (`c_chast`) и 4а (`c_ves_atr`); `c_signaly`: `tf_sobytij` → `c_blok`.

G1. Сквозные тесты Ц17е зелёные.
CHECK: python3 -m pytest tests/diap/test_c_c12_skvoz.py -q
EXPECT: 0 failed
EVIDENCE: 19 passed

G2. Мутации пойманы (копия `scripts/diap` + `C_DIAP_SKRIPTY`; мутация → упавший тест).
CHECK: C_DIAP_SKRIPTY=<копия> python3 -m pytest tests/diap/test_c_c12_skvoz.py -q
EXPECT: падение на каждой
EVIDENCE: 6 из 6 (+ 1 дополнительная):
- маска только базе (`zapret` не идёт во второе правило) → test_zapret_otbora_na_oba_pravila_i_ne_zakryvaet_poziciyu;
- отбор по ряду с `top_n` → test_bumazhnyj_progon_bez_top_n_i_bez_vesa (первый вариант теста мутацию НЕ ловил: `top_n` 3 не давил; поправлено на `top_n` 1);
- бумажный прогон с весом → test_bumazhnyj_progon_bez_top_n_i_bez_vesa;
- вес до `vtoroe` → test_ves_odin_na_otrezok_… и test_poryadok_shagov_…;
- `chast_vyhod` после `stop_pct` → test_poryadok_shagov_3a_stop_4a_predel_dnya_plecho (только порядок вызовов: позиция от порядка 3а/4 не зависит — шаги
  перестановочны, цель и стоп не могут сработать на одном баре; мутация по результатам эквивалентна, ловится шпионом порядка);
- `tf_sobytij` передан второму правилу → test_tf_sobytij_baza_po_zakrytiyu_poluchasa_vtoroe_pravilo_na_10_minutah;
- (доп.) предел дня до веса → test_predel_dnya_po_vzveshennym_pozitsiyam и test_poryadok_shagov_….

G3. Порча цен после T не меняет таблицу допуска периодов с P0 ≤ день T и позиции баров ≤ T (записи вида 1007, 1104, 1105).
CHECK: python3 -m pytest tests/diap/test_c_c12_skvoz.py -q -k porcha
EXPECT: 3 passed
EVIDENCE: 3 passed (проверка не пуста: таблица после T меняется, позиции после T меняются, до T есть ненулевые позиции)

G4. Без полей круга 12 — побитно прежний результат (sha256 по `dni`, `sdelki`, `pozicii`; отпечатки — код коммита f41564cfc).
CHECK: python3 -m pytest tests/diap/test_c_c12_skvoz.py -q -k pobitno
EXPECT: 4 passed
EVIDENCE: 4 passed (S6 с `vtoroe`; S6 со `stop_pct`+`predel_nochi`; S5 с `vtoroe`; S6 с `top_n`+`dopusk_bumagi`). Отпечатки зависят от версии numpy/pandas.

G5. Прежние тесты.
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: 1352 passed, 1088 deselected, 0 failed (126 с)

G6. Сквозной счёт на настоящих данных разработки (≤ 30.12.2021), без записи в реестр: `c_dannye.zagruzit("razrabotka","M10")` → `poschitat`
(скрипт — scratchpad `c17e_real.py`).
CHECK: python3 c17e_real.py 1007 | 1105 | 1008 | 1106
EXPECT: 1007 ≈ 2,16; 1105 ≈ 2,73 (сетки); контроли 1008, 1106 равны строкам реестра (хэши 642157f1…, 252b2a89…)
EVIDENCE: 1007 Шарп R 2,1572, 712 сделок; 1105 Шарп R 2,7321, 1363 сделки; 1008 = 2,357310 (реестр 624 и 727), 1106 = 2,802353 (реестр 385…) — равны.

G7. Файл ≤ 500 строк, функция ≤ 60.
CHECK: wc -l scripts/diap/c_dvizhok.py scripts/diap/c_posle.py scripts/diap/c_signaly.py tests/diap/test_c_c12_skvoz.py
EXPECT: каждый ≤ 500
EVIDENCE: 269, 177, 189, 332; новые функции ≤ 12 строк

Реестр: закрыто 7 из 7; ABANDON: 0; pending: 0
