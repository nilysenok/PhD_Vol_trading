# GATES Ц13в «Поля и пропуски» (круг 11, 07.12.2026)

Контракт: `C_KONTRAKT_DOP4.md` разделы 1–3, 12 (раздел 12 главнее). Владение: `c_variant.py`, `c_propuski.py` (нов.), `c_signaly.py`,
`c_ispolnenie.py`, `tests/diap/test_c_c11_propuski.py`. Поле `predel_ubytka_dnya_pct` — только проверка и канон (применяет лист г);
код причины `predel_dnya` = 8 в `c_ispolnenie.PRICHINY`.

G1. Все Т листа написаны и проходят.
CHECK: python3 -m pytest tests/diap/test_c_c11_propuski.py -q
EXPECT: 0 failed
EVIDENCE: 123 passed in 1.23s

G2. Каждая М поймана (копия каталога скриптов с мутацией, `C_DIAP_SKRIPTY`).
CHECK: C_DIAP_SKRIPTY=<копия с мутацией> python3 -m pytest tests/diap/test_c_c11_propuski.py -q
EXPECT: падение на каждой мутации
EVIDENCE: 12 из 12 пойманы (мутация → упавшие тесты):
- `≤` вместо `<` у `rost_pct` → test_granica_ind_izm_ravenstvo_i_nan_propusk (2 failed);
- `≥` вместо `>` у `porog_pct` → он же (3 failed);
- NaN пропускает вход → он же (3 failed);
- запрет по бару решения = g от дня решения → 20 failed (таблица дней, пятница, vhod_s, top_n, календарь, инвариант);
- g = 3 как g = 2 → 12 failed (test_pered_pereryvom_tablica, таблица дней, пятница, vhod_s, окно);
- календарь бумаги вместо общего → 8 failed (test_raspisanie_obshchij_kalendar…, пятница, vhod_s, инвариант, таблица дней);
- последний день — ложь → 11 failed (таблица, инвариант, окно);
- null в каноне → 3 failed (test_umolchanie_v_kanon…, test_hashi_vsekh_strok_reestra_prezhnie, test_propusk_vo_vtoroe…);
- true принимается как g → 1 failed (test_otkazy);
- поле базы наследуется вторым правилом → 1 failed (test_vtoroe_propusk_tolko_u_svoego_pravila);
- napr_syroj меняется пропуском → 1 failed (test_bez_polya_sobytie_est_i_napr_syroj_ne_menyaetsya);
- e(i) без учёта vhod_s у запрета перерыва → 1 failed (test_vhod_s_reshenie_v_pyatnicu…; первая версия теста не ловила — тест дополнен).

G3. Хэши всех строк `cel/reestr.csv` равны (поля по умолчанию выключены, в канон не пишутся).
CHECK: python3 -m pytest tests/diap/test_c_c11_propuski.py -q -k reestr
EXPECT: 1 passed
EVIDENCE: 1 passed, 122 deselected

G4. Прежние тесты `test_c_` не ослаблены и не упали из-за листа.
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed (иначе — список упавших с причиной)
EVIDENCE: 1093 passed, 1 failed (test_c_integr::test_skvoznoj_run… — sha_koda в реестре ≠ текущему: во время прогона соседние листы
правили `c_*.py`); повтор `pytest tests/diap/test_c_integr.py` отдельно — 3 passed. Прежние тесты не менялись.
