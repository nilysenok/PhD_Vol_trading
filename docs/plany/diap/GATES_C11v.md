# GATES Ц11в «После ядра» (06.12.2026)

G1. Все Т строки Ц11в написаны и проходят.
CHECK: python3 -m pytest tests/diap/test_c_posle.py -q
EXPECT: 0 failed
EVIDENCE: 51 passed in 0.87s

G2. Каждая М поймана (в копиях каталога через C_DIAP_SKRIPTY).
CHECK: C_DIAP_SKRIPTY=<копия с мутацией> python3 -m pytest tests/diap/test_c_posle.py -q
EXPECT: падение на каждой мутации
EVIDENCE: хвост по закрытию (доля без +1) — 2 failed; стоп на баре пробоя — 3 failed; алфавит вместо силы — 2 failed;
предел только по базе — 1 failed; null в каноне — 21 failed; top_n второго правила не действует — 1 failed

G3. Прогон всех test_c_ — список упавших с причиной.
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: упавшие — только стыки соседей или объявленные контрактом
EVIDENCE: 7 failed, 3 errors (834 passed). Контракт: test_c_variant::test_otkaz[34] (urovni R3 теперь допустим), test_c_vtoroe::test_otkaz[op7]
(top_n во втором правиле, умолчание 7). Соседи: test_c_dannye, test_c_dvojniki, test_c_integr (3 error) — Otkaz дивиденда 2015-07-10
(лист б, c_dannye); test_c_luchshij::test_kazhdoe_nepustoe_pole_opisaniya_daet_frazu (фразы для новых полей — лист е);
test_c_vorota, test_c_vorota_sverka (V26 — лист д).

G4. Хэши всех строк cel/reestr.csv пересчитаны и равны записанным.
CHECK: hash_opisaniya по 365 строкам реестра; тест test_hashi_vsekh_strok_reestra_prezhnie
EXPECT: расхождений 0
EVIDENCE: 365 строк, расхождений 0
