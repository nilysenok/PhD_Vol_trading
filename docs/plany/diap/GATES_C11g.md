# GATES Ц11г «Уровни и объём» — 06.12.2026

Файлы: `scripts/diap/c_urovni_dop.py` (нов.), `scripts/diap/c_signaly.py`, `tests/diap/test_c_urovni_dop.py`.

G1. Все Т строки Ц11г раздела 8 написаны и проходят.
CHECK: `python3 -m pytest tests/diap/test_c_urovni_dop.py -q`
EXPECT: 0 failed
EVIDENCE: 13 passed (+ test_c_signaly, test_stik_c2b_signatury: 38 passed вместе)

G2. Каждая М поймана (в копиях кода, C_SKRIPTY=копия).
CHECK: М1 текущий период вместо прошлого; М2 среднее объёма с текущим днём; М3 среднее по всем барам
EXPECT: падение
EVIDENCE: М1 10 failed; М2 4 failed; М3 4 failed

G3. Прежние тесты `test_c_`: `-k test_c_` → 8 failed, 3 error (до снятия моего параметра sila_po; он ломал test_stik_c2b_signatury — снят).
Остаток — не мой: test_c_dannye::struktura (rynok "v": 2, лист б); test_c_dvojniki, test_c_integr x3 (Otkaz дивиденд 2015-07-10, лист б); test_c_variant[34], test_c_vtoroe[op7] (c_variant, лист в); test_c_luchshij, test_c_vorota, test_c_vorota_sverka (лист д).
EVIDENCE: см. ответ

G4. Хэши описаний 365 строк `cel/reestr.csv`.
CHECK: пересчёт `c_variant.hash_opisaniya`
EXPECT: расхождений 0
EVIDENCE: строк 365, проверено 365, расхождений 0
