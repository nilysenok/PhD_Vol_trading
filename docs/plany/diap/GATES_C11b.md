# GATES Ц11б «Дивиденды» (06.12.2026)

Файлы: `scripts/diap/c_dividendy.py` (нов.), `c_dannye.py`, `c_ispolnenie.py`, `tests/diap/test_c_dividendy.py`.

## G1 Т раздела 8 строки Ц11б написаны и проходят
CHECK: `python3 -m pytest tests/diap/test_c_dividendy.py -q`
EXPECT: 0 failed
EVIDENCE: 16 passed

## G2 каждая М поймана (временная правка с возвратом)
CHECK: 6 мутаций по очереди — тесты падают
EXPECT: по каждой failed >= 1
EVIDENCE: налог 1,0 у длинной — 1 failed (net дня отсечки); запрет на день отсечки — 6 failed; зачисление в бар g−1 — 4 failed; столбец dps_rub — 1 failed (test_sha_faila_i_granica…); граница строгая — 1 failed (тот же тест, 30.12 выпал); запрет по бару решения — 4 failed (в т. ч. инвариант). После возврата: 16 passed.

## G3 прежние тесты c_
CHECK: `python3 -m pytest tests/diap -q -k test_c_`
EXPECT: перечень упавших с причиной
EVIDENCE: 7 failed, 3 errors, 783 passed. Моё объявленное контрактом: test_c_dannye::test_sobrat_rynok_struktura_i_setka (`"v": 2`). Мои, по причине «таблица дивидендов читается всегда»: test_c_integr (3 errors) и test_c_dvojniki::test_skvoznoj… — синтетические бары с именами реальных бумаг дают dps/close 0,82 > 0,5 (Otkaz); правка — `puti` с пустой таблицей в тестах (прежние тесты не менял). Соседи: test_c_variant::test_otkaz[34], test_c_vtoroe::test_otkaz[op7] (c_variant, Ц11в); test_c_luchshij (фразы, Ц11д/е); test_c_vorota, test_c_vorota_sverka (V26, Ц11д).

## G4 хэши описаний строк cel/reestr.csv
CHECK: `c_variant.hash_opisaniya(opisanie)` для каждой из строк реестра равен записанному `hash`
EXPECT: расхождений 0
EVIDENCE: строк 365, расхождений 0

## G5 сверка
CHECK: `python3 scripts/diap/c_dividendy.py --sverka --check`
EXPECT: код 0, 172 выплаты, медиана 0,82, доля 88,4 %
EVIDENCE: код 0; 172 выплаты (загружено 172), медиана 0,823, доля в [0,5; 1,5] 0,884, при сдвигах −2/−1/+1/+2: 0,023/0,017/0,041/0,018
