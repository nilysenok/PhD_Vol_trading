# GATES_ORT — тестировщик раздела OR (Ж-306), 22.11.2026
Тесты: `tests/test_s18_dre_orc_syn.py`, `tests/test_s18_dre_orc_real.py`, помощники `tests/s18_dre_orc_helpers.py`, `tests/s18_dre_orc_real_helpers.py`. Мутанты — копии в scratchpad `ort/`. Код автора не правился.

## T1 — известный ответ на синтетике (OR-c, OR-i, ничья, интервал, отказы, пороги, запас, таблица)
CHECK: python3 -m pytest -q -W ignore tests/test_s18_dre_orc_syn.py
EXPECT: passed
EVIDENCE: 22.11 — 22 passed (syn + real вместе, 9,7 с). Закрыт.

## T2 — мутанты пойманы заданным этапом: max вместо min, порог по меньшему Q_b, обратная доля, 22 наименьших z, подпись удалена (таблица, отчёт), годы по d, число в отчёте
CHECK: pytest -k mutant
EXPECT: каждый пойман; пойман этапом, объявленным в списке
EVIDENCE: 22.11 — passed. «clip по F» как clip(F0 в [rv; Fe]) — эквивалентный мутант (медиана трёх), заменён clip(F0 в [F0; Fe]); пойман. Закрыт.

## T3 — реальные ряды: Q W9/DRe/RG-e/K2/K3 = RG_MAIN.csv до 12 знаков; пороги = OSNOVA до 1e-12; таблица, запас, годы по t⁺, 2022, top22, OR_DAYS, признаки a–h = независимый счёт
CHECK: pytest tests/test_s18_dre_orc_real.py
EXPECT: passed
EVIDENCE: 22.11 — passed. Закрыт.

## T4 — `--check` rc 0 и снимок (docs/otchety/harj_struct, CHECKPOINT, ALL_TRIALS, data/regen/harj_struct) не меняется; мутант «check пишет» и подмена числа в копии ловятся; `write`: отказ при ином содержимом
EVIDENCE: 22.11 — passed. Закрыт.

Закрыто 4 из 4; дефектов не найдено.
