# GATES K38b — оборот VTBR после консолидации (07.12.2026)

Задание: `docs/plany/kontr/zadaniya/K38b_oborot_VTBR.md`. Не коммитить.
Решение: столбца `value` в собранных файлах нет (`sborka_dannyh.py`: `T.OHLCV`, 10-минутные бары читаются без `value`) — делитель 5000 для VTBR только на датах < 2024-07-15 (константа `KONSOLIDACIYA_VTBR`, «требует подтверждения фактом»).

## G1 новые тесты зелёные, мутант падает
CHECK: `python3 -m pytest tests/test_kontr_pr_k38b_oborot.py -q -p no:cacheprovider`
EXPECT: passed (в т.ч. мутант «постоянный делитель» ловится)
EVIDENCE: 5 тестов, зелёные (вместе с `k38_oborot` — 24 passed); мутант `test_mutant_postoyannyj_delitel_padaet` — ЗАКРЫТ

## G2 таблицы круга 25 на разработке побайтно прежние (10 файлов)
CHECK: прежние `KRUG_25*.csv` против `python3 -m moex_volatility.kontr.pravila.krug --karta 25 --out <tmp>`, `cmp`
EXPECT: все совпали
EVIDENCE: `cmp` — 10 из 10 файлов совпали — ЗАКРЫТ

## G3 набор K38 + карта 25
CHECK: `python3 -m pytest tests/test_kontr_pr_k38*.py tests/test_kontr_pr_krug25_karta.py -q -p no:cacheprovider`
EXPECT: 0 failed
EVIDENCE: `149 passed` — ЗАКРЫТ

## G4 только владение
CHECK: `git status --short`
EXPECT: изменены oborot.py, tests/test_kontr_pr_k38*, DVIZHOK.md, GATES_K38b.md
EVIDENCE: изменены `oborot.py`, `DVIZHOK.md`; новые `GATES_K38b.md`, `tests/test_kontr_pr_k38b_oborot.py` — ЗАКРЫТ

## G5 данные ≥ 2022 и `out/pravila/vorota/` не читались
CHECK: ручной (по ходу работы)
EXPECT: не читались
EVIDENCE: не читались (только `ls` каталога `out/pravila/`, круг 25 считался на разработке) — ЗАКРЫТ
