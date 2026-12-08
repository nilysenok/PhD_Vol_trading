# GATES K61b — сборка: исполнение члена (ключ члена `ispolnenie`) (09.12.2026)

Задание: `docs/plany/kontr/zadaniya/K61b_sborka_ispolnenie.md`. Не коммитить. Гейты записаны до первой правки; EVIDENCE — после прогона. Мутанты лежат в `test_kontr_pr_k61b_ispolnenie.py` (отдельного `_mutanty.py` нет).

## G1 тесты k61b зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k61b_*.py -q -p no:cacheprovider`
EXPECT: все passed
EVIDENCE: `22 passed` (`_ispolnenie` 21, `_vorota` 1) — ЗАКРЫТ

## G2 мутанты падают (≥ 3): ключ не действует; ключ только в одном столбце; исполнения перепутаны
CHECK: `python3 -m pytest tests/test_kontr_pr_k61b_ispolnenie.py -k myutant -v -p no:cacheprovider`
EXPECT: passed (мутант пойман)
EVIDENCE: 4 passed: ключ не действует, ключ только в столбце «закрытие t», исполнения перепутаны, ключ теряется у S2; плюс контроль, что ряды r1 при e = 0 и 1 различны — ЗАКРЫТ

## G3 сверка суммы рядов на разработке: AR01 (otkrytie_t1, 1) + I06 (zakrytie_t, 0,5)
CHECK: `PYTHONPATH=. python3 <scratchpad>/k61b/probe.py <scratchpad>/k61b/karta`
EXPECT: расхождение ≤ 1e-12; столбцы равны
EVIDENCE: макс. расхождение портфеля 1,7 · 10⁻¹⁸ (1709 дней, S1/S2, оба столбца); столбцы равны между собой (`array_equal` True); сделок S1 / S2 168,5 / 163,5 = AR01(e1) 60 / 55 + 0,5 · 217 — ЗАКРЫТ

## G4 `krug --karta` на временной карточке — код 0
CHECK: `python3 -m moex_volatility.kontr.pravila.krug --karta 9999 --out <tmp> --varianty <scratchpad>/k61b/karta`
EXPECT: код 0
EVIDENCE: `krug_rc=0`, 11 файлов `KRUG_9999*.csv` (в том числе `_sborka.csv`) — ЗАКРЫТ

## G5 регресс кругов 1–43 побайтно
CHECK: `regress.sh 1 14`; `15 28`; `29 43` (после последней правки кода)
EXPECT: `plohih priznak: 0`
EVIDENCE: 90 / 0; 136 / 0; 150 / 0 — ЗАКРЫТ

## G6 полный прогон
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider -W ignore`
EXPECT: 0 failed
EVIDENCE: `7836 passed in 384.73s` (7807 + 7 k52 + 22 новых) — ЗАКРЫТ

## G7 владение
CHECK: `git status --short`
EXPECT: к K61 добавились только `sborka_zagruzka.py`, `sborka_schet.py`, `DVIZHOK.md`, `GATES_K61b.md`, `tests/test_kontr_pr_k61b_*.py`
EVIDENCE: так и есть; `vorota*.py` не менялись (сборка в них считается через `sborka_schet.schitat`); файлы ≤ 187 строк — ЗАКРЫТ

## G8 хэши W01–W04 прежние; ключ без значения в хэш не входит, значения входят и различны
CHECK: `test_heshi_W01_W04_prezhnie`, `test_znacheniya_klyucha_v_heshe_null_net`, `test_null_klyucha_ravno_otsutstviyu`, `test_kontr_pr_krug19_karta.py`
EXPECT: passed
EVIDENCE: passed (в G1 и G6): хэш по формуле без ключа равен; девять сочетаний ключей различны; `null` = отсутствию — ЗАКРЫТ
