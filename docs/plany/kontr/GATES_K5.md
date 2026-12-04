# GATES K5 — «до года Y»: убрать утечку одного бара

Задание: `docs/plany/kontr/zadaniya/K5_bar.md`. Причина: `VERIFY_A2.md`, замечание 1.
Правка: в варианте «до года Y» маска окна отбора кончается на баре `train_end-2` (включительно), а не `train_end-1`:
доходность бара `t` = ln(close[t+1]/close[t]), поэтому последний бар маски `train_end-1` брал close первой сессии года Y.

## G1 тест падает до правки и проходит после
CHECK: `python3 -m pytest tests/test_kontr_a2_bar.py -q` (до правки и после)
EXPECT: до правки — красный; после — зелёный
EVIDENCE: до правки — 5 failed, 10 passed (4 инварианта: зерно 11/2022 и зерно 7/2023, порча первой сессии и всего года; мутант — нет константы). После — 15 passed (37 с).

## G2 «как напечатано» побайтно прежнее
CHECK: `python3 -m moex_volatility.kontr.run_a_itog --out <новый каталог>`; сравнение со старым каталогом
EXPECT: rc 0, 136 из 136, «как напечатано» идентично прежнему
EVIDENCE: «как напечатано: клеток 136, совпало … полностью 136»; копия без замены = неизменная 34 из 34; позиции из комбинаций 272 из 272. ITOG без столбца do_goda_Y — равен; строки kak_napechatano в TIKERY/GODY/PARAMETRY — одинаковый shasum до и после.

## G3 новые числа «до года Y»
CHECK: `docs/plany/kontr/A2/A2_ITOG.csv`, `A2_GODY.csv`
EXPECT: Шарп S1 ≈ −0,131, S2 ≈ −0,022, корреляция ≈ 0,600
EVIDENCE: S1 −0,1307, S2 −0,0223, корреляция 0,6001; остальные — в A2_OTCHET.md (раздел 1 «что изменилось в числах», раздел 3 по годам).

## G4 все тесты зелёные, мутант пойман
CHECK: `python3 -m pytest tests/test_kontr_*.py -q`; `KONTR_SLOW=1 python3 -m pytest tests/test_kontr_a2_*.py -q`
EXPECT: все зелёные; мутант (`STROKA_MASKA_NOVAYA = STROKA_MASKA`) — инвариант нарушен
EVIDENCE: 148 passed, 5 skipped; медленный: 26 passed. Мутант: `test_mutant_posledniy_bar_snova_smotrit_v_god_Y_lovitsya` — зелёный (т. е. мутант ловится).
