# GATES_K33 — точная устойчивость открытого варианта на 2022–03.02.2026 (07.12.2026)

Счёт на настоящих данных открытого периода не запускался (запрещено заданием); все проверки — на синтетике.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k33_*.py -q -p no:cacheprovider`
EXPECT: все passed, код возврата 0
EVIDENCE: `14 passed in 3.21s` (07.12.2026)

## G2 мутанты падают (мутанты внутри тестов: тест подменяет код и требует, чтобы проверка упала)
Мутанты (`mutations.md`): № 30 запись реестра после чтения; № 12 ddof=0 в Шарпе бутстрапа; «без бумаги» делит на 17 (бумага обнулена, не убрана);
№ 17 чтение за границей периода (граница снята).
CHECK: `python3 -m pytest tests/test_kontr_pr_k33_*.py -q -p no:cacheprovider -k mutant`
EXPECT: все passed
EVIDENCE: `4 passed, 10 deselected in 0.48s` (test_mutant_bez_bumagi_delit_na_17, test_mutant_butstrap_ddof0, test_mutant_reestr_posle_chteniya, test_mutant_chtenie_za_granicej)

## G3 весь набор kontr_pr зелёный
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `2363 passed, 12 warnings in 153.56s`

## G4 файл кода ≤ 500 строк
CHECK: `wc -l moex_volatility/kontr/pravila/vorota_ustoj.py moex_volatility/kontr/pravila/vorota_ustoj_schet.py`
EXPECT: у каждого файла ≤ 500
EVIDENCE: vorota_ustoj.py 193, vorota_ustoj_schet.py 123

## G5 в git status — только файлы владения
CHECK: `git status --short`
EXPECT: мои: vorota_ustoj*.py, tests/test_kontr_pr_k33_*.py, DVIZHOK.md (M), GATES_K33.md
EVIDENCE: мои файлы — только эти; остальные `??` (GATES_V28, VERIFY_*, zadaniya/*, out/) — чужие/прежние, не мои

## G6 раздел «Дополнение K33» в конце DVIZHOK.md
CHECK: `grep -n "Дополнение K33" docs/plany/kontr/pravila/DVIZHOK.md`
EXPECT: одна строка заголовка, последний раздел файла
EVIDENCE: `632:## Дополнение K33 (07.12.2026, К-034): …` — последний раздел

## G7 реестр до чтения, повтор без новых строк и побайтно
CHECK: `python3 -m pytest tests/test_kontr_pr_k33_*.py -q -p no:cacheprovider -k "reestr or povtor"`
EXPECT: passed
EVIDENCE: входит в G1 (`test_reestr_do_chteniya`, `test_povtor_bez_novyh_strok_pobajtno`, `test_povtor_dopisyvaet_tolko_novoe`, `test_mutant_reestr_posle_chteniya`): 14 passed
