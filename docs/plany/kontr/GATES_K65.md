# GATES K65 — пакет пары S1 BG11 / S2 BI03 (блок К-071)

Счёт на настоящих данных не запускался (его запускает дирижёр). Все гейты — на синтетике.

## G1 новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k65_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: `32 passed in 16.47s`

## G2 мутанты падают
CHECK: `python3 -m pytest tests/test_kontr_pr_k65_*.py -q -p no:cacheprovider -k mutant`
EXPECT: каждый `test_mutant_*` passed (внутри — проверка падает на подложенной ошибке: делитель n вместо n−1, просмотр после чтения, лишнее изменение строки, вес не применён, вес только у S2, вход не сдвинут, сверка отключена, граница дат снята, запись в свод открытий)
EVIDENCE: `9 passed, 23 deselected in 6.14s` (9 мутантов)

## G3 весь набор `tests/test_kontr_pr_*.py` зелёный (один прогон)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 0 failed
EVIDENCE: `8396 passed, 77 warnings in 415.60s (0:06:55)`

## G4 файлы кода ≤ 500 строк
CHECK: `wc -l moex_volatility/kontr/pravila/para_paket*.py tests/test_kontr_pr_k65_*.py tests/kontr_pr_k65.py`
EXPECT: у каждого файла не больше 500
EVIDENCE: наибольший — `tests/test_kontr_pr_k65_paket.py` 277 строк; `para_paket.py` 182, `para_paket_schet.py` 144, `para_paket_stroki.py` 114, `para_paket_pozzhe.py` 59

## G5 `git status --short` — только файлы владения
CHECK: `git status --short`
EXPECT: только para_paket*.py, tests/*k65*, PARA_PAKET_stroki.json, GATES_K65.md, DVIZHOK.md (и `?? moex_volatility/kontr/out/` — было до задания; `PARA_BG11_BI03_pravila.md` — файл другого агента)
EVIDENCE: совпало (вывод проверен после прогона)

## G6 раздел «Дополнение K65» в конце DVIZHOK.md
CHECK: `grep -n "Дополнение K65" docs/plany/kontr/pravila/DVIZHOK.md`
EXPECT: одна строка заголовка в конце файла
EVIDENCE: `1265:## Дополнение K65 (09.12.2026): пакет пары S1 BG11 / S2 BI03 — `para_paket` (блок К-071)`

## G7 PARA_PAKET_stroki.json совпадает с таблицами записи
CHECK: `python3 -m pytest tests/test_kontr_pr_k65_stroki.py -q -p no:cacheprovider -k zapis`
EXPECT: passed
EVIDENCE: `2 passed, 5 deselected in 0.51s` (имена 15 сдвигов и 5 строк Б = таблицы записи; веса 0,99 / 1,21 / 1,107 / 1,353 / 1,26 / 1,54)
