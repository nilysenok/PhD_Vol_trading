# GATES K66 — пакет пары: строки «капитал» и «заём» по сделкам (блок К-071 п. 2)

Задание: `docs/plany/kontr/zadaniya/K66_kapital_zaem.md`. Копия `PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Счёт на настоящих данных не запускался (запускает дирижёр).

## G1 — новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k66_*.py -q -p no:cacheprovider`
EXPECT: все тесты пройдены, код возврата 0
EVIDENCE: `43 passed in 9.08s`

## G2 — мутанты падают
CHECK: тесты `test_mutant_*` в тех же файлах (каждый подкладывает ошибку и требует падения проверки); число — `grep -c "def test_mutant" tests/test_kontr_pr_k66_*.py`
EXPECT: не меньше четырёх мутантов, все проходят (проверка на подложенной ошибке падает)
EVIDENCE: kapital 3, paket 4, sdelki 4 (оборот — 2 варианта), zaem 3 — всего 14 функций; в прогоне G1 все зелёные

## G3 — весь набор `test_kontr_pr_*`
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider` (один прогон)
EXPECT: зелёный
EVIDENCE: `8439 passed, 77 warnings in 435.51s (0:07:15)`

## G4 — файлы кода ≤ 500 строк
CHECK: `wc -l` по `para_paket_sdelki.py`, `para_paket_kapital.py`, `para_paket_zaem.py`, `tests/kontr_pr_k66.py`, `tests/test_kontr_pr_k66_*.py`
EXPECT: у каждого ≤ 500
EVIDENCE: 367 / 121 / 100 / 51 / 114 (kapital) / 209 (paket) / 145 (sdelki) / 150 (zaem)

## G5 — `git status --short` только владение
CHECK: `git status --short`
EXPECT: файлы K66 (3 модуля, тесты и помощник, этот файл), `DVIZHOK.md`; `VERIFY_PARA_PAKET.md` — файл проверяющего; `moex_volatility/kontr/out/` — не от K66
EVIDENCE: изменён `docs/plany/kontr/pravila/DVIZHOK.md`; новые — `GATES_K66.md`, три модуля, `tests/kontr_pr_k66.py`, четыре `tests/test_kontr_pr_k66_*.py`; прочее (`VERIFY_PARA_PAKET.md`, `out/`) — не от K66

## G6 — раздел «Дополнение K66» в `DVIZHOK.md`
CHECK: `grep -n "Дополнение K66" docs/plany/kontr/pravila/DVIZHOK.md`
EXPECT: заголовок в конце файла
EVIDENCE: найден (после раздела K65)

## Тождество (обязательное, до остального)
CHECK: `test_tozhdestvo_ryadov_iz_sdelok`, мутанты `test_mutant_poteryana_sdelka`, `test_mutant_neverny_ves`, `test_mutant_perepyutan_znak_dnya`
EXPECT: проходят
EVIDENCE: пройдены в прогоне G1
