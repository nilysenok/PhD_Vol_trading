# GATES — K52 (инструменты дирижёра), автор инструментов, 08.12.2026

Файл создан по ходу работы (после написания первых сценариев, до закрытия гейтов); EVIDENCE — фактический вывод.

## G1 — kand.py: кандидаты круга 35
CHECK: `python3 docs/plany/kontr/instrumenty/kand.py 35 | tail -1`
EXPECT: `kandidaty: AM01/S1, AM01/S2, AM02/S1, AM02/S2, AM03/S1, AM03/S2, AM04/S1, AM04/S2, AM05/S1, AM05/S2, AM06/S1, AM06/S2, AM09/S1`
EVIDENCE: вывод совпал дословно (13 кандидатов).

## G2 — kand.py: кандидаты круга 34
CHECK: `python3 docs/plany/kontr/instrumenty/kand.py 34 | tail -1`
EXPECT: `kandidaty: AL01/S1, AL01/S2, AL02/S1, AL02/S2, AL03/S1, AL03/S2, AL04/S1, AL05/S1, AL05/S2, AL06/S1, AL06/S2, AL09/S1, AL09/S2, AL10/S1, AL11/S1`
EVIDENCE: вывод совпал дословно (15 кандидатов).

## G3 — regress.sh 34 35
CHECK: `sh docs/plany/kontr/instrumenty/regress.sh 34 35 <scratchpad>/k52/reg | tail -1`
EXPECT: `plohih priznak: 0`, X > 0
EVIDENCE: `sravneno fajlov: 20; plohih priznak: 0`

## G4 — sverka_heshej.py: испорченный хэш → не VSE_OK
CHECK: `python3 -m pytest tests/test_kontr_pr_k52_instrumenty.py -k sverka`
EXPECT: passed (синтетика: верный → VSE_OK, испорченный хэш → NE_OK, «ждёт проверки» → NE_OK)
EVIDENCE: входит в `7 passed` (G5)

## G5 — тесты K52
CHECK: `python3 -m pytest tests/test_kontr_pr_k52_instrumenty.py -q`
EXPECT: все passed (границы условий (а)/(б)/(е), дневной id, знак, чужое определение; regress: один круг, пустой запуск Y=1, лишний файл)
EVIDENCE: `7 passed in 26.37s`

## G6 — README: три строки запуска
CHECK: `wc -l docs/plany/kontr/instrumenty/README.md`
EXPECT: заголовок + 3 строки запуска
EVIDENCE: 4 строки (заголовок + 3)
