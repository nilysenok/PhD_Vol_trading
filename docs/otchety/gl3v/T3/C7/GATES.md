# GATES — лист Р4-T23S, часть 2: LightGBM h22, цикл 7 (28.11.2026)

| id | результат | CHECK | EXPECT | EVIDENCE (28.11, 11:3x) |
|---|---|---|---|---|
| G1 | карточка до регистрации; закрытое перечислено; ≤ 6 вариантов (использовано 4) | `python3 -W ignore -m models_v2.gl3v.t3c7.run --check-card` | rc 0 | rc 0: «зарегистрирована 11:05:45; sha совпал: True; строк T3c7.* раньше карточки: 0» |
| G2 | регистрация до счёта; full — только принятые | `python3 -m pytest tests/test_gl3v_t3c7_reg.py -q` | passed | 4 passed, боевой реестр не тронут (размер не изменился) |
| G3 | вложение: S10 при зерне 42 даёт ряд `T3c3.NOES` побитно | `python3 -m pytest tests/test_gl3v_t3c7_fit.py -q` | passed | 7 passed |
| G4 | мутанты: колонки монотонности, веса по будущему, ES/будущее в обучении, число листьев | `python3 -m pytest tests/test_gl3v_t3c7_*.py -q` | passed | 11 passed |
| G5 | ряды не старше регистрации | `python3 -W ignore -m models_v2.gl3v.t3c7.run --check-reg` | rc 0 | rc 0: «регистраций T3c7: 9; рядов раньше регистрации: 0» |
| G6 | `C7_DEV.md`, `C7_FULL.md` | `python3 -W ignore -m models_v2.gl3v.t3c7.report --check dev` и `full` | rc 0 | оба rc 0 «совпадает с пересборкой» |
| G7 | файлы ≤ 200 строк | `wc -l models_v2/gl3v/t3c7/*.py` | все ≤ 200 | максимум 147 |
| G8 | `t3c3`, `t3c5`, `t3c6` не изменены | `python3 -W ignore -m models_v2.gl3v.t3c6.report --check dev` | rc 0 | C6_DEV.md и C6_FULL.md совпадают с пересборкой |

ABANDON: нет. Full не считался: ни одна из четырёх ступеней не принята по R2 (MON отклонена только по (г): p = 0,178; решение «открыть ли full для MON» — за дирижёром).
