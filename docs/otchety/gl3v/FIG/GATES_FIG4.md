# GATES — Р4-FIG, рисунки 3.1–3.9 из рядов снимка TAB3 (kodir, 28.11.2026)

## G1 — `--write` пишет 9 PNG, 9 CSV, FIG_ITOG_REESTR.md, FIG_UTVERZHDENIYA.md
CHECK: python3 -W ignore -m models_v2.gl3v.fig4.build --write
EXPECT: rc 0; в `docs/otchety/gl3v/FIG/` файлы `FIG_ITOG_3.1…3.9` (.png, .csv)
EVIDENCE: «записано: 9 рисунков, 9 CSV, FIG_ITOG_REESTR.md, FIG_UTVERZHDENIYA.md», rc 0; 18 файлов FIG_ITOG_3.*, реестр, утверждения

## G2 — `--check` по снимку TAB3: пересборка равна файлам, ничего не пишется; в снимке проверяются только файлы рядов `data/…`
CHECK: python3 -W ignore -m models_v2.gl3v.fig4.build --check
EXPECT: rc 0, «ОК»
EVIDENCE: «ОК: CSV, реестр и утверждения равны пересборке по снимку TAB3; числа рисунков = ячейки TAB_ITOG; PNG по CSV», rc 0 (повторно после правок)

## G3 — неизвестный флаг, два флага, запуск без флага — отказ rc 2, ничего не записано; `--check` зелёный и не пишет
CHECK: python3 -m pytest tests/test_gl3v_fig4_cli.py -q
EXPECT: passed
EVIDENCE: входит в «64 passed» (`tests/test_gl3v_fig4_*.py`)

## G4 — числа CSV рисунка равны ячейкам `TAB_ITOG_*`; 3.7–3.9: HAR-J по годам = `TAB_ITOG_3.2`, полная М17 и версия гибрида = `TAB_ITOG_3.6`
CHECK: python3 -m pytest tests/test_gl3v_fig4_tie.py -q
EXPECT: passed (реальные файлы и синтетика с известным ответом)
EVIDENCE: passed в составе «64 passed»

## G5 — мутанты ловятся: рисунок не из ряда таблицы (7 ячеек), «рисунок по воспроизведённому ряду», гибрид другой версии на 3.8/3.9 (подпись и полная М17), две версии гибрида, правка CSV и PNG от другого CSV
CHECK: python3 -m pytest tests/test_gl3v_fig4_mut.py -q
EXPECT: passed
EVIDENCE: passed в составе «64 passed»

## G6 — первоначальные числа читаются из ISHODNYE (выражения усреднения считаются безопасно); известный ответ
CHECK: python3 -m pytest tests/test_gl3v_fig4_orig.py -q
EXPECT: passed
EVIDENCE: passed в составе «64 passed»

## G7 — четыре утверждения: критерии объявлены в `claims_spec.py` до счёта; статусы по старым, воспроизведённым и новым рядам; известный ответ и мутанты
CHECK: python3 -m pytest tests/test_gl3v_fig4_claims.py -q
EXPECT: passed; `FIG/FIG_UTVERZHDENIYA.md` создан
EVIDENCE: passed в составе «64 passed»; файл создан (итоговая таблица: 1 — подтв./нет/нельзя; 2 — подтв./подтв./нельзя; 3 — нет/нет/нельзя; 4 — подтв./подтв./нельзя)

## G8 — в пакете нет чисел результатов, вписанных руками; файл ≤ 200 строк; функция ≤ 40
CHECK: python3 -m pytest tests/test_gl3v_fig4_literals.py -q
EXPECT: passed
EVIDENCE: passed в составе «64 passed» (исключение — `claims_spec.py`: тезисы диссертации и критерии)

## G9 — закрытый пакет не затронут
CHECK: python3 -W ignore -m models_v2.gl3v.fig.build --check
EXPECT: rc 0
EVIDENCE: «ОК: 9 рисунков …» и «ОК: fig_kal.csv …», rc 0; `tests/test_gl3v_fig_cli.py`, `test_gl3v_fig_data.py`: 18 passed

## G10 — py_compile своих файлов
CHECK: python3 -m py_compile models_v2/gl3v/fig4/*.py
EXPECT: rc 0
EVIDENCE: rc 0
