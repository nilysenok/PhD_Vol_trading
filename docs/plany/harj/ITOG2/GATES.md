# GATES — пакет базовой HAR-J K11.Jl15 (`harj_itog2`), обновлён 05.12.2026 (ряды теста 2019 отдельным прогоном в `ryady/`; G17, G18)

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`. Закрыто 18 из 18. G13 относился к состоянию до 05.12: README с тех пор дополнен разделом про ряды теста 2019 (по заданию владельца), шесть рядов full — прежние (G17).

## G1 — пересчёт движком равен рядам `POD/K11` и числам `STUPENI.csv` до 1e-12
CHECK: `python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check` (внутри — `i2_dannye.control`); `docs/plany/harj/ITOG2/KONTROL.json`
EXPECT: `check: ок`; `ok: true`; девять рядов (dev, full, тест 2019 × h1, h5, h22), расхождение ≤ 1e-12
EVIDENCE: `check: ок`, код 0; KONTROL.json: ok = true (в него входит и контроль строк сравнения, G16)

## G2 — первая строка отчёта: шесть чисел, отклонения, D, планка, запас числом; статус версии
CHECK: `head -c 700 docs/plany/harj/ITOG2/ITOG.md`
EXPECT: «Базовая HAR-J (решение владельца 04.12.2026) `K11.Jl15`»; full 0.488425 / 0.725221 / 0.882000; тест 0.300500 / 0.406838 / 0.464379; D = 1.999964 %; планка 3-я; запас 0.000036 п.п.
EVIDENCE: строка 1 `ITOG.md` содержит все эти числа и статус (D = 1.999964 %, запас 0.000036 п.п.)

## G3 — разделы отчёта 1–9 и таблицы
CHECK: `grep -c "^## " docs/plany/harj/ITOG2/ITOG.md; ls docs/plany/harj/ITOG2`
EXPECT: 9; TIKERY, GODA, T2019, FILTR_ZAMENY, FILTR_GODA, FILTR_M17, USTOJCH_GOD, USTOJCH_BUMAGA, USTOJCH_BOOT, USTOJCH_SRAVNENIE, SVOD (.csv), ITOG.md, KONTROL.json, GATES.md, ryady/
EVIDENCE: 9; все файлы на месте (USTOJCH_SRAVNENIE.csv — 12 строк данных: версия × вариант фильтра)

## G4 — ряды для чатов гибрида и стратегий: состав, формат образца, sha в README
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_ryady.py -q`
EXPECT: 6 passed
EVIDENCE: 6 passed in 0.97s

## G5 — устойчивость базовой: обе строки (с фильтром, без), D шести чисел, без года / без бумаги, бутстрап
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_ustojch.py -q`
EXPECT: 8 passed (известные ответы на обеих строках; три мутанта убиты)
EVIDENCE: 8 passed in 2.27s

## G6 — тест 2019: отдельный прогон, не срез общего ряда
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_t2019.py -q`
EXPECT: 5 passed
EVIDENCE: 5 passed in 1.90s

## G7 — варианты «без фильтра» при λ = 0.625
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_filtr.py -q`
EXPECT: 6 passed
EVIDENCE: 6 passed in 1.25s

## G8 — `--check` не пишет, расхождение ловит, неизвестный флаг — отказ
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_check.py -q`
EXPECT: 4 passed
EVIDENCE: 4 passed in 36.76s

## G9 — значения с датами 2026 не напечатаны в отчётах и таблицах
CHECK: `grep -rn "2026-" docs/plany/harj/ITOG2/ITOG.md docs/plany/harj/ITOG2/*.csv docs/plany/harj/ITOG2/KONTROL.json docs/plany/harj/ITOG2/ryady/README.md | wc -l`
EXPECT: 0
EVIDENCE: 0 (даты цели января 2026 есть только в столбце `tp` рядов `ryady/*.csv|parquet` — как у образца)

## G10 — запреты: чужие файлы не тронуты
CHECK: `git status --short | grep -v '^??' | grep -v -E "harj_itog2|ITOG2|itog2" | wc -l`
EXPECT: 0 (изменены только файлы пакета `harj_itog2`, `docs/plany/harj/ITOG2/`, `tests/test_gl3v_harj_itog2_*.py`)
EVIDENCE: 0

## G11 — строки сравнения устойчивости: известный ответ и три мутанта
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_sravn.py -q`
EXPECT: 10 passed (известные числа на своих рядах версии; счёт D ≤ 2 / 3 / 5 % и доли бутстрапа; точная версия — D по трём числам full с пометкой и справочным D; сводная таблица с «не применимо»; бутстрап = `U.boot_values` того же seed; мутанты «на рядах базовой», «D шести чисел у точной», «другой seed» убиты; готовая таблица = таблицам базовой и SVOD)
EVIDENCE: 10 passed in 7.30s

## G12 — числа базовой K11.Jl15 не изменились
CHECK: `python3 /Users/nilysenok/.claude/jobs/1f358ca9/tmp/cmp.py` (копия до правки — `/Users/nilysenok/.claude/jobs/1f358ca9/tmp/itog2_do/`; сравнение всех CSV без строки статуса и подписей версий в SVOD)
EXPECT: «расхождений: 0»
EVIDENCE: расхождений: 0 (FILTR_GODA, FILTR_M17, FILTR_ZAMENY, GODA, SVOD, T2019, TIKERY, USTOJCH_BOOT, USTOJCH_BUMAGA, USTOJCH_GOD — «числа без изменений»)

## G13 — ряды `ryady/` и README не изменены (sha256)
CHECK: `shasum -a 256 -c /Users/nilysenok/.claude/jobs/1f358ca9/tmp/ryady_sha_do.txt | grep -vc ": OK"`
EXPECT: 0
EVIDENCE: 0 (семь файлов — шесть рядов и README — совпали с суммами до правки)

## G14 — статус версии в отчёте: «базовая HAR-J (решение владельца 04.12.2026)», без «итоговая / ближайшая к целям»
CHECK: `grep -c -E "итоговая версия|Итог версии|ближайш[а-я]+ к цел|итоговая \(" docs/plany/harj/ITOG2/ITOG.md docs/plany/harj/ITOG2/SVOD.csv`
EXPECT: 0 в обоих файлах; формулировка «базовая HAR-J (решение владельца 04.12.2026)» есть в обоих
EVIDENCE: 0 и 0; формулировка: ITOG.md — 1 строка, SVOD.csv — 1 строка (плюс первая строка отчёта и заголовок; строка статуса каждого CSV)

## G15 — сводная таблица в начале раздела 6 (версия × D, случаи без года / без бумаги, бутстрап; с фильтром и без)
CHECK: `grep -n -A4 "^## 6" docs/plany/harj/ITOG2/ITOG.md | grep -c "Сводная таблица"; grep -c "не применимо" docs/plany/harj/ITOG2/ITOG.md`
EXPECT: 1; не менее 2 (точные версии и формула 2.6 — «без фильтра: не применимо»)
EVIDENCE: сводная таблица — строка 200 (раздел 6 — строка 196), 12 строк версия × фильтр; «не применимо» — для точных версий и формулы 2.6

## G16 — контроль воспроизведения строк сравнения (движок = сохранённые ряды и числа STUPENI, 1e-12; K3.S1 и точные версии — числа `ITOG/SVOD.csv`)
CHECK: `python3 -c "import json;k=json.load(open('docs/plany/harj/ITOG2/KONTROL.json'));print(k['ok'],sorted(k['сравнение']),all(v['ok'] for v in k['сравнение'].values()))"`
EXPECT: True; шесть версий; True
EVIDENCE: True ['EXACT', 'K10.Jlag-625', 'K3.S1', 'K5.k1-N-W6', 'K5.k1-W6', 'K9.B60-W55'] True

## G17 — шесть рядов full не изменились (sha256 до и после `--out`)
CHECK: `cd docs/plany/harj/ITOG2/ryady && shasum -a 256 HARJ_K11.Jl15_h* | diff - <(grep -v T2019 /tmp/sha_full_before.txt) && echo FULL_SAME`
EXPECT: FULL_SAME
EVIDENCE: FULL_SAME (h1 csv 27d17573…, parquet 44f79a96…; h5 csv 9dfded6b…, parquet 0eeddbad…; h22 csv 964c04b1…, parquet 8584c5d6…)

## G18 — ряды теста 2019 отдельным прогоном: 13 файлов в `ryady/`, М17 строк test2019 / val2018, csv = parquet, sha в README, `--check`
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_harj_itog2_*.py; python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check`
EXPECT: все тесты пройдены (в том числе 7 новых в `test_gl3v_harj_itog2_ryady_t2019.py`); `check: ок`
EVIDENCE: 46 passed in 43.20s; `check: ок`, код 0. М17 test2019 0.300500 / 0.406838 / 0.464379, val2018 0.346769 / 0.418673 / 0.425501; строк по 8602 на горизонт
