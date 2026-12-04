# GATES — итоговый пакет K11.Jl15 (`harj_itog2`), 04.12.2026, 21:13 по `date`

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`. Закрыто 10 из 10.

## G1 — пересчёт движком равен рядам `POD/K11` и числам `STUPENI.csv` до 1e-12
CHECK: `python3 -m models_v2.gl3v.harj_itog2.i2_komanda --check` (внутри — `i2_dannye.control`); `docs/plany/harj/ITOG2/KONTROL.json`
EXPECT: `check: ок`; `ok: true`; девять рядов (dev, full, тест 2019 × h1, h5, h22), расхождение ≤ 1e-12
EVIDENCE: `check: ок`, код 0; KONTROL.json: ok = true, рядов 9, наибольшее относительное расхождение 0.0, чисел сверено 19, все ok

## G2 — первая строка отчёта: шесть чисел, отклонения, D, планка, запас числом
CHECK: `head -c 700 docs/plany/harj/ITOG2/ITOG.md`; тест `test_head_numbers_and_d_consistent`
EXPECT: версия K11.Jl15; full 0.488425 / 0.725221 / 0.882000; тест 0.300500 / 0.406838 / 0.464379; D = 1.999964 %; планка 3-я; запас 0.000036 п.п.
EVIDENCE: строка 1 `ITOG.md` содержит все эти числа (D = 1.999964 %, запас 0.000036 п.п.); тест passed

## G3 — разделы отчёта 1–9 и таблицы
CHECK: `grep -c "^## " docs/plany/harj/ITOG2/ITOG.md; ls docs/plany/harj/ITOG2`
EXPECT: 9; TIKERY, GODA, T2019, FILTR_ZAMENY, FILTR_GODA, FILTR_M17, USTOJCH_GOD, USTOJCH_BUMAGA, USTOJCH_BOOT, SVOD (.csv), ITOG.md, KONTROL.json, GATES.md, ryady/
EVIDENCE: 9; все файлы на месте

## G4 — ряды для чатов гибрида и стратегий: состав, формат образца, sha в README
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_ryady.py -q`
EXPECT: 6 passed (набор файлов точный; столбцы и типы как у `ITOG/ryady`; ряды = `POD/K11` до 1e-12; sha в README = sha файлов; числа выходов = пересчёту из рядов)
EVIDENCE: 6 passed in 1.22s

## G5 — устойчивость: обе строки (с фильтром, без), D шести чисел, без года / без бумаги, бутстрап
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_ustojch.py -q`
EXPECT: 8 passed (известные ответы на обеих строках; три мутанта убиты: «без фильтра считается с фильтром», «D по трём full», «исключение бумаги не пересчитывает тест 2019»)
EVIDENCE: 8 passed in 3.49s

## G6 — тест 2019: отдельный прогон, не срез общего ряда
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_t2019.py -q`
EXPECT: 5 passed (известный ответ на синтетике закона A/B; два мутанта «тест 2019 в таблице — срез общего ряда» убиты)
EVIDENCE: 5 passed in 3.12s

## G7 — варианты «без фильтра» при λ = 0.625
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_filtr.py -q`
EXPECT: 6 passed (известный ответ А/Б/О/П; мутанты «без фильтра оставляет замены ниже минимума», «F = ŷ² вместо ŷ^(1/λ)» и «предыдущий прогноз из заменённой строки» убиты; вариант А = `f_nof` движка)
EVIDENCE: 6 passed in 1.79s

## G8 — `--check` не пишет, расхождение ловит, неизвестный флаг — отказ
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog2_check.py -q`
EXPECT: 4 passed (снимок файлов до и после равен; подмена таблицы и сорванный контроль дают код 1; `--freeze` и пустой аргумент — код 2)
EVIDENCE: 4 passed in 15.98s

## G9 — значения с датами 2026 не напечатаны в отчётах и таблицах
CHECK: `grep -rn "2026-" docs/plany/harj/ITOG2/*.md docs/plany/harj/ITOG2/*.csv docs/plany/harj/ITOG2/*.json docs/plany/harj/ITOG2/ryady/README.md | wc -l`
EXPECT: 0
EVIDENCE: 0 (даты цели января 2026 есть только в столбце `tp` рядов `ryady/*.csv|parquet` — как у образца)

## G10 — запреты: чужие файлы не тронуты
CHECK: `git status --short | grep -v '^??' | wc -l`
EXPECT: 0 (отслеживаемые файлы не изменены; новое — `models_v2/gl3v/harj_itog2/`, `docs/plany/harj/ITOG2/`, `tests/test_gl3v_harj_itog2_*.py`, ряды `data/regen/gl3v/HARJ/ITOG2/`)
EVIDENCE: 0
