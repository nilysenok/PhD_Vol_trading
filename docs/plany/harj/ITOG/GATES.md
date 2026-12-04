# GATES — итог выбранной спецификации K5.k1-N-W6, kodir, 04.12.2026 (16:11 по `date`)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj`, `OMP_NUM_THREADS=2`.

## G1 — гипотеза записана до счёта и до регистрации
CHECK: `head -3 docs/plany/harj/ITOG/TEST2019_DO_SCHETA.md; grep -n "K5.k1-N-W6.T2019.*,1," docs/otchety/gl3v/REESTR.csv | cut -c1-40`
EXPECT: время записи гипотезы 15:55:38 раньше регистрации 15:58:10
EVIDENCE: «Время записи: 2026-12-04T15:55:38»; регистрация `reg,K5.k1-N-W6.T2019 … 2026-12-04T15:58:10`; первый расчёт `--out` — после (16:00+).

## G2 — шесть пар теста 2019 зарегистрированы до счёта, результатов по одному
CHECK: `grep -c "^res,K5.k1-N-W6.T2019\|^res,K3.S1.T2019" docs/otchety/gl3v/REESTR.csv`; тест `test_registry_before_calc`, `test_real_registry_has_pairs_once`
EXPECT: 6; тесты зелёные
EVIDENCE: 6; `tests/test_gl3v_harj_itog_export.py` 7 passed

## G3 — контроль: пересчёт общего ряда движком равен сохранённому до 1e-9
CHECK: `python3 -m models_v2.gl3v.harj_itog.it_komanda --check` (внутри — `it_data.control`, шесть рядов dev/full); `docs/plany/harj/ITOG/KONTROL.json`
EXPECT: `check: ок`; все `ok: true`
EVIDENCE: `check: ок`; max отн. расхождение 0.0 у всех шести рядов (`ITOG.md`, «Контроль»)

## G4 — тест 2019: отдельный прогон на синтетике и три мутанта
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog_t2019.py -q`
EXPECT: 12 passed (известный ответ ×3 h; мутанты «в обучение 2018», «цель закрыта позже 31.12.2017», «срез общего ряда» ×3 h)
EVIDENCE: 12 passed

## G5 — «без фильтра» без замен; категории замен
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog_filtr.py -q`
EXPECT: 4 passed
EVIDENCE: 4 passed

## G6 — устойчивость: числа выходов равны пересчёту, бутстрап детерминирован
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog_ustojch.py -q`
EXPECT: 5 passed
EVIDENCE: 5 passed

## G7 — экспортированные ряды равны исходным, sha в README, М17 из файлов равен доложенному, файлы не игнорируются
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog_export.py -q; git check-ignore docs/plany/harj/ITOG/ryady/*; echo $?`
EXPECT: 7 passed; `git check-ignore` — пусто, код 1
EVIDENCE: 7 passed; ign=1

## G8 — `--check` не пишет и проходит; неизвестный флаг — отказ
CHECK: `python3 -m pytest tests/test_gl3v_harj_itog_check.py -q`
EXPECT: 2 passed
EVIDENCE: все 30 тестов пакета: `30 passed` (16:11)

## G9 — чужие тесты не сломаны (реестр, K5)
CHECK: `python3 -m pytest tests/test_gl3v_common_reestr.py tests/test_gl3v_harj_k5_check.py tests/test_gl3v_harj_k5_poryadok.py -q`
EXPECT: passed без красных
EVIDENCE: 31 passed (60 с). Остальные K5-тесты (`vybor`, `vyhody`, `real`, `dvizhok`, `potok`) не гонялись целиком (долгие); реестр дописан только строками `*.T2019`.

## G10 — файлы ≤ 500 строк (пакет), синтаксис
CHECK: `wc -l models_v2/gl3v/harj_itog/*.py | tail -1; python3 -m py_compile models_v2/gl3v/harj_itog/*.py`
EXPECT: самый длинный файл ≤ 500; компиляция без ошибок
EVIDENCE: максимум 107 строк (`it_export.py`); compiled ok. `ruff`/`pyflakes` в окружении нет — не запускались.

## Реестр
закрыто 10 из 10; ABANDON: 0; pending: 0
