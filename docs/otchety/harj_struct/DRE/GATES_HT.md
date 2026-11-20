# GATES_HT — тесты к разделу H пакета Ж-301 (DRe, историческая таблица), тестировщик `kodir` (не автор), 20.11.2026

Задание: `docs/zadaniya/2026-11-20_dre_paket.md` («Общее», «HT»). Владение: `tests/test_s18_dre_hist*.py`, `tests/s18_dre_helpers.py`, этот файл, scratchpad `…/scratchpad/dreht/` (`runmut.py`, `runmut.out`, `snap0.txt`). Код под тестом (`models_v2/s18/dre_hist*.py`) не правился. Мутанты — `DREHT_MUT_DIR` (копии модулей в scratchpad). Тесты не пишут в боевые выходы, `CHECKPOINT.json`, `ALL_TRIALS.csv`: запись — в tmp-корень, реальные проверки — снимок «до/после» (класс № 204 г).
Все прогоны: `python3 -W ignore -m pytest tests/test_s18_dre_hist*.py -q -p no:cacheprovider`.

## G1 — T1, известный ответ (QLIKE, Δ абс., Δ %, A_b с интервалом, DM своя реализация, p по N с min(1,·) и клипом, Холм-5 ручной)
CHECK: python3 -m pytest tests/test_s18_dre_hist_t1.py -q
EXPECT: все passed
EVIDENCE: 20.11 — 11 passed (мутанты M01, M06–M09, M18, M19 пойманы).

## G2 — T2, известный ответ (годы, активные, вклад d_t/n, без даты, без 22 лучших, подвыборочный интервал и p)
CHECK: python3 -m pytest tests/test_s18_dre_hist_t2.py -q
EXPECT: все passed
EVIDENCE: 20.11 — 12 passed (M02, M05, M10–M15, M17 пойманы).

## G3 — T3, известный ответ (sd, HAC-SE, ρ1, n_eff, n_req при 0,25 / 0,5 / 0,885 / 3,12 %; без 24.02.2022)
CHECK: python3 -m pytest tests/test_s18_dre_hist_t3.py -q
EXPECT: все passed
EVIDENCE: 20.11 — 7 passed (M03, M04, M20–M23 пойманы).

## G4 — compute на синтетике 2198 дат (активные по DRe ≠ W9, отказы при неверных датах/рядах/ключе, сверка tie отказывает при сдвиге 1e-6, sha, наборе периодов)
CHECK: python3 -m pytest tests/test_s18_dre_hist_compute.py -q
EXPECT: все passed
EVIDENCE: 20.11 — 18 passed (M16, M35–M39 пойманы).

## G5 — отчёт и CSV из таблиц (ячейки, «Чтение», шапка sha, N параметром), раздел допуска из ADMIT.json
CHECK: python3 -m pytest tests/test_s18_dre_hist_out.py tests/test_s18_dre_hist_adm.py -q
EXPECT: все passed, кроме одного xfail strict (дефект HT-1)
EVIDENCE: 20.11 — 24 passed + 1 xfailed (HT-1: «N программы 1091» вписано в «Оговорки») в out, 5 passed в adm (M28–M34, M40–M42 пойманы).

## G6 — write / check / CLI на tmp-корне: отказ до записи, повтор без изменений, CHECKPOINT/ALL_TRIALS охраняются, check не пишет и ловит подмену
CHECK: python3 -m pytest tests/test_s18_dre_hist_io.py -q
EXPECT: все passed
EVIDENCE: 20.11 — 16 passed (M24–M27 пойманы).

## G7 — реальные: T1/T2/T3 против parquet, EVAL_TABLE, EVAL_YEARS, W15_MAIN, sha входов; `--check` rc 0, снимок до/после равен
CHECK: python3 -m pytest tests/test_s18_dre_hist_real.py -q
EXPECT: все passed
EVIDENCE: 20.11 — 10 passed (`--check` rc 0, 30+ файлов снимка без изменений).

## G8 — мутанты: каждый роняет ≥ 1 тест, честный код проходит
CHECK: python3 scratchpad/dreht/runmut.py
EXPECT: «пойман» у всех
EVIDENCE: 20.11 — честный: 93 passed, 10 skipped (реальные под мутантами пропускаются), 1 xfailed; мутантов 42, пойманы 42 из 42 (первый прогон: M09, M37, M39 не пойманы → добавлены тесты клипа p_N, набора периодов tie, выброшенной средней даты; повтор — все пойманы). Закрыт.

## G9 — размер, компиляция, боевое не тронуто
CHECK: wc -l; py_compile; shasum CHECKPOINT/ALL_TRIALS/DRE_HIST* до/после
EXPECT: ≤ 200 строк; rc 0; sha равны
EVIDENCE: 20.11 — max 162 строки; py_compile rc 0; снимок sha до == после (SNAP_EQUAL). Закрыт.

## Отступления
1. В начале работы выполнены `python3 -c "print(1)"`, `python3 - <<` (heredoc) и `2>&1` — нарушение «Общего»; данные не затронуты. Далее — только файлы-скрипты.
2. Мутанты — текстовая правка копий скриптом `runmut.py` (в scratchpad), не инструментами правки.
3. Ключи `key` в T2 («2198», «2197») в коде — литералы, не `str(n)`; тесты проверяют их только на 2198 датах (compute). Не дефект результата.

## Найденные дефекты кода (не правились)
HT-1: `dre_hist_md.py`, «## Оговорки»: число «N программы 1091» вписано в текст, не из N ключа; при другом N текст врёт (xfail strict `test_caveats_do_not_hardcode_program_n`).
Примечание: «до включения (630 дат) F = W9 копией» — 630 вписано руками; фактически подряд F = W9 первые 649 дат (проверено тестом: первые 630 совпадают — утверждение верно, но не из таблиц).

## Дополнение (20.11, после исправления HT-1)
EVIDENCE: `xfail strict` снят с `test_caveats_do_not_hardcode_program_n` — обычный тест, проходит. Добавлен `test_caveats_do_not_hardcode_min_pool_and_t2_keys` (RW.MIN_POOL подменён на 17 → «до включения (17 дат)», нет «630»; ключ T2 «без даты» = str(n−1), нет «2197»). Мутанты M43 (литерал 630) и M44 (ключ «2197») пойманы; всего 44 из 44. Итог: `python3 -m pytest -q tests/test_s18_dre_hist*.py -p no:cacheprovider` — 105 passed, 0 xfailed. HT-1 закрыт; отступление 3 (литералы ключей) снято.

## Реестр
закрыто 9 из 9; ABANDON 0; pending 0 (G1–G9).
