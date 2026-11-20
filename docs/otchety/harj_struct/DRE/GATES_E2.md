# GATES — E2: источник, календарь, ввод-вывод (`models_v2/s19/dre2_{io,src,cal}.py`), kodir-1, 20.11.2026

SP = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/e2`. Проверки автора — `SP/t_e2.py <имя>` (синтетический fwd2 во временной папке, сети нет, цены новых дат не читаются), мутанты в памяти — `SP/mut.py`. Ожидание везде: строка `OK <имя>` и rc 0. Тесты `tests/test_dre2_*.py` пишет другой агент. Python 3.9.6, cwd — корень проекта. Файлы: `dre2_io.py` (211 стр.), `dre2_src.py` (200), `dre2_cal.py` (107), `__init__.py` (пустой). Прогон 20.11.2026 вечером MSK.

## G1 — E2-ARX1: `Src2` = `fwd_src.Src` побитно (begins, bars, index_days; 18 инструментов; cut 2026-02-27, 2026-06-30, 2026-11-10)
CHECK: python3 -m models_v2.s19.dre2_src --check-arx
EXPECT: строка `ok: Src2 = fwd_src.Src побитно …`, rc 0
EVIDENCE: ok: Src2 = fwd_src.Src побитно (3 cut × 18 инструментов), снимок data/fwd2, data/dre_fwd, DRE/ не изменился; rc 0 (≈ 4 с). То же `t_e2.py arx1` → OK arx1.

## G2 — E2-ARX2: `cal_at(2026-11-10, Src2())` = `data/fwd/models/calendar.parquet` (exact)
CHECK: python3 SP/t_e2.py arx2 ; python3 -m models_v2.s19.dre2_cal --check
EXPECT: OK arx2 ; `ok: cal_at(2026-11-10) = calendar.parquet побитно …`
EVIDENCE: OK arx2, rc 0; ok: cal_at(2026-11-10) = calendar.parquet побитно; снимок не изменился, rc 0.

## G3 — E2-ARX3: основная сессия достаточна (узлы на `MainOnly` = узлы на полном `Src`)
Узлы: K1 (`build_daily_sber`), склад (`build_store`), C-входы (`c_data.build_inputs`), wdr (`prepare` целиком + `build_prep` трёх последних сессий), строка K2/K3 при cut 2026-11-09 (`build_k23(dates=[cut], t_next=2026-11-10)`). Оговорка: C_sessions и склад wdr сверены на уровне входов и `prepare`, полный `c_run.compute` / `build_prep` всех сессий не прогонялись (минуты; вход побитно равен, значит и выход).
CHECK: python3 SP/t_e2.py arx3
EXPECT: OK arx3
EVIDENCE: K1 ok, склад ok, C_inputs ok, wdr prepare ok, wdr build_prep(3 сессии) ok, K2/K3 строка 11-09 ok; OK arx3, rc 0 (≈ 85 с). `MainOnly.bars` короче полного `Src.bars` (проверено в самом тесте).

## G4 — E2-PIT1: порча баров с begin > d 18:40 (бар 18:50 в `_main` дня d, файлы дней > d; манифест пересинхронизирован) не меняет `bars`, `begins`, `index_days` дня d и `files_used(d)`
CHECK: python3 SP/t_e2.py pit1
EXPECT: OK pit1
EVIDENCE: OK pit1, rc 0 (SBER, IMOEX, AFLT; последний бар = d 18:40; в `files_used(2026-11-12)` нет файлов 13, 14, 16 ноября).
Оговорка: порча файла дня d без пересинхронизации манифеста — отказ по sha (G8), а не «без изменений»: файл вне манифеста недоверенный.

## G5 — E2-PIT2: `t_plus_exp` не видит `weekday_closed` с `announced_at` > d 18:40 и неподтверждённую; день без основной сессии IMOEX — не канонический; субботний `_main` с баром 18:40 — не канонический день
CHECK: python3 SP/t_e2.py pit2
EXPECT: OK pit2
EVIDENCE: OK pit2, rc 0 (объявлено 18:40 — известно, 18:41 — нет; неподтверждённая — неизвестна; пт → пн; `issue_pair` отказывает для субботы и для дня без данных; день с неполным набором инструментов — отказ, не подстановка; IMOEX только с баром 18:50 — день не в `index_days` и не в календаре).

## G6 — E2-PIT3: закрытые пары по t⁺ ≤ cut, а не d ≤ cut
CHECK: python3 SP/t_e2.py pit3
EXPECT: OK pit3
EVIDENCE: OK pit3, rc 0 (cut 2026-11-13: последняя пара (11-12, 11-13); пары (11-13, 11-16) нет).
Оговорка: `closed_pairs` — замороженная функция, я проверяю её поведение на кадре `cal_at` из `Src2`; своего кода по закрытым парам в E2 нет.

## G7 — E2-OTK1: цены fwd2 без `OPENED_DRE_r3.json` → `SealedError`; `begins` без замка отдают только begin; дни ≤ 2026-11-10 — без замка r3
CHECK: python3 SP/t_e2.py otk1 ; python3 SP/mut.py
EXPECT: OK otk1 ; CAUGHT «замок не проверяется»
EVIDENCE: OK otk1, rc 0; мутант «is_open_r3 всегда True» — CAUGHT. Мутант «замок после чтения» — порядок операций бегуна (E4b), не E2.

## G8 — E2-OTK2: sha файла ≠ манифесту, файла нет, цепочка `prev` манифеста нарушена → отказ до счёта; `write_once` иным содержимым → отказ, тем же → no-op; `append_line`, `append_rows` — отказы и префикс
CHECK: python3 SP/t_e2.py otk2 ; python3 SP/mut.py
EXPECT: OK otk2 ; CAUGHT «sha не сверяется», CAUGHT «write_once перезаписывает»
EVIDENCE: OK otk2, rc 0; OK mut, rc 0 (4 мутанта пойманы: замок, sha, write_once, t⁺ = d + 1 календарный). Проверено: тот же объект — no-op; иной — `Refusal`, файл и каталог без изменений; обрыв строки и неверный `prefix_sha` — отказ без дозаписи; `append_rows`: тот же ключ иным содержимым, дубль ключа, иная схема — отказ, 3 строки не изменились; снимок ловит добавленный файл.

## G9 — E2-CHK: `--check-arx` и `--check` только читают (снимок sha `data/fwd2`, `data/dre_fwd`, `DRE/` до и после)
CHECK: python3 -m models_v2.s19.dre2_src --check-arx ; python3 -m models_v2.s19.dre2_cal --check
EXPECT: оба rc 0, в выводе «снимок … не изменился»
EVIDENCE: rc 0 и rc 0 (см. G1, G2). Оговорка: параллельная запись другим агентом в `DRE/` во время проверки даст FAIL снимка — повторить.

## G10 — E2-NAM: в `models_v2/s19/dre2_{io,src,cal}.py` нет `LAST_SESSION`, ≤ 500 строк, нет `python3 -c` и `/dev/null`; записи только в `dre2_io`
CHECK: python3 SP/t_e2.py nam
EXPECT: OK nam
EVIDENCE: OK nam, rc 0 (граница архива r2 — своя константа `R2_END`, не срез).

## G11 — календарь r3: прежние байты `W5_CALENDAR_PIT.csv` — префикс `W5_CALENDAR_PIT_r3.csv`; правка прежней строки, не префикс, нет файла — отказ
CHECK: python3 SP/t_e2.py r3
EXPECT: OK r3
EVIDENCE: OK r3, rc 0 (проверено на синтетической копии: старый файл + строка — принят, +1 строка; подмена «yes»→«no» в старой строке, усечённый файл, отсутствующий файл — `SystemExit`; равный файл — принят). Файла `W5_CALENDAR_PIT_r3.csv` от `issledovatel` на момент проверки нет: на реальном r3 прогнать `python3 -m models_v2.s19.dre2_cal --check` после его появления (проверка префикса включится сама).

## G12 — `Src2.last_session()` без зашитой границы; `files_used` не зависит от файлов дней > cut (№ 178); список инструментов = загрузчику E1
CHECK: python3 SP/t_e2.py last
EXPECT: OK last
EVIDENCE: OK last, rc 0 (манифеста нет → 2026-11-10; с синтетическими днями → 2026-11-16; `files_used(11-12)` не меняется от дописанных дней, `files_used(11-13)` длиннее; `INSTRUMENTS` = SBER + 16 + IMOEX как в `fwd2_m10_io`).

## G13 — компиляция
CHECK: python3 -m py_compile models_v2/s19/dre2_io.py models_v2/s19/dre2_src.py models_v2/s19/dre2_cal.py
EXPECT: rc 0
EVIDENCE: rc 0.

Закрыто 13 из 13 (G3 — с оговоркой выше; G11 — на синтетике, реальный r3 ещё не доставлен).

## Правка D1 (найдено E5T): неполный выходной день не блокирует `Src2._days`
Вариант: проверка полноты 18 инструментов — только для будних дней; сб/вс её пропускают, отдаются бары тех инструментов, у которых файл есть в манифесте (как отдаёт архив, SPEC разд. 8: «`Src2` их отдаёт, календарь отбрасывает»). Выходные не бывают ни d, ни t⁺: `daily.build_daily` и `fwd_cal.canonical_days` исключают сб/вс по дню недели (`weekend_2025`). Неполный будний день — по-прежнему `Refusal` (Д4).
CHECK: python3 -m models_v2.s19.dre2_src --check-arx; python3 -m models_v2.s19.dre2_cal --check; pytest tests/test_dre2_src*.py tests/test_dre2_cal*.py tests/test_dre2_io*.py
EVIDENCE: rc 0 и rc 0; pytest: 70 passed, test_incomplete_weekend_day_must_not_block_next_weekday_issue — XPASS(strict) (ожидалось, снимет тестировщик).
