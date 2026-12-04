# ZHURNAL_spec — лист С (исходная спецификация XGBoost против текущей), 04.12.2026

Время — по `date` на Маке (MSK). Все команды из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Записи до 11:12 восстановлены по отметкам сессии (после сжатия контекста текст команд не сохранился дословно) — помечены «восст.».

| время | команда / событие | результат |
|---|---|---|
| 10:58:29 | чтение PRAVILA.md, KARTA_VHODOV.md, FIX_h*.json, кода печатного ряда (восст.) | входы определены |
| 10:59:34 | загрузка печатных рядов с обрезкой по дате ≤ 31.12.2025 (восст.) | 39492 строк на h, 17 бумаг |
| 11:03:54 | `GATES.md` записан до расчётов (восст.) | G1–G9, EVIDENCE pending |
| 11:09:50 | пробная сборка `build_all()` (восст.) | 11 таблиц, около 4 с |
| 11:12:22 | `python3 -m py_compile models_v2/gl3v/xgbfix/spec_*.py`; `python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --write` | rc 0; 11 csv + SPEC_SRAVNENIE.md + KLYUCH_CHISLA.md; h1 exact HAR-J без ряда (нет KAL-файла) |
| 11:1x | pytest `test_gl3v_xgbfix_spec_calc.py`: падения `pair_L` (в тесте передавались кадры, не списки кадров), исправлен тест | 15 passed |
| 11:1x | pytest `test_gl3v_xgbfix_spec_mut.py`: мутант M_HOLM = 1 вызывал исключение `holm` вместо ошибки сверки; заменён на M_HOLM = 4 | 17 passed |
| 11:1x | pytest `test_gl3v_xgbfix_spec_real.py`: `pytest.approx` на Series не сравнивал; заменено на `np.allclose` | 9 passed |
| 11:16:18 | `--gate G1`, `G2`, `G4`, `G6`, `G7` | G1, G2, G6, G7 ok; G4 FAIL: 4 из 6 строк со статистикой DM (нет ряда h1 exact) |
| 11:16:33 | проверка: в основной копии есть `data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1.parquet`; `shasum -a 256` = 97911614…e8c06 | совпадает с `FIX_h1.json` |
| 11:16:3x | `cp` этого файла в `data/regen/gl3v/KAL/` своей копии (источник только читался) | файл неотслеживаемый, не коммитить |
| 11:16:4x | `spec_run --write` повторно; `--gate G4` | rc 0; основных строк 6 из 6 со статистикой, p Холма у каждой; справочных строк 51 |
| 11:17:19 | OTCHET.md написан (числа с запятой — из SPEC_SRAVNENIE.md и KLYUCH_CHISLA.md) | проверка G9 ниже |

## Правки по замечаниям проверяющего (`proverki/VERIFY_SPEC.md`), 04.12.2026

Журнал только дополняется: запись 11:16:3x («`cp` этого файла») не подтверждена фактом — см. 12:04.

| время | команда / событие | результат |
|---|---|---|
| 11:55:07 | `date`; `git branch --show-current` (gl3-v-xgb); копия каталога spec и sha256 «до» (`shasum -a 256 docs/plany/xgb/spec/*`) в scratchpad | csv до правок сохранены |
| 11:58 | чтение PRAVILA.md, VERIFY_SPEC.md, GATES/OTCHET/KLYUCH_CHISLA/ZHURNAL, spec_*.py, тестов | план правок: S5, C15/C16, C09, обрезка t⁺, тест окна, симлинк |
| 12:00:58 | `date`; в общей scratchpad другой лист (h22) переписал `before/GATES.md`, `before/OTCHET.md` — копия csv «до» сверена с sha256 (csv и KLYUCH/SPEC/ZHURNAL — совпали), взята в отдельный каталог `sheetC_before` | сверка не затронута |
| 11:59–12:03 | правки: `spec_series.tp_of` (чтение с фильтром date ≤ 2025-12-31, без `kal.calc._tp_table`), `spec_calc.attach_tp(L, tp, h)` (NaT только у последних h строк бумаги), `spec_orig` (C09, C15, C16, `best_params_refs`, столбец `best_in_docx`), `spec_tables` (`targets_vs_harj`, `protiv_harj`, S5), `spec_md` (разд. 3.3, KLYUCH, вывод С1), `spec_run` (G10, G11) | py_compile ok |
| ≈11:59 | `python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --check` на старых csv после смены `tp_of` (до `--write`) | «сверено: 11 csv + 2 md», rc 0 — числа не изменились |
| ≈12:00 и ≈12:03 | `python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --write` (второй раз — после правки склонения «против точной R14») | 12 csv + 2 md |
| 12:04 | `ls -la data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1.parquet`; `readlink`; `shasum -a 256`; `find … -type l / -type f` | символьная ссылка → `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/KAL/…` (03.12 22:50; mtime цели 27.11 16:56); sha256 = FIX_h1.json:971; ссылок 329, обычных файлов 0. Отдельной копии `cp` нет |
| 12:04:21 | `--check`; `--chek`; sha каталога до/после; `--gate G1 G2 G4 G6 G7` | rc 0 / rc 2 / sha_same; все `ok` |
| 12:0x | `pytest tests/test_gl3v_xgbfix_spec_win.py`: красные прогоны причины — (а) мутанты одного размера в одну секунду брали чужой .pyc; (б) при h = 5 стык лет уравновешен симметрично — добавлены дыра в конце 2019 и сверка М17 и потерь бумаг; (в) сканер best_params видел файлы мутантов в своём каталоге; (г) неверный номер строки в тесте источника; (д) подстрока `.replace(",", ".")` встречается дважды | исправлены в тесте; код расчётов не менялся |
| 12:05:25 | `py_compile`; pytest calc + mut + real + win | «61 passed in 7.20s» |
| 12:05 | `python3 …/scratchpad/sheetC_cmp_before_after.py` (csv до/после) | 3606 ячеек, изменено 2 (C09 observed, verdict); новые: best_in_docx, C15, C16, S5_PROTIV_HARJ.csv |
| 12:06:30 | `--gate G10`, `--gate G11`; pytest `-k "honest_window or by_target_year"` | ok; 10 passed |
| 12:0x | OTCHET.md переписан (расхождения 1–5, сводка «против какой HAR-J», выводы без «значимо», правки по проверке); `--gate G9` | 93 числа с запятой, не найдено []; rc 0 |
| 12:0x | GATES.md: G10–G16, повторы G3/G5 | закрыто 16 из 16 |
| 12:31 | круг 2 начат (`date`); csv «до» скопированы в scratchpad `circ2_before`; прочитаны `spec_*.py`, `K2_spec.md` | — |
| 12:3x–12:41 | новые модули `spec_cal`, `spec_facts`, `spec_tables2`, `spec_md2`, `spec_gates2`; правки `spec_series`, `spec_tables`, `spec_md`, `spec_run`; пробные запуски scratch-скриптами | числа калибровки = числа аналитика |
| 12:41:38–12:41:54 | `spec_run --write` (первый) | 20 csv + 2 md, 15 с |
| 12:4x | правки текста: порядок номеров строк U1, регулярка U3 (`\btp\d+\b`), доля «знак меняется» при смене знака разницы, заголовок разд. 7 с окном 2023–2025; второй `--write` | `--check` rc 0 |
| 12:45–12:48 | тесты `test_gl3v_xgbfix_spec_cal.py`, `…_cal_doc.py`; красные прогоны: мутант правила (лишний `rows`), список csv в `test_every_csv…`, слово-оценка в тексте OTCHET | исправлены (G24) |
| 12:47:56 | pytest явным списком | 87 passed, 1 failed (сканер слов в OTCHET) |
| 12:49:42 | py_compile; `--check`; sha до/после; G9, G17–G23; pytest; сверка csv до/после | rc 0; sha_same; 88 passed; изменено 0 из 3829 |
| 12:51:26 | `--chek` отдельно | rc 2 |
| 12:5x | OTCHET.md (круг 2, «передача», вопрос владельцу), GATES.md (G17–G26), этот журнал | закрыто 10 из 10 |
