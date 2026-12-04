# GATES — лист С (исходная спецификация XGBoost против текущей, h1/h5/h22), агент kodir, 04.12.2026

Основа: `docs/plany/xgb/PRAVILA.md` разд. 0 и 3; `.claude/rules/polnota.md`. Все команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb`, окружение `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, интерпретатор `python3`. Записано до первого расчёта таблиц; EVIDENCE — фактический вывод (заполняется после запуска).

## G1 — D1 печатного ряда совпал с печатью 0,400 / 0,956 / 1,127 (допуск 0,001)
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G1
EXPECT: три строки `ok`, |D1 − печать| ≤ 0,001 при h = 1, 5, 22; rc 0
EVIDENCE (04.12 11:16:18, rc 0): ok h1 D1 0.4002, печать 0.400, |Δ| 0.0002; ok h5 D1 0.9555, печать 0.956, |Δ| 0.0005; ok h22 D1 1.1274, печать 1.127, |Δ| 0.0004. Независимо: `tests/test_gl3v_xgbfix_spec_real.py::test_d1_of_printed_series_independent_matches_print_and_csv` — passed.

## G2 — М17 full текущих версий воспроизведён: 0,3686 / 0,6228 (LAD.XG5.XL6.К1) / 0,6230 (UPR8.XG5.I5) / 1,0550, до 4 знаков
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G2
EXPECT: четыре строки `ok`; rc 0
EVIDENCE (04.12 11:16:18, rc 0): ok cur h1 0.368602 → 0.3686; ok cur h5 0.622765 → 0.6228; ok cur_i5 h5 0.623009 → 0.6230; ok cur h22 1.054985 → 1.0550.

## G3 — таблицы записаны в csv, SPEC_SRAVNENIE.md собран из csv, `--check` сверяет и ничего не пишет; неизвестный флаг — отказ без записи
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --check; затем sha256 файлов каталога spec до и после (`shasum -a 256 docs/plany/xgb/spec/*`) и `python3 -m models_v2.gl3v.xgbfix.spec_run --chek; echo rc=$?`
EXPECT: `--check` rc 0, «сверено: N csv + md», sha до = sha после; опечатка в флаге — rc 2, файлы не изменены
EVIDENCE (04.12 11:17:37): `--check` → «сверено: 11 csv + 2 md», rc 0; `--chek` → «использование: …», rc 2; `shasum -a 256 docs/plany/xgb/spec/*` до и после — совпали (sha_same). md собран из прочитанных csv (`test_every_csv_listed_and_md_built_from_csv` — passed).

## G4 — таблица DM: 6 основных строк (2 спецификации × 3 горизонта, full, база — точная HAR-J R14) с Холмом m = 6 рядом с сырыми p, плюс справочные строки (простая R14, печатный HAR-J, окна 2022–2025 и 2019, XGBoost h5 `UPR8.XG5.I5`)
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G4
EXPECT: основных строк 6, p по Холму у каждой, справочных строк = число из таблицы; rc 0
EVIDENCE (04.12 11:16:4x, rc 0, после добавления в копию входного файла KAL.HARJ.KL1.full.h1.parquet — в первом прогоне 11:16:18 был FAIL: 4 из 6 строк, нет ряда exact h1): ok основных строк 6 (ожидалось 6); ok строк со статистикой DM: 6 из 6; ok p по Холму (m = 6) у каждой из 6; справочных строк с расчётом: 51.

## G5 — тесты на синтетике с известным ответом и мутанты пойманы: № 125 (знак Δ, «лучше/хуже»), № 140 (Δ от неверной базы), № 160 (М17 ≠ среднее годовых), № 103 (N Холма), № 221 а (первое зерно вместо среднего потерь), обрезка 2025, строгое full по t⁺, p обратной гипотезы
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_spec_calc.py tests/test_gl3v_xgbfix_spec_mut.py tests/test_gl3v_xgbfix_spec_real.py
EXPECT: все тесты passed, 0 failed (мутанты — копии модуля во временном каталоге теста, тест на мутанте падает)
EVIDENCE (повтор после правок, 04.12 12:05:25, команда с добавленным `tests/test_gl3v_xgbfix_spec_win.py`): «61 passed in 7.20s» (calc 15, mut 17, real 9, win 20; обратно ссылаются G13–G14).
EVIDENCE (первое закрытие, 04.12 11:17:37): «41 passed in 5.70s» (calc 15, mut 17 — из них 13 мутантов расчётов, 3 мутанта md, мутант допуска сверки, мутант обрезки; real 9). Мутанты: №125 (знак, слова, в md), №140, №160, №103 (m = 4, без m), №221 а, строгое по дате прогноза, p обратной, двусторонний p, перестановка ролей, окно 2022–2025, база отклонения от цели, допуск `same`, чтение без обрезки.

## G6 — определение цели y одно: на общих строках y печатного ряда = y текущих рядов и рядов HAR-J (доля совпадений, максимум расхождения)
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G6
EXPECT: доля совпадений 1,0 и максимум расхождения 0 по всем парам; иначе — первой строкой отчёта и две оценки
EVIDENCE (04.12 11:18:16, rc 0): 12 строк `ok`, на каждой общих 39492, доля 1.000000, макс. расхождение 0.0 (h1: cur, har_exact, har_simple, har_print; h5: cur, cur_i5, har_exact, har_simple, har_print; h22: cur, har_exact, har_print).

## G7 — С1: каждая ячейка сверки гиперпараметров (params_h*.json × таблица 2.6) имеет значение, диапазон, вердикт и путь источника; проверки происхождения (234 входа, нет калибровки, годовое переобучение, копия ряда, воспроизведение X0/M0) — вердикт и источник
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G7
EXPECT: пустых источников 0; число ячеек и число проверок напечатаны; rc 0
EVIDENCE (04.12 11:16:18, rc 0): ok ячеек 39, проверок 14, пустых источников 0. Вердикты: C01–C10, C13 подтверждается; C11, C12 не подтверждается; C14 не найдено (расхождения вынесены первой строкой отчёта).

## G8 — строки после 31.12.2025 не материализуются (обрезка при чтении parquet по дате прогноза), мутант без обрезки пойман тестом
CHECK: python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_xgbfix_spec_calc.py -k "cut or obrezka"
EXPECT: passed, 0 failed
EVIDENCE (04.12 11:17:37): «2 passed, 13 deselected»; мутант без обрезки (`test_cut_obrezka_mutant_without_cut_is_caught`) читает 2026 и пойман, входит в G5.

## G9 — отчёт OTCHET.md и журнал ZHURNAL_spec.md: числа отчёта сверены с csv, все команды журнала с временем по `date`
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G9
EXPECT: каждое число таблицы отчёта найдено в csv; rc 0
EVIDENCE (04.12 11:17:37, rc 0): ok чисел с запятой в OTCHET.md: 72, не найдено в таблицах: []; ok журнал есть, время по date указано.

## Правки по замечаниям проверяющего (`proverki/VERIFY_SPEC.md`), 04.12 12:0x

Гейты G10–G16 записаны по заданию правок; файл гейтов дополнен после реализации кода, не до неё (отступление от `polnota.md` А.1, названо в отчёте). Окружение — как выше.

## G10 — сводка «против какой HAR-J»: S5 = копия S3_DM (окно full; 2 спецификации × 3 горизонта × 3 базы: разница, p одност., p двуст., число строк), «по целям» читается из документа, не вписано
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G10; grep -n "### 3.3\|## Против какой HAR-J" docs/plany/xgb/spec/SPEC_SRAVNENIE.md docs/plany/xgb/spec/KLYUCH_CHISLA.md
EXPECT: 6 строк `ok` по целям, строка «расхождений с S3_DM: 0», rc 0; заголовки разделов есть в обоих md
EVIDENCE (04.12 12:06:30, rc 0): ok orig/cur h1/h5/h22: цель -18.7 / +25.7 / +22.2 % = документ (docs/plany/Целевые_значения_глава3.md:85); ok строк 6, расхождений с S3_DM (full, rel_pct, p_one, p_two, n_rows): 0 []. Независимо: `tests/test_gl3v_xgbfix_spec_win.py::test_real_s5_equals_s3_and_targets_come_from_document` — passed (разбор документа регулярным выражением в тесте, заголовки md).

## G11 — С1: C15 (best_params.json вне диапазонов таблицы 2.6), C16 (набор читает params_h*.json; best_params.json не читает ни один скрипт), вывод С1 одной строкой из csv, C09 помечен «не пересчитано»
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G11; sed -n 110p moex_volatility/results/final/code/walk_forward_full.py; grep -n "Вывод С1" docs/plany/xgb/spec/SPEC_SRAVNENIE.md
EXPECT: params_h*.json вне диапазона 10 из 24, best_params.json 8 из 24, C16 «подтверждается» (чтений 0, записей 2), C09 «не пересчитано, источник — документ»; строка 110 читает params_h{h}.json; rc 0
EVIDENCE (04.12 12:06:30, rc 0): ok 10 из 24; ok 8 из 24; C15: h1 subsample=0.999145, colsample_bytree=0.915324, min_child_weight=1; h5 colsample_bytree=0.970117, min_child_weight=1; h22 max_depth=9, colsample_bytree=0.838047, min_child_weight=1 — вне диапазонов; C16: записей 2 (03_train_boosting.py:186, 236), чтений 0; ok C09 не пересчитано, источник — документ (docs/otchety/2026-10-25_vneshnie_dannye.md:125). Строка 110: `    with open(f'models/xgboost/params_h{h}.json') as f:` (путь `moex_volatility/results/final/code/walk_forward_full.py`). Тесты: `test_best_params_out_of_docx_independent_count_is_8_of_24`, `test_scan_best_params_known_answer_and_mutants`, `test_real_c1_facts_walk_forward_line_c09_marked_and_c16_no_reader` — passed (3 passed).

## G12 — состояние входного файла `KAL.HARJ.KL1.full.h1.parquet` в копии описано по факту (не по журналу)
CHECK: ls -la data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1.parquet; shasum -a 256 data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1.parquet; grep -n "KAL.HARJ.KL1.full.h1.parquet" docs/otchety/gl3v/FIX/FIX_h1.json; find data/regen/gl3v/KAL -maxdepth 1 -type l | wc -l; find data/regen/gl3v/KAL -maxdepth 1 -type f | wc -l
EXPECT: описание в OTCHET.md (п. 4 «Расхождений») совпадает с выводом
EVIDENCE (04.12 12:04): `lrwxr-xr-x … 3 дек. 22:50 …KAL.HARJ.KL1.full.h1.parquet -> /Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1.parquet` — символьная ссылка (mtime цели 27.11 16:56, 879796 байт); sha256 `97911614021f12c67566f41a0ef6cd02fdf95924107e86a785338159a91c8e06` = значение в `FIX_h1.json:971`; ссылок в каталоге 329, обычных файлов 0; каталог неотслеживаемый (`git status`: `?? data/regen/gl3v/KAL/`). Отдельной копии «cp» нет; запись журнала 11:16:3x не подтверждается — исправлена в OTCHET.md и ZHURNAL_spec.md.

## G13 — панель t⁺ режется по дате прогноза ≤ 31.12.2025 при чтении; числа не изменились
CHECK: python3 -m pytest -q -p no:cacheprovider -W ignore tests/test_gl3v_xgbfix_spec_win.py -k "tp_of or attach_tp"; сверка csv до/после (G15)
EXPECT: passed; мутант без обрезки читает 2026 и пойман; на реальной панели t⁺ равен t⁺ полной панели там, где t⁺ ≤ 31.12.2025, и пуст (17·h строк) после обрезки
EVIDENCE (04.12 12:05:48): «3 passed, 17 deselected» (`test_tp_of_cuts_panel_at_read_and_mutant_without_cut_is_caught`, `test_tp_of_real_panel_equals_full_panel_where_defined_and_nat_after_cut`, `test_attach_tp_nat_only_for_last_h_rows_with_h_given`). Числа таблиц не изменились (G15).

## G14 — окно года задаётся годом ДАТЫ ПРОГНОЗА: синтетика на стыке лет (h = 5 и 22, дыра в конце 2019), мутант «окно по году даты цели» пойман в `dm_row` и в `totals`, `year_table`, `ticker_table`
CHECK: python3 -m pytest -q -p no:cacheprovider -W ignore tests/test_gl3v_xgbfix_spec_win.py -k "honest_window or by_target_year"
EXPECT: 10 passed (2 честных + 4 мутанта × 2 горизонта); мутант без найденного фрагмента — падение теста (`load_mutant` проверяет ровно одно вхождение)
EVIDENCE (04.12 12:06:30): «10 passed, 10 deselected». Первые прогоны нового теста были красными по причинам теста, не кода: (а) мутанты одного размера в одну секунду брали чужой .pyc — имена файлов мутантов уникальны; (б) при h = 5 симметричный стык лет уравнивал число строк — добавлены дыра в конце 2019 и сверка значений М17 и потерь бумаг; (в) сканируемый каталог содержал файлы мутантов — разделены.

## G15 — существующие числа не изменились: csv до/после построчно
CHECK: python3 /private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/e4bfa5d9-529c-4705-a3f5-d82cc04223f3/scratchpad/sheetC_cmp_before_after.py <копия csv до: …/scratchpad/sheetC_before> docs/plany/xgb/spec
EXPECT: изменены только ячейки C09 (observed, verdict) в S1_PROISHOZHDENIE; новые: столбец best_in_docx, строки C15 и C16, файл S5_PROTIV_HARJ.csv
EVIDENCE (04.12 12:05): S0_Y, S1_D1_PECHAT, S1_RYAD, S2_2019, S2_BUMAGI, S2_GODY, S2_ITOG, S3_DM, S4_PARA — «изменено 0» (ячеек 96, 48, 27, 100, 408, 504, 91, 1386, 408); S1_GIPERPARAMETRY — 468 из 468 совпало, новый столбец best_in_docx; S1_PROISHOZHDENIE — 68 из 70 совпало, изменены C09/observed и C09/verdict, новые строки C15, C16; новый файл S5_PROTIV_HARJ.csv. Всего сверено 3606 ячеек, изменено 2 (оба — C09, по заданию п. 4). Копия «до» (`…/scratchpad/sheetC_before`) снята в 11:55 до правок; её csv сверены с sha256 каталога, снятым в тот же момент (`scratchpad/sha_before.txt`): совпали. Код сверки — `…/scratchpad/sheetC_cmp_before_after.py` (вне репозитория).

## G16 — `--check` rc 0 и ничего не пишет; опечатка флага — rc 2; sha каталога до и после совпали
CHECK: shasum -a 256 docs/plany/xgb/spec/* > до; python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --check; python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --chek; shasum … > после; diff
EXPECT: `сверено: 12 csv + 2 md`, rc 0; `--chek` rc 2; diff пуст
EVIDENCE (04.12 12:04:21): «сверено: 12 csv + 2 md», rc 0; `--chek` — «использование: …», rc 2; sha_same (до = после). Повтор G1, G2, G4, G6, G7 после правок: все `ok`, rc 0 (G7: ячеек 39, проверок 16, пустых источников 0); G9 — «чисел с запятой в OTCHET.md: 93, не найдено в таблицах: []», rc 0.

## Круг 2 (дополнение 04.12, после счёта): гейты G17–G26. Записаны до расчёта новых таблиц; EVIDENCE — фактический вывод (04.12 12:41–12:51, все команды из корня копии, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`)

## G17 — калибровка уравнена: исходная без КЛ / с КЛ1 / с КЛ по правилу (24) / текущая / текущая без КЛ на трёх h; числа совпали с независимым расчётом аналитика
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G17
EXPECT: правило выбрало KL2 / KL4 / KL0 (h1 / h5 / h22); М17 исходной + КЛ по правилу 0,3678 / 0,8056 / 1,0798; + КЛ1 0,3666 / 0,7552 / 0,8753; разница текущей к исходной + правило +0,21 / -22,70 / -2,30 %; p двуст. 0,8533 / 0,1467 / 0,2177; пересчёт текущей из сырого ряда = ряд версии; rc 0
EVIDENCE (04.12 12:41:54 и 12:49:42, rc 0): все 12 строк `ok` (правило KL2/KL4/KL0; М17 0.3678/0.8056/1.0798; КЛ1 0.3666/0.7552/0.8753; разница +0.21/-22.70/-2.30 %; p двуст. 0.8533/0.1467/0.2177; текущая без КЛ h1 0.4157); «макс. |Δ М17| 0.0e+00». Расхождений с `docs/plany/xgb/cikly/K2_spec.md` нет.

## G18 — Холм m = 3 по горизонтам внутри вида сравнения и окна; в `S4_PARA` h5 p 0,0468 → p Холма 0,0936
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G18
EXPECT: независимый пересчёт Холма (сортировка, (m − i)·p, накопленный максимум) совпал в `S4_PARA` и `S6_KAL_PARA` во всех группах; h5: 0,0468 → 0,0936; rc 0
EVIDENCE (04.12 12:49:42, rc 0): «S4_PARA: … групп с расхождением 0»; «S6_KAL_PARA: … групп с расхождением 0»; «S4_PARA h5 full: p 0.0468 → Холм 0.0936». Тест: `test_holm_groups_known_answer_m3`, мутант m = число строк пойман (`test_holm_mutant_m_equals_row_count_caught`).

## G19 — окна «без 2022» и «2022–2025» против точной HAR-J: числа аналитика
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G19
EXPECT: текущая h5 -1,68 → +0,62 %; h22 +17,83 → +1,45 %; исходная h5 +45,04 → +21,81 %; p (текущая h5 без 2022) 0,805; окно без 2022 короче full; rc 0
EVIDENCE (04.12 12:49:42, rc 0): все 5 строк `ok` (cur h5 -1.68/+0.62; cur h22 +17.83/+1.45; orig h5 +45.04/+21.81; p 0.8049; окно короче). Исходная без 2022 по h1 и h22 — в `S7_BEZ2022.csv` (+7,21 %, +2,84 %).

## G20 — особенности исходного ряда и отбор: проверка по источнику, пути с номерами строк
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G20; текст источников — `S_UTECHKI.csv`, `S_OTBOR.csv`
EXPECT: 6 фактов U1–U6 и 5 фактов O1–O5, проверено «да» у всех, шаблоны отсутствия (нет очистки) выполнены, нейтральный вывод в `SPEC_SRAVNENIE.md`; rc 0
EVIDENCE (04.12 12:49:42, rc 0): «S_UTECHKI: фактов 6, проверено да у всех»; «S_OTBOR: фактов 5, проверено да у всех»; нейтральный вывод есть. U3 первый прогон давал «нет» (шаблон `\btp\b` ловил переменную `tp` в `walk_forward_full.py`) — шаблон заменён на `\btp\d+\b`, теперь «да». Номера строк в цитатах задания смещены на 1 от файла (например `00_prepare_data.py:51`); в таблицах — найденные по тексту.

## G21 — расхождение с целевым документом: цели из файла с путём:строкой, расчёт рядом
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G21
EXPECT: цели -18,7 / +25,7 / +22,2 % (`docs/plany/Целевые_значения_глава3.md:85`); расчёт текущей h5 -1,68 %, h22 +17,83 %; без 2022 +0,62 % и +1,45 %; rc 0
EVIDENCE (04.12 12:49:42, rc 0): 3 строки `ok`. Вопрос владельцу — `OTCHET.md`, «Требует решения».

## G22 — sha256 входов, `--check` называет изменившийся вход
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G22; python3 -m pytest -q tests/test_gl3v_xgbfix_spec_cal_doc.py -k "sha_diff or names_changed_input"
EXPECT: 30 входов (цели, STUPENI, FIX_h*.json, печатные ряды, params, источники), расхождений 0; при подмене sha одного входа в копии каталога `--check` rc ≠ 0 и «вход изменился: <путь>», каталог не меняется
EVIDENCE (04.12 12:49:42, rc 0): «файлов 30, расхождений 0 []»; тесты `test_sha_diff_names_changed_input`, `test_real_check_names_changed_input_and_writes_nothing` — passed.

## G23 — слов-оценок о статистическом выводе нет там, где p Холма ≥ 0,05 (сканер по трём md)
CHECK: python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --gate G23; тест `test_mutant_word_significant_at_holm_ge_005_caught`
EXPECT: сканер ничего не находит в `SPEC_SRAVNENIE.md`, `KLYUCH_CHISLA.md`, `OTCHET.md`; строк с p Холма ≥ 0,05 в `S6_KAL_PARA` — 31; мутант (слово при p Холма ≥ 0,05) пойман; rc 0
EVIDENCE (04.12 12:49:42, rc 0): 4 строки `ok`. Первый прогон 12:47 был FAIL: в тексте `OTCHET.md` сама фраза о проверке содержала слово — формулировка заменена.

## G24 — тесты на синтетике с известным ответом и мутанты (явный список)
CHECK: python3 -m pytest -q -p no:cacheprovider -W ignore tests/test_gl3v_xgbfix_spec_calc.py tests/test_gl3v_xgbfix_spec_mut.py tests/test_gl3v_xgbfix_spec_real.py tests/test_gl3v_xgbfix_spec_win.py tests/test_gl3v_xgbfix_spec_cal.py tests/test_gl3v_xgbfix_spec_cal_doc.py
EXPECT: 0 failed; мутанты: КЛ применена к одному ряду пары при «одинаково», правило (24) заменено на КЛ1, Холм m = число строк, окно «без 2022» не исключает год, слово при p Холма ≥ 0,05 — пойманы
EVIDENCE (04.12 12:49:42): «88 passed in 65.71s» (прежние 61 + 27 новых). Красные промежуточные прогоны — ошибки теста: мутант правила давал `return "KL1", rows, rows` (исправлен фрагмент); `test_every_csv_listed…` не знал `VHODY_SHA.csv` (имя по заданию, без префикса S) — условие обновлено; `test_real_md_have_no_word_significant` падал до правки OTCHET (G23). Предупреждения numpy «divide by zero / overflow in matmul» в `stat/core.py` — при нулевой разности рядов (идентичные ряды при одной КЛ) и в уже существовавшем `t_dm`; на результаты не влияют.

## G25 — существующие числа не изменились: csv до/после построчно
CHECK: python3 …/scratchpad/sheetC_cmp_before_after.py …/scratchpad/circ2_before docs/plany/xgb/spec
EXPECT: «изменено 0» во всех прежних csv; новое: столбец `p_holm` в `S4_PARA`, семь новых csv
EVIDENCE (04.12 12:49:42): сверено 3829 ячеек, изменено/удалено 0; новый столбец `p_holm` в S4_PARA; новые файлы S6_KAL_PARA, S6_KAL_PRAVILO, S6_KAL_RYADY, S7_BEZ2022, S_CELI, S_OTBOR, S_UTECHKI (и VHODY_SHA).

## G26 — `--check` rc 0 и ничего не пишет; опечатка флага — rc 2; sha каталога до и после совпали; G9 (числа отчёта в таблицах)
CHECK: shasum -a 256 docs/plany/xgb/spec/* до и после; python3 -W ignore -m models_v2.gl3v.xgbfix.spec_run --check; … --chek; --gate G9
EXPECT: «сверено: 20 csv + 2 md», rc 0; `--chek` rc 2; sha_same; G9 `ok`
EVIDENCE (04.12 12:49:42–12:51:26): «сверено: 20 csv + 2 md», rc 0; `--chek` rc 2; sha_same; G9 — «чисел с запятой в OTCHET.md: 111, не найдено в таблицах: []».

## Реестр (круг 2)
закрыто 10 из 10 (G17–G26); ABANDON: 0; pending: 0. Вопрос владельцу (класс A) — в `OTCHET.md`, поэтому документ называется «передача». Реестр круга 1 ниже — без изменений.

## Реестр (круг 1)
закрыто 16 из 16; ABANDON: 0; pending: 0. Оговорка 1: G4 в первом прогоне (11:16:18) был красным — не было ряда точной HAR-J h1; закрыт повторной сборкой (запись журнала о «копировании» файла исправлена: в копии символьная ссылка, G12). Оговорка 2: G10–G16 записаны после реализации.
