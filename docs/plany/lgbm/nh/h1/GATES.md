# GATES — В26-H1, h1 на новой опоре, kodir, 07.12.2026 (≈ 16:47 по `date`; карточка `KARTOCHKA.md` раньше первого обучения). Состояние на 17:42: закрыто 8 из 8

## G1 — карточка записана раньше любого ряда
CHECK: `python3 -c "import glob,os;c=os.path.getmtime('docs/plany/lgbm/nh/h1/KARTOCHKA.md');r=[os.path.getmtime(f) for f in glob.glob('data/regen/gl3v_lgbm/nh/h1/*.parquet')];print(all(c<x for x in r),len(r))"`
EXPECT: True
EVIDENCE: «True 2» (17:34; рядов N и O), rc 0

## G2 — известный ответ: код без опоры воспроизводит сохранённый dev-ряд H1-5.OBA
CHECK: `python3 -m models_v2.gl3v.lgbm_nh1 --dev-equal`
EXPECT: ok=True, max|Δ ln F| ≤ 1e-12
EVIDENCE: «dev-equal: ok=True max|Δ ln F|=0.0 по частям {chain 0.0, tr_raw 0.0, tr_es 0.0, tr_k1p 0.0, ens 0.0} М17 dev 0.267819; ключи равны True; побитно True» (17:33), rc 0

## G3 — PIT опоры; мутанты (внутривыборочная опора, сдвиг на строку) ловятся
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh1.py -q -k "pit or mutant_insample or mutant_shift"`
EXPECT: passed
EVIDENCE: тесты test_pit_honest_support_passes_and_covers_2017, test_mutant_insample_support_is_caught, test_mutant_shift_support_forward_is_caught — в полном прогоне «16 passed» (17:34 вместе с охраной: 33 passed). На реальных данных check_pit выполнен перед обучением P, O, PO (иначе отказ).

## G4 — вид O: строка без опоры не в обучении (мутант ловится); ES/тест без опоры — отказ
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh1.py -q -k "no_support or rows_without"`
EXPECT: passed
EVIDENCE: test_vid_o_rows_without_support_not_in_training, test_mutant_no_support_rows_in_training_is_caught, test_vid_o_es_or_test_row_without_support_refused — passed (в «16 passed»). Реальные данные: n_fit шага 2017 у O = 1071 строка.

## G5 — три вида на dev: 45 обучений на вид
CHECK: `python3 -m models_v2.gl3v.lgbm_nh1 --dev --vid P` (O, PO)
EXPECT: файлы `H1N.<вид>.dev.parquet`, в мета 45 моделей
EVIDENCE: «P 45, O 45, PO 45» моделей (мета `H1N.<вид>.dev.json`); М17 dev: P 0.267446, O 0.286832, PO 0.282069 (17:41), rc 0

## G6 — таблица VIDY.csv/.md (≤ 60 знаков), без выбора вида
CHECK: `python3 -m models_v2.gl3v.lgbm_nh1 --table`
EXPECT: файлы записаны, ширина ≤ 60
EVIDENCE: VIDY.csv и VIDY.md записаны; максимальная ширина строки таблицы 55 знаков; слова «выбран» нет (17:41), rc 0

## G7 — `--full` и `--t19`: отказ без разрешения, замок до чтения, одно открытие, файлы результата (синтетика)
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_nh1.py -q -k "full or t19"`
EXPECT: passed
EVIDENCE: 6 тестов (full_refuses_before_reading_data, full_lock_before_read_one_opening_and_files, full_without_dev_mark_refused, full_abort_leaves_lock_and_blocks_repeat, t19_refuses_without_row_and_runs_once, t19_training_pairs_end_2017) — в «16 passed»; на реальных данных не запускались

## G8 — охрана замыканий ворот и тесты листа
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py tests/test_gl3v_lgbm_nh1.py -q`
EXPECT: 17 passed + тесты листа
EVIDENCE: «33 passed» (17:34), rc 0
