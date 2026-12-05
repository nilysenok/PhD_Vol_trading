# GATES — лист В23-LOSS (H22-96, H22-97: gamma на RV и веса строк по времени), kodir, 05.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; M = `python3 -W ignore -m models_v2.gl3v.lgbm_h22l`. Файл записан до регистрации и до первого обучения кандидата (время — `REGISTR.md`, `date`, МСК). Только dev; `--gate` не запускается. EVIDENCE заполнено 18:20 МСК по выполненным командам.

## G1 — карточки H22-96, H22-97, PORYADOK и код определений зарегистрированы до первого обучения кандидата
CHECK: M --check-cards
EXPECT: cards: OK (sha = REGISTR.md; ни один ряд кандидата старше регистрации)
EVIDENCE: cards: OK (после 540 обучений; регистрация 17:44:20, первое обучение кандидата 17:44:37)

## G2 — известные ответы: ENS.K 0,434424; H22-60.BAG 0,459742; BAG8 0,459145; таблица H22-63 из рядов `h22s` = строка `STAC_SVODKA.csv` побитно
CHECK: M --data-root R --base
EXPECT: base: OK
EVIDENCE: base: М17 ENS.K = 0.434424; H22-60.BAG = 0.459742; BAG8 = 0.459145; max |Δ ln F| слоёв 0.0; таблица H22-63 = строка STAC_SVODKA.csv: True; base: OK (прогон до регистрации)

## G3 — при выключенных изменениях путь обучения даёт действующий член побитно (шаг 2017, зерно 42, весь набор)
CHECK: M --data-root R --known
EXPECT: known: DONE (max |Δ ln F| = 0,0 у всех четырёх)
EVIDENCE: F3 и MON × обе ступени: max |Δ ln F| к `T3c3.NOES.h22.s42` / `T3c11.M22.h22.s42` = 0.0, ключи True, побитно True, деревьев 1471, цель regression; known: DONE (прогон до регистрации)

## G4 — веса дошли до обучения (мутант «веса не переданы» ловится), вес зависит только от дат, gamma на синтетике даёт ожидание, IRAO вне обучения только у H22-96, параметры дошли до модели, отказ на t⁺ > 2021-12-31, ключ кэша зависит от параметров ступени, непредельный прогноз — версия не определена
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22l.py
EXPECT: все тесты passed
EVIDENCE: 14 passed (в том числе настоящая матрица: 234 столбца = действующая, 23 пары IRAO, RV > 0 на всех строках dev)

## G5 — 540 обучений готово
CHECK: M --data-root R --status
EXPECT: models_done 270 / 270 у H22-96 и H22-97; stale_files 0; max_tp_fit ≤ 2019-12-30; max_date_test ≤ 2021-11-30
EVIDENCE: H22-96 270/270, H22-97 270/270, stale_files 0, max_tp_fit 2019-12-30, max_date_test 2021-11-30; 540 json в data/regen/gl3v_lgbm/h22l/

## G6 — параметры ступени присутствуют в каждой готовой модели (мета из строки модели)
CHECK: M --data-root R --dump-check
EXPECT: dump: OK
EVIDENCE: dump: OK (моделей 540; H22-96 без gamma / IRAO 0, H22-97 без весов или с IRAO 0, MON без монотонности 7 0); H22-96: gamma, max_delta_step 2, исключено строк IRAO 21…23 на модель; H22-97: weighted 1, w_min 0,2767, IRAO 0

## G7 — таблицы и вердикты (а)–(ж) по готовым ступеням к BAG8, справочно к ENS.K; число «плохих» 2020; строка K1 для принятой
CHECK: M --data-root R --table ; затем M --data-root R --check
EXPECT: write …; check: OK
EVIDENCE: write: LOSS_A…LOSS_META (9 файлов, `docs/plany/lgbm/gipotezy_h22_r18/`); check: OK; обе ступени не приняты (0 из 7), строка K1 не строится

## G8 — ничего вне владения не изменено (пакеты ворот, `lgbm_h22r`, `lgbm_h22s`, `lgbm_h22bag`, VOROTA.csv, tests/test_gl3v_lgbm_vorota_sha.py)
CHECK: git status --short -- models_v2 docs/plany/lgbm/VOROTA.csv tests
EXPECT: изменённых отслеживаемых файлов нет; новые — только `lgbm_h22l/` и `tests/test_gl3v_lgbm_h22l.py` (плюс чужие новые каталоги, не мои)
EVIDENCE: изменённых отслеживаемых файлов нет; мои новые — `models_v2/gl3v/lgbm_h22l/`, `tests/test_gl3v_lgbm_h22l.py` (чужие: `lgbm_h5q/`, `tests/test_gl3v_lgbm_h5q.py`); tests/test_gl3v_lgbm_vorota_sha.py — 17 passed

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 8 из 8; ABANDON: 0; pending: 0
