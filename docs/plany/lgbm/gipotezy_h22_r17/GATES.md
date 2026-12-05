# GATES — лист В22-REG (H22-90, H22-91: настройки членов против лотереи режима), kodir, 05.12.2026

Команды — из корня копии `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; R = `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; M = `python3 -W ignore -m models_v2.gl3v.lgbm_h22r`. Файл записан до карточек, до регистрации и до первого обучения кандидата (время — `REGISTR.md`, `date`, МСК). Только dev; `--gate` не запускается.

## G1 — карточки H22-90, H22-91, PORYADOK и код определений зарегистрированы до первого обучения кандидата
CHECK: M --check-cards
EXPECT: cards: OK (sha = REGISTR.md; ни один ряд кандидата старше регистрации)
EVIDENCE: pending

## G2 — известные ответы: ENS.K 0,434424; H22-60.BAG 0,459742; BAG8 0,459145; таблица H22-63 из сохранённых рядов `h22s` = строка `STAC_SVODKA.csv` текстом побитно
CHECK: M --data-root R --base
EXPECT: base: OK (все числа совпали; строка H22-63 побитно)
EVIDENCE: pending

## G3 — при выключенных новых параметрах путь обучения даёт действующий член побитно (шаг 2017, зерно 42, весь набор): F3 и MON на 234 столбцах = `T3c3.NOES.h22.s42`, `T3c11.M22.h22.s42`; F3 и MON на 23 столбцах = ряды H22-63 (`h22s`)
CHECK: M --data-root R --known
EXPECT: known: DONE (max |Δ ln F| = 0,0 у всех четырёх)
EVIDENCE: pending

## G4 — параметры дошли до модели (дамп: extra_trees, feature_fraction_bynode, linear_tree, линейные листья с коэффициентами), монотонность MON при линейных листьях действует на сетке, мутант «параметр не передан» ловится, отказ на строке t⁺ > 2021-12-31, ключ кэша зависит от параметров
CHECK: python3 -m pytest -q tests/test_gl3v_lgbm_h22r.py
EXPECT: все тесты passed
EVIDENCE: pending

## G5 — 540 обучений готово (2 ступени × 2 члена × 5 шагов × 3 зерна × 9: b = 0 и b = 1…8); H22-91 — первой до конца
CHECK: M --data-root R --status
EXPECT: models_done 270 / 270 у H22-90 и H22-91; stale_files 0; max_tp_fit ≤ 2019-12-30; max_date_test ≤ 2021-11-30
EVIDENCE: pending

## G6 — разбор дампа реальных моделей: параметры ступени присутствуют в каждой модели (meta flags), у H22-91 линейные листья с коэффициентами есть
CHECK: M --data-root R --dump-check
EXPECT: dump: OK
EVIDENCE: pending

## G7 — таблицы и вердикты (а)–(ж) по готовым ступеням к BAG на общих b = 1…8, справочно к ENS.K и H22-63; число «плохих» 2020; строка K1 для принятой
CHECK: M --data-root R --table ; затем M --data-root R --check
EXPECT: write …; check: OK
EVIDENCE: pending

## G8 — ничего вне владения не изменено (пакеты ворот, `lgbm_h22s`, `lgbm_h22bag`, VOROTA.csv, tests/test_gl3v_lgbm_vorota_sha.py)
CHECK: git status --short -- models_v2 docs/plany/lgbm/VOROTA.csv tests
EXPECT: изменённых отслеживаемых файлов нет; новые — только `lgbm_h22r/` и `tests/test_gl3v_lgbm_h22r.py` (плюс чужие новые каталоги, не мои)
EVIDENCE: pending

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 0 из 8; ABANDON: 0; pending: 8
