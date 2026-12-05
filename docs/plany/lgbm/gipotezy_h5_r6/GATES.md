# GATES — В15-H5X: h5, рычаг 5 — по тикерам, HAR-опора, объём и диапазон дня; kodir, 05.12.2026 (записан до первого обучения, 11:14 MSK; EVIDENCE — 11:24–11:25 по `date`)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; пакет `python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R <режим>`. Режим `--gate` не запускается. Потоков LightGBM 2.

## G0 — карточки H5-20…H5-23, PORYADOK и RAZVEDKA зарегистрированы (sha256, время) до первого обучения; файлы после регистрации не менялись
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --check-order
EXPECT: «order: OK», rc 0
EVIDENCE: «order: OK», rc 0. Регистрация 11:14:04; первое обучение (B0, воспроизведение) 11:19:48; первый кандидат (H5-20) 11:20:11.

## G1 — только t⁺ ≤ 31.12.2021: отказ в коде на строке t⁺ 2022-01-03; таблица признаков h1 читается с фильтром даты; max t⁺ в парах ≤ 2021-12-31
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --check-guard
EXPECT: «guard: OK», rc 0
EVIDENCE: «guard: max t⁺ в парах 2021-12-30, max дата 2021-12-23, таблица признаков до 2021-12-30; guard: OK», rc 0.

## G2 — первая строка счёта: воспроизведение GF175 своим обучением (B0): max |Δ ln f| ≤ 1e-9 к сохранённым dev-рядам, М17 dev 0,3693627562 ± 5e-7, H5-7.SREZ 0,361472 ± 5e-7
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --known
EXPECT: «known: DONE», rc 0
EVIDENCE: зёрна 42, 43, 44: строк 21 386, max |Δ ln f| = 0,0; «М17 dev GF175 0.3693627562 (ref 0.3693627562); H5-7 0.361472 (ref 0.361472); known: DONE», rc 0.

## G3 — исключение IRAO: найдено 23 пары h5 из PARY.csv в панели, все до 2017 года; исключены из обучения; B0X посчитана отдельной строкой «база с исключением»
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --check-defect
EXPECT: «defect: OK» и строка B0X (М17 dev, H5-7 над B0X), rc 0
EVIDENCE: «пар в панели 23, max дата 2015-02-18; снято с обучения: B0 [0], B0X [23]; B0X М17 dev КЛ1 0.3692724833, срез 0.361482, эффект к H5-7 −0.003 %, эффект КЛ1 к GF175 0.024 %; defect: OK», rc 0.

## G4 — PIT и мутанты: признаки h1 подключены по дате d (мутант «по t⁺» ловится), коэффициенты HAR зависят только от строк t⁺ ≤ 31.12.(A−3) (мутант «МНК позже» ловится), init_score входит в прогноз (мутант «без HAR» ловится), маска IRAO работает (мутант «не по той бумаге» ловится), сдвиг 252 и «чужая бумага» меняют ряд, вложение (пустая маска, общая модель) = lgb_fit_model побитно
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5c.py -q
EXPECT: passed, 0 failed
EVIDENCE: 18 passed, rc 0. Мутации кода (правка → падение → возврат, sha файлов после возврата прежние): маска IRAO не применяется — 2 теста упали; прогноз без init_score — 2 упали; МНК HAR на всех строках — 2 упали; сосед = сама бумага — 1 упал (затем тест модели по бумагам переписан на независимый ожидаемый ответ, чтобы падали оба).

## G5 — судья (условия (i)–(vii)) на своём B0 воспроизводит числа круга 2: +2,14 %, годы +3,12/+2,01/+4,40/+2,02/−1,80, 11 бумаг, p DM 0,0068, зёрна +2,16/+2,15/+2,09, без хвоста +1,42, без MTLR +1,46 (допуск 0,005 п. п.)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --check-judge
EXPECT: «judge: OK», rc 0
EVIDENCE: «эффект 2.136 %, лет 4, бумаг 11, p DM 0.0068 расхождения: нет; judge: OK», rc 0.

## G6 — все обучения готовы: B0, B0X, H5-20, H5-20.S, H5-21, H5-21.S, H5-22 (153 модели), H5-23, H5-23.F; HAR; ключи Д5 текущие
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --status
EXPECT: «всего моделей бустинга 225 из 225, устаревших 0», rc 0
EVIDENCE: «всего моделей бустинга 225 из 225, устаревших 0», rc 0; десять конфигураций 9/9 шагов.

## G7 — признаки диапазона дня: число пустых lx, lx5 (выходные и короткие дни) на dev-строках пар раскрыто таблицей `NAN_PRIZNAKI.csv`
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --nan
EXPECT: «nan: OK», строки по причинам (выходной день, будний день), rc 0
EVIDENCE: «nan: OK», rc 0. lx: все пары dev 32 341, пусто 702 (85 выходных, 617 будних); строки оценки 2017–2021 21 386, пусто 130 (68 выходных, 62 будних). lx5: 710 (85 + 625) и 130 (68 + 62). vol20, vol60: 170 пустых (первые 10 строк бумаги), в оценке 0.

## G8 — вердикт по (i)–(vii) для 4 ступеней × 2 строки («сама», «½-ансамбль с GF175») посчитан, таблицы записаны, пересборка `--check` совпадает
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --judge && python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --check
EXPECT: «check: OK», rc 0
EVIDENCE: все 8 строк — отказ (принятых нет); «check: OK», rc 0 (таблицы `tablitsy/*.csv`).

## G9 — тест 2019 замороженного протокола: код протокола на своём B0 даёт 0,404545 / H5-7 0,386889 (допуск 5e-7); у непринятых строк тест не считается (отказ в коде); у принятой — посчитан
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --check-t19 && python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --t19
EXPECT: «t19: OK», rc 0; «принятых строк нет — тест 2019 не считался» (принятых нет)
EVIDENCE: «GF175 0.404545 (ref 0.404545), H5-7 0.386889 (ref 0.386889), max |Δ ln f| к t19 0; t19: OK», rc 0; `--t19`: «принятых строк нет — тест 2019 не считался», rc 0. Отказ непринятой ступени в коде — внутри `--check-t19` (`run_stage(..., False)` → SystemExit).

## G10 — читались только разрешённые файлы (без `_add_`, full, vorota, itog, srav, proverka, fwd, OTL, PROTOKOL_OTLOZH, .env); даты чтения ≤ 2021-12-31
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5c --data-root $R --check-reads
EXPECT: «reads: OK», rc 0
EVIDENCE: «reads: чтений 5; OK», rc 0 (features_all ×2, features_pit_v3, `h1a/FEATURES.parquet` — с фильтром date ≤ 2021-12-31; PARY.csv). Оговорка: сохранённые ряды `_dev_` и t19 читаются в `--known` / `--check-t19` (в журнал этой проверки не входят); `fstage.final_spec` (код закрытых этапов) читает dev-таблицы выбора HP — не логируется.

## G11 — файлы кода ≤ 500 строк; чужие пакеты, тесты и VOROTA.csv не изменены; `tests/test_gl3v_lgbm_vorota_sha.py` зелёный; пакет ворот не импортирует этот пакет
CHECK: wc -l models_v2/gl3v/lgbm_h5c/*.py | sort -n | tail -3; git status --short -- models_v2 tests docs/plany/lgbm/VOROTA.csv; python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q; grep -rln lgbm_h5c models_v2 tests
EXPECT: максимум ≤ 500; изменённых отслеживаемых файлов нет; vorota_sha passed; импортов нет
EVIDENCE: максимум 173 строки (fit.py), тест 275 строк; в `git status` по этим путям отслеживаемых изменений нет (новые каталоги: свой `lgbm_h5c/`, `tests/test_gl3v_lgbm_h5c.py`; `lgbm_h22h/`, `lgbm_h22t/`, `lgbm_s0/`, их тесты — других листов); vorota_sha — 16 passed (вместе с моими 18: «34 passed»); `grep` — только сам пакет и его тест.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0
