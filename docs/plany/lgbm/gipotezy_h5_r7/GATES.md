# GATES — В16-RVI5: h5, опережающий сигнал RVI и внешние ряды; kodir, 05.12.2026 (записан до первого обучения, 12:08 MSK; EVIDENCE — 12:12–12:13 по `date`)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; пакет `python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R <режим>`. Режим `--gate` не запускается (в CLI листа — отказ rc 2 без чтения и записи; проверен единственным вызовом на отказ). Потоков LightGBM 2.

## G0 — карточки H5-25, H5-26, PORYADOK и RAZVEDKA зарегистрированы (sha256, время) до первого обучения; файлы после регистрации не менялись
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --check-order
EXPECT: «order: OK», rc 0
EVIDENCE: «order: OK», rc 0. Регистрация 12:06:35; первое обучение (B0, воспроизведение) 12:08:23; первое обучение кандидата (H5-25) 12:08:42 (mtime файлов).

## G1 — внешние файлы = SHA256SUMS.txt; только t⁺ ≤ 31.12.2021: отказ в коде на строке t⁺ 2022-01-03; предикат чтения внешних рядов отсекает строки после границы
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --sums && python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --check-guard
EXPECT: «sums: OK», «guard: OK», rc 0
EVIDENCE: «sums: OK» rc 0; «guard: max t⁺ в парах 2021-12-30, max дата 2021-12-23, таблица признаков до 2021-12-30; guard: OK». Предикат чтения — тест `test_read_series_drops_rows_after_cut_and_never_reads_2026`.

## G2 — Д1 внешних рядов для h5 посчитана первой строкой журнала: SDVIG.csv, SDVIG_RAZBOR.csv; усечение по d на 40 датах — значение не меняется у всех признаков; не прошедший признак не входит в блоки
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --sdvig
EXPECT: «не в расчёт: ['prem5'] ; в блоках из них: нет», rc 0
EVIDENCE: «sdvig: sha внешних файлов OK; не в расчёт: ['prem5'] ; в блоках из них: нет ; заявлено заблокированными: ['prem5']», rc 0; усечение: 12 из 12 признаков True. Время вычисления Д1 — 12:04 (до карточек и регистрации).

## G3 — первая строка счёта: воспроизведение GF175 своим обучением (B0): max |Δ ln f| ≤ 1e-9 к сохранённым dev-рядам, М17 dev 0,3693627562 ± 5e-7, H5-7.SREZ 0,361472 ± 5e-7
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --known
EXPECT: «known: DONE», rc 0
EVIDENCE: зёрна 42, 43, 44: строк 21 386, max |Δ ln f| = 0,0; «М17 dev GF175 0.3693627562 (ref 0.3693627562); H5-7 0.361472 (ref 0.361472); known: DONE», rc 0 (Δ = 0).

## G4 — мир с исключением: 23 пары IRAO найдены, до 2017 года; B0, H5-25 их не снимают, B0X, H5-25X, H5-26X снимают; B0X H5-7.SREZ = 0,361482 ± 5e-7
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --check-defect
EXPECT: «defect: OK», rc 0
EVIDENCE: «пар в панели 23, max дата 2015-02-18; снято с обучения: B0 [0], B0X [23], H5-25 [0], H5-25X [23], H5-26X [23]; B0X H5-7.SREZ 0.361482 (ref 0.361482); КЛ1 0.3692724833; defect: OK», rc 0.

## G5 — PIT и мутанты (синтетика): порча источника после d не меняет строк ≤ d (мутанты «сдвиг 1 берёт ≤ d», «окно правее строки», «премия по M_w дня d+1» ловятся усечением); Д1 блокирует подложенную утечку и пропускает чистый ряд; курс ЦБ «≤ d»; предикат чтения; вложение (пустой блок = lgb_fit_model побитно); контроль сдвига меняет ряд
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5v.py -q
EXPECT: passed, 0 failed
EVIDENCE: 19 passed, rc 0 (5,6 с). Мутации в тестах (подмена функции → тест на подмене падает бы без мутантной ветки): `shift1 → asof_le` (ловит vix1, ovx1, brent5), `own_rows` с окном правее (drvi5, imx_r5, imx_r22), `market._align` на d+1 (prem5, prem22), подложенная утечка Д1 (argmax +1, блок), «ключ без блока/контроля/исключения» (ключи различны), «подключение по t⁺» (другой ряд), маска IRAO (n_excluded 23 только в мире с исключением).

## G6 — судья на своём B0 воспроизводит числа круга 2: +2,14 %, годы +3,12/+2,01/+4,40/+2,02/−1,80, 11 бумаг, p DM 0,0068, зёрна +2,16/+2,15/+2,09 (допуск 0,005 п. п.)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --check-judge
EXPECT: «judge: OK», rc 0
EVIDENCE: «эффект 2.136 %, лет 4, бумаг 11, p DM 0.0068 расхождения: нет; judge: OK», rc 0.

## G7 — все обучения готовы: B0, B0X, H5-25, H5-25.S, H5-25X, H5-26, H5-26.S, H5-26X (по 9 шагов, 72 модели); ключи Д5 текущие
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --status
EXPECT: «всего моделей бустинга 72 из 72, устаревших 0», rc 0
EVIDENCE: «всего моделей бустинга 72 из 72, устаревших 0», rc 0; восемь конфигураций 9/9 шагов (обучение 4–10 с на конфигурацию).

## G8 — входы блоков: пустые значения и давность сдвига 1 раскрыты таблицей BLOK.csv
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --nan
EXPECT: «nan: OK», строки по признакам, rc 0
EVIDENCE: «nan: OK», rc 0. Пустых в строках оценки 2017–2021 — 0 у всех 12 признаков; на парах dev: `prem22` 357 (первые 21 сессия × 17 бумаг), `prem5` 68, остальные 0. Давность сдвига 1: VIX и OVX макс 4 дня (0 % строк оценки старше 4 дн), Brent макс 6 дней (0,48 % строк оценки старше 4 дн) — отметка Д4.

## G9 — вердикт по (i)–(viii) для 2 ступеней × 2 строки посчитан, таблицы записаны, пересборка `--check` совпадает
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --judge && python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --check
EXPECT: «check: OK», rc 0
EVIDENCE: «check: OK», rc 0. Все 4 строки — отказ: H5-25 сама −2,33 % / ½ −0,75 %; H5-26 сама −0,09 % / ½ +0,58 % (отказ (ii), (iv)). Принятых нет.

## G10 — тест 2019 замороженного протокола: код протокола на своём B0 даёт 0,404545 / H5-7 0,386889 (допуск 5e-7); у непринятых строк тест не считается (отказ в коде); у принятой — посчитан
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --check-t19 && python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --t19
EXPECT: «t19: OK», rc 0; у принятой — число против планки 0,3794; у непринятых — «принятых строк нет — тест 2019 не считался»
EVIDENCE: «GF175 0.404545 (ref 0.404545), H5-7 0.386889 (ref 0.386889), max |Δ ln f| к t19 0; t19: OK», rc 0; `--t19`: «принятых строк нет — тест 2019 не считался», rc 0 (отказ непринятой ступени в коде — внутри `--check-t19`).

## G11 — что принятая строка делает на 85 строках хвоста и на MTLR (общий уровень даты) — описательно; если принятых нет — «описание не требуется»
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --tail
EXPECT: таблица TAIL.csv или «принятых строк нет», rc 0
EVIDENCE: «tail: принятых строк нет — описание не требуется», rc 0. Код описания проверен на синтетике с известным ответом (`test_tail_describe_known_answer_common_level_and_own_part_of_mtlr`).

## G12 — читались только разрешённые файлы (без `_add_`, full, vorota, itog, srav, proverka, fwd, OTL, PROTOKOL_OTLOZH, .env); даты чтения ≤ 2021-12-31
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5v --data-root $R --check-reads
EXPECT: «reads: OK», rc 0
EVIDENCE: «reads: чтений 10; OK», rc 0 (features_all ×2, features_pit_v3 — date ≤ 2021-12-31; PARY.csv; шесть внешних файлов — предикат при чтении). Оговорка: сохранённые ряды `_dev_` и t19 читаются в `--known` / `--check-t19` (в журнал этой проверки не входят); `fstage.final_spec` (код закрытых этапов) читает dev-таблицы выбора HP — не логируется.

## G13 — файлы кода ≤ 500 строк; чужие пакеты, тесты и VOROTA.csv не изменены; `tests/test_gl3v_lgbm_vorota_sha.py` зелёный; пакет ворот не импортирует этот пакет
CHECK: wc -l models_v2/gl3v/lgbm_h5v/*.py | sort -n | tail -3; git status --short -- models_v2 tests docs/plany/lgbm/VOROTA.csv; python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q; grep -rln lgbm_h5v models_v2 tests
EXPECT: максимум ≤ 500; изменённых отслеживаемых файлов нет; vorota_sha passed; импортов нет
EVIDENCE: максимум 168 строк (checks.py), тест 293 строки; в `git status` по этим путям мои изменения — только новые `models_v2/gl3v/lgbm_h5v/` и `tests/test_gl3v_lgbm_h5v.py` (прочие изменения — других листов: `lgbm_s0`, `lgbm_h22v`, `lgbm_irao`); vorota_sha — вместе с моими 19: «35 passed»; `grep` — только сам пакет и его тест.

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 14 из 14; ABANDON: 0; pending: 0
