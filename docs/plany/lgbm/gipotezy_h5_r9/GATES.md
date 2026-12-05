# GATES — В18-H5TURN: h5, всплеск оборота (и доля ночной дисперсии) входом модели; kodir, 05.12.2026 (записан до первого обучения, 13:31 MSK по `date`; EVIDENCE — 13:34–13:52 по `date`)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; пакет `python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R <режим>`. Режим `--gate` не запускается (в CLI листа — отказ rc 2 без чтения и записи; тест `test_cli_refuses_gate_and_full_and_unknown`). Потоков LightGBM 2. Обучения — командой `--fit ID --budget 8` (≤ 10 минут, возобновление).

## G0 — карточки H5-50, H5-52 и PORYADOK зарегистрированы (sha256, время) до первого обучения; файлы после регистрации не менялись
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --check-order
EXPECT: «order: OK», rc 0
EVIDENCE: «order: OK», rc 0 (повтор 13:43). Регистрация 13:32:01 (`REGISTR.md`); таблица признаков ZT.parquet — 13:35:01; первое обучение (B0, воспроизведение) 13:35:07 (первый файл 13:35:12); первое обучение кандидата (H5-50) 13:36:11 (файл 13:36:25).

## G1 — только t⁺ ≤ 31.12.2021: отказ в коде на строке t⁺ 2022-01-03; таблица признаков не позже границы dev; построение признаков с границей 2022-01-03 и ≥ 2026-03-02 — отказ
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --check-guard
EXPECT: «guard: OK», rc 0
EVIDENCE: «guard: max t⁺ в парах 2021-12-30, max дата 2021-12-23, таблица признаков до 2021-12-30; guard: OK», rc 0.

## G2 — признаки: таблица листа равна `r8feat.build()` (max |Δ| = 0); усечение панели и баров после X не меняет z̃ на d ≤ X (реальные данные, 3 точки); мутант «бар d+1» (`lead=1`) ловится
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --check-feat
EXPECT: «feat: OK», rc 0
EVIDENCE: «столбцов 8; кэш ZT = свежей сборке: max |Δ| 0.00e+00; = r8feat.build(): 0.00e+00; реальный 2017-06-30 / 2019-12-27 / 2020-03-16: 0.00e+00; мутант +1 день во всех трёх точках: inf; чтений 18, замечаний нет; feat: OK», rc 0 (2 мин 41 с).

## G3 — покрытие: число пустых значений признаков на парах dev, обучающих строках якорей и строках оценки раскрыто таблицей COVER.csv
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --cover
EXPECT: «cover: OK», пустых на строках оценки 2017–2021 — 0, rc 0
EVIDENCE: «cover: OK», rc 0. zt_turn5: пусто 5 338 из 32 341 пар; обучение якорей 2017 / 2019 / 2021 — 5 338 из 6 586 (81,05 %) / 10 870 (49,11 %) / 19 472 (27,41 %); zt_onsh22: 4 630 из 32 341; якоря — 4 630 из 6 586 (70,30 %) / 10 870 (42,59 %) / 19 472 (23,78 %); оценка 2017…2021 — 0. Совпадает с числами карточек (посчитаны до регистрации).

## G4 — первая строка счёта: воспроизведение GF175 своим обучением (B0): max |Δ ln f| ≤ 1e-9 к сохранённым dev-рядам, М17 dev 0,3693627562 ± 5e-7, H5-7.SREZ 0,361472 ± 5e-7
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --known
EXPECT: «known: DONE», rc 0
EVIDENCE: зёрна 42, 43, 44: строк 21 386, max |Δ ln f| = 0,0; «М17 dev GF175 0.3693627562 (ref 0.3693627562); H5-7 0.361472 (ref 0.361472); known: DONE», rc 0 (Δ = 0).

## G5 — судья на своём B0 воспроизводит числа круга 2: +2,14 %, годы +3,12/+2,01/+4,40/+2,02/−1,80, 11 бумаг, p DM 0,0068, зёрна +2,16/+2,15/+2,09 (допуск 0,005 п. п.)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --check-judge
EXPECT: «judge: OK», rc 0
EVIDENCE: «эффект 2.136 %, лет 4, бумаг 11, p DM 0.0068 расхождения: нет; judge: OK», rc 0.

## G6 — все обучения готовы: B0, H5-50, H5-50.N, H5-50.S, H5-52, H5-52.N, H5-52.S (по 9 шагов, 63 модели); ключи Д5 текущие
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --status
EXPECT: «всего моделей бустинга 63 из 63, устаревших 0», rc 0
EVIDENCE: «всего моделей бустинга 63 из 63, устаревших 0», rc 0; семь конфигураций 9/9 шагов (обучение 27–83 с на конфигурацию, потоков 2); 13:35:07–13:42:28.

## G7 — вердикт по (i)–(vii) для 2 ступеней × 2 строки посчитан, таблицы записаны, пересборка `--check` совпадает; чтения только разрешённые
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --judge && python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --check && python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --check-reads
EXPECT: «check: OK», «reads: … OK», rc 0
EVIDENCE: «check: OK», «reads: чтений 2; OK», rc 0. Все 4 строки — отказ по (i)–(vii): H5-50 сама −1,544 % / ½ −0,658 %; H5-52 сама −1,741 % / ½ −0,687 %. Принятых нет. Таблицы — `tablitsy/` (STUPENI, KONTROLI, BAZY, BUMAGI, GODY_RISK, SLOZHNOST, READS, COVER).

## G8 — тест 2019 замороженного протокола: код протокола на своём B0 даёт 0,404545 / H5-7 0,386889 (допуск 5e-7); у непринятых строк тест не считается (отказ в коде); у принятой — посчитан
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --check-t19 && python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --t19
EXPECT: «t19: OK», rc 0; у принятой — число против планки 0,3794; у непринятых — «принятых строк нет — тест 2019 не считался»
EVIDENCE: «GF175 0.404545 (ref 0.404545), H5-7 0.386889 (ref 0.386889), max |Δ ln f| к t19 0; t19: OK», rc 0; `--t19`: «принятых строк нет — тест 2019 не считался», rc 0 (отказ непринятой ступени в коде — внутри `--check-t19`).

## G9 — что принятая строка делает на 85 строках хвоста и на MTLR (общий уровень даты) — описательно; если принятых нет — «описание не требуется»
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5t --data-root $R --tail
EXPECT: rc 0
EVIDENCE: «tail: принятых строк нет — описание не требуется», rc 0.

## G10 — тесты на синтетике и мутанты: PIT признака (усечение, `lead=1`, нестационарная стандартизация), подключение по (d, бумага), контроли меняют вход, ключ Д5 зависит от состава, вложение (без добавок = `lgb_fit_model` побитно), ансамбль, порядок, граница dev
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5t.py -q
EXPECT: passed, 0 failed
EVIDENCE: 16 passed, rc 0 (≈ 60 с). Мутации (подмена функции — тест на подмене падает без мутантной ветки): `lead=1` (признак дня d+1; ловится усечением), стандартизация по всей выборке вместо расширяющейся (ловится усечением), подключение по t⁺ (другой ряд), контроль «сосед» / «сдвиг 252» (иной столбец), ключ без состава признаков (ключи различны), порядок и граница dev (отказы), `--gate` (rc 2). Первая версия `cover_table` делила на ноль в пустом срезе (оценка 2021 в синтетике) — исправлено до финала (`max(1, n)`), поведение на реальных данных не менялось. Параллельно `tests/test_gl3v_lgbm_vorota_sha.py`: 16 passed.

## G11 — готовность принятой ступени к воротам full названа (правило: не хуже H5-7.SREZ 0,620229); если принятых нет — «не применимо»
CHECK: ручной (текст отчёта; ряд full требует файлов окна после 2021 и инструмента ворот, которых у ступени нет)
EXPECT: строка в OTCHET_V18_H5TURN.md
EVIDENCE: принятых нет — «не применимо», сказано в отчёте разд. 6.

## G12 — существующие пакеты, их тесты и VOROTA.csv не изменены; `git add` не делался
CHECK: git status --short -- models_v2/gl3v/lgbm_h5a models_v2/gl3v/lgbm_h5b models_v2/gl3v/lgbm_h5c models_v2/gl3v/lgbm_h5v tests/test_gl3v_lgbm_vorota_sha.py docs/plany/lgbm/VOROTA.csv
EXPECT: пусто
EVIDENCE: пусто (13:51); новые пути листа — `models_v2/gl3v/lgbm_h5t/`, `tests/test_gl3v_lgbm_h5t.py`, `docs/plany/lgbm/gipotezy_h5_r9/`, `data/regen/gl3v_lgbm/h5t/`.

## G13 — отчёт OTCHET_V18_H5TURN.md: числа из файлов и команд, время регистрации и первого обучения, число обучений, сложность, честная оценка
CHECK: ручной
EXPECT: файл существует, числа сверены с таблицами
EVIDENCE: файл записан ≈ 13:55; числа сверены с `tablitsy/STUPENI.csv`, `KONTROLI.csv`, `COVER.csv` (чтением таблиц после `--check`).
