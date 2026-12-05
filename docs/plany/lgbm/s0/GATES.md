# GATES — В15-S0 + В16-S0b (аудит 211 внешних признаков S0, чистый пересчёт h22 и h5), kodir, 05.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Статус на 12:25: G1–G15 (исходные) и G16–G20 (добавлены в В16-S0b) закрыты; ABANDON 0. Содержательный итог — `OTCHET_V16_S0b.md`: ни одна строка S0 не принята.

## G1 — разведка: где S0, откуда 0,8444, состав 234 = 23 + 211
CHECK: `grep -c "0,8444" docs/plany/lgbm/s0/RAZVEDKA.md`
EXPECT: ≥ 1
EVIDENCE: 3 (файл `RAZVEDKA.md`, разд. 1–4)

## G2 — `AUDIT_S0.csv`: 211 признаков, у каждого вердикт, причина, как исправить
CHECK: `python3 -c "import pandas as pd; a=pd.read_csv('docs/plany/lgbm/s0/AUDIT_S0.csv'); print(len(a), a['признак'].nunique(), a['вердикт'].value_counts().to_dict(), a[['источник','вердикт','причина','как_исправить']].isna().sum().sum())"`
EXPECT: `211 211`, вердикты ⊂ {чист, заглядывает, неясно}, пустых 0
EVIDENCE: `211 211 {'заглядывает': 111, 'чист': 98, 'неясно': 2} 0` (вердикт по матрице диссертации); по `features_pit_v3`: чист 191, неясно 20

## G3 — аудит усечением входов на ≥ 40 датах + Д1 (сдвиги −2…+1) + чтение кода построения
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --audit | head -3`
EXPECT: `дат усечения: 48`, первая 2014-11-19, последняя 2021-12-30
EVIDENCE: `дат усечения: 48`, `первая: 2014-11-19`, `последняя: 2021-12-30`; колонки `diss_пик_сдвига_Д1`, `pit_v3_пик_сдвига_Д1` в `AUDIT_S0.csv`; доказательства дат — `AUDIT_DOKAZ.csv` (cpi_us: 96 из 96 меток; key_rate_cbr: 39 из 39 изменений)

## G4 — сверка с «135 из 211» (XGBoost / М0)
CHECK: `python3 -c "import pandas as pd; s=pd.read_csv('docs/plany/lgbm/s0/AUDIT_SVERKA_M0.csv'); print((s['m0_помечен']=='да').sum(), s['категория'].value_counts().to_dict())"`
EXPECT: 135 помечено М0; расхождения названы по категориям
EVIDENCE: `135 {'согласны: заглядывает': 111, 'согласны: чист или не помечен': 76, 'М0 пометил, мой вердикт не «заглядывает»': 24}`; «заглядывает по моему тесту, М0 не пометил» — 0

## G5 — карточки S0-0…S0-3 и PORYADOK.md записаны до первого обучения (и не менялись)
CHECK: `stat -f "%Sm %N" -t %H:%M:%S docs/plany/lgbm/s0/PORYADOK.md docs/plany/lgbm/s0/S0-?.md; stat -f "%Sm %N" -t %H:%M:%S data/regen/gl3v_lgbm/s0/*.parquet | sort | head -1`
EXPECT: время файлов карточек и порядка раньше времени первого parquet обучения; время изменения = 11:32
EVIDENCE: PORYADOK 11:32:25, карточки 11:32:14–11:32:16; первый parquet обучения 11:33:53 (смоук без записи 11:32:27); в В16-S0b файлы не правились (дополнения — только `DOPOLNENIE.md`)

## G6 — известные ответы h22 первой строкой: ENS.K М17 dev 0,434424; печатный S0 воспроизведён
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --known; echo rc=$?`
EXPECT: `совпало: True` обоих, rc=0
EVIDENCE: ENS.K m17 0.434423731590738, dlnf 0.0, 21097 строк; печатный S0: М17 0.5331650989924791 = T3.S0.h22.s42, max |Δ ln F| 1.8e-15; rc=0 (перезапущено в В16-S0b)

## G7 — известный ответ h5: GF175 0,369363, H5-7.SREZ М17 dev 0,361472; печатный S0 h5 воспроизведён побитно
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --known-h5; echo rc=$?`
EXPECT: GF175 0,3693628 и H5-7.SREZ 0,361472 ± 5·10⁻⁷; печатный S0 h5 (схема D, seed 42) = `T3.S0.h5.s42`, max |Δ ln F| < 1e-9; rc 0
EVIDENCE: GF175 0.3693627561804216, H5-7.SREZ 0.36147245548539847 (B0X под срезом 0.3614819, как в OTCHET_V15_H5X); печатный S0 h5: 21386 из 21386 строк, max_dlnF 0.0, среднее ln(f/RV) по годам 2017–2021: +6.285 / +4.461 / +0.536 / +0.763 / +0.787; rc=0

## G8 — тесты листа, включая подложенные ошибки
CHECK: `python3 -W ignore -m pytest tests/test_gl3v_lgbm_s0.py -q`
EXPECT: все прошли
EVIDENCE: `22 passed` (14 прежних + 8 новых: усечение на синтетике с мутантом «без сдвига на 1 день» и мутантом «метка начала месяца», сдвиг правила = закрытие предыдущей сессии, окно h5 = окно GF175 (мутант esy 1 даёт другое окно), годы теста якоря, ключ h5, М17 известный ответ и ориентация, ½-ансамбль и ключи, режимы CLI h5)

## G9 — правило дефекта IRAO: своя реализация совпадает с `PARY.csv` (23 пары, h5 и h22)
CHECK: смоук `build_matrix` + сверка множества (бумага, дата) с `PARY.csv` (read-only)
EXPECT: множества равны
EVIDENCE: S0-1 h22: 23 = 23, равны True; S0-1 h5: 23 = 23, True; S0-0 h22/h5: 23 = 23, True; в метаданных всех шагов `n_defect_removed` = 23

## G10 — обучение h22: S0-1, S0-2, S0-3, S0-0 × 3 зерна × 5 лет = 60 шагов
CHECK: `ls data/regen/gl3v_lgbm/s0/S0-?.h22.P.*.json | wc -l`
EXPECT: 60
EVIDENCE: 60 (12:13)

## G11 — счёт h22: строки «сама» и «членом», база с исключением ENS.Kx, оценка утечки
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --score 22; ls docs/plany/lgbm/s0/S0_DEV_H22.csv S0_USLOVIYA_H22.csv S0_PDELENIE.csv S0_SYROJ_H22.csv`
EXPECT: таблицы записаны (К к ENS.K и Кx к ENS.Kx), итоги заполнены, rc 0
EVIDENCE: rc 0; 18 строк `S0_DEV_H22.csv` (ENS.K, ENS.Kx, 4 варианта × {сама, членом} × {к ENS.K, к ENS.Kx}); строка ENS.Kx — М17 0,484488, −11,524 % (как `H22H_DEV.md`)

## G12 — обучение и счёт h5: 4 варианта × 3 зерна × 3 якоря = 36 шагов (окно GF175) + 36 (схема карточек E1), правила (i)–(vii)
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --status | grep h5; ... --score 5; ... --score 5 --scheme E1`
EXPECT: по 9 шагов на вариант; `S0_DEV_H5.csv`, `S0_DEV_H5_E1.csv`
EVIDENCE: 9 / 9 / 9 / 9 (основная схема), 36 файлов `*.h5.E.*.json` (схема E1); обе таблицы записаны, вердикты — отказ (i)–(vii) у всех строк; тест 2019 не считался (принятых нет)

## G13 — только dev и запретные файлы не читались
CHECK: `grep -rn "gate\|2026-03\|_add_\|VOROTA_REZ\|ITOG_YEARS\|ITOG_SUMMARY" models_v2/gl3v/lgbm_s0/*.py | head`
EXPECT: только строки отказа и документация
EVIDENCE: найдены только строки отказа CLI (`__main__.py:6,19,20`) и `data._add_targets` (имя функции); чтение — предикат при чтении (`raw.read_dev`, `fit.read_filtered`), загрузчики рядов отказывают при дате или t⁺ > 31.12.2021 (`fit.load`, `fit5.load_raw`, `fit5e.load_raw`); тест `test_read_dev_never_returns_rows_after_cut`; `--gate` не запускался

## G14 — размер файлов ≤ 500 строк
CHECK: `wc -l models_v2/gl3v/lgbm_s0/*.py tests/test_gl3v_lgbm_s0.py`
EXPECT: каждый ≤ 500
EVIDENCE: максимум 217 (`tests/test_gl3v_lgbm_s0.py`), модули ≤ 211 (`fit.py`), всего 1625 строк

## G15 — отчёт
CHECK: `ls docs/plany/lgbm/s0/OTCHET_V15_S0.md docs/plany/lgbm/s0/OTCHET_V16_S0b.md`
EXPECT: файлы есть
EVIDENCE: оба есть

## G16 — дополнения записаны ДО счёта (В16-S0b): `DOPOLNENIE.md` раньше `--score` и первого обучения h5 схемы по разд. 2; разд. 2а — до обучений E1
CHECK: `stat -f "%Sm %N" -t %H:%M:%S docs/plany/lgbm/s0/DOPOLNENIE.md data/regen/gl3v_lgbm/s0/_staryj_klyuch_h5/*.json data/regen/gl3v_lgbm/s0/*.h5.E.*.json | sort | head -4` (файлы таблиц перезаписаны финальным прогоном, их mtime не доказательство — времена первых запусков в `ZHURNAL_S0.md`)
EXPECT: разд. 1–3 раньше первого h5-шага и первого `--score`; разд. 2а раньше первого шага E1
EVIDENCE: разд. 1–3 записаны 11:56:37 (`stat` снят в тот момент; mtime файла теперь 12:07:48 из-за правки разд. 2а); первый h5-шаг — 11:57:22; первый `--score 22` — 12:13:55; первый `--score 5` — 12:06:25 (после разд. 1–3, до разд. 2а); разд. 2а записан 12:07:40, первый шаг E1 — 12:08:14

## G17 — последствия отступления «P-деление вместо D» раскрыты числом (`S0_PDELENIE.csv`)
CHECK: `python3 -c "import pandas as pd; print(pd.read_csv('docs/plany/lgbm/s0/S0_PDELENIE.csv').round(4).to_string())"`
EXPECT: строки обучения P и D по годам; М17 печатный (D), P с исключением, P без исключения
EVIDENCE: М17 dev (seed 42, 234 признака): печатный D 0,533165; P с исключением 0,542463; P без исключения 0,505136 (справочный прогон, 5 шагов); строк обучения P (после снятия 23 пар) на 1,7–6,0 % меньше, чем D (2017: 6274 против 6671; 2021: 23444 против 23841)

## G18 — прогон без исключения не входит в приём и не влияет на решения
CHECK: `grep -c "PN" docs/plany/lgbm/s0/S0_USLOVIYA_H22.csv`
EXPECT: 0
EVIDENCE: 0 (ряды `S0-0.h22.PN.*` читает только `pdel.table`)

## G19 — сырые ряды S0 h5: диагностика завышения прогноза (`S0_SYROJ_H5*.csv`) записана
CHECK: `ls docs/plany/lgbm/s0/S0_SYROJ_H5.csv docs/plany/lgbm/s0/S0_SYROJ_H5_E1.csv docs/plany/lgbm/s0/S0_SYROJ_H22.csv`
EXPECT: три файла
EVIDENCE: файлы есть; печатный S0 h5 завышает прогноз и сам (+6,3 в 2017) — свойство модели на коротком обучении, не ошибка конвейера (G7: побитное воспроизведение)

## G20 — не более 4 процессов обучения; дублей нет
CHECK: `ps -A -o command | grep "python.*lgbm_s0" | grep -v "grep\|sh -c" | wc -l`
EXPECT: 0 к концу работы
EVIDENCE: 0; в 12:08 около 50 секунд шло 5 процессов (три цикла h22, справочный прогон, цепочка E1): справочный прогон приостановлен `kill -STOP` 12:08:53 до окончания двух циклов h22, затем продолжен

## Реестр
закрыто 20 из 20 (исходные 15: G1–G15; новые 5: G16–G20); pending: 0; ABANDON: 0
