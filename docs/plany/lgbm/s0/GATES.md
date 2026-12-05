# GATES — В15-S0 (аудит 211 внешних признаков S0 и чистый пересчёт), kodir, 05.12.2026

Команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. Статус на 11:36: аудит, карточки, порядок, тесты, известные ответы h22 закрыты; обучение h22 идёт в фоне (4 процесса), h5 и оценка — передача (`HANDOFF.md`).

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
EVIDENCE: `дат усечения: 48`, `первая: 2014-11-19`, `последняя: 2021-12-30`; колонки `diss_пик_сдвига_Д1`, `pit_v3_пик_сдвига_Д1` в `AUDIT_S0.csv`; доказательства дат — `AUDIT_DOKAZ.csv` (cpi_us: граница m30 не раньше релиза BLS у 96 из 96 меток; key_rate_cbr: 39 из 39 изменений с заседанием за ≤ 10 дней до метки)

## G4 — сверка с «135 из 211» (XGBoost / М0)
CHECK: `python3 -c "import pandas as pd; s=pd.read_csv('docs/plany/lgbm/s0/AUDIT_SVERKA_M0.csv'); print((s['m0_помечен']=='да').sum(), s['категория'].value_counts().to_dict())"`
EXPECT: 135 помечено М0; расхождения названы по категориям
EVIDENCE: `135 {'согласны: заглядывает': 111, 'согласны: чист или не помечен': 76, 'М0 пометил, мой вердикт не «заглядывает»': 24}`; «заглядывает по моему тесту, М0 не пометил» — 0

## G5 — карточки S0-0…S0-3 и PORYADOK.md записаны до первого обучения
CHECK: `stat -f "%Sm %N" -t %H:%M:%S docs/plany/lgbm/s0/PORYADOK.md docs/plany/lgbm/s0/S0-?.md; stat -f "%Sm %N" -t %H:%M:%S data/regen/gl3v_lgbm/s0/*.parquet | sort | head -1`
EXPECT: время файлов карточек и порядка раньше времени первого parquet обучения
EVIDENCE: PORYADOK 11:32:25, карточки 11:32:14–11:32:16; первый parquet обучения 11:33:53 (смоук-шаг без записи — 11:32:27–11:33:13, после PORYADOK)

## G6 — известные ответы h22 первой строкой: ENS.K М17 dev 0,434424; печатный S0 воспроизведён
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --known; echo rc=$?`
EXPECT: `совпало: True` обоих, rc=0
EVIDENCE: ENS.K m17 0.434423731590738, dlnf 0.0, 21097 строк, max_tp 2021-12-30, совпало True; печатный S0: М17 0.5331650989924791 (печатный ряд) = T3.S0.h22.s42, max |Δ ln F| 1.8e-15, 21097 строк, совпало True; rc=0

## G7 — известный ответ h5: H5-7.SREZ М17 dev 0,361472
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --known-h5` (режим не написан)
EXPECT: 0,361472 ± 5·10⁻⁷
EVIDENCE: pending — передача (HANDOFF, шаг 4)

## G8 — тесты листа, включая подложенные ошибки
CHECK: `python3 -W ignore -m pytest tests/test_gl3v_lgbm_s0.py -q`
EXPECT: все прошли
EVIDENCE: `14 passed` (вердикты, даты доступности, Д1, правило дефекта IRAO с мутантом окна 21, границы окна обучения, ключ кэша, печатные настройки, `read_dev` не отдаёт строки после 2021-12-31, CLI отказывает `--gate`/`--full`). Отсутствует: тест усечения на синтетике со встроенным построителем (мутант «Yahoo без сдвига на 1 день») — передача

## G9 — правило дефекта IRAO: своя реализация совпадает с `PARY.csv` (23 пары, h5 и h22)
CHECK: скрипт смоука `build_matrix` + сверка множества (бумага, дата) с `PARY.csv` (read-only)
EXPECT: множества равны
EVIDENCE: S0-1 h22: 23 = 23, равны True; S0-1 h5: 23 = 23, True; S0-0 h22/h5: 23 = 23, True

## G10 — обучение h22: S0-1, S0-2, S0-3, S0-0 × 3 зерна × 5 лет = 60 шагов
CHECK: `ls data/regen/gl3v_lgbm/s0/S0-?.h22.P.*.json | wc -l`
EXPECT: 60
EVIDENCE: pending — идёт в фоне (pid 74950–74953), см. `HANDOFF.md`

## G11 — счёт h22: строки «сама» и «членом», база с исключением ENS.Kx, оценка утечки
CHECK: `python3 -W ignore -m models_v2.gl3v.lgbm_s0 --data-root $R --score 22; ls docs/plany/lgbm/s0/S0_DEV_H22.csv`
EXPECT: таблицы записаны, итоги заполнены
EVIDENCE: pending — код `score.py` написан, не запущен (нужны 60 шагов)

## G12 — обучение и счёт h5 (3 якоря × 3 зерна × 4 варианта = 36 шагов), правила (i)–(vii)
CHECK: `--fit S0-N --h 5` ×4; `--score 5` (режим не написан)
EXPECT: 36 шагов; таблица S0_DEV_H5.csv
EVIDENCE: pending — передача

## G13 — только dev и запретные файлы не читались
CHECK: `grep -rn "gate\|2026-03\|_add_\|VOROTA_REZ\|ITOG_YEARS\|ITOG_SUMMARY" models_v2/gl3v/lgbm_s0/*.py | head`
EXPECT: только строки отказа и документация
EVIDENCE: см. отчёт; чтение строк после 2021-12-31 — предикат при чтении (`raw.read_dev`, `fit.read_filtered` через `lgbm_h22n.panel.read_filtered`), тест `test_read_dev_never_returns_rows_after_cut`

## G14 — размер файлов ≤ 500 строк
CHECK: `wc -l models_v2/gl3v/lgbm_s0/*.py tests/test_gl3v_lgbm_s0.py`
EXPECT: каждый ≤ 500
EVIDENCE: максимум 211 (`fit.py`), всего 1070 строк

## G15 — отчёт `OTCHET_V15_S0.md`
CHECK: `ls docs/plany/lgbm/s0/OTCHET_V15_S0.md`
EXPECT: файл есть
EVIDENCE: pending — обновляется после G10–G12

## Реестр
закрыто 9 из 15 (G1–G6, G8, G9, G14); G13 — ручной, см. отчёт (не закрыт командой); pending: G7, G10, G11, G12, G15; ABANDON: 0
