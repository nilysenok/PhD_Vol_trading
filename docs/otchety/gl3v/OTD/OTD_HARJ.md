# Таблица 2 — HAR-J после исправления подмены HAR-RV (Ж-318 п. 5)

Статус: **разработка, после аудита.**
Код: git 6311809e6ae53f0946b437d5d1e081dc9d56d394; sha256 модулей `models_v2/gl3v/otd/` f26120f34194.
Генератор: `python3 -W ignore -m models_v2.gl3v.otd.build --write | --check | --check-known`; времени в тексте нет, `--check` пересобирает и сверяет побайтно (строка «Код: git» — по формату).
Входы (sha256, первые 12 знаков): `docs/otchety/gl3v/FIX/FIX_h1.json` 32463d11e2aa; `docs/otchety/gl3v/FIX/FIX_h5.json` 654638e1f045; `docs/otchety/gl3v/FIX/arhiv/FIX_h1_5f5e6188.json` 32a0211db116; `docs/otchety/gl3v/FIX/arhiv/FIX_h5_5f5e6188.json` 3e02331d5c35; `docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv` 97254b6bc6a9; `docs/otchety/gl3v/T1/S3/S3_DEV.md` b11b070d1327; `docs/otchety/gl3v/T1/S3/decision.json` f8ad10a8f303; `docs/otchety/gl3v/T1/S4/S4_DEV.md` 2759f11a2cbe; `docs/otchety/gl3v/T1/S4/SPEC_MIN.md` f168cc430c4d; `docs/otchety/gl3v/T1/S4/decision.json` 7ef750a0213b; `docs/otchety/gl3v/T1/S5/decision.json` 301e27cb7e76

До исправления «простая» и «рекомендованная» версии HAR-J на деле были HAR-RV (без компоненты скачков): `T1S.S1`, `T1S2.R1` (h = 1), `T1-U5-K6x0` (h = 5). Идентификаторы — архивный выпуск `FIX/arhiv/FIX_h{1,5}_5f5e6188.json`; список HAR-RV — `T1/S4/SPEC_MIN.md`.
После исправления: в выпуске R7 — `T1S4.h1.R1`, `T1S4.h5.Cjfe` (HAR-J со скачком ln J); в текущем выпуске R8 простая и рекомендованная h = 1 — `T1S5.h1.Z.K1E1` ((116); `T1S4.h1.R1` вытеснена), h = 5 — `T1S4.h5.Cjfe`; точная `T1-FULL-FINAL` (пять столбцов скачков). Версии HAR-RV остались контролем, не заменой (101). Все М17 — с калибровкой КЛ1 (М17 dev — шкала О, окно dev 2017–2021; М17 full — 2017–2025, просмотр).
Признаков и параметров — `STAT/SLOZHNOST_V2.csv`, версии выпуска R8 — `T1/S5/decision.json` (параметры модели; слой калибровки — ещё один параметр). Спецификации — `T1/S4/SPEC_MIN.md`, `S4_DEV.md`; абляция — `T1/S3/S3_DEV.md`, `decision.json`; h = 22: подмены не было, все роли HAR-J — `T1-FULL-FINAL` (со скачками).

## Версии HAR-J до и после исправления (h = 1 и h = 5)

| Версия | Горизонт | Фаза | Роль в FIX | Компонента скачков | Признаков | Параметров модели (без слоя КЛ) | М17 dev | М17 full | Источник |
|---|---|---|---|---|---|---|---|---|---|
| T1S2.R1 | 1 | до исправления (архив FIX 5f5e6188) | простая и рекомендованная | нет (HAR-RV) | 3 | 4 | 0,2839 | 0,3744 | docs/otchety/gl3v/FIX/arhiv/FIX_h1_5f5e6188.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1S.S1 | 1 | до исправления (архив FIX 5f5e6188) | прежняя простая (принята по (42); вытеснена T1S2.R1 по (42) против S1) | нет (HAR-RV) | 3 | 4 | 0,2844 | 0,3733 | docs/otchety/gl3v/FIX/arhiv/FIX_h1_5f5e6188.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1U.K6x0 | 1 | до исправления (архив FIX 5f5e6188) | промежуточная простая (принята по (42) не простейшая) | нет (HAR-RV) | 3 | 20 | 0,2838 | 0,3742 | docs/otchety/gl3v/FIX/arhiv/FIX_h1_5f5e6188.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1S4.h1.R1 | 1 | после исправления: промежуточная (выпуск R7), вытеснена в R8 | прежняя простая и рекомендованная (вытеснена T1S5.h1.Z.K1E1 по (42) и (116)) | да | 4 | 5 | 0,2839 | 0,3744 | docs/otchety/gl3v/FIX/FIX_h1.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1S5.h1.Z.K1E1 | 1 | после исправления (текущий FIX R8) | простая и рекомендованная | да | 3 | 5 | 0,2847 | 0,3763 | docs/otchety/gl3v/FIX/FIX_h1.json; docs/otchety/gl3v/T1/S5/decision.json; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1-FULL-FINAL | 1 | точная (оба выпуска) | точная (сильнейшая) | да | 8 | 25 | 0,2836 | 0,3737 | docs/otchety/gl3v/FIX/FIX_h1.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1-U5-K6x0 | 5 | до исправления (архив FIX 5f5e6188) | простая и рекомендованная | нет (HAR-RV) | 3 | 20 | 0,3742 | 0,6337 | docs/otchety/gl3v/FIX/arhiv/FIX_h5_5f5e6188.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1S4.h5.Cjfe | 5 | после исправления (текущий FIX R8) | простая и рекомендованная | да | 4 | 21 | 0,3742 | 0,6337 | docs/otchety/gl3v/FIX/FIX_h5.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |
| T1-FULL-FINAL | 5 | точная (оба выпуска) | точная (сильнейшая) | да | 8 | 25 | 0,3740 | 0,6354 | docs/otchety/gl3v/FIX/FIX_h5.json; docs/otchety/gl3v/STAT/SLOZHNOST_V2.csv; docs/otchety/gl3v/T1/S4/SPEC_MIN.md |

## Абляция S3 и калибровка: потеря на dev против точной (FINAL + КЛ1)

| Версия | Горизонт | М17 dev | Что убрано | М17 dev точной | Потеря на dev, % | Граница 90 %, % | Принято по (42) | Источник |
|---|---|---|---|---|---|---|---|---|
| Ad (S3) | 1 | 0,2987 | без дневного члена d | 0,2836 | 5,32 | 7,42 | нет | docs/otchety/gl3v/T1/S3/decision.json; docs/otchety/gl3v/T1/S3/S3_DEV.md |
| Aw (S3) | 1 | 0,2908 | без недельного члена w | 0,2836 | 2,55 | 3,51 | нет | docs/otchety/gl3v/T1/S3/decision.json; docs/otchety/gl3v/T1/S3/S3_DEV.md |
| Am (S3) | 1 | 0,2853 | без месячного члена m | 0,2836 | 0,61 | 1,37 | нет | docs/otchety/gl3v/T1/S3/decision.json; docs/otchety/gl3v/T1/S3/S3_DEV.md |
| C1 (S4) | 1 | 0,3070 | без калибровки (КЛ0) | 0,2836 | 8,26 | 10,97 | нет | docs/otchety/gl3v/T1/S4/decision.json; docs/otchety/gl3v/T1/S4/S4_DEV.md |
| C1 (S4) | 5 | 0,3956 | без калибровки (КЛ0) | 0,3740 | 5,77 | 11,55 | нет | docs/otchety/gl3v/T1/S4/decision.json; docs/otchety/gl3v/T1/S4/S4_DEV.md |
