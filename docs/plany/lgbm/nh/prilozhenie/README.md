# Материалы для приложения: LightGBM, итоговые версии (лист В36-PRIL)

Статус: после независимой проверки; тест 2019 закрыт. Пакет `models_v2/gl3v/lgbm_nhpr` (`--write`, `--check`), тесты `tests/test_gl3v_lgbm_nhpr.py`. Обучений нет, строки позже 03.02.2026 не читались.

## Файлы

- `PO_GODAM.md / .csv` — М17 по годам 2017–2025 и «янв–фев 26»: итоговые версии full, новая HAR-J, прежняя LightGBM; чтения А и Б
- `PO_BUMAGAM.md / .csv` — QLIKE по 17 бумагам: два периода × два чтения (full), тест 2019 (одно чтение); строка М17 в конце каждой таблицы
- `DVA_PERIODA_DVA_CHTENIYA.md / .csv` — сводная: шесть чисел и строки сравнения × три периода × два чтения; тест 2019
- `POPYTKI.md` — счёт попыток и открытий: сверка с ожиданием, открытия full и теста 2019, просмотры, повторы, ступени dev, все строки VOROTA, все замки
- `POPYTKI_*.csv` — те же таблицы полностью (с путями первичных файлов): OTKRYTIYA_FULL, OTKRYTIYA_TEST2019, ZAMKI, VOROTA, STUPENI, POVTORY
- `GATES.md, OTCHET_V36_PRIL.md` — гейты листа и отчёт

## Определения

- Потеря QLIKE: r = RV/F, r − ln r − 1 (`common.evalq`); строки RV ≤ 0 вне счёта. QLIKE бумаги — среднее по её строкам; М17 — среднее по 17 бумагам. У h5 потеря строки — среднее по зёрнам 42–44.
- Чтение А: строка относится к году даты прогноза. Чтение Б: плюс дата цели не позже конца окна — 31.12.2025 для 2017–2025.
- Окна с 2026 годом («2017 — 03.02.2026», «янв–фев 2026»): все цели не позже 03.02.2026, поэтому чтение Б равно А (определение листа; дословное «цель ≤ 31.12.2025» убрало бы строки 2026 года целиком, и Б этого периода совпало бы с Б столбца 2017–2025).
- Прежняя версия — действующая до блока 07.12 (`itog/VERSII.csv`): h1 `H1-5.OBA`, h5 `H5-7.SREZ`, h22 `H22-11.ENS.K` (без сигнала) и `H22-18.ENSK1.K` (с сигналом). Рядов 2026 года и теста 2019 у неё нет — «–».
- HAR-J — новая K14.W62.U125 (`ITOG2/ryady`, сумма по записке до чтения; строки 2026 года — `ryady_2026`). Дата цели для чтения Б — из ряда HAR-J того же горизонта.
- Базовая версия h22 — с дивидендным сигналом (K1); без сигнала — строка сравнения. h5 теста 2019: основное `N+O` 0,371057, рядом `H5-T3.P.A` 0,377300 (дообучение на 2018 годе).
- Ряд `H5-T3.P.A` взят из `nh/t19r/T19R_P.parquet` (зёрна, столбец G); его М17 равен числу из файла потерь пакета рядов `LGBM_NH_POTERI_T2019_h5A` (соседний лист; 0,377300, расхождение 0).
- Метрики — только импорт (`lgbm_h5a.score`, `common.m17`, `lgbm_nhc.chtenie`, `lgbm_nhsr.series`); второго определения нет. Числа сверяются с записанными до шести знаков (`--check`).
- Не вошло: строка S0 (справочная, не итоговая) — её число 0,903371 в `POPYTKI.md`; отложенная выборка (с 02.03.2026) не открывалась; обучений нет.

## Хэши входов (sha256)

```
e7f9283b5eb0d907260b0049e2da5bd156c4a3809119c4b59eb507df3c5acb4c  data/regen/gl3v_lgbm/nh/h1/H1-N.OBA.P.series.parquet
7d75585b595fd887dbf45f93904148796e711c43305edd801b6d36c2f56d1a96  data/regen/gl3v_lgbm/nh/sloj/H5-NHS.DS.full.series.parquet
7c07277310a2d7e9401a8a17e4165bca3050c239901aa290c64436e1be120b9a  data/regen/gl3v_lgbm/nh/sloj/H22-NHS.DS.full.series.parquet
5016650823950198da554329ab524f0477a16c74d21329caa566b9871847800f  data/regen/gl3v_lgbm/nh/t19e/T19E_N+O.parquet
69c447ac28e7b2dae2b2407ee1e17c920ae68b0136d8eefa4140b64a01705d53  data/regen/gl3v_lgbm/nh/h22/H22-NH.P.t19.series.parquet
a4470605edb0d03c45532b93a6186762a070fa4efd526ea20ddb1b116a22d272  data/regen/gl3v_lgbm/nh/t19r/T19R_P.parquet
daa34ae219c2c6c6cc0daab2e8ea6f3effa2637156479696d8c420a63a31017c  data/regen/gl3v_lgbm/nh/tik/s0full/S0-1.CLEAN.h22.full.parquet
e57cdd6f4db090bb500ef1e13cdb05c6ac9a6105416ec9ddb3e59c7e6376c500  data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h1.parquet
b570d31a4ffe9c8f89bc02f740da399ff5afc7a0671f4553ed2c2e4eec589672  data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h1P.parquet
8d405c9fb49b509e66e4a762af3c5359436c952649cdfca4c7d22cec3d6a9d8c  docs/plany/lgbm/VOROTA.csv
41b7918694a170f8ba2b79f7df7c6506616f7e572fd93a4820d2861d92d2efa7  docs/plany/lgbm/itog/VERSII.csv
64ecfad19dacb174cc7e37a69df98425ec67479d6e27ac92b033cd5720928314  data/regen/gl3v_lgbm/nh/ryady/ryady_2026/LGBM_NH_Y2026_h1.parquet
1fe80faa76adcd4cd482f1c78006d15ba187c2eb3cc785b9b6444916824273a9  data/regen/gl3v_lgbm/nh/ryady/ryady_2026/LGBM_NH_Y2026_h22.parquet
2e0d7f2371930b83ac1e166ff720934449bfcc20a70f2c457f2feb5710a677cc  data/regen/gl3v_lgbm/nh/ryady/ryady_2026/LGBM_NH_Y2026_h22k1.parquet
2cb56e8fd683c20261347740a0f94198d1cf2e3d7c1a595140f92cf2fc665062  data/regen/gl3v_lgbm/nh/ryady/ryady_2026/LGBM_NH_ZERNA_Y2026_h5.parquet
56023fb60557764f395bbde05226f46fc6868ad61badcca8e25165f385dbad96  data/regen/gl3v_lgbm/nh/h1/OPENINGS.jsonl
0876c378cd2fb3787553aca97e79f271ff5e592da01840501c106a596092794a  data/regen/gl3v_lgbm/nh/h5/OPENINGS_NH5.jsonl
bf255b8425d45c4580a73dda3382c36b49f05771f5342bb772b5ed4374be0fab  data/regen/gl3v_lgbm/nh/t19/OPENINGS.jsonl
0eae2eab856b29739b6ff5b8870b6425addad8618652480086a6a12cebaba673  data/regen/gl3v_lgbm/nh/t19e/OPENINGS_T19E.jsonl
d353839f4aed25e3d9e3fdc5eaa4ffe64dd5edf6af4425b0b3b139d053df207f  data/regen/gl3v_lgbm/nh/t19r/OPENINGS_T3.jsonl
375a0dc4657a337e9ba005afa128ee2482533432ed7dc4688a440f1a9a4cd54f  data/regen/gl3v_lgbm/nh/ryady/H1T19_P.json
e159574f21a855bae61f0ef51cda667172450d8c048b94dd38042c264d0da637  data/regen/gl3v_lgbm/nh/ryady/H1T19_PO.json
e7d87a9e1ea6c1a48f05763b93d120c39970ef0e8e059142dd2ee6377926afe2  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h1.parquet
b8b659c39e48bd96dc3c033eeeb9c6e0c84ccdc9a6ed527c6de80e292a5b5ffc  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h1.parquet
e80a233d7cae186b48bd704958d854ce29056127090e1f6ff86301c7b040add0  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_Y2026_h1.parquet
4918b33c57e222cfc2a4d09d4ce5a90bd39f818f6e043d7c35f60f050426a91e  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h5.parquet
ecc0afd418a9aaf5afd48e831b30275785bd85ec90b6e6aa39d51c1c1523b948  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h5.parquet
686e1d4ba25ef1b85033c0940e21ce31108646f7edfae45352a1b46831393334  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_Y2026_h5.parquet
99d8bdf53b5104101989d41777a8f401c4160d53354dbfa4abc4329f01aa3b73  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h22.parquet
299d60a4f33ab67273ada9da2f724c0970459b2a9a8ab19d8ab958ca7d296041  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_T2019_h22.parquet
357628e9e98500ebf8afe80374552dabc5cd973098dc92e168954aa4b795ac46  HARJ_K14.L6250.J5-6-8-10-12.W62.U125_Y2026_h22.parquet
200a2904f6bddca30dfc9db054b05e02855711699bc02f749a5701dc7828a274  data/regen/gl3v_lgbm/h1g/H1-5.OBA.full.s0.parquet
f24daa612fb4f9f5e03755be4b0e6fc03c3bc7c7965ad928773ac341cabb1ff1  data/regen/gl3v_lgbm/h5a/H5-7.SREZ.full.h5.parquet
955ed8916194700d1f71c341dccd1bbc0536671515bfcd1d53df6d0604572fc8  data/regen/gl3v_lgbm/h22m/H22-11.ENS.K.full.h22.parquet
c3fcdffe8083582a5253038b50e8c2920b3cd301305b290d24d2651f4e572c2d  data/regen/gl3v_lgbm/h22m/H22-18.ENSK1.K.full.h22.parquet
```
