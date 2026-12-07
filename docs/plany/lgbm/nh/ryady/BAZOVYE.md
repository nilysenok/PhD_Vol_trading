# Базовые версии LightGBM для гибрида (указатель; решение владельца 07.12.2026)

| роль | версия | А | Б |
|---|---|---|---|
| базовая | h1 full | 0,359757 | 0,359885 |
| базовая | h5 full | 0,625507 | 0,625923 |
| базовая | h22 full с сигналом | 0,823033 | 0,826227 |
| сравнение | h22 full без сигнала | 0,848841 | 0,851982 |
| базовая | h1 т2019 PO | 0,267570 | 0,267570 |
| сравнение | h1 т2019 P | 0,266391 | 0,266391 |
| базовая | h5 т2019 N+O | 0,371057 | 0,371057 |
| сравнение | h5 т2019 +дообуч. 2018 | 0,377300 | 0,377300 |
| базовая | h22 т2019 с сигналом | 0,396870 | 0,396870 |
| сравнение | h22 т2019 без сигнала | 0,415257 | 0,415257 |

Версии, файлы и оговорки:

- **h1 full** (базовая): `H1-N.OBA.P`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_full_h1.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h1.parquet`. цель взята; ряд ворот `H1-N.OBA.P`.
- **h5 full** (базовая): `H5-NHS.DS`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_full_h5.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h5.parquet`. хуже прежней версии на 0,85 % (0,620229 → 0,625507); пересчёт проверяющего 07–08.12: 5 якорей × 3 зерна переобучены, макс. |Δ ln F| = 0; траектория веса слоя с HAR-J совпала (0 расхождений из 2 325 дат), средний вес 0,1078.
- **h22 full с сигналом** (базовая): `H22-NHS.DS.K1`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_full_h22k1.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h22k1.parquet`. цель взята с запасом 3,2 % (в чтении Б 2,8 %); слой K1 над той же основой, что у версии без сигнала.
- **h22 full без сигнала** (сравнение): `H22-NHS.DS`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_full_h22.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h22.parquet`. запас 0,14 %; в чтении Б 0,851982 выше цели; основа — одна реализация неустойчивой конструкции (устойчивая оценка 0,8894).
- **h1 т2019 PO** (базовая): `H1-N.OBA.PO.T19`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h1.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_T2019_h1.parquet`. вид выбран по валидации 2018 (Т79); ряд — повтор прогона, не открытие.
- **h1 т2019 P** (сравнение): `H1-N.OBA.P.T19`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h1P.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_T2019_h1P.parquet`. рядом с `PO`, для сравнения; повтор прогона.
- **h5 т2019 N+O** (базовая): `H5-T2.N+O.t19`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h5.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_T2019_h5.parquet`. пятое открытие теста 2019 для h5; правило выбора записано после просмотра годовых чисел 2019 года; запас 0,25 %.
- **h5 т2019 +дообуч. 2018** (сравнение): `H5-T3.P.A.t19`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h5A.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_T2019_h5A.parquet`. рядом (с дообучением на 2018 годе); цель не взята (+1,4 %); только строки 2019 года.
- **h22 т2019 с сигналом** (базовая): `H22-NH.P.t19.K1`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h22k1.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_T2019_h22k1.parquet`. цель 0,445 ставилась версии без сигнала; в файле только 2019 год.
- **h22 т2019 без сигнала** (сравнение): `H22-NH.P.t19`; ряд `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h22.parquet`; потери `data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_T2019_h22.parquet`. в файле только 2019 год.

Полная таблица — `BAZOVYE.csv`. h5 теста 2019: пятое открытие, правило выбора записано после просмотра 2019 года (см. README).
