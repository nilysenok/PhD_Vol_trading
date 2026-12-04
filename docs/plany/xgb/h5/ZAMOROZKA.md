# Пакет к заморозке: `LAD.XG5.XL6.К1` (XGBoost h = 5) — заготовка, выпуск не делается

Статус: заготовка для дирижёра основной линии (следующая заморозка). Файлы выпуска (`docs/otchety/gl3v/FIX/**`, `REESTR.csv`, `VERIFY_STATUS_ITOG.csv`, `TAB/**`, `STAT/**`) этим листом не правились; строки ниже — только в этом файле и в `ZAMOROZKA.json` (машинная копия). Решение о принятии — владельца (X-001 п. 1; Ж-348 п. 4).

## 1. Идентификация и роль

- id: `LAD.XG5.XL6.К1` (буква «К» кириллическая); пара без калибровки: `LAD.XG5.XL6.К0`. h = 5, КЛ — KL1, команда T2, модель XGBoost.
- Предложение по ролям: простая и рекомендованная — `LAD.XG5.XL6.К1` вместо `UPR8.XG5.I5` (та остаётся отдельной строкой, роль extra); точная `T2S2.D1` остаётся точной.

## 2. Реестр: `reg` раньше `res`

| id | reg: позиция / время | res: позиция / время | reg раньше res | sha кода reg = res | sha кода ряда = reg |
|---|---|---|---|---|---|
| LAD.XG5.XL6.К0 | 6240 / 2026-12-03T23:06:30 | 6254 / 2026-12-03T23:06:42 | да | да | да |
| LAD.XG5.XL6.К1 | 6241 / 2026-12-03T23:06:30 | 6255 / 2026-12-03T23:06:42 | да | да | да |

## 3. Ряды XL6 и sha256 (служебные json — рядом)

| Файл | sha256 | статус |
|---|---|---|
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s42.parquet` | `3738840f62d5a24e05b39631e6468d2566eca23d8d1cba37c67af8015dc459e4` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s42.json` | `eb7fe0103bb598b9a2ad5cf2b205082d5c8dc90f614912d8c4456cf54d3b9e70` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s43.parquet` | `4244fb1308bdb7a9cb939a9913810c515f671cccf23aa4cdd31bc4610a29dfff` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s43.json` | `f50347081d504efaba6afc9ac051d9abd3b854f8dca1d94071b3b437547bb9dc` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s44.parquet` | `23f1e407922fa308d1706954007e05365ac685eb9803144310c9f2992d6dfce9` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s44.json` | `258aa20dd3e09fb8f7adde7371d950280c36d8c41b1a895bfcb56bcf79ef64bb` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s42.parquet` | `d9761e0fbacca1dfa6a4f4193c06c6e9dec814690e583206cf60b5a3337582cc` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s42.json` | `f09772cc77006d49b431e3b912dd00086f92ffc89cf190accd092387990d8297` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s43.parquet` | `a335b3371045553ff71e936b6a0b73001baa90f6af3166de0efe55045af73b11` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s43.json` | `13638fbf1e07bec71f0feab2574179789411b1e2cae5047b8796de31cab0a645` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s44.parquet` | `e0169b1712283f9733930e6c5089112d6d5145606e4873c161797af328d2b09c` | есть |
| `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s44.json` | `2438e149c1fa54eb156b7c8f927d63c40654a01a3871dbe4fa9921886f3220a1` | есть |

Ряды сравнения и панель t⁺ (для воспроизведения):

| Файл | sha256 | статус |
|---|---|---|
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s42.parquet` | `32e04799c559b32607c170d6597c021e6cce8f202c633373547e2034ed597aed` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s42.json` | `74d66d25b32f63ecfb1b6a1ac40e53fc275c6b30c0e9d9c37e0b968382b8b881` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s43.parquet` | `4ca05bfaaf54afec3ade53eef42d39a892940ba9457985466a3787b5b425df4b` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s43.json` | `cca4a5605b28accc4d99f1bbd05f13abf511107c5528254df5cddc4daaa40559` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s44.parquet` | `c7c64e16d86c2194394431f09b19e52b88c8c1a4df51fe82d7541786f457181c` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s44.json` | `02b4916f2e778b23e0213ad52d5a485b47c7de7c46f64b89fa601dba7e003f20` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s42.parquet` | `0869772b1be10ca7359128df31451f7823729dff2fe46ea5e115fcc00f1bcc38` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s42.json` | `379b41e49a83e3d2292cc066eb2975499962dd7f75cbdcae9ff392c2ddef3888` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s43.parquet` | `8bea04590bd0821dd58f99e60f7483b32996fa3559abf5f7dea79dedab6d97e3` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s43.json` | `0ae70fd025b2e82efd63fb65f9facd356c6be415ebc741c12ad355f059c52aeb` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s44.parquet` | `5b7bc2209757235133235ff43c33eedd4cab8f18019e47fb83eda5a9597a47eb` | есть |
| `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s44.json` | `d876487dc9e89c7261deab2285bdd5dd9c526d1a65f31e67de1aa12a9105efae` | есть |
| `data/regen/gl3v/T2/T2S5.K2_h5_dev_s42.parquet` | `588614ce135bfd786beb94855bc10bb0ba272a78a2839e5b8c421090e23ad017` | есть |
| `data/regen/gl3v/T2/T2S5.K2_h5_dev_s43.parquet` | `6153727635f01cbe8d7452cdf5e0485a02e1c8241b01913880352834dcf777a5` | есть |
| `data/regen/gl3v/T2/T2S5.K2_h5_dev_s44.parquet` | `ebe5bc00a6d8e104d2ca11d5e3c07f03f17932b7348b908612a0e3fe3d411e6e` | есть |
| `data/regen/gl3v/T2/T2S5.K2_h5_add_s42.parquet` | `9f6b247a97f5e5882ec048458950a11853bfd05f8bdd3e1e121ca71cfb7ea22a` | есть |
| `data/regen/gl3v/T2/T2S5.K2_h5_add_s43.parquet` | `d0461935cc14593b19173501d63fb3e5b54e1072719aec38a9f6217b33d0b940` | есть |
| `data/regen/gl3v/T2/T2S5.K2_h5_add_s44.parquet` | `8593f243bf9d14d90357505b91a69e1215fbcab431d59a49957802c4503bf2e3` | есть |
| `data/regen/gl3v/U/T2S2/D1_h5_s42.parquet` | `6827a4ac49770794fa13c80a8849ee2f33116ffd357da6cafcf7d56bfa2058f3` | есть |
| `data/regen/gl3v/U/T2S2/D1_h5_s43.parquet` | `172c7a5968dfb7ace10733333d061b61f49657ec01b512ce955b8293ea3a2c2a` | есть |
| `data/regen/gl3v/U/T2S2/D1_h5_s44.parquet` | `f4629cc546ad827e8ea60c41bac4e3b5768d7efa3987797280a2bcb355442973` | есть |
| `moex_volatility/data/features/features_all.parquet` | `e8ce91413d0a808dcd1465dca69aa678906d2b946d334bb107b6c742aa8f8262` | есть |

## 4. `code_sha` расчётного кода лестницы

- прежний (`MANIFEST.json` лестницы; `lest_xg5.spec.code_sha()`): `1ccb7da386e89584dabeec06936ffb1a5f09cca5463b4e6db68649b6906d73a1`; в манифесте лестницы `1ccb7da386e89584dabeec06936ffb1a5f09cca5463b4e6db68649b6906d73a1`; совпали.
- расширенный (то же хэширование + `run.py` и `report.py`): `ea7c25b948e0f0788dd728239d4da1f34069371d585f17c857e96124cf3caad1`.
- по замыканию импортов расчёта ступени: `bcd6ffc11273d8aa0af0bc72bed6727503adc4d2895f2feebdbaa571cbbe4304` (124 файлов `models_v2/gl3v/**`; построение — раздел ниже).

| Файл | sha256 | в прежнем | в расширенном |
|---|---|---|---|
| `models_v2/gl3v/lest_xg5/spec.py` | `f3dc5014f3bb135d5a851fd3ec1aefae8029427af8e1df73b8401ff54ac225e5` | да | да |
| `models_v2/gl3v/lest_xg5/series.py` | `79f7f6f8e4be8462f5c4999a07da9ecf51a07694a4060fac86206c1ce8a9774b` | да | да |
| `models_v2/gl3v/lest_xg5/decide.py` | `232f2b314626ad7b73da7b59aaa93300b0362601a0ddb37725b1dd96b269987f` | да | да |
| `models_v2/gl3v/lest_xg5/frames.py` | `ff22082900ec8de6a9af1b73fce448c5e046b39d811ed968073dd51533af7708` | да | да |
| `models_v2/gl3v/lest_xg5/run.py` | `3670cac74d18413a130af5892ccf6c47327b8e1c153a7e829f1a8c7f77894059` | нет | да |
| `models_v2/gl3v/lest_xg5/report.py` | `987c47d9bc1782a5639e3795757206b880fbe11d108a1dae95cb23db13177c49` | нет | да |
| `models_v2/gl3v/upr8/evalr.py` | `518d1f79cdb7ea8c1ff00116de1f033b08865c65607bf0649936756b8227d3d5` | да | да |
| `models_v2/gl3v/upr8/spec.py` | `51ade36777a4681aa3e88eabe00ee458d753fc9666fbaf16468ad308f7ffaafd` | да | да |
| `models_v2/gl3v/t2s5/calc.py` | `77597c7fa1a92d25a3a079cfcdf8c2b421cddf655a285f946c8bf10dafc52e8d` | да | да |
| `models_v2/gl3v/t2/steps.py` | `23b39039d09ed11047531c3182c43881673ee715dc63adf1dee7346dc40c0029` | да | да |
| `models_v2/gl3v/t2/ctx.py` | `23a70298eddfce8ae2caa56c9d3c78a93aae2b6ac022380e1b52486d9a92d3ac` | да | да |
| `models_v2/gl3v/t2s4/sel.py` | `0478668bdcddb9c3d4eae25b4c20365dbcd4e4f0fbdc4849e00e5bff1aa954fd` | да | да |
| `models_v2/gl3v/kal/calc.py` | `ed59e8a9d49d5f5a16c51ccaa09742c920d0a593c073249035f7867d62b3c027` | да | да |
| `models_v2/gl3v/kal/pit.py` | `1f4accb378a1a6f678e600d6ec03e1bd8aab798499afd0cb3970f1a901553842` | да | да |
| `models_v2/gl3v/common/m17.py` | `04518500143f1b66b8099bc2941f2a3629136d8246ce1dc732fa5bcb382ad4fe` | да | да |
| `models_v2/gl3v/common/m17_table.py` | `b6aa081461f877d63a07d0b117ed5b1f421938d85ad55e534d56c1433d1f71e3` | да | да |
| `models_v2/gl3v/common/evalq.py` | `cb9f82be4242fe76431611d195f9fa4824128ce79a4ebc7ce16cb7c2f28480f4` | да | да |
| `models_v2/gl3v/common/m17_extra.py` | `fab3d7dff81edca2d14cf7cda211d9530640b948ed3fe5fcb0027a6eb0511b9a` | да | да |
| `models_v2/gl3v/stat/core.py` | `0fa7b2010d63d11867ae42f9a47df641f66b41540b86bc9c8afd2ea2643e0cd0` | да | да |
| `models_v2/gl3v/stat/series.py` | `0cb5a0e5c48cfb52aae76eb7df2ecd375758812493c58c151fe6a0dccf1c0d98` | да | да |
| `models_v2/gl3v/common/data.py` | `ed16ad3627aedea04e0dd89c638c05bf4932903329e4a2b4d6288ed067759c46` | да | да |

**Замыкание импортов** (замечание проверяющего H5: расширенный sha не покрывал путь обучения): статический разбор `ast` от `models_v2.gl3v.lest_xg5.run`, `models_v2.gl3v.lest_xg5.report`, включая импорты внутри функций и относительные, только файлы `models_v2/gl3v/**` — это верхняя оценка (файл мог бы исполняться не на каждом пути), зато без пропусков; динамические импорты (`importlib`) и файлы данных не видны. Всего 124 файлов (`h5_closure.csv`, `code_files_closure` в `ZAMOROZKA.json`); не входили в расширенный sha 103, среди них `models_v2/gl3v/t2/__init__.py`, `models_v2/gl3v/t2/core.py`, `models_v2/gl3v/t2/spec.py` (порядок строк `x0_order` и гиперпараметры).

- файл порядка строк: `data/regen/gl3v/T2/x0_order.parquet`, sha256 `ecd1abfc3c006a196fc405a5347badd50fc55ae00f5bf748d4ccff882379cfb6`; версия xgboost: `2.1.4`.
- Побитная воспроизводимость рядов зависит от файла порядка строк (он задаёт порядок строк обучения и тем самым subsample XGBoost) и от версии xgboost; при замене любого из них ряды могут отличаться (проверка H5, разделы 2 и 7 `VERIFY_H5.md`); критерий сохранности — sha256 рядов (раздел 3 `ZAMOROZKA.md`).
- Перечень и sha256 замыкания — **на момент сборки** (снимок `h5_snap.csv`). Правка основной линией инструментов выпуска `common/fix_h*.py` (они в замыкании через ленивый импорт) после сборки не краснит `--check`: она выводится строкой в `h5_main --gotovnost` и замечанием `--g4`; правка прочего кода замыкания — ошибка `--g4`.

## 5. Заготовки строк (в файлы выпуска не вносятся)

**Наложение `FIX/FIX_R<N>_SPEC.csv`** (`h,team,model,role,series_id,kl,rec,source,decision`; формат `fix_h_s12.apply_overlay`):

```
5,T2,XGBoost,"extra:прежняя простая и рекомендованная (вытеснена LAD.XG5.XL6.К1 по Ж-348 п. 4)",UPR8.XG5.I5,KL1,нет,patch,"версия остаётся в манифесте отдельной строкой; XL6·К1 против неё: dev +0,060 % (p1 0,5605, p2 0,8790); full основное -0,039 % (p1 0,4000, p2 0,7999); 2019 +1,271 % (p1 0,9125, p2 0,1750); различие не подтверждено (p двуст. ≥ 0,05) в окнах: dev, full основное, full строгое, 2019, 2022–2025"
5,T2,XGBoost,"simple",LAD.XG5.XL6.К1,KL1,да,new,"Ж-348 п. 4, LESTNICA.md (В2): LAD.XG5.XL6.К1 (4 входа rv_d0, rv_w0, rv_m0, jump; аддитивные пни; потолок 200 деревьев с ранней остановкой; три зерна; переобучение раз в год; КЛ1): М17 dev 0,3793, full 0,6228 (строгое 0,6232); потеря +0,110 % против базы T2S5.K2; бумаг 15 из 17, лет 4 из 5, кризис -2,996 %; В2 у XL6·К1 — вне порога: годы 2019 (+1,286 %); бумаги MOEX (+1,041 %), PHOR (+1,615 %); у I5·К1 — все годы и все бумаги в пределах порога; против I5·К1: dev +0,060 % (p1 0,5605, p2 0,8790); full основное -0,039 % (p1 0,4000, p2 0,7999); 2019 +1,271 % (p1 0,9125, p2 0,1750); карточка docs/plany/xgb/h5/KARTOCHKA_XL6K1.md"
```

**Числа версии** (`KAL/KAL_OSN.csv` или `FIX_READY.md`; поля `fix_h.NUMS`; `_raw` — КЛ0, то есть `LAD.XG5.XL6.К0`):

```
m17_dev_raw: 0.40473365628373975
m17_full_raw: 0.7430021102666471
d1_dev_raw: 0.4047240352259033
d1_full_raw: 0.7636550144739308
m17_dev: 0.3793442693493856
m17_full: 0.6227651807698222
d1_dev: 0.37919987043312353
d1_full: 0.6371003717670299
m17_full_strict: 0.6231621048151225
```

**`VERIFY_STATUS_ITOG.csv`** (`объект,вердикт,sha256,время,примечание`) — строка по независимой проверке H5; вердикт, sha256 файла проверки и примечание собраны генератором из файла проверки, время вносит дирижёр при записи:

```
LAD.XG5.XL6.К1,воспроизведено с замечаниями,4dae265f790ace7b643536af0689d27441b59369b81c4628e4752b5b8aa9213f,<ДД.ММ ЧЧ:ММ — время записи строки дирижёром>,"docs/plany/xgb/proverki/VERIFY_H5.md: числа, ряды, переобучение, В2, PIT и пакет заморозки подтверждены; замечаний, меняющих числа или решение, нет; есть слабые места в охране (тесты автора не ловят 2 мутанта, code_sha не покрывает HP)."
```

## 6. Сухая проверка готовности (шаги §G `KARTA_VHODOV.md`)

Таблица — **снимок на момент сборки пакета** (`h5_snap.csv`: sha256 прочитанных файлов выпуска и нужные строки, `h5_snap_reestr.csv`): `h5_main --check` живых файлов выпуска не читает и не краснеет от выпуска (класс № 178 / 215). **Текущее** состояние шагов по живым файлам и изменённые после сборки файлы выпуска и код (в том числе `common/fix_h_src.py`) показывает `h5_main --gotovnost` (только чтение).

| № | Шаг | Статус | Основание |
|---|---|---|---|
| 1 | ряды XL6 посчитаны; регистрации К0/К1 (`reg`) раньше `res` | выполнено | h5_reestr.csv; h5_sha.csv |
| 2 | строка в `FIX/FIX_R4_SPEC.csv` через наложение `FIX_R<N>_SPEC.csv` (роль версии) | остаётся | в FIX_R4_SPEC.csv нет строки LAD.XG5.XL6.К1; заготовка — ZAMOROZKA.md |
| 3 | числа версии в `KAL/KAL_OSN.csv` или `FIX_READY.md` (М17 dev / full, D1) | остаётся | строк LAD в KAL_OSN.csv: 0; заготовка чисел — ZAMOROZKA.md |
| 4 | независимая проверка: строка в `VERIFY_STATUS_ITOG.csv` и `VERIFY_*.md` | остаётся | строк LAD.XG5.XL6.К1 в VERIFY_STATUS_ITOG.csv: 0; проверка H5 — отдельный агент (PRAVILA п. 0.11) |
| 5 | метаданные и критерий: `RESHENIE.csv`, `REZULTAT.md`, `MANIFEST.json` есть; `lest_xg5.run --check` зелёный в этой копии | выполнено | `lest_xg5.report.check()` (выполнен): check: ok |
| 6 | обработчик версии в `common/fix_h_r4.NEW` (образец `fix_h_s12.NEW`): без него `fix_h --plan 5` версию не видит | остаётся | ('LAD.XG5.XL6.К1', 5) в fix_h_r4.NEW: False; `fix_h_src.raw_files`: 0 файлов (имена рядов LEST.XG5.XL6_* другого образца) |
| 7 | `fix_h --plan 5` («Готово к заморозке: да»), затем `--freeze 5 REV` и `--check 5` | остаётся | plan() файлов не пишет (запись — freeze и merge_overlay); XL6 в план не входит, пока нет шагов 2, 3, 4, 6; `--freeze` — дирижёр основной линии |

`fix_h --plan 5` не запускался: код `plan()` файлов не пишет (запись — `freeze` и `merge_overlay`), но XL6·К1 в план не входит, пока нет шагов 2, 3, 4, 6; запуск дал бы план прежнего выпуска без этой версии и не проверил бы ничего нового (строка 7 таблицы).

## 7. Известные замечания

- Окно 2026: в full основное входят пары с датой прогноза в 2025 году и датой цели в январе 2026 (счёт — раздел 3 карточки); решение владельца Ж-348 п. 1 — оставить «по дате прогноза».
- `GATES_R.md` лестницы написан после расчёта; расширенный `code_sha` покрывает `run.py` и `report.py` (замечание проверяющих `ITOG_V2.md`).
- Ряд `T2S2.D1` (`D1_h5_s{42,43,44}`) в этой копии есть, сравнение с ним посчитано (разделы 3–5, 7 карточки); файлы `D1_h5_s*.parquet` в копии — символьные ссылки на другую копию проекта (3 из 3), sha256 — по содержимому. Шаг 5 таблицы раздела 6: выполнено — `lest_xg5.report.check()` (выполнен): check: ok.

## 8. Независимая проверка H5

Файл: `docs/plany/xgb/proverki/VERIFY_H5.md`; sha256 на момент сборки пакета: `4dae265f790ace7b643536af0689d27441b59369b81c4628e4752b5b8aa9213f` (считает генератор; `h5_main --check` сообщает отдельной строкой, если файл изменится). Вердикт проверяющего: **воспроизведено с замечаниями**. Первая строка файла дословно: «воспроизведено с замечаниями — числа, ряды, переобучение, В2, PIT и пакет заморозки подтверждены; замечаний, меняющих числа или решение, нет; есть слабые места в охране (тесты автора не ловят 2 мутанта, code_sha не покрывает HP).».

**Что проверено** — первые абзацы разделов проверки (пересчёт из рядов, переобучение, В2, PIT, пакет) и таблица «число автора — число проверяющего» дословно; полный текст — в файле проверки:

*1. Числа: автор — из рядов — из переобучения*

> Окна: dev = t⁺ ≤ 31.12.2021; full = даты прогноза 2017–2025; строгое = цель ≤ 31.12.2025. Источники: `VH5_A_WINDOWS.csv`, `VH5_B_M17.csv`.

| Число | Автор | Мои, из рядов | Мои, из переобучения | Расхождение |
|---|---|---|---|---|
| М17 dev, К1 | 0,3793 | 0,379344 | 0,379344 | 0 (≤1e-16) |
| М17 full основное, К1 | 0,6228 | 0,622765 | 0,622765 | 0 |
| М17 full строгое, К1 | 0,6232 | 0,623162 | 0,623162 | 0 |
| М17 2019, К1 | 0,4171 | 0,417056 | 0,417056 | 0 |
| М17 2022–25, К1 | 0,9135 | 0,913499 | 0,913499 | 0 |
| D1 full, К1 | 0,6371 | 0,637100 | 0,637100 | 0 |
| М17 dev / full без КЛ (К0) | 0,4047 / 0,7430 | 0,404734 / 0,743002 | совпало | 0 |
| В2: потеря dev против К2 | 0,110 % | 0,110063 % | — | 0 |
| В2: бумаг / лет / кризис | 15 / 4 / −3,0 % | 15 / 4 / −2,996 % | — | 0 |
| DM против I5, full: Δ / p1 | −0,039 % / 0,40 | −0,03915 % / 0,39996 | — | 0 |
| DM против D1, full: Δ / p1 | −0,189 % / 0,2358 | −0,18937 % / 0,235794 | — | 0 |
| DM против D1, 2022–25: Δ / p1 | −0,537 % / 0,0374 | −0,53653 % / 0,037408 | — | 0 |

*2. Независимое переобучение (б)*

> Свой цикл xgboost. Совпало: входы, HP, зёрна 42–44, якоря A = 2017…2025, обучение t⁺ ≤ 31.12.(A−2), блок ES (дата в A−1, t⁺ ≤ 31.12.(A−1)), `iteration_range`.
> - Прогнозы: на всех 39 492 строках по 3 зёрнам совпали побитно. Макс.|ΔF| = 0, доля точно равных = 1, число деревьев равно во всех 27 якорях (`VH5_B_ROWS.csv`, `VH5_B_TREES.csv`).
> - М17 dev / full: расхождение 0 (допуск 0,0005).
> - Сверка не «слепая» (`VH5_B_SENS.csv`). Подложенные отличия меняют результат:

*3. Критерий В2 против T2S5.K2·К1 (в)*

> Источник: `VH5_C_B2.csv`.
> - Потеря ≤ 1,0 % у бумаг: 15 из 17 (порог ≥ 14) — выполнено; худшая +1,615 %.
> - По годам: 4 из 5 (порог ≥ 4) — выполнено; провален 2019 (+1,286 %).
> - Кризис 01.02–30.04.2020: −2,996 % (порог ≤ 1,0 %) — выполнено.
> - Ворота full ≤ 0,9021: 0,6228 — выполнено.
> - Контроль: К0 без калибровки В2 не проходит (4 бумаги, 2 года, кризис +32 %). Критерий различает версии. I5·К1 В2 проходит (17 / 5 / −0,06 %).
> - Мои значения совпадают с записью в реестре (`VH5_C_B2_SVERKA.csv`).
> - Цель теста 2019 (0,385): факт 0,4171, не достигнута. Автор это раскрыл (OTCHET.md, строки 23–30 и 44). К В2 это не относится.

*4. PIT (г)*

> - Признаки дня d: 20 случайных строк пересчитаны из истории ≤ d, расхождение 0. Отравление RV после d (×1000) не меняет признаки, расхождение 0. `rv_m0` совпал с сохранённым рядом по всем строкам. `jump = max(rv − bv, 0)` совпал по всей панели.
> - КЛ1 (3 зерна × 4 даты D, отравление y ×7 у пар с t⁺ > D): максимальное изменение калиброванных прогнозов строк ≤ D равно 0, и у моей КЛ1, и у проектной. Мутанты ловятся: «закрыто + 1 день» даёт до 0,0071, «по дате вместо t⁺» — до 0,0356 (`VH5_G_KL1_POISON.csv`).
> - Обучение якоря: отравление ln-целей пар с t⁺ > 31.12.(A−1) не меняет прогнозы года A, 9 якорей из 9, макс.|Δ| = 0, число деревьев то же. Мутанты ловятся: обучение с t⁺ в A — до 6,1, ES-блок до конца A — до 0,44 (`VH5_G_ANCHOR_POISON.csv`).
> - Оговорка: проверка выбора якорей и эмбарго — по построению. Отдельной проверки, что t⁺ = дата цели (h = 5 сессий), я не делал. Я взял `tp` из панели.

*5. Пакет заморозки (е)*

> Источник: `VH5_E_PACKAGE.csv`. 20 пунктов из 23 выполнены, 3 «красные» — это замечания 2 (два пункта) и 4 (ниже).
> - Выполнено:
>   - sha256 12 рядов, 22 файлов сравнения и 21 файла кода равны диску. sha в `ZAMOROZKA.md` и `.json` идентичны (57 из 57).
>   - Реестр `LAD.XG5.XL6.К0/К1`: `reg` (позиции 6240/6241, 23:06:30) раньше `res` (6254/6255, 23:06:42). Строк по одной, `code_sha` у reg и res равен коду рядов, лишних строк нет. Буква «К» кириллическая.
>   - Прежний code_sha 1ccb7da3… = MANIFEST.json = мета рядов. Расширенный ea7c25b9… воспроизведён моим кодом.
>   - Заготовки строк: сухое наложение на `FIX_R4_SPEC.csv` попадает ровно в одну строку I5 (patch) и добавляет строку К1. После наложения у XGBoost h5 ровно одна «simple + рекомендованная» (К1), точная — T2S2.D1. Формат `VERIFY_STATUS_ITOG.csv` — 5 полей. Файлы выпуска не менялись.
>   - `h5_main --check` rc 0, «check: ok». `lest_xg5.run --check` rc 0, ok. `h5_main --g4` ok. Каталоги `h5`, `lestnicy/XG5`, ряды `LEST/XG5` и `REESTR.csv` до и после не изменились.
>   - Тесты `test_gl3v_xgbfix_h5_calc.py` и `test_gl3v_xgbfix_h5_doc.py`: 31 passed.
> - Мутанты в копии `h5_calc.py` в scratch (`VH5_H_MUTANTS.csv`). Два и больше пойманы:

**Что не проверено** (раздел файла проверки дословно):

- Данные ≥ 2022 в части целей (RV) я не пересчитывал из сырых баров. Беру панель `features_all` и цели в сохранённых рядах (для 85 пар с целью в янв. 2026 — только оттуда, строки с датой прогноза ≥ 2026 не использовались).
- Сами сравниваемые ряды (I5, D1, K2) взяты по sha из пакета как есть, я их не переобучал.
- Независимость xgboost: версия и платформа те же, что у автора. На другой версии побитность не гарантирована (см. §2, `n_jobs` и порядок строк).
- Полный набор тестов проекта не гонялся (только два файла по заданию).

**Замечания проверяющего** (дословно):

1. **Тесты автора не ловят M4 и M5** (`tests/test_gl3v_xgbfix_h5_calc.py`). Двусторонний p = 2·p1 (вместо 2·min(p1, p_rev)) и ворота без буфера 3 % проходят 31 тест. Ловит их только `h5_main --check`, сверкой с csv на диске. Если csv перегенерируют с ошибкой, оба дефекта пройдут. Воспроизвести: `scripts_h5/h_mutants.py`. Рекомендация: добавить синтетические тесты на `p_two` и на `S.gate()`. Числа не затронуты.
2. **Расширенный code_sha не покрывает путь обучения.** В него не входят `t2/core.py` (порядок `x0_order`) и `t2/spec.py` (HP: шаг, subsample, colsample, min_child_weight, alpha, lambda, gamma). Сам `T2/x0_order.parquet` (sha ecd1abfc…) не в списке sha ZAMOROZKA. Изменение HP не изменит code_sha. Побитность рядов от них зависит (см. §2). Рекомендация: добавить оба модуля в EXT и sha `x0_order.parquet` в пакет. Пока что код и HP не менялись: переобучение побитно совпало.
3. Реальные тесты (M1, M2, M7) ловятся только на настоящих рядах. Синтетика их не ловит. Это допустимо, но синтетический тест окна «строгое / dev по t⁺» стоит добавить. Мелкое.
4. В заготовке имя файла проверки `VERIFY_h5.md`, а файл называется `VERIFY_H5.md`. На macOS одно и то же, на Linux — нет. Мелкое.
5. Статус цели «тест 2019» у автора раскрыт: 0,4171 против цели 0,385 не достигнута. Решение — за владельцем. К воспроизведению отношения не имеет.

Учёт в листе H5 (правки 04.12; гейты — `GATES.md`): замечание 1 — тесты на синтетике ловят двусторонний p = 2·p1 и ворота без буфера; замечание 2 — замыкание импортов, sha файла порядка строк и версия xgboost (раздел 4); замечание 3 — синтетические тесты окон и зёрен; замечание 4 — имя файла проверки в заготовке (раздел 5) строится из того же файла, регистр точный; замечание 5 — решение владельца (разделы 4 и 7 карточки).

## 9. Что готово и что остаётся дирижёру основной линии при выпуске

**Готово** (шаги раздела 6, статус «выполнено»):

- шаг 1: ряды XL6 посчитаны; регистрации К0/К1 (`reg`) раньше `res`
- шаг 5: метаданные и критерий: `RESHENIE.csv`, `REZULTAT.md`, `MANIFEST.json` есть; `lest_xg5.run --check` зелёный в этой копии
- сравнение с `UPR8.XG5.I5` и `T2S2.D1` (КЛ1): разница % и DM по пяти окнам — `h5_dm.csv`, раздел 7 карточки;
- заготовки строк раздела 5 (наложение `FIX_R<N>_SPEC.csv`, числа версии, строка `VERIFY_STATUS_ITOG.csv`) собраны из csv пакета.

**Остаётся** (в файлы выпуска этим листом не вносилось; вносит дирижёр основной линии при выпуске):

- шаг 2: строка в `FIX/FIX_R4_SPEC.csv` через наложение `FIX_R<N>_SPEC.csv` (роль версии) — в FIX_R4_SPEC.csv нет строки LAD.XG5.XL6.К1; заготовка — ZAMOROZKA.md
- шаг 3: числа версии в `KAL/KAL_OSN.csv` или `FIX_READY.md` (М17 dev / full, D1) — строк LAD в KAL_OSN.csv: 0; заготовка чисел — ZAMOROZKA.md
- шаг 4: независимая проверка: строка в `VERIFY_STATUS_ITOG.csv` и `VERIFY_*.md` — строк LAD.XG5.XL6.К1 в VERIFY_STATUS_ITOG.csv: 0; проверка H5 — отдельный агент (PRAVILA п. 0.11)
- шаг 6: обработчик версии в `common/fix_h_r4.NEW` (образец `fix_h_s12.NEW`): без него `fix_h --plan 5` версию не видит — ('LAD.XG5.XL6.К1', 5) в fix_h_r4.NEW: False; `fix_h_src.raw_files`: 0 файлов (имена рядов LEST.XG5.XL6_* другого образца)
- шаг 7: `fix_h --plan 5` («Готово к заморозке: да»), затем `--freeze 5 REV` и `--check 5` — plan() файлов не пишет (запись — freeze и merge_overlay); XL6 в план не входит, пока нет шагов 2, 3, 4, 6; `--freeze` — дирижёр основной линии
- заготовки раздела 5 вносятся в `FIX/FIX_R<N>_SPEC.csv`, `KAL/KAL_OSN.csv` или `FIX_READY.md` и `VERIFY_STATUS_ITOG.csv` целиком из этого файла (машинная копия — `ZAMOROZKA.json`); время строки `VERIFY_STATUS_ITOG.csv` — при записи (раздел 5);
- решение о принятии ступени — владельца (X-001 п. 1; Ж-348 п. 4); независимая проверка H5 — отдельным агентом (PRAVILA п. 0.11, раздел 1);
- обработчик версии в `common/fix_h_r4.NEW` — вне владения листа H5.

## 10. Что нужно в коде выпуска для id `LAD.*`

Перечень для дирижёра основной линии. Код выпуска (`models_v2/gl3v/common/fix_h*.py`) этим листом **не правится**; каждый пункт проверен по коду и читающей пробой при сборке (`h5_rel.probes`, без записи), результат записан в снимок `h5_snap.csv`; путь:строки — на момент сборки. `--check` код выпуска не вызывает; текущее состояние — `h5_main --gotovnost`.

| № | Пункт | Где (путь:строки) | Что вернул код выпуска | Вывод | Что нужно | Чем проверить |
|---|---|---|---|---|---|---|
| 1 | решение (42): `accepted_42` для `LAD.*` | `models_v2/gl3v/common/fix_h_r4.py:36–60; вызов 133–148` | accepted_42('LAD.XG5.XL6.К1', h=5) = False; у `UPR8.XG5.I5` = True; `_validate` с этой версией: «рекомендованная простая LAD.XG5.XL6.К1 + KL1 h5: нет принятого решения (42) (NI_FIX / S_DEV)» | подтверждено | ветка для префикса `LAD.` с источником решения (Ж-348 п. 4, `lestnicy/XG5/rezultat/RESHENIE.csv`) | `fix_h_r4.accepted_42(DOCS, 5, 'LAD.XG5.XL6.К1', 'KL1')` → True |
| 2 | вердикт проверки для `LAD.*` не читается | `models_v2/gl3v/common/fix_h_r4.py:100; 146` | 'LAD.XG5.XL6.К1' в списках `IDS` (S9+S12+S13+S14): False; `_validate` при подменённом (42): «препятствий нет» — статус остаётся «ждёт проверки (Р4-V)» | подтверждено | `verify(sid)` и `IDS` для версии; строка `VERIFY_STATUS_ITOG.csv` без этого не читается | `fix_h_r4.build_new` → `verify.required.status` ∈ {«воспроизведено», «с замечаниями»} |
| 3 | наложения читаются только R12–R14; `RELEASE` | `models_v2/gl3v/common/fix_h_r4.py:154; 84` | имена файлов: FIX/FIX_R12_SPEC.csv FIX/FIX_R13_SPEC.csv FIX/FIX_R14_SPEC.csv; `RELEASE` = 14; проба: файл `FIX_R14_SPEC.csv` с заготовкой добавляет 1 строк, `FIX_R15_SPEC.csv` — 0 | подтверждено | модуль наложения следующего выпуска (образец `fix_h_s15`), подключение в `apply`, `RELEASE` | проба в `h5_main --gotovnost` не пишет; после правки `delta_r<N>` = 1 |
| 4 | код обучения XL6 не входит в группу кода T2 | `models_v2/gl3v/common/fix_h_src.py:14; fix_h_src.py:167 (code_files)` | пакеты группы T2: t2 t2c3 t2h t2s2 t2s3 t2s4; в замыкании группы файлов `lest_xg5/`: 0; `t2s5/calc.py`: False (файлов группы 97) | подтверждено | `lest_xg5`, `t2s5` в `TEAMS['T2']` или `code_sha_closure` пакета в версию манифеста | `fix_h_src.code_files('T2', True)` содержит `lest_xg5/run.py` и `t2s5/calc.py` |
| 5 | шаг про `KAL_OSN.csv` к версии `source = new` не относится | `models_v2/gl3v/common/fix_h_r4.py:93; fix_h.py:109` | числа новой версии берёт обработчик `NEW[(id, h)](h)` (`m17_*`, `d1_*` из его результата); `read_kal()` — только план прежних версий | подтверждено по коду (статически) | шаг 3 заменяется обработчиком `NEW` (шаг 6): числа версии = пересчёт из рядов | `fix_h_r4.build_new` не обращается к `KAL_OSN.csv` |
| 6 | кириллическая «К» в id | `common/fix_h_ver.py:40, :101; common/reestr.py:87` | код символа U+041A; `_id_in` находит id в тексте: кириллица True, латиница False; `registry_status` по строке заготовки: кириллица True, латиница False (None = «ждёт проверки»); реестр сравнивает id побуквенно (`==`), латинская K — другая пара | подтверждено | в заготовках и реестре — только U+041A; проверка кода символа в `--g5` пакета | `h5_main --g5` и `h5_release.csv` (пробы) |

## 11. Входы вне git и восстановление

Файлы, от которых зависит побитная сверка пакета. «В git» и «копии» — снимок на момент сборки (`h5_copies.csv`); ссылка и sha256 (полностью — `h5_outside.csv`) — с диска этой копии. Ссылки ведут через `~/Desktop/Старое/PhD_Vol_trading` (это ссылка на основную копию `~/Developer/PhD_Vol_trading`).

| Группа | Файл | В git | Ссылка | sha256 | Копии |
|---|---|---|---|---|---|
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s42.parquet` | нет | нет | `3738840f62d5a24e…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s42.json` | нет | нет | `eb7fe0103bb598b9…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s43.parquet` | нет | нет | `4244fb1308bdb7a9…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s43.json` | нет | нет | `f50347081d504efa…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s44.parquet` | нет | нет | `23f1e407922fa308…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_dev_s44.json` | нет | нет | `258aa20dd3e09fb8…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s42.parquet` | нет | нет | `d9761e0fbacca1df…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s42.json` | нет | нет | `f09772cc77006d49…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s43.parquet` | нет | нет | `a335b3371045553f…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s43.json` | нет | нет | `13638fbf1e07bec7…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s44.parquet` | нет | нет | `e0169b1712283f97…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| XL6 | `data/regen/gl3v/LEST/XG5/LEST.XG5.XL6_add_s44.json` | нет | нет | `2438e149c1fa54eb…` | совпал: _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s42.parquet` | нет | нет | `32e04799c559b326…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s42.json` | нет | нет | `74d66d25b32f63ec…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s43.parquet` | нет | нет | `4ca05bfaaf54afec…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s43.json` | нет | нет | `cca4a5605b28accc…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s44.parquet` | нет | нет | `c7c64e16d86c2194…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_dev_s44.json` | нет | нет | `02b4916f2e778b23…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s42.parquet` | нет | нет | `0869772b1be10ca7…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s42.json` | нет | нет | `379b41e49a83e3d2…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s43.parquet` | нет | нет | `8bea04590bd0821d…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s43.json` | нет | нет | `0ae70fd025b2e82e…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s44.parquet` | нет | нет | `5b7bc22097572351…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| I5 | `data/regen/gl3v/UPR8/UPR8.XG5.I5_add_s44.json` | нет | нет | `d876487dc9e89c72…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| K2 | `data/regen/gl3v/T2/T2S5.K2_h5_dev_s42.parquet` | нет | нет | `588614ce135bfd78…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| K2 | `data/regen/gl3v/T2/T2S5.K2_h5_dev_s43.parquet` | нет | нет | `6153727635f01cbe…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| K2 | `data/regen/gl3v/T2/T2S5.K2_h5_dev_s44.parquet` | нет | нет | `ebe5bc00a6d8e104…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| K2 | `data/regen/gl3v/T2/T2S5.K2_h5_add_s42.parquet` | нет | нет | `9f6b247a97f5e588…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| K2 | `data/regen/gl3v/T2/T2S5.K2_h5_add_s43.parquet` | нет | нет | `d0461935cc14593b…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| K2 | `data/regen/gl3v/T2/T2S5.K2_h5_add_s44.parquet` | нет | нет | `8593f243bf9d14d9…` | совпал: _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| D1 | `data/regen/gl3v/U/T2S2/D1_h5_s42.parquet` | нет | → `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/U/T2S2/D1_h5_s42.parquet` | `6827a4ac49770794…` | совпал: основная, _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| D1 | `data/regen/gl3v/U/T2S2/D1_h5_s43.parquet` | нет | → `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/U/T2S2/D1_h5_s43.parquet` | `172c7a5968dfb7ac…` | совпал: основная, _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| D1 | `data/regen/gl3v/U/T2S2/D1_h5_s44.parquet` | нет | → `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/U/T2S2/D1_h5_s44.parquet` | `f4629cc546ad827e…` | совпал: основная, _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| порядок строк | `data/regen/gl3v/T2/x0_order.parquet` | нет | → `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/T2/x0_order.parquet` | `ecd1abfc3c006a19…` | совпал: основная, _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| панель | `data/regen/features_pit_v3.parquet` | нет | → `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/features_pit_v3.parquet` | `8c51bfa1eb6ee862…` | совпал: основная, _gl3v, _gl3v_143, _gl3v_harj, _gl3v_lest; иной: — |
| панель | `moex_volatility/data/features/features_all.parquet` | да | нет | `e8ce91413d0a808d…` | совпал: основная, _gl3v, _gl3v_143, _gl3v_diap, _gl3v_harj, _gl3v_kontr, _gl3v_lest, _gl3v_lgbm, _gl3v_trend; иной: — |

Строки реестра `LAD.XG5.*` (`docs/otchety/gl3v/REESTR.csv`) по локальным веткам на момент сборки: `gl3-v-harj`: 28, `gl3-v-lestnicy`: 28, `gl3-v-xgb`: 28; в остальных ветках, в том числе `gl3-v` и `main`, их нет (проверка `git grep -c LAD.XG5`). Позиции в `h5_reestr.csv` — позиции в ветке этой копии; при переносе строк в основную линию они изменятся, `--check` позиции живого реестра не читает.

**Восстановление рядов.** Единственная команда проекта — расчётчик лестницы:

```
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.lest_xg5.run --dev    # ряды dev XL6 (если файлов нет)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore -m models_v2.gl3v.lest_xg5.run --full   # добавка 2022–2025
```

**Предупреждение:** `--dev` и `--full` пишут в `docs/otchety/gl3v/REESTR.csv` (строки `res`, один раз на пару; повторная запись отказывает) и перезаписывают `docs/plany/lestnicy/XG5/rezultat/ROWS.json`; `--register` пишет строки `reg` (дубль пары отказывает). Запускать только в копии, где это допустимо. Без записи в реестр ряды переобучает независимый скрипт проверки `docs/plany/xgb/proverki/scripts_h5/b_retrain.py` (ряды — только в scratch, сверка с сохранёнными; нужны `x0_order.parquet`, `features_all.parquet`). Ряды I5, K2, D1 пакет не обучает: они лежат в `data/regen/gl3v/UPR8`, `data/regen/gl3v/T2`, `data/regen/gl3v/U/T2S2` (D1 — ссылки на основную копию).

