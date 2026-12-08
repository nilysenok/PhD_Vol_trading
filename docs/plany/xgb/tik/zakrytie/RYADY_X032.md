# Ряды XGBoost (принятая версия) и опора без деревьев — sha256 и самопроверка, ЗК-Л2, 08.12.2026

Статус: разработка; данные после 27.02.2026 не читались; `POPYTKI.csv` не менялся. Каталог: `data/regen/gl3v/XGBTIK/ryady_x032/`. Команды: `python3 -m models_v2.gl3v.xgbtik.st43_ryady --write | --check | --readme`.

## Самопроверка

Версия: файлы `XGB_BAZA_*` побайтно равны `ryady_x026/XGB_X026_*` (24 из 24).

| h  | чт. | М17 файлов | VYBOR    |
|----|-----|------------|----------|
| 1  | A   | 0.377919   | 0.377919 |
| 1  | B   | 0.378051   | 0.378051 |
| 1  | T19 | 0.269554   | 0.269554 |
| 5  | A   | 0.670719   | 0.670719 |
| 5  | B   | 0.671226   | 0.671226 |
| 5  | T19 | 0.379763   | 0.379763 |
| 22 | A   | 0.801046   | 0.801046 |
| 22 | B   | 0.803130   | 0.803130 |
| 22 | T19 | 0.430517   | 0.430517 |

Опора без деревьев (форма версии), М17 по файлам потерь; «VK» — `VKLAD.csv`:

| h  | А        | Б        | 2019     |
|----|----------|----------|----------|
| 1  | 0.376777 | 0.376910 | 0.279621 |
| 5  | 0.656525 | 0.656993 | 0.386649 |
| 22 | 0.776789 | 0.778562 | 0.444231 |

| h  | VK А     | VK 2019  |
|----|----------|----------|
| 1  | 0.376777 | 0.279621 |
| 5  | 0.656525 | 0.386649 |
| 22 | 0.776789 | 0.444231 |

Строки, ключи и rv против рядов базовой HAR-J:

| h  | строк | ключи | rv отн. |
|----|-------|-------|---------|
| 1  | 39492 | 0/0   | 0.0e+00 |
| 5  | 39492 | 0/0   | 0.0e+00 |
| 22 | 39492 | 0/0   | 0.0e+00 |

Опора h22 в лучшей по dev форме (`f_dev`): М17 А 0.774428, VKLAD «опора*» 0.774428.

## sha256

```
OPORA_LOGHAR_POTERI_T2019_h1.csv
  5357b032656f3c15a849cf473b8e90fe
  29c5c222c647ecda4f582832fa6c81ca
OPORA_LOGHAR_POTERI_T2019_h1.parquet
  a0256593a9fe64222f1b8a09c9bf925b
  61a00022e9b0c062ab2329277dd066e3
OPORA_LOGHAR_POTERI_T2019_h22.csv
  b2da37a6013d597f8ebfd82c1dc72a25
  23eb08c3083cecb88024056a8721965b
OPORA_LOGHAR_POTERI_T2019_h22.parquet
  3d0705335961f24276b309720e9aeae5
  8b3f0bb60186d60c87b83ea9404e52ca
OPORA_LOGHAR_POTERI_T2019_h5.csv
  f7a6b3ac701d612f4c17f005019337e3
  2ae8f8b4b2098628601125470c76e5bf
OPORA_LOGHAR_POTERI_T2019_h5.parquet
  c85fb8e529c270b3e5edd7be0b157715
  57a01c0cae1f7b54cbdf7bc2f2782fd2
OPORA_LOGHAR_POTERI_full_h1.csv
  43c352a0c565034e6c48b95099319794
  46f216173626210e81d9bda38e3de637
OPORA_LOGHAR_POTERI_full_h1.parquet
  9615cfa996db198e7cd57fb04b2c6c64
  e63ff755a647ed8285f3ddaf6bf06a67
OPORA_LOGHAR_POTERI_full_h22.csv
  0d47b1c9b8bd77de06ab9505ef739dc9
  1fdf473d54aefd358b5e04a740d6113e
OPORA_LOGHAR_POTERI_full_h22.parquet
  4758f34de404be232d2ecb1943f9409c
  01b48907cbdcf63e1a8e034a35e27a0a
OPORA_LOGHAR_POTERI_full_h5.csv
  fba5be78702b9338bc26a3b086cc1c1a
  0bb2bd7fa7d242f497de59f0a680be90
OPORA_LOGHAR_POTERI_full_h5.parquet
  f4041b9cafe30636a20c52ca1b3d07c7
  12f9bd1d7d14566faa383b1756150cfc
OPORA_LOGHAR_T2019_h1.csv
  8f285cc73b63e50c370445c7dcdbffef
  3b9424d356debb2ebbcc76776920ad5a
OPORA_LOGHAR_T2019_h1.parquet
  c26b7749631a46e36f7e90bc99036dfd
  2d7a172d9f8df6fc538e1c968d34da56
OPORA_LOGHAR_T2019_h22.csv
  04002d75099ab4c574da2445d55fe206
  49df28357b6b16fb70dd47c961436a06
OPORA_LOGHAR_T2019_h22.parquet
  ddcf04a41b32862db8b8bd1acfade760
  8c9b80400feef4a30783d9e88c1d9ff4
OPORA_LOGHAR_T2019_h5.csv
  6d2bc962aaf312ed4fd26719392058aa
  cbfd1a7f384a7171362e58ef05a3a16a
OPORA_LOGHAR_T2019_h5.parquet
  4725e97314ac8afd16329712c481e49d
  b6c639371cf75066056347e5e9d8bb7d
OPORA_LOGHAR_h1.csv
  b752efcf34b740f5e36590ddee9dc223
  18874a17f55545d0b2dab8ab66c60165
OPORA_LOGHAR_h1.parquet
  c517c7fb7fa5f908c004a2f7554121db
  a399ca20ab9c9e6c7d495378ce485362
OPORA_LOGHAR_h22.csv
  123e825b558ff78fbf9163dc7bce2e38
  436a198b9cd007a9420a1c2baa17e53c
OPORA_LOGHAR_h22.parquet
  a335ae88d9c6dfec311cb9f76bb2ea75
  8fd641bdda86dbb18560991dbb7dfc5f
OPORA_LOGHAR_h5.csv
  ddaad14787c1e919c6b44806ec445803
  efc2f5d9b37b7e680439b8c9569c9aab
OPORA_LOGHAR_h5.parquet
  2733dbfa0f1cc6de4a992fb389a72b48
  a2d477975cd914fbf7718fff4c2c5f3f
XGB_BAZA_POTERI_T2019_h1.csv
  cb2e5cc63d0e45315bf816b22617ad9f
  7986b163e57acbdac7db08a5b460fd81
XGB_BAZA_POTERI_T2019_h1.parquet
  7298d6a11b31828ee14afcc30d297005
  024f4522f1dbc21cff11546e6423d265
XGB_BAZA_POTERI_T2019_h22.csv
  11f91d788a44e0869eb9a670dfa4b386
  c0d8b80411e051e6e065b3c141b0291a
XGB_BAZA_POTERI_T2019_h22.parquet
  981a20aa11e4c32abe50de7b1d72e985
  123d2ab2d0741f275ca5a261277f4cce
XGB_BAZA_POTERI_T2019_h5.csv
  5d87f14672d4d32a4dcaf67cc0bd8353
  b14c62032107e29ac5f241755d633eb3
XGB_BAZA_POTERI_T2019_h5.parquet
  d12319c91cff85ea160531c6a703f340
  3acc8435d9b586bd7eef73df9714aaaa
XGB_BAZA_POTERI_full_h1.csv
  ddf8a711c85a27be028dcc6fbdc98da0
  dfec28a2cb440aae69075e553db82b15
XGB_BAZA_POTERI_full_h1.parquet
  4a3916243bbe3e818a22c39ad7662ccd
  5a2ce637627f72783f14c412ed22c60e
XGB_BAZA_POTERI_full_h22.csv
  fc2ae526fe91d128e708d49e0d5565cc
  d85a98cfa31a7f8a0929dbd35831b959
XGB_BAZA_POTERI_full_h22.parquet
  c72ca794bf70a25582b33799a13c47d8
  65731bb2f73023728cd089253cbed5bd
XGB_BAZA_POTERI_full_h5.csv
  49243683332e51bf6a522585265ad577
  d3edf3896fa51f957b25ff08ee86c0b3
XGB_BAZA_POTERI_full_h5.parquet
  68eb6524451c37ca93fc60bd9a342e79
  3bf6011c91dd0d978de763abb23c14d1
XGB_BAZA_T2019_h1.csv
  02d58aabc05bf7855168f0a568997444
  63e1a201086a2880bb11d6aac0a14eb5
XGB_BAZA_T2019_h1.parquet
  bae0ad01450ce0f75f8c9570fd259fd2
  04e647b6e28b6c2d8296a28423dc04e2
XGB_BAZA_T2019_h22.csv
  d1fc78219a9b31384b98e32bcd2fc81e
  c8354c3dbfa6ef23a3dbd2993f79e3ac
XGB_BAZA_T2019_h22.parquet
  8bd8010605af588be526b2bbe970ccbb
  4f1eb406025699c4ca03cfe4ea3ebe10
XGB_BAZA_T2019_h5.csv
  c73b40daa0ee245e379ad2044250c2cb
  6b3005268e93e2f7a6839d7d8fdddbb6
XGB_BAZA_T2019_h5.parquet
  4b6acf72acdd399f6afc93d49ff7b057
  6ec55f50f7b66f819c8aa9953a713781
XGB_BAZA_h1.csv
  fbf8c26aeab92d72cb834f0c662bb350
  e8d6296609f4687cb51dba92ae6e50ce
XGB_BAZA_h1.parquet
  e058c9e44fee62e4d039f1afb934ce29
  64448602b92b6aabcc03b926c01ed899
XGB_BAZA_h22.csv
  dbb1b6e21cb4cfae88b5ee91be5b98fa
  862c6bd3bced160246d478875f81939d
XGB_BAZA_h22.parquet
  30206709db0eb22be0ba85f16cdb9955
  22b510671a1073dff8900ec8e1ae19f0
XGB_BAZA_h5.csv
  f13a908bb43185fb9615e05fe9800085
  f68606cca80eabb85a367ef09175f56f
XGB_BAZA_h5.parquet
  9de15f5127e0e2232e8c61c8e284ec52
  a08ff66db9f77571003605ae89575bed
```
