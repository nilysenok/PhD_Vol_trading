# GATES — лист ЗК-Л4 (пять дефектов оформления по VERIFY_X032), 08.12.2026

Файл написан до первой правки. Статус: разработка; данные после 27.02.2026 не читались; новых пар не открывалось; версия не менялась; `POPYTKI.csv`, `PROSMOTRY.csv`, `VYBOR_K11.csv` и ряды `ryady_x026/`, `ryady_x032/` не менялись.
До работы: sha256 `POPYTKI.csv` `7356b920…`, `PROSMOTRY.csv` `0b2f0634…`, `VYBOR_K11.csv` `56288b99…`; свёртка sha256 файлов рядов `03978a42…`.

## G1 — округление ячеек строится от точного значения
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st45_okruglenie.py
EXPECT: зелёные; тест падает до правки (0,3725 / 0,6511 / 0,6761 вместо 0,3726 / 0,6510 / 0,6760); число сверенных ячеек названо
EVIDENCE: до правки «3 failed, 5 passed»; после — 8 passed; сверено ячеек: 501 (приложение, части 2–4; описание 5.5 и 5.8; строка md-источника содержит все 4-значные числа строки документа); в трёх документах ячейки 0,3726 / 0,6510 / 0,6760

## G2 — `st43_ryady --readme` создаёт `RYADY_X032.md`
CHECK: python3 -m pytest -q -p no:cacheprovider -p no:warnings tests/test_gl3v_xgbtik_st45_readme.py; ls docs/plany/xgb/tik/zakrytie/RYADY_X032.md
EXPECT: тест падает до правки; файл существует
EVIDENCE: до правки «1 failed, 3 errors» (AssertionError: таблица 61 знак); после — 6 passed; файл `RYADY_X032.md` существует

## G3 — число файлов в `MANIFEST_X026.md` берётся из манифеста
CHECK: python3 -W ignore -m models_v2.gl3v.xgbtik.st41_manifest --check; pytest tests/test_gl3v_xgbtik_st45_manifest.py
EXPECT: «совпали 21968 файлов»; в md то же число
EVIDENCE: «совпали 21968 файлов (манифест MANIFEST_X026.csv)»; тесты — 4 passed (до правки 4 failed); в md «21968 файлов», строка `ryady_x032/` — 49

## G4 — строки таблиц и списков записки не шире 60
CHECK: pytest tests/test_gl3v_xgbtik_st45_readme.py
EXPECT: зелёные; тест падал до правки на списке sha256 и на пунктах списка
EVIDENCE: 6 passed; остались шире 60 только три строки с абсолютными путями (`ZAPISKA_GIBRIDU.md`, раздел «Ряды и потери»); хэш — двумя строками по 32 знака

## G5 — число бумаг в `VYHODNYE.csv` целое
CHECK: pytest tests/test_gl3v_xgbtik_st45_vyhodnye.py
EXPECT: зелёные; до правки падает на «17.000000»
EVIDENCE: до правки «2 failed, 1 passed»; после — 3 passed; `data;…;17;1;17`, `god;2018;…;4318`

## G6 — фраза про номер 12 в ZAPISKA, PRILOZHENIE, POPYTKI_PO_KRUGAM
CHECK: pytest tests/test_gl3v_xgbtik_st45_krug12.py
EXPECT: зелёные; фраза в трёх файлах; `PROSMOTRY.csv` не менялся
EVIDENCE: 3 passed; до правки фразы не было

## G7 — сверки и полный прогон
CHECK: st37_run, st38_ryady, st40_run, st42_run, st43_ryady, st44_run, st41_manifest `--check`; st30_run `--check --krug 8|9|10|11`; полный pytest tests/test_gl3v_xgbtik_*.py
EXPECT: все зелёные; хэши `POPYTKI` / `PROSMOTRY` / `VYBOR` и рядов прежние
EVIDENCE: st37 «8 из 8»; st38 «файлов 24; нарушений 0»; st40 «3 из 3»; st42 «6 из 6»; st43 «файлов 48; нарушений 0»; st44 «4 из 4»; st41 «совпали 21968 файлов»; st30 кругов 8, 9, 10, 11 — «3 файла совпали» ×4; хэши прежние; полный прогон «1940 passed, 1 failed» (упал `test_phrase_is_in_the_three_built_texts_and_files`: фраза в записке перенесена на строки ≤ 60) → тест сравнивает без переносов; `st45_*` — 24 passed
