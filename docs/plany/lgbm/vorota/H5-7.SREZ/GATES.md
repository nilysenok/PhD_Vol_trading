# GATES — лист В13-H5A (пакет `lgbm_h5a`: версия H5-7.SREZ = GF175 → срез, инструмент ворот h5), kodir, 05.12.2026

Лист готовит инструмент. `--gate` на реальных данных НЕ запускался (ни вручную, ни в тестах); файлы окна после 2021 (`_add_`), full и `*.full.*` не читались; строки и бары ≥ 2026-03-02 не читались; обучений нет.

## G1 — dev-ряд пакета = ряд диагностики аналитика (три зерна и ансамбль) до 1e-12 по ln F
CHECK: python3 -m models_v2.gl3v.lgbm_h5a --dev-equal --cand H5-7.SREZ --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v
EXPECT: max |Δ ln F| ≤ 1e-12 по зёрнам и ансамблю; ключи равны; М17 dev версии 0,361472, базы 0,369363; тест 2019 замороженный 0,386889; отметка с sha
EVIDENCE: rc 0; «строк 21386, ключи равны: True; max |Δ ln F| по зёрнам {42: 0.0, 43: 0.0, 44: 0.0}, ансамбль 0.0» (побитно); М17 dev версии 0.361472 (0.36147245548539847; диагностика 0.361472), базы 0.369363 (0.3693627561804216); тест 2019 заморожен 0.386889 (0.38688870092316924), база 0.404545; отметка data/regen/gl3v_lgbm/h5a/DEV_EQUAL_OK.H5-7.SREZ.json (3 с)

## G2 — sha замыкания кода стабилен и равен sha в отметке
CHECK: python3 -m models_v2.gl3v.lgbm_h5a --sha (дважды) и чтение отметки
EXPECT: одинаковый sha, равный code_sha256 отметки
EVIDENCE: 729ba5a589e6dd512fe37b7216f5210c750440362f56727451aa94de3aae7caf ×3 (два вызова и отметка); модулей 42

## G3 — тесты листа зелёные (синтетика, tmp_path), мутанты пойманы
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5a.py -q
EXPECT: все passed
EVIDENCE: 31 passed in 21.7s (файл 500 строк); мутантов, пойманных тестами (MUTANT-CAUGHT), 17 — перечень в OTCHET_V13_H5A.md

## G4 — известный ответ среза: w = 0 тождество; w = 1 относительный уровень = якорю; средний ln по дате сохраняется; независимый перебор
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5a.py -q -k "known or identity or anchor or mean or brute"
EXPECT: passed
EVIDENCE: 5 passed, 26 deselected (перебор циклами = слой до 1e-12 по ln G, w совпал; якорь m252 циклами = roll_anchors до 1e-12)

## G5 — PIT: порча RV после даты не меняет G ранее; мутанты «пара закрыта по d», «окно якоря +1», «пары не заморожены» ловятся
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5a.py -q -k "pit or leak or frozen"
EXPECT: passed
EVIDENCE: 2 passed (порча ×1000 после 2019-06-28: Δ G строк d ≤ X0 = 0 побитно; мутанты ловятся; замороженный тест 2019: w и число пар постоянны и равны значению на 2018-12-31)

## G6 — отказы `--gate` до чтения и записи: нет строки / другой sha / не «разрешено» / повтор (результат, ряд, замок) / нет отметки / отметка другого sha / нет dev-ряда
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5a.py -q -k "refusal"
EXPECT: passed
EVIDENCE: 13 passed (11 случаев + «dev-ряд изменён после dev-equal / нет входа»; rc 3, данные не читались, дерево файлов не изменилось)

## G7 — замок до чтения; предикат даты < 2026-03-02 при чтении; строка ≥ 2026-03-02 — отказ; мутанты ловятся
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5a.py -q -k "lock or predicate or forbidden"
EXPECT: passed
EVIDENCE: 6 passed (замок раньше всех 7 чтений; мутанты «замок после чтения», «без предиката», «без предиката и страховки», «без трёх линий защиты» ловятся)

## G8 — ворота на синтетике: известный ответ М17 full версии и базы, правило «версия ≤ база», по годам, по зёрнам, число изменённых строк; `--check` не пишет и ловит подмену
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5a.py -q -k "end_to_end or check or base_mismatch or dev_part"
EXPECT: passed
EVIDENCE: 4 passed (М17 full версии и базы и по годам/зёрнам = независимому счёту до 1e-12; повтор — rc 3; --check не пишет; подмена числа, md, ряда, кода ловится; база не сошлась — версия не считалась, замок остался)

## G9 — dev-equal ловит подмену ряда
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5a.py -q -k "devequal"
EXPECT: passed
EVIDENCE: 3 passed (подмена одной строки на 1e-9 — rc 1, отметки нет; ослабленный допуск пропускает — мутант пойман; ключи, тест 2019 ≠ известному ответу — rc 1; подмена в слое — rc 1)

## G10 — охрана sha ворот не стала краснее; пакет добавлен в таблицу охраны
CHECK: python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q (до и после правки)
EXPECT: до правки красных 5 (известно: .K без пакета в таблице охраны); после — не больше 5, новых причин нет
EVIDENCE: до правки 5 failed; после (PKG + "H5-7.SREZ": "lgbm_h5a") 5 failed — те же тесты, причина прежняя: ворота .K (H22-11.ENS.K, H22-18.ENSK1.K) со строкой и результатом, но без пакета в таблице охраны; у H5-7.SREZ строки и результата ещё нет — охрана его пропускает. Чужое не чинилось

## G11 — чужое не тронуто
CHECK: git status --short
EXPECT: мои новые ?? — lgbm_h5a, tests/test_gl3v_lgbm_h5a.py, vorota/H5-7.SREZ; изменён из чужого только tests/test_gl3v_lgbm_vorota_sha.py (одна строка PKG)
EVIDENCE: git diff --stat tests/test_gl3v_lgbm_vorota_sha.py → 1 insertion, 1 deletion; остальные ?? и M в дереве (t19/T19.md, T19K*, lgbm_t19/t19k*, proverka/H5R2, gipotezy_h5_r4, vorota/H1-5.OBA/*) — листы других сессий; data/regen/gl3v_lgbm/h5a (исключён `.git/info/exclude`: `/data/regen/*/**`, как h1g, h22m) — мой

## G12 — `--gate` не запускался; запретное не читалось (ручной)
CHECK: РУЧНОЙ — журнал команд листа и список чтений в отметке
EXPECT: в журнале нет `--gate`; чтения реальных данных — только dev; в списке чтений нет `_add_`, `full`
EVIDENCE: команды листа: --sha, --dev-equal (×2), --check (dev), pytest на синтетике; reads в отметке: features_all.parquet (date ≤ 2021-12-31), UPR8.LG5.GF175_dev_s42/43/44.parquet, UPR8.LG5.GF175.t19.s42/43/44.parquet; в data/regen/gl3v_lgbm/h5a нет замка, ряда full и результата

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0
