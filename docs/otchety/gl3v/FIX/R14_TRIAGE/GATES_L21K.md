# GATES Л21-К: четыре модуля, читающие живой манифест FIX (Ж-347 п. 4, Ж-348) — ПЕРЕДАЧА

Статус: расследование и воспроизведение сделаны; правка кода НЕ внесена (причина — ниже, «Блокер»). Числа, манифесты, реестр, материалы не менялись.

## G1. Что читается, кем, какой манифест правильный
| модуль | читает из живого манифеста | закрытые потребители | правильный манифест | в хэше регистрации |
|---|---|---|---|---|
| `t4c7/inputs.py` (`live_versions`, `verify`, `check_core`) | версии (sha рядов, `n_inputs`) для сверки с PIN | C7: `frame` → `g0/g1/g5/g22`, `run_in`, `run_full` | архив `FIX_h*_5f5e6188.json` (внутри коммит `fa467fc5` = коммит PIN) | да: `t4c7.reg.code_sha` (все `t4c7/*.py` кроме reg/run/rep*) |
| `t4map/frames.py` (`hybrid_dev`, `opponent_frames`) | блок `hybrid` (id, файл) и версии соперников | `t4map` (MAP.md, «манифест R12») | архив R12 `FIX_h*_ac7437be.json` (`release` = 12) | нет реестра; код `t4map/*.py` — в шапке MAP.md (нужен `report --write`, числа те же) |
| `t4k1/inp.py` (`model_frames` → `final_rows.base_frames`) | роль «точная» → версии и ряды | K1, K1s, K1U, K1p, `dx5.diag`; `t4k1s.chk` частично защищён `release_snapshot` | R12–R14 (архивы `ac7437be`, `9010324d`, живой): набор точных версий h1/h5/h22 совпадает во всех трёх | да: K1, K1s, K1U (`CALC`/`EXTERNAL`) |
| `stat/final_rows.py` (`base_version`, `base_frames`, `input_files`, `hybrid`) | через `series.fix_versions`/`tek_rows.hybrid_block`: снимок, если активен, иначе живой | под своим снимком — t4c9–t4c12, `stat.final`, `r10/r11`, `t4abl`, `t2ust`; БЕЗ снимка — `t4k1/inp`, `t4c6/rep_cmp`, `t4c7/rep_cmp`, `t4c8/rep_full` | живой — законно для `stat.final`, `tekushchie`; закрытые — снимок своего выпуска | да: K1U (`EXTERNAL`) |

Живые потребители (законно): `stat.final`, `stat.tekushchie`, `svod`, `otd.*`, `tab3`, `t2019`, `cov`, `fig4`.

## G2. Воспроизведение до правки (копия `tmp/zhivoy`, симлинки `data`, `moex_volatility`, `fastbt`, …; боевое дерево не тронуто)
Подмена в живом манифесте копии (имитация R15): роли «точная» ↔ другой версии у каждой пары (h, модель), id канала гибрида +`.R15`, sha одного файла ряда `T1-FULL-FINAL`, ряд `T3S2.R2` заменён рядом `UPR8.LG5.GF175`.
- Проба `l21k/probe.py` (до/после подмены), различия: `t4c7.inputs.frame h1` — `NotFrozen` (0 → исключение); `t4map.hybrid_dev h5/h22` — `SystemExit`; `t4map.opponent LightGBM h5` — ряд другой (`f993c956b5` → `b7afaa0b2e`); `final_rows.base_frames` — 8 из 9 пар (h, модель) меняют версию и числа; `t4k1.inp.model_frames` — 6 из 7 моделей меняют версию и ряд БЕЗ исключения.
- Цикл `--check` (177 модулей, копия): базовая копия — 4 красных (артефакты копии: `m7z.gjr3_report`, `otd.otchet` ×2, `t4k1s.reg`); с подменой — к ним добавились `cov.build`, `otd.build`, `svod.build`, `t2019`, `tab3` (живые потребители, ожидаемо). Закрытые этапы через четыре модуля в цикле НЕ краснеют: молчаливая смена чисел K1-цепочки и `t4map` циклом не ловится (`t4k1s.chk` спасает перебор `release_snapshot`).

## Блокер (почему правки нет)
`t4k1/inp.py`, `stat/final_rows.py`, `t4c7/inputs.py` входят в `code_sha` зарегистрированных пар (K1, K1s, K1U, C7). Любая правка этих файлов делает `t4k1s.reg --check` (в цикле) красным, а `t4k1u.reg --check`, ворота `t4c7.run`/`run_full` — отказом; реестр только дополняется. Это класс № 217 (правка после регистрации). Для `t4map/frames.py` правка допустима (нужен `t4map.report --write` ради sha кода в шапке), но два существующих теста (`tests/test_gl3v_t4map_tables.py::_fake_root`) строят ФАЛЬШИВЫЙ живой `FIX_h5.json` и сломаются от перехода на архив; `t4map/inputs.py:20–21` дополнительно пинит sha ЖИВЫХ манифестов (после R15 `--inputs-check` покраснеет) — модуль вне владения.

## Как разрезать (предложение)
1. Решение владельца/дирижёра по реестру: либо перерегистрация K1/K1s/K1U/C7 с новым `code_sha` (побитная сверка рядов, как в Л12 с `M7z`), либо исправление через НЕХЭШИРУЕМЫЕ слои: ограничение выпуска на входах `--check` (`t4k1s/chk.py`: предпочитать архив R13 живому; `t4c7/rep*`, `t4k1p/rep.py`, `t4k1u/rep*` оборачивать в `use_snapshot(архив)`), без правки `inp.py`/`final_rows.py`/`inputs.py`.
2. Общий механизм: черновик `l21k/fixrel_draft.py` (`path/load/snapshot` по образцу `t4c2/fixarch.py`, отказ без архива, проверка выпуска/коммита) → `common/fixrel.py` в листе после решения п. 1; тесты — тестировщик.
3. `t4map`: `frames.py` + `inputs.py` (пин по архиву R12) + `report --write`; тестовые фикстуры — тестировщик.
4. Не вошло в четыре модуля, но того же класса: `t4c6/rep_cmp.py`, `t4c7/rep_cmp.py`, `t4c8/rep_full.py` (sha живого FIX в шапке), `t4map/inputs.py`.

## Гейты
- G1: закрыт (таблица выше).
- G2: «до» закрыт; «после» — ABANDON: L21K-G2b нет правки (блокер).
- G3: ABANDON: L21K-G3 цикл на боевом дереве не гонялся — код не менялся (на копии: 177 модулей, база 4 красных-артефакта копии).
- G4: ABANDON: L21K-G4 тесты не гонялись — нечего проверять без правки.
- G5: `git status` — новый только этот файл.

---
# Продолжение Л21-К (04.12, второй кодер): правка без изменения хэшируемых файлов — ПЕРЕДАЧА (3 красных теста-фикстуры, правит тестировщик)
Решение дирижёра (класс B, прецедент Л12, толкование (13)): `t4k1/inp.py`, `stat/final_rows.py`, `t4c7/inputs.py` не правятся (в `code_sha` 343 пар), реестр не трогается. Что сделано: `common/fixrel.py`; `t4map/{frames,inputs}.py`; `t4c6/rep_cmp.py`, `t4c7/rep_cmp.py`, `t4c8/rep_full.py`, `t4k1u/rep.py` (все пять — вне `code_sha`: `reg` исключает `rep*`; `rep_cmp`/`rep_full` проверено по `*/reg.py`); `T4/MAP/MAP.md` пересобран `report --write` (меняются только sha кода и входов в шапке; таблицы `MAP_*.csv` и числа те же). План шага R15 — `L21K_PLAN_R15.md`.

## Что закрыто (модуль → как)
| модуль / этап | до правки (копия `tmp/zhivoy` с подменой живых манифестов R15) | после |
|---|---|---|
| `t4map.frames.hybrid_dev` | `SystemExit` (гибрид `T4C9H5.F.R15`) | 21386 / 21097 строк как до подмены; манифест — архив R12 (`fixrel`, выпуск 12, коммит 93f1170d) |
| `t4map.frames.opponent_frames` (LightGBM h5) | ряд другой (fp `f993c956b5` → `b7afaa0b2e`) | fp `f993c956b5` — как до подмены (снимок R12) |
| `t4map.run --inputs-check` | красный и без подмены: sha живых `FIX_h5/22.json` ≠ пину R12 (`ce66ec72…` ≠ `8fcb7ade…`) | зелёный: пины — sha архива `FIX_h{5,22}_ac7437be.json` |
| `t4c6/c7.rep --check cmp`, `t4c8.rep --check full` (закрытые C6, C7, C8) | зелёные, но слабо: при другом sha FIX сверяли md с csv, числа не пересчитывали | пересчёт под манифестом выпуска с sha шапки (`repfix9.resolve`, архивы `f9c22c68`, `e62e88e7`, `6311809e`) — те же файлы побитно; нет архива — `FixNotFound` |
| `t4k1u.rep --check` | `РАСХОДИТСЯ`: `K1S_UST.*` и результаты реестра T4K1U1.B.* (6,05 → 9,62 и др.) | «сверка ок» (под манифестом R13, `RG.FIX_REL`) |
Не закрыты (в `code_sha`, перенос на R15, план — `L21K_PLAN_R15.md`): `t4k1/inp.model_frames` (K1, K1s, K1U: 6 из 7 моделей молча меняют версию — расчёт; `t4k1s.chk` страхует перебором выпусков); `t4c7/inputs.live_versions/verify` (красный `NotFrozen` при пересчёте кадра C7: `t4c10/11a/12.kadr --check` краснеют); `stat/final_rows.py` править не нужно — вызовы под снимком (п. выше); `t4k1p/rep.py` — защищён отпечатком `exact_fp` (красный, не молчаливый; правка ломает sha кода в шапке `K1_POTOLOK.md`) — оставлен.

## Гейты
- G2-после: ЗАКРЫТ. CHECK: проба `l21k/probe.py` и `--check` в копии `tmp/zhivoy` (подмена `mut.py`+`mut2.py`, файлы кода синхронизированы). EVIDENCE: `probe_after.txt` — строки `t4map.*` совпали с `probe_base.txt`; `after_checks_zhivoy.txt` — `t4map.run --inputs-check`, `--tables-check`, `t4map.report --check`, `t4c6.rep --check`, `t4c7.rep --check`, `t4c8.rep --check full`, `t4k1u.rep --check` — все зелёные. Цикл `--check` в копии: красных 13 = артефакты копии (`otd.otchet` ×2, `t4k1s.reg`) + живые потребители (законно: `cov.build`, `otd.build`, `svod.build`, `t2019`, `tab3`, `common.fix_h --check 1|5`) + незакрытые `t4c10.kadr10`, `t4c11a.kadr11a`, `t4c12.kadr12` (правка `t4c7/inputs.py` на R15). Модель шага R15 (правки а, б плана в копии): красных 12, `kadr10/11a/12` зелёные, добавились `t4c8.lin_full`, `t4k1s.chk` (проверка `code_sha`) — п. 5 плана.
- G3: ЗАКРЫТ. CHECK: `bash tmp/l14k2/all.sh l21k2` в настоящей копии. EVIDENCE: `модулей 177, зелёных 177`. `git diff --stat` материалов: только `T4/MAP/MAP.md` (1 строка: sha кода `4a684f13…` → `46dc4724…`, sha входов `226f88e3…` → `828f5f28…`); `MAP_*.csv` не менялись.
- G4: НЕ ЗАКРЫТ (передача). CHECK: `pytest -q -p no:cacheprovider tests/test_gl3v_t4map*.py tests/test_gl3v_t4c6*.py tests/test_gl3v_t4c7*.py tests/test_gl3v_t4c8*.py tests/test_gl3v_t4k1*.py tests/test_gl3v_t4fix_live.py tests/test_gl3v_stat_final*.py`. EVIDENCE: `3 failed, 986 passed` (5 мин 26 с), все три красных — фикстуры, закрепляющие прежнее поведение (тесты не менялись):
  1. `tests/test_gl3v_t4map_tables.py::test_hybrid_dev_keeps_only_tplus_up_to_2021` и 2. `…::test_mutation_target_beyond_2021_is_caught_15` — `_fake_root` (строка 238) строит ФАЛЬШИВЫЙ живой `FIX/FIX_h5.json`; нужен архив `docs/otchety/gl3v/FIX/arhiv/FIX_h5_ac7437be.json` с полями `release: 12`, `commit` на `93f1170d…`, `hybrid: {id: "T4C9H5.F", frame: {file, forecast: "lnf", log: true}}` (ошибка сейчас — `NoRelease: нет архива`).
  3. `tests/test_gl3v_t4c6_rep.py::test_cmp_check_by_snapshot_when_fix_changed` (строка 97) — закрепляет «при переизданном FIX отчёт не пересчитывается, сверка md/csv» (`rows` заменён на бросающую функцию, ждёт `{}`); новое поведение — пересчёт под архивом выпуска с sha шапки: подменить `FX.resolve` на путь тестового манифеста и `rows`/`adjust` на заглушки, ждать непустой `outputs`; мутант «нет архива» → `FixNotFound`. Для C7 и C8 аналогичных тестов в выборке нет.
- G5: ЗАКРЫТ. `git status` (кроме заранее проиндексированного и неотслеживаемого `data/…`, `moex_*`): изменены `T4/MAP/MAP.md`, `t4map/{frames,inputs}.py`, `t4c6/rep_cmp.py`, `t4c7/rep_cmp.py`, `t4c8/rep_full.py`, `t4k1u/rep.py`, этот файл; новые `common/fixrel.py`, `L21K_PLAN_R15.md`.
