# FIX R13 — записка кодера листа Р12-R13 дирижёру (01.12.2026)

Код выпуска готов (`RELEASE = 13`). **Заморозка не сделана**, манифесты `FIX_h*.json` (R12) не тронуты. `--plan 1`, `--plan 5`, `--plan 22` — «Готово к заморозке: да».

## 0. Что входит в R13

| Пункт | Что | Где |
|---|---|---|
| 1 | Тест 2019 на манифестах выпуска: проверка свежести снимка `T2019_FIX_SNAP.json` (снимок другого выпуска или переизданного манифеста — красный `--check`); `t2019` в цепочке выпуска и в `scripts/gl3v_check_moduli.txt`; резерв гибрида h22 берётся по id точной версии из манифеста | `t2019/spec.py` (`stale`, `res_src`), `t2019/run.py`, `t2019/hyb.py` |
| 2 | Простая и рекомендованная LightGBM h22 — `UPR10.LG22.T400` (КЛ0; (136)); точная `T3c3.F3` остаётся точной (М17 dev 0,526468 против 0,529380), рекомендованной не является | `common/fix_h_s13.py`, `FIX/FIX_R13_SPEC.csv` (наложение, как R12) |
| 3 | Гиперпараметры точных версий XGBoost и LightGBM (три горизонта) — блок `versions[].hp` манифеста, строки в `--plan` | `common/fix_h_hp.py` |
| 4 | Проверка REB G6 читает статусы из `COVERAGE/STATUSY.csv` | `REB/scripts/svod_check.py` |

**Версия T400.** Ряды `data/regen/gl3v/UPR10/UPR10.LG22.T400.{dev,full}.s{42,43,44}.parquet`; `files_by_window`: `dev` — три файла `.dev.`, `full` — три файла `.full.` (по одному на окно и зерно, класс № 223 (а)). М17 dev 0,529380 и full 0,933149 — пересчёт из рядов, совпал с `decisions_LG22.json` до 1e-9 (тест). Решение (42) — `UPR10/decisions_LG22.json` (победитель клетки и принятый шаг); вердикт — строка `UPR10.LG22.T400` реестра `VERIFY_STATUS_ITOG.csv` («воспроизведено», `VERIFY_UPR10.md`).

## 0а. Дополнение листа Р12-K13: простая и рекомендованная HAR-J h1 и h5 (UPR11, Ж-327, (138))

| h | Простая и рекомендованная | Прежняя (теперь «extra») | Ряды | Код |
|---|---|---|---|---|
| h1 | `UPR11.HJ1.R9` (КЛ0): один раз на старте | `T1S5.h1.Z.K1E1` | `data/regen/gl3v/UPR11/UPR11.HJ1.R9.{dev,full}.parquet` | `common/fix_h_s14.py` |
| h5 | `UPR11.HJ5.C1` (КЛ0): сочетание R9 и P1 | `T1S7.h5.Z.E2P6` | `data/regen/gl3v/UPR11/UPR11.HJ5.C1.{dev,full}.parquet` | `common/fix_h_s14.py` |

Роли — `FIX/FIX_R13_SPEC.csv` (те же наложения, что у T400). Точные версии HAR-J (`T1-FULL-FINAL` h1, `T1c10.E1` h5, `UPR8.HJ22.N1` h22) и h22 не меняются (Ж-327). Отчёт серии — `UPR11/UPR11.md`, решения — `UPR11/decisions_HJ{1,5}.json`.
`files_by_window`: `dev` — файл `.dev.`, `full` — файл `.full.` (по одному на окно, зёрен нет; класс № 223 (а)).
Мера сложности — блок `complexity` версии: `new` и `base` (параметры, свободные члены бумаги / группы, оценки за dev, переоценок на dev и full, подпись частоты, окно, КЛ, время хода). Числа читаются из `cx` шага и базы в `decisions_HJ*.json`, подпись частоты — `upr11.report.freq_txt`; литералов нет (тест `test_complexity_is_read_from_files_not_literals`). Известный ответ: h1 новая 5 / 1 / 5 / «один раз на старте» / 22 против базы 5 / 1 / 15 / «раз в 2 года» / 22; h5 новая 3 / 1 / 3 против базы 9 / 6 / 45 / «раз в год» / 22.

**Условие заморозки.** Заморозка только после вердикта «воспроизведено» (или «воспроизведено с замечаниями») по `UPR11.HJ1.R9` и `UPR11.HJ5.C1` в `VERIFY_STATUS_ITOG.csv` (независимая проверка UPR11 идёт параллельно). Пока строк нет, `--plan 1` и `--plan 5` печатают «Готово к заморозке: НЕТ» с единственным препятствием «нет вердикта…» — так и задумано (правило R9); `--plan 22` — «да». Тест `test_roles_and_exact_unchanged` с подложенным вердиктом даёт «да» и ноль препятствий; вердикт «не воспроизведено» блокирует.
Выпуск числом не меняется (`RELEASE = 13`). После заморозки рекомендованная HAR-J h1 и h5 в тесте 2019 — другая версия (теги id единиц по коду `t2019.spec`: `T2019.HARJ.exact` / `.rec`); совпадает ли id пары с прежней и нужна ли новая регистрация, покажет `t2019 --register` (**не выполнялся**, до счёта обязателен, как для LightGBM h22); числа напечатанных таблиц 3.x с HAR-J — решение координатора.

## 1. Порядок для дирижёра

1. Закоммитить код листа. REV = этот коммит.
2. Архив R12 (имя — первые 8 знаков коммита) и копия спецификации, затем слияние наложения:

```
REV13=$(git rev-parse --short=8 HEAD)
for h in 1 5 22; do cp docs/otchety/gl3v/FIX/FIX_h$h.json docs/otchety/gl3v/FIX/arhiv/FIX_h${h}_${REV13}.json; done
cp docs/otchety/gl3v/FIX/FIX_R4_SPEC.csv docs/otchety/gl3v/FIX/arhiv/FIX_R4_SPEC_${REV13}.csv
python3 -W ignore -m models_v2.gl3v.common.fix_h_s13 --merge
```

3. Заморозка (как R12): `rm` трёх манифестов, `--freeze $h $(git rev-parse HEAD)`, `--check $h` ×3 («ряды и числа совпали»).
4. Снимок `python3 docs/otchety/gl3v/FIX/snap_w8.py snap /tmp/before.json` — до п. 5; после — `snap` и `diff` для `IZMENENO_R13.md`.
5. **`--write` в порядке R12 (`FIX_R12_PLAN.md` п. 1.7), с добавлением пропущенного со времён R6 тестa 2019 и закрытых этапов** (`REB/RASSL_T19.md`):

```
stat.ni_fix, stat.final, stat.tekushchie, stat.slozhnost,
t2019.ids --write            # привязки с суффиксом .F13 (журнал T2019_IDS.csv только дополняется)
t2019 --register             # регистрация новых пар (id, h) ДО счёта; N программы растёт — в отчёт
t2019 --write                # T2019.csv, T2019.md, ряды, снимок T2019_FIX_SNAP.json (с номером выпуска)
t2019 --check                # зелёный только после --write: снимок прежнего выпуска — красный
t2tab.build --write, t2ust.build --write, stat.slozhnost2 --write
tab3 --write, fig4.build --write, svod.build --write, pres.build --write, cov.build --write,
otd.build --write, dx5.gen, stat.r11_znach, otd.otchet
```

   затем `--check` тех же. Модуль каждого шага — `python3 -W ignore -m models_v2.gl3v.<модуль>`.
6. Тесты: `pytest -q -p no:cacheprovider tests/test_gl3v_{fix*,r11*,r12*,r13*,t2019*,stat*,tab3*,svod*,cov*,otd*,pres*,fig4*,def7*}.py`; красные — `RED_R13.md`.

## 2. Что меняется в числах и id (для решения класса A/B, Ж-314 п. 10–11)

- **Тест 2019 (3.1–3.5)** не пересобирался с R6: после `t2019 --write` версии теста 2019 станут рекомендованными R13; разности М17 2019 до 0,0079 (`REB/VERSIONS_T2019.csv`). Решение о пересчёте напечатанных чисел — у координатора/владельца (`RASSL_T19.md`); код этого не решает.
- **id единиц LightGBM h22:** до R13 `T2019.LGB.both` (F3 была и точной, и рекомендованной); в R13 — `T2019.LGB.exact` (F3) и `T2019.LGB.rec` (T400). Это **новые пары реестра** (регистрация обязательна кодом `t2019 --register`); прежняя пара `T2019.LGB.both,22` остаётся историей. Резерв гибрида h22 — копия ряда `T2019.LGB.exact` (код: `t2019.spec.res_src`).
- **`FIX_R13_SPEC.csv`** вне перечня файлов листа (как `FIX_R12_SPEC.csv` в R12): новый файл-наложение; в `FIX_R4_SPEC.csv` ничего не правилось (иначе архив R12 унёс бы спецификацию R13). Откат — удалить файл.

## 3. Гиперпараметры точных версий (Ж-326), значения читаются из файлов

Блок `hp` — у версий роли `exact` команд T2, T3; в `--plan` — строки «HP точной …»; `--check` краснеет при смене sha источника. Нет значения — «нет источника», не выдумано.

| h | Модель | Версия | Параметры | HP по годам | Источники |
|---|---|---|---|---|---|
| h1 | XGBoost | `T2S5.S1` | colsample_bylevel 0,99788; colsample_bytree 0,73717; gamma 0,0017844; learning_rate 0,030138; max_depth 4; min_child_weight 8; reg_alpha 0,42682; reg_lambda 7,9338e-06; subsample 0,55237 | — | `data/regen/gl3v/T2/T2S5.S1_h1_{dev,add}_s42.json` (hp совпали) |
| h1 | LightGBM | `T3c5.F2f` | json диссертации `params_h1.json` (dart в файле; при обучении boost из спецификации цепочки — gbdt, n_jobs 1); n_estimators 784, num_leaves 33, max_depth 6, learning_rate 0,10561 | 5 лет (`chain_h1.json`) | `moex_volatility/models/lightgbm/params_h1.json`, `docs/otchety/gl3v/T3/C2/chain_h1.json` |
| h5 | XGBoost | `T2S2.D1` | colsample_bytree 0,6; gamma 0; learning_rate 0,04; max_depth 1; min_child_weight 20; reg_alpha 0,1; reg_lambda 1; subsample 0,7 | — | `data/regen/gl3v/U/T2S2/D1_h5.json` |
| h5 | LightGBM | `T3S2.R2` | основа `params_h5.json` (n_estimators 634, num_leaves 44, max_depth 8, learning_rate 0,11809) | **нет источника**: в служебных файлах ряда только `params_sha`; состояние H1 (общие HP шага 2022) строится кодом (`S2_CARD.md`) | `moex_volatility/models/lightgbm/params_h5.json` |
| h22 | XGBoost | `T2S4.Kc` | colsample_bylevel 0,54110; colsample_bytree 0,74735; gamma 0,25899; learning_rate 0,0097245; max_depth 3; min_child_weight 5; reg_alpha 0,61375; reg_lambda 3,2756e-08; subsample 0,64000 | — | `data/regen/gl3v/U/T2S4/Kc_h22.json` |
| h22 | LightGBM | `T3c3.F3` | основа `params_h22.json` (n_estimators 1471 — число деревьев без ES, num_leaves 182, max_depth 15, learning_rate 0,033918) | пуст в спецификации цепочки (`chain_h22.json`) | `moex_volatility/models/lightgbm/params_h22.json`, `docs/otchety/gl3v/T3/C2/chain_h22.json` |

Полные значения — в манифесте после заморозки (`versions[].hp.params`). **Оговорка:** в служебном файле XGBoost `n_jobs` записан как при запуске (2 или 4) — число потоков не параметр модели, на результат не влияет; значение сохранено как есть.

## 4. Закрепляющие R12 старые тесты (правит тестировщик)

Прогон `tests/test_gl3v_{fix_h,fix_h_r4,fix_h_r4b,def7_fix_h,r12_*,t2019*}.py` после кода: 172 зелёных, 1 пропущен, **5 красных — все закрепляют R12 или прежний замысел проверки**, код не дефектен:
- `test_gl3v_r12_block.py::test_release_is_12` — литерал `RELEASE == 12`;
- `test_gl3v_r12_block.py::test_freeze_release_12_simple_at_every_h_and_check_green` — ждёт `release 12` в записанном манифесте;
- `test_gl3v_t2019_snap.py::test_republish_check_independent_of_live_fix`, `::test_check_never_touches_live_manifests` — закрепляют «`t2019 --check` не читает манифесты FIX»; по пункту 1 задания `--check` читает их ради свежести снимка (`spec.stale`; единицы и числа по-прежнему из снимка);
- `test_gl3v_t2019_snap.py::test_snapshot_unit_with_substituted_number_is_caught` — проверяет снимок на старых манифестах (`old_fix`) против живого `FIX_DIR` по умолчанию: теперь первым отказывает свежесть; тест должен передать свой `fix_dir`.

## 5. Не закрыто

- Заморозка, архив, слияние, `--write` цепочки — дирижёр. Репетиция цепочки не делалась (поручение).
- `t2019 --check` красный до `t2019 --write` (снимок R12, без номера выпуска) — **так и задумано**.
- Модуль `t4c4/t2019h.py` (вне владения листа): константа `RESERVE[22] = ("T2019.LGB.both", …)` остаётся R12; код `t2019` её не использует для id (сверяется только модель резерва). Тест `test_gl3v_t2019_hyb_res.py` (`spec.RES_SRC == t2019h.RESERVE`) остаётся верным, пока `RES_SRC` — константа R12.
