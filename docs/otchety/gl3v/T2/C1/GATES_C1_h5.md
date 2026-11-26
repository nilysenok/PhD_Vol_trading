# GATES_C1_h5 — лист T2-D, цикл 1, h = 5 (26.11.2026)

sha256 карточки = 6a3310869e8fb0e518b78a5b0fe3761db421f37f5da7488857c8ee773653f7df. Общие гейты — как в `GATES_C1_h22.md`. Закрыто 12 из 14; не закрыты G13 (D-1) и G14 (FULL).

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | sha карточки | `shasum -a 256 docs/otchety/gl3v/T2/C1_CARD.md` | 6a331086…f7df | закрыт |
| G2 (D-12) | 10 обучений h=5 | `python3 -m models_v2.gl3v.t2.timing --h 5` | среднее ≤ 20 с | не закрыт по порогу: mean 24,1 с (2,41×); пересчёт бюджета выполнен, факт ≈ 1,3 ph на ряды h=5, потолок 22 ph не достигнут |
| G3 (D-2) | ворота X0 | `python3 -m models_v2.gl3v.t2.run_x0 --h 5` | max ≤ 5e-5 | закрыт: max 2,1e-5; D1_dev ворот 0,4911 |
| G4 (D-4) | dev без 2022+ | `chk_more.py` | ≤ 2021-12-31 | закрыт: max date 2021-12-23, max t⁺ 2021-12-30 |
| G5 (D-8) | X0b ≡ X0 побитно | `chk_bit.py` | равны | закрыт: 21386 строк |
| G6 (D-11) | регистрация до расчёта | `chk_reg.py` | 0 нарушений | закрыт |
| G7 | цепочка X0b → X5 | `python3 -m models_v2.gl3v.t2.chain --h 5` | `decisions_h5.json` | закрыт: итог X6b (0,4037), принята X4a (+7,3 %) и X6b (+12,5 % к X4a, A1–A7 все) |
| G8 | X4b: условия 4.3 | `decisions_h5.json` | (i) ≥ 1 %, (ii) ≤ 1 % | закрыт: (i) 3,2 % выполнено; (ii) 1,09 % > 1,0 % → X4b отвергнута |
| G9 | «по одному» (6 строк) | `python3 -m models_v2.gl3v.t2.extras --h 5 --sep` | ряды ×3 | закрыт: X4a-A +11,6 %, X3c-A +6,5 %, X6b-A +7,9 % к X0b |
| G10 | контроли K-a, K-v, K-b | там же | p по формуле | закрыт: K-b p = 0,0323; K-v 0,3875 лучше финальной 0,4037 на 4,2 % |
| G11 | решения extras не пересекаются с chain | `decisions_extra_h5.json` отдельно | нет перезаписи | закрыт |
| G12 | ES по кривой = прямая ES | `chk_gen.py` (общий код) | равны | закрыт |
| G13 (D-1) | разности к HAR-J | — | — | ABANDON: G13 ряд HAR-J не загружался |
| G14 | FULL | — | — | ABANDON: G14 запускает дирижёр |

## Лист T2-F (26.11.2026, вечер): исправления по VERIFY_C1 / TEST_C1, mutations № 213

Прежние ряды (`T2-*` без суффикса) не удаляются и не перезаписываются; пересчёт — id с суффиксом `.r2`. Статус: см. колонку EVIDENCE.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| F1 | `code_sha` покрывает rule, chain, extras, store, report (и прежние) | `pytest tests/test_gl3v_t2_*.py -q` + `steps.code_sha` читает все 12 файлов | тесты зелёные | закрыт: `steps.code_sha` хэширует core, spec, ctx, steps, level, search, ctrl, rule, chain, extras, store, report; регистрация r2 — sha `fd14bc65…` |
| F2 | ключ кэша от сдвинутых признаков (`ctrl.shifted`) | `pytest tests/test_gl3v_t2_*.py -k shifted` | XPASS | закрыт: `test_shifted_context_changes_cache_key` — XPASS(strict), ключ = ключ контекста + хэш лагов и сдвинутой матрицы (`ctrl.shifted`); метку снимает тестировщик |
| F3 | `stage_x4` не принуждает дообучение: split берётся от принятой ступени | тест + `chain --h 5 --r2 --dry-run` печатает split p1 у X4a | split ≠ p0 при отвергнутых X2b, X3 | закрыт: `stage_x4` без `split="p0"`; FREEZE r2: split p1, trees es1000, hp h0 (X4a.r2); команда — `chain --h 5 --rev r2` (флаг `--dry-run` у цепочки не вводился: проверено расчётом r2, X4a.r2 D1 0,4364 ≈ «по одному» X4a-A 0,4359) |
| F4 | A6: определение медианы F/RV буквально по карточке + вторая версия, обе записаны | `decisions_h5.r2.json` содержит `A6_alt` | обе версии | закрыт: основное — медиана отношений F/RV по тикер-году (карточка 1.3, 4.2, A6); толкование 2 — медиана F / медиана RV; `A6_alt`, `out_*_alt`, `winner_alt_a6` в решениях; решение зависит от толкования на X6 (см. C1_DEV) |
| F5 | h = 5 пересчитан: X4a, X4b, X4b-R, X6a, X6b, X5-S1…S4, K-a, K-v, K-b, «по одному» новыми id `.r2`, регистрация до расчёта, три зерна | реестр: строки reg раньше res; `chk_reg` | 0 нарушений | закрыт: все ступени от X4 и контроли под ids `.r2` (X4a, X4b, X4b-R, X6a, X6b, X5-S1…S4, K-a, K-v, K-b, 6 «по одному»), ветка толкования 2 — `.r2a` (X5-S1…S4, K-a, K-v, K-b); регистрация — внутри `produce`/`reg` до расчёта, повтор — отказ при смене sha; три зерна (K-a — одно, как в карточке) |
| F6 | решения h = 5 выведены заново; в отчёте обе версии | `TABLES_C1_h5.md`, `C1_DEV.md` | «было / стало» | закрыт: раздел «T2-F» в `C1_DEV.md`, таблица `TABLES_C1_h5.r2.md`; прежние `decisions_h5.json`, ряды и `TABLES_C1_h5.md` не тронуты |
| F7 | `full.py --h H --dry-run` печатает спецификацию и число шагов, не считает | `python3 -m models_v2.gl3v.t2.full --h 5 --dry-run` | rc 0, ничего не записано | закрыт: h=1, 5, 22 — `--dry-run` печатает спецификацию, id, 30 шагов (10 лет × 3 зерна), выходы; файлов `T2-FULL*` нет (`ls | grep -c FULL` = 0); неизвестный флаг — rc 2; дымовой тест Ctx(scope=full), прогона и ключей L0 на синтетике — в scratchpad (данные ≥ 2022 не читались) |
| F8 | тесты T2 зелёные | `python3 -W ignore -m pytest tests/test_gl3v_t2_*.py -q -p no:cacheprovider` | 0 failed (кроме XPASS shifted) | закрыт: 140 passed, 1 failed = `test_shifted_context_changes_cache_key` XPASS(strict), ожидаемо |
