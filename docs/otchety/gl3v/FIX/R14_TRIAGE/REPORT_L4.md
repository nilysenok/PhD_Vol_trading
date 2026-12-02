# Лист Л4 — ПЕРЕДАЧА (не готово): G2 не закрыт; закрыто 3 из 4 (записано дирижёром из ответа агента), 02.12.2026

Незакрыто: **G2** (широкий прогон r14*/r13k_harj/r13_otd/svod*/tab3*/pres*) — повис: `import matplotlib` не возвращается. Причина установлена дирижёром (02.12 15:3x): на машине висит системная проверка подписи кода — `codesign -dv` висит на любом файле, включая `/bin/ls` (стек: `SecStaticCodeCheckValidityWithErrors` → `xpc_connection_send_message_with_reply_sync`); загрузка `matplotlib/_c_internal_utils…so` стоит в `dyld` → `fcntl`. Это не дефект кода и не тестов. Нужен перезапуск служб `amfid`/`syspolicyd`/`trustd` (пароль администратора) или перезагрузка.

## Причины трёх красных svod10 — закрепление раскладки до (142), дефекта материалов нет
SVOD, таблицы главы 3 и слайды дают одинаковые 14 клеток: HAR-J h1 и h5 — основная строка точная в обеих ячейках, рядом «HAR-J (простая)»; на h22 этой строки нет; COVERAGE — 12 клеток, статус цели по рекомендованной версии.
1. `test_every_material_gives_the_same_number_and_version_for_each_cell` ждал 12 клеток везде → ожидание из манифеста FIX (`oracle142`), точная сверка набора ключей (COVERAGE 12, остальные 14).
2. `test_cross_material_comparison_catches_one_material_with_other_version` → `compare142`, смысл прежний (ровно одна клетка, PRES XGBoost h5).
3. `test_svod_table_status_column_is_the_coverage_status` (`KeyError ('HAR-J (простая)', 1)`) → у основной HAR-J h1/h5 статус «—» с отсылкой на строку «простая», статус покрытия — в строке «простая»; остальные строки = COVERAGE; 14 строк.
Добавлены `test_oracle142_has_simple_rows_only_where_recommended_differs_from_exact`, `test_cross_material_comparison_catches_old_layout_in_one_material` (мутант: слайды в прежней раскладке).

## Проверено
- G1: `tests/test_gl3v_svod10*.py` — 27 passed (до правки 3 failed, 22 passed).
- G3: мутанты статуса (scratchpad `test_mut_l4.py`): честный проходит, три мутанта ловятся (статус «простая» h1 подменён; основной HAR-J h5 «да»; статус XGBoost испорчен); два мутанта клеток — внутри тестов.
- G4: `git diff --stat 4676b21a9 -- models_v2 scripts docs/otchety/gl3v/GL2/scripts` пуст.
- G2 частично: `test_gl3v_r14_k1p.py` 4 passed, `test_gl3v_r14_k1u.py` 9 passed; остальное не прогнано.

## Отступления
Гейты — `docs/otchety/gl3v/FIX/R14_TRIAGE/GATES_L4.md` (корневой `GATES_L4.md` — старый, другой лист).
