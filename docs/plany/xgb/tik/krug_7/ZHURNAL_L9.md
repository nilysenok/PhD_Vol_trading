# ZHURNAL_L9 — круг 7, лист Л9 (починка `st22_otchet` после отказа 05.12.2026 20:04)

Гейты: `GATES_L9.md`. Боевые `--otkryt`, `--peresobrat`, `--check --krug 7` не запускались; числа full и 2019 не читались и не печатались. sha256 `POPYTKI.csv` и `PROSMOTRY.csv` до и после совпали (8c27f3a9…bae7bf, ce492059…ffc8c).

## Причины
1. **Отказ после записи.** `st22_report.py:build7` (проверка «остатки Т2в не готовы», строка 126 до правки) вызывается из `otchet_run.otkryt` ПОСЛЕ `P.register` (запись попыток) и из `otchet_run.peresobrat` ПОСЛЕ записи PROSMOTRY.csv; `st22_otchet.new_svodka` писал просмотры до `build7`. Проверка готовности пары нигде не стояла до записи. Починка без правки `otchet_run.py`: `st22_otchet.precheck_recorded` — тот же предикат (`st22_stages.unready_pairs`) по всем записанным парам круга ≤ N и по планируемым; вызывается (а) в `make_register` перед записью, (б) в `run_krug` перед `otchet_run.main` для `--peresobrat`, (в) в `new_svodka` перед записью просмотров.
2. **Слой st16 и T2v.** `build7` требовал `S.ostatki_ready(ступень)` для любой пары с T2v, а у слоёв st16 форма хранится готовым столбцом `f_T2v` (остатков валидации нет). Теперь готовность пары = `st22_stages.unready_pairs`: слой — наличие `f_<форма>` в ячейках (`forms_of`), прочие — T2v только при полных остатках.

## Красное до правки (6 из 6 новых тестов упали)
`FAILED …st22_otkaz.py::` `test_peresobrat_refuses_unready_recorded_pair_before_any_write`, `test_otkryt_refuses_unready_recorded_pair_before_any_write`, `test_svodka_write_refuses_unready_recorded_pair_before_any_write`, `test_layered_t2v_is_ready_by_column_and_opens`, `test_layered_default_forms_include_t2v_and_recorded_pair_rebuilds_without_new_attempts`, `test_layered_pair_without_column_stays_unready_and_refuses_before_writes` — `6 failed in 5.90s`. После правки: `7 passed` (седьмой — сверка IRAO, ниже).

## Проверки на боевых ячейках (только чтение, без full)
- `scratchpad/dev_t2v.py`: M17 dev (T19p/T19s/T19sp и справки `_0`, T2v, h22), прочитанный обёрткой, = `OCENKA_dev_L2.csv`: max |Δ| 1,1·10⁻¹⁶, расхождений 0 (T19s: 0,533640359307).
- `scratchpad/ready_all.py` (схемы и маркеры; прогнозы не читаются): 242 пары круга 7 — не готовых 0; `ready7` у всех 22 ступеней = нужно.

## Отступление: сверка IRAO (T12_18gp12_d)
До правки обёртка открывала бы её только на h5 и h22 и включила бы в выбор круга 7. Теперь `st22_stages.SVERKA = {"T12_18gp12_d": (1, 5, 22)}`: три горизонта, справка (`is_ref`), в выбор не входит; строки h1 в STUPENI.csv — числа без правила круга 7 (отношение к HAR-J, планка пустые, допуск «нет», причина «h1: вне правила круга 7»). Тест `test_sverka_irao_opens_h1_and_stays_out_of_the_choice`. На боевых ячейках: `hs_of` = (1, 5, 22), `ready7` = 459/459, `is_ref` = True.

## Повторные просмотры и пересборка
`make_register`: пара, уже есть в POPYTKI.csv, — строка «повторный просмотр» в PROSMOTRY.csv, не попытка (тест: повторный `--otkryt` тех же пар не меняет POPYTKI.csv). `--peresobrat`: новых попыток нет (тест: POPYTKI.csv побайтно тот же), файлы круга строятся по записанным парам.

## Не сделано / красное
Полный прогон: 1 failed, 1067 passed. Красный: `tests/test_gl3v_xgbtik_sravn_reestr.py::test_register_all_knows_every_pair_of_popytki_and_vybor` — `sravn_data.register_all` регистрирует только st14 (без ступеней круга 7), а боевой POPYTKI.csv теперь содержит их (242 строки). Причина — состояние боевого журнала, а не эта правка; `sravn_*` вне владения листа. Лечение: `sravn_data.register_all` вызывать `st22_otchet.st22_register_all()` (одна строка, решение дирижёра).
