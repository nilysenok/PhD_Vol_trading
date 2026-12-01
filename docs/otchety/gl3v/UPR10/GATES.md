# GATES — Р10-UPR10 (LightGBM h1, h22), 01.12.2026

Закрыто 9 из 9. Выводы команд — из запуска листа (`OMP_NUM_THREADS=2`, корень копии).

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 карточка до регистрации | `python3 -m models_v2.gl3v.upr10.run --card-check` | `карточка раньше регистрации: ok` | `карточка раньше регистрации: ok` |
| G2 регистрация до счёта, 16 пар | `python3 -m models_v2.gl3v.upr10.run --reg-check` | `зарегистрировано до счёта: ok` | `зарегистрировано до счёта: ok` (16 строк `UPR10.*` в `REESTR.csv`) |
| G3 лестницы до первого не прошедшего, три зерна | `python3 -m models_v2.gl3v.upr10.run --dec-check` | `решений 2 из 2: ok` | `решений 2 из 2: ok` |
| G4 full только у принятых | `python3 -m models_v2.gl3v.upr10.run --full-check` | `full только у принятых: ok` | `full только у принятых: ok` |
| G5 ряды принятой ступени (dev, full, среднее) | `python3 -m models_v2.gl3v.upr10.run --series-check` | `ряды принятых на диске (dev, full, среднее): ok` | `ряды принятых на диске (dev, full, среднее): ok` |
| G6 отчёт равен пересборке | `python3 -m models_v2.gl3v.upr10.report --check` | `UPR10.md совпадает с пересборкой` | `UPR10.md совпадает с пересборкой` |
| G7 базы воспроизводятся побитно | `python3 -m pytest tests/test_gl3v_upr10_nest.py -q` | все зелёные | `6 passed` |
| G8 мутанты ловятся (№ 99, одно зерно, отбор по dev-ошибке, эмбарго 1 при h22, № 228, отбор по всей выборке) | `python3 -m pytest tests/test_gl3v_upr10_pit.py tests/test_gl3v_upr10_rules.py tests/test_gl3v_upr10_report.py -q` | все зелёные | `43 passed` |
| G9 весь набор листа | `python3 -m pytest tests/test_gl3v_upr10_*.py -q` | все зелёные | `49 passed in 79.87s` |
