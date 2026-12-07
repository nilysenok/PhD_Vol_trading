# В28-H1T19 — починка пути `--t19` lgbm_nh1 (07.12.2026)

Причина: `gate.py:112` (`sp = env.spec()`) вызывает метод, которого нет у `EnvT19` (`env.py`); у `Env` и у подделки `Fake` в тестах он был. Автор проверял путь только на `Fake`.
Правка: `EnvT19.spec()` → `pipe.spec_full()` (та же спецификация, по которой `h1.prepare` строит матрицу). `--full`, `--dev`, виды, ряды не менялись.

Тесты (дописаны в `tests/test_gl3v_lgbm_nh1.py`), оба падали до правки (AttributeError / «у EnvT19 нет ['spec']»), после — passed:
- `test_t19_real_env_class_runs_whole_path` — `gate.t19` на настоящем `EnvT19` (подделаны только чтение файлов, `h1.prepare`, `support.read_t19`, размер HP);
- `test_env_contract_every_env_call_in_gate_exists_on_real_classes` — по AST все `env.<имя>` в `_full`/`_t19` есть у `Env` / `EnvT19`.
Прочие вызовы пути `--t19`: `h1.prepare`, `support.read_t19`, `cut.*`, `tguard.*`, `t19score.*`, `eng.make_split`, `steps.run` — чужие/общие классы, вызываются настоящими; на настоящих данных проверены сухим прогоном (ниже); подделаны в тесте только чтение файлов.

Сухой прогон на настоящих данных (до оценки 2019, без замка и записи; скрипт в каталоге сессии): пар 23841, строк 2019 года 4284 = N_TEST, опора с PIT-проверкой ок, `check_train` ок (макс. t⁺ обучения 2017-12-29), для P, O, PO: ES и тест имеют опору, шаг 2018 — тоже. Сама оценка (обучение, `loss_rows`, `m17`) на настоящих данных не прогонялась: она печатает число 2019.

dev-equal P: max|Δ ln F| = 0.0. sha256 результата ворот и ряда — до и после совпали (csv 708f1d4c…, md 3f9e0a08…, series e7f9283b…, json 437b4fb0…).
Замки: лежат `H1-N.OBA.{P,PO}.T19.GATE_LOCK` и `.GATE_ABORT.txt` (AttributeError) в `data/regen/gl3v_lgbm/nh/h1/`; результата, `docs/.../H1-N.OBA.*.T19/` и `OPENINGS.jsonl` нет.
Новый sha замыкания: `1228749abc62fd9e5aef03b6fe56a992a2464a0f82e5346e8ec9db560486e9eb` (был ac47beb6…).
