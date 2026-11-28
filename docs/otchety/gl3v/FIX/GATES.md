# GATES — Р4-FIX: переиздание манифестов заморозки FIX_h{1,5,22}.json (28.11.2026)

Владение: `models_v2/gl3v/common/fix_h*.py`, `docs/otchety/gl3v/FIX/*`, `tests/test_gl3v_fix_h_*.py`. Процессов 1. Запреты листа учтены (нет `.env`, `test_locked/`, `data/fwd*`, данных ≥ 2026 в выборе).

Решение владельца (дословно): «Сохранять три версии: 1. Наиболее точная корректная модель. 2. Наиболее простая модель, удовлетворяющая целевым требованиям. 3. Рекомендованная итоговая модель. Если это одна версия, не создавать дополнительные искусственные конфигурации.»

## Гейты (закрыто 8 из 9; G8 — частично, G9 — красное названо)

### G1 — старые манифесты в архиве без изменений
- CHECK: `shasum -a 256 docs/otchety/gl3v/FIX/arhiv/FIX_h*_*.json` и `git show gl3-v:docs/otchety/gl3v/FIX/FIX_h<h>.json | shasum -a 256`
- EXPECT: три файла `FIX_h1_ca652fca.json`, `FIX_h5_cb783044.json`, `FIX_h22_ca652fca.json`; sha256 равны blob-ам `gl3-v`
- EVIDENCE: закрыт. 9255070a…efe07b (h1), 8bf1c241…11e6f (h22), a0df83ee…d4f (h5); те же значения у `git show gl3-v:…`; тест `test_old_manifests_archived_unchanged` — passed

### G2 — новые манифесты записаны и проходят `--check`
- CHECK: `python3 -W ignore -m models_v2.gl3v.common.fix_h --check 1` (и 5, 22)
- EXPECT: rc 0, «ряды и числа совпали», предупреждений о коде нет
- EVIDENCE: закрыт. «заморозка h = 1 / 5 / 22: ряды и числа совпали», rc=0 ×3, предупреждений нет; коммит заморозки c16f76d857965f0a5124fc596176224c37c24e34

### G3 — три версии на модель и горизонт по (42), (49), (55)
- CHECK: `pytest tests/test_gl3v_fix_h_r4.py::test_roles_table_known_answer`
- EXPECT: h1: HAR-J FINAL+КЛ1 / S1+КЛ1 / рек. S1; XGBoost T2-FULL+КЛ2 единая (рек.); LightGBM F2f+КЛ0 единая; h5: HAR-J FINAL / K6x0 (рек.), HAR-C отдельная строка (точная), XGBoost T2-FULL.r2+КЛ4 / T2U.Kv.r2+КЛ1 (рек.), LightGBM T3-FULL+КЛ4 / US.L4+КЛ1 (рек.); h22: без изменений; у каждой модели одна рекомендованная
- EVIDENCE: закрыт. 31 passed (`test_gl3v_fix_h_r4.py` + `test_gl3v_fix_h.py`), в т. ч. `test_roles_table_known_answer`, `test_one_recommended_per_model_and_no_artificial_duplicates`; таблица — `FIX_R4.md` разд. 2

### G4 — каждая версия со ссылкой на строку решения
- CHECK: `pytest tests/test_gl3v_fix_h_r4.py::test_every_version_has_decision_reference`
- EXPECT: у версии поле `r4.decision` непусто (ссылка на строку `NI_FIX.csv` / `S_DEV.md` / `S_FULL.md` и номер толкования); у новых версий статус «ждёт проверки (Р4-V)»
- EVIDENCE: закрыт. passed

### G5 — новые id `T1S.S1` (h1) и `US.L4` (h5): числа = отчётам команд
- CHECK: `pytest tests/test_gl3v_fix_h_r4.py::test_new_ids_numbers_equal_team_reports`
- EXPECT: М17 full 0.3733 / 0.6328; М17 dev 0.2844 / 0.3742 (4 знака)
- EVIDENCE: закрыт. passed; манифест: S1 dev 0.2844 full 0.3733, US.L4 dev 0.3742 full 0.6328

### G6 — мутант «рекомендованная взята без решения (42)»
- CHECK: `pytest tests/test_gl3v_fix_h_r4.py::test_mutation_recommended_without_decision_is_refused`
- EXPECT: сборка отказывает, если рекомендованная простая версия не имеет принятой строки; XGBoost h1 с T2H.Kv рекомендованной отвергается; при подмене `accepted_42` на «всегда да» отказа нет (мутант виден)
- EVIDENCE: закрыт. passed

### G7 — разбор предупреждения `fix_h --check 5` (t3c5/fix.py, report.py) и t1c5/fix_ready.py
- CHECK: `pytest tests/test_gl3v_fix_h_r4.py::test_warned_modules_do_not_build_series` + `FIX/FIX_R4.md` разд. 4
- EXPECT: правки не пишут рядов, модули расчёта рядов побитно прежние, ряды в манифесте совпали; вывод в `FIX_R4.md`
- EVIDENCE: закрыт. из замыкания кода отличаются ровно три файла (t3c5/fix.py, t3c5/report.py, t1c5/fix_ready.py), все — генераторы `.md`; fit.py, run.py и прочие побитно прежние; passed

### G8 — сводка и покрытие
- CHECK: `svod.build --write`, затем `--check`, `--check-known`; `cov.build --check`
- EXPECT: rc 0; если `cov` красный из-за манифестов — доклад
- EVIDENCE: svod закрыт («записан …/SVOD.md»; «сверка ок»; «известный ответ ок; мутантов поймано 26 из 26»). `cov.build --check`: КРАСНЫЙ — «расходятся с пересборкой (нужен --write): DISSERTATION_COVERAGE.md, TSELI_12.md, TSELI_12.csv»; `cov` не правился, доложено

### G9 — соседние проверки от манифестов
- CHECK: `t4c2.rep --check`, `t4c2.hrep --check`, `stat.ni_fix --check`, `stat.slozhnost --check`, `pytest tests -k "gl3v and (fix or svod or cov or t4c2 or t4c3 or stat or t1s or t2tab or t2019 or zapusk)"`
- EXPECT: зелёные; красное — назвать и доложить
- EVIDENCE: `t4c2.hrep --check` ok, `stat.ni_fix --check` ok; КРАСНЫЕ (причины — `FIX_R4.md` разд. 6): `t4c2.rep --check` (KeyError T3c5.U5), `stat.slozhnost --check`, тесты: 528 passed, 6 failed, 3 errors (t4c2_rep ×4, t4c2_hh ×2, stat_gen ×3 — slozhnost, tekushchie ×2). Чужие модули не правились
