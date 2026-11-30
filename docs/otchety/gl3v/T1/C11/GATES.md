# GATES — Р7-HJ2: HAR-J h = 22, цикл C11 (альтернативная параметризация, калибровка, функция потерь), kodir, 30.11.2026

Записан до первой правки кода (карточка `CARD.md` — до регистрации и счёта). Закрыто 13 из 13 (G8 и G13 — «условие не наступило»: принятых кандидатов нет, отказ проверен).
Нарушение при работе: один вызов Bash с heredoc (`python3 - <<'EOF'` с пустым телом) при создании `__init__.py` — запрещённая форма, действия не произвёл; файл создан `touch`. Второе: запуск `zapusk start` с `--out` на имя файла превратил его в каталог, расчёт упал на записи первой таблицы до любой записи (`logs/T1-C11-dev_fail1_out_collision.log`, строка `fail` в `ZAPUSKI.csv` остаётся); повтор `T1-C11-dev2` — ok.

## G1 — карточка и 22 пары dev регистрируются ДО расчёта; неизвестный флаг без записи; тесты не пишут в боевой реестр
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_run.py; python3 -W ignore -m models_v2.gl3v.t1c11.c11_run --reg
EXPECT: зелёные; «зарегистрировано новых пар: 22»; reg-строки раньше рядов `T1c11.*`; code_sha и params_sha реестра = текущие
EVIDENCE: 12 passed; «зарегистрировано новых пар: 22», rc 0; reg 2026-11-30 16:42:23, ряды `T1c11.*.dev.h22.parquet` 16:44:06; в реестре 22 reg + 22 res (44 строки), code_sha `991b9ef7…`, params_sha `c1ad8d30…` = `decision.json` и текущие (`S.code_sha() == dec["code_sha"]`: True, card: True); `--help` rc 2, реестр не менялся

## G2 — вложения (в): мой движок на J1b = ряд C10 J1b побитно; D1 при c ≡ 1 = D0 побитно; Q1 при 0 итераций = J1b побитно; L1 при q = 1, ρ = ∞ = КЛ6b (≤ 1e-12: exp от ln); P3 при окне ∞ = D0 (≤ 1e-9); G3 при 17 группах = J1b (≤ 1e-9)
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_nest.py; dev_inputs.csv
EXPECT: зелёные; максимумы |Δ ln F| в `dev_inputs.csv` (столбцы nest_*) равны 0.0 (J1b_vs_c10, D1_off_vs_D0, Q1_it0_vs_J1b), ≤ 1e-12 (L1_off_vs_KL6b), ≤ 1e-9 (P3_inf_vs_D0, G3_17_vs_J1b); допуск — `S.NEST_TOL`, до расчёта запуск отказывает при превышении
EVIDENCE: 4 passed; `dev_inputs.csv`: nest_J1b_vs_c10 0.0, D1_off_vs_D0 0.0, Q1_it0_vs_J1b 0.0, L1_off_vs_KL6b 0.0, P3_inf_vs_D0 0.0, G3_17_vs_J1b 0.0

## G3 — известные ответы: QLIKE-IRLS на гамма-синтетике (МНК смещён на ψ(k) − ln k, IRLS нет); P3 на синтетике со сдвигом свободного члена; G3 терцильные группы; L1 шаг ≤ ρ; D1 уровень = взвешенное среднее обрезанных отношений
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_known.py
EXPECT: зелёные
EVIDENCE: 8 passed (мутанты: знак z, МНК вместо IRLS, первые пары вместо последних в P3, шаг без предела)

## G4 — PIT и мутанты: окно с днём d+1 (L1, D1, Q1), панель full при scope dev, год Y в обучении, квантиль из будущего, группы G3 по данным теста; возмущение данных после d не меняет прогнозы ≤ d
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_pit.py
EXPECT: зелёные, мутанты ловятся
EVIDENCE: 15 passed (7 рядов × возмущение с 2019 г.; мутанты «год Y в обучении» для D1, P3, G3; «окно d+1» и «квантиль из будущего» в L1; «панель full при scope dev»; правила closed/diss по датам)

## G5 — контроли CL, CM, CU, абляции и правило принятия: каждое условие в одиночку отклоняет; p перестановок с «+1»; один лаг вместо 20 ловится
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_ctrl.py
EXPECT: зелёные
EVIDENCE: 9 passed (мутанты «снят CL», «снят CM», «снят perm_ok», «снята абляция», «абляция D1 по одной диагностике»; граница k = 1 / k = 2)

## G6 — dev: D1, P3, Q1, L1, диагностики D0 и JL, контроли, G3 (6 КЛ); decision.json, dev_*.csv; результаты пар в реестре
CHECK: python3 -W ignore -m models_v2.gl3v.common.zapusk start --task T1-C11-dev2 … -- python3 -W ignore -m models_v2.gl3v.t1c11.c11_run --dev
EXPECT: rc 0; таблицы и decision.json; res-строки всех 22 dev-пар
EVIDENCE: `ZAPUSKI.csv` T1-C11-dev2: ok, rc 0 (7 с: 16:43:59 → 16:44:06); «выбран: None | принятые: [] | G3 прошла (42): False | заменяет J1b: False»; 11 `dev_*.csv`, `decision.json`, 13 рядов `T1c11.*.dev.h22.parquet`; res-строк 22

## G7 — КЛ выбирается только на dev; full читает КЛ из decision.json (мутант «КЛ по full» ловится)
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_run.py -k kl
EXPECT: зелёные
EVIDENCE: 2 passed (`test_kl_selection_refuses_full_window_series`; `test_todo_takes_only_accepted_candidates_and_g3_with_kl_from_decision`); у G3 выбранная КЛ — KL0 (ни одна КЛ не принята на dev)

## G8 — full только принятым; без принятых — отказ ДО регистрации; регистрация перед счётом
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_run.py tests/test_gl3v_t1c11_full.py; c11_run --full
EXPECT: зелёные (в т.ч. сквозной full на синтетике: только принятые, регистрация до счёта); `--full` без принятых — rc 1 без записи
EVIDENCE: 12 passed + 3 passed; `--full`: «full не считается: ни один кандидат не принят на dev», rc 1; число строк реестра 4758 до и после, новых файлов нет. Условие не наступило: принятых на dev нет, full не считался (G3 не прошла (42))

## G9 — отчёты C11_DEV.md, C11_FULL.md генератором: --write, --check (по снимку; sha кода — из decision.json, не из живого кода; реестр не читает; ничего не пишет), неизвестный флаг — отказ
CHECK: c11_report --write; c11_report --check; c11_report --help; python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_smoke.py tests/test_gl3v_t1c11_full.py
EXPECT: OK; rc 2 на неизвестном флаге; зелёные (подмена числа/слова/знака в таблице и отчёте ловится; в тексте генератора нет вписанных результатов и обращений к реестру)
EVIDENCE: `--write` rc 0; `--check` «OK» rc 0; `--help` «флаги: --write | --check» rc 2; smoke 3 passed, full 3 passed. `C11_FULL.md` не создан: принятых нет (проверка отчёта full — на синтетике)

## G10 — окно оценки: направление закрыто прежними циклами; источники существуют (K4-R1…R5, EW2, EW4, G1, П23); новых счётов нет
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t1c11_smoke.py -k window
EXPECT: зелёные; источники в таблице закрытых направлений
EVIDENCE: 1 passed; в `C11_DEV.md` разд. 5 — 6 направлений, источники существуют (`T1/C1/C1_DEV.md`, `T1/C2/C2_DEV.md`, `T1/S7/S7_CARD.md`, `T1/C8/C8_DEV.md`, `KAL/KAL_DEV.csv`, `T1/C8/ANALIZ.md`, `T1/S2…S4/S*_CARD.md`); рядов окна `T1c11.*` нет

## G11 — владение и размеры: файлы ≤ 200 строк; правки только в своём списке
CHECK: wc -l models_v2/gl3v/t1c11/*.py tests/test_gl3v_t1c11_*.py; git status --porcelain (свои пути)
EXPECT: ≤ 200; изменены только t1c11/, tests/test_gl3v_t1c11_*, tests/gl3v_t1c11_helpers.py, T1/C11/, data/regen/gl3v/T1/T1c11.*, дозапись REESTR.csv и ZAPUSKI.csv
EVIDENCE: максимум 161 строка (`c11_run.py`), у остальных ≤ 140; `git status`: мои новые пути — `models_v2/gl3v/t1c11/`, `tests/gl3v_t1c11_helpers.py`, 7 файлов `tests/test_gl3v_t1c11_*.py`, `docs/otchety/gl3v/T1/C11/`, дозапись `REESTR.csv`, `ZAPUSKI.csv`; ряды `T1c11.*` в игнорируемом `data/regen`; файлы T3c11 — чужой лист, не трогались

## G12 — подстановка RV ≤ 0 (Д4) названа в карточке; число на dev — 0 (замер), на full — в отчёте
CHECK: grep -n "Д4" docs/otchety/gl3v/T1/C11/CARD.md; dev_inputs.csv
EXPECT: раздел карточки; n_rv_le0 = 0 на dev
EVIDENCE: CARD.md строка 28 («Подстановка RV ≤ 0 (Д4) …»); `dev_inputs.csv`: n_rv_le0 0, n_rv_nan 0, 32426 строк, 17 бумаг, last_date 2021-12-30; на full не считалось

## G13 — плато соседей принятого кандидата (канон `otbor_statistika.md` п. 3): регистрируется и считается только при принятии; иначе «условие не наступило»
CHECK: python3 -W ignore -m models_v2.gl3v.t1c11.c11_run --plateau (если есть принятые)
EXPECT: `dev_plateau.csv` при принятии; отказ без записи без принятых
EVIDENCE: «плато не считается: ни один кандидат не принят на dev», rc 1; реестр 4758 строк до и после; `dev_plateau.csv` нет; регистрация плато в тесте `test_plateau_registered_before_calculation_and_only_for_accepted` (до расчёта, только принятым). Условие не наступило
