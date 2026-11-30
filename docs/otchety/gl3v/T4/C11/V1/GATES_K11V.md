# GATES_K11V — лист Р7-K11V (kodir): гибрид C11, h22 направление В1 (S1 ASY½, S2 TS0-DN) и Г-пары направлений Б (h5) и В2 (h22), 30.11.2026

Рабочая копия `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v` (ветка `gl3-v`). Код — `models_v2/gl3v/t4c11v/`, тесты — `tests/test_gl3v_t4c11v_*.py`, ряды — `data/regen/gl3v/T4/T4C11V*`, `T4C11B*`. Запуск — из корня, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`, процессов ≤ 2. Выпуск FIX для сравнения на full — **R8** (живой манифест, коммит `6311809e`); R9 не заморожен.
Время — по `date` на Маке. Закрыто 11 из 11 (G1–G11); ABANDON нет.

↺ Отступление до счёта: автор кода (kodir) в этом листе пишет и тесты своего модуля (по заданию владельца листа: «целевые тесты своего модуля»); роль независимого тестировщика — V11V1 (отдельный лист), тесты автора не заменяют проверку.
↺ к2 считается генератором `perm9.perm_block` (seed бумаги = [seed, номер бумаги]); просмотр `V1/diag/v4_ctl.py` брал один поток на все бумаги — p к2 может отличаться от просмотра (0,05 на обоих). Раскрыто в `C11V1_DEV.md`.
↺ Ряд единицы C11V1 имеет к2 «справочно для ASY» при F ≡ B0 (карточка требует к2 принятой цепочки; принятой нет).

G1 — кадр dev и full h22: HS22 по формуле C8 PIN ≡ ряд HS22 единицы C9; М17 dev HS22 0,49577, M22 0,51090; сторож dev; строк без входа P5½ — печать.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c11v.kadr11 --check
EXPECT: rc 0; строка `h22 dev: строк 21097`, `М17 dev HS22 0.49577 … совпало`, `M22 0.51090 … совпало`, `HS22 ≡ единица C9`; full: строк 39488, вход P5½ у всех, кроме печатаемых
EVIDENCE: 30.11 18:30, вывод: `h22 dev: строк 21097, бумаг 17 … вход P5½ 21097 из 21097`; `HS22 ≡ единица/full C9: max |Δ ln F| 0.00e+00 совпало`; `HS22: М17 dev 0.49577 (просмотр 0.49577) совпало`; `M22: М17 dev 0.51090 (просмотр 0.51090) совпало`; `h22 full: строк 39488 … вход P5½ 39484 из 39488 (без входа 4: HS22 ≡ M22)`; `OK`

G2 — формулы S1/S2 и контролей: известные ответы (ℓ5 ≡ 0 ⇒ M22 побитно; κ₊ = κ₋ = ⅓ ⇒ HS22 до 1e-12; κ ≡ ⅓ ⇒ HS22; синтетика κ̂ ∈ [0,35; 0,45]; 2017 ≡ HS22).
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c11v_form_known.py
EXPECT: все тесты passed
EVIDENCE: 30.11 18:31, весь набор листа `78 passed in 20.21s` (в нём `test_gl3v_t4c11v_form_known.py` без падений; файл прогонялся и отдельно при написании)

G3 — мутанты V1-M1…M11 и мутанты ступеней (PIT-пул «закрыто + k», `np.roll`, κ₊ ↔ κ₋, ASYL по всей выборке, границы [0, 1], ȳ₁₀ за 2021-12-30, не PIN, N Холма, запись до отказа, `--check` пишет, code_sha по замыканию) ловятся тестами; мутант 1 — на реальных кадрах dev и full.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c11v_mut.py tests/test_gl3v_t4c11v_kadr_real.py
EXPECT: все passed
EVIDENCE: 30.11 18:31, `78 passed in 20.21s` (набор листа, включая `test_gl3v_t4c11v_mut.py`, `test_gl3v_t4c11v_kadr_real.py`, `test_gl3v_t4c11v_rep.py` с мутантами отчётов и full)

G4 — регистрация до счёта: dry-run печатает 14 строк (V1 — 12, `T4C11B.G` h5, `T4C11V2H22.G` h22), все отказы до первой записи; `--write` пишет их; повтор отказывает.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c11v.reg11 --dry-run; затем --write; затем повтор --write
EXPECT: dry-run rc 0, ничего не записано; --write rc 0, +14 строк `reg`; повтор — отказ (rc ≠ 0), строк не прибавилось
EVIDENCE: 30.11 18:29:02 dry-run: `пар: 14 {'V1': 12, 'B': 1, 'V2': 1} code_sha 1f415e71a910 params_sha {'V1': '628624e260f8', 'B': '042fa95d584f', 'V2': 'e9cbd712be1c'}`; --write: те же 14 пар, `grep -c "^reg,T4C11" REESTR.csv` = 14; повтор (18:30:42) — `Refusal: в реестре уже есть результаты … регистрация после счёта не допускается`, rc 1, строк `reg,T4C11` по-прежнему 14

G5 — счёт dev V1: сторож регистрации (sha), ступени S1 → S2 → B0, к1, к2 (99), ряд единицы `T4C11V1H22.unit_h22_O.pkl`, результаты в реестр; повторный счёт отказан.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c11v.run11 --dry-run; затем run11; затем run11 --check
EXPECT: rc 0; F названа; `check: ок`
EVIDENCE: 30.11 18:29:07–18:29:10 (3,5 с): dry-run `h22: пар 14 зарегистрировано, sha сходятся; кадр 21097 строк, бумаг 17`, `dry-run: ок`; счёт `h22: F = B0, к2 (ASY, справочно): 99 перестановок`, `записан; F = B0, М17 dev 0.495766, B0 0.495766`, `результатов в реестр: 11`; `run11 --check`: `h22: ок`, `check: ок` (повторно 18:31); повторный запуск run11 — rc 1 (отказ)

G6 — отчёт dev `C11V1_DEV.md` и CSV генератором; `--check` ничего не пишет и совпадает; sha кода и карточек — из записи регистрации (№ 230 а); N Холма — по строкам `T4C11V1*` (№ 178).
CHECK: python3 -W ignore -m models_v2.gl3v.t4c11v.rep11 --write dev; затем --check dev
EXPECT: `ok (записано)`; `ok (только проверка)`
EVIDENCE: 30.11 18:30: `ok (записано)`; `ok (только проверка)`; в отчёте `code_sha 1f415e71a910, params_sha 628624e260f8 (из записи регистрации)`, `N Холма В1 = 10`; тесты `test_dev_report_is_generated_checked_read_only_and_n_is_own`, `test_report_independent_of_registry_tail_and_later_writes`

G7 — full только принятого: при F ≡ B0 — отказ `NotAccepted`, full-ряда нет; при принятии — регистрация `reg full`, счёт, dev-часть побитно, DM против точных (FIX R8) с Холмом m = 9, `C11V1_FULL.md`.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c11v.full11 --dry-run
EXPECT: по результату G5 — либо отказ «на dev ничего не принято», либо dry-run ок
EVIDENCE: 30.11 18:30: `ОТКАЗ: на dev ничего не принято: full не считается, F ≡ B0 (HS22)` rc 1; `full11 reg` — тот же отказ, в реестре 0 строк `T4C11V1H22.F.full`; `rep11 --write full`/`--check full` — `ok`, `C11V1_FULL.md` фиксирует «F ≡ B0, full ступеней не считался»; ветка принятия проверена тестами `test_full_registered_before_calc_dev_part_bitwise_and_no_overwrite`, `test_mutation_full_dev_part_differs_is_refused`, `test_mutation_full_code_changed_after_registration_is_refused` (синтетика, tmp-реестр)

G8 — Г-пара Б (`T4C11B.G`, h5) и инструмент «линза шоковых дат»: `lens --write` → `LENS_h5.csv` (новый файл), `--check` читает и сверяет; отчёт `C11B_G.md`.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c11v.lens --write; затем --check; python3 -W ignore -m models_v2.gl3v.t4c11v.repg11 --write; затем --check
EXPECT: rc 0; числа линзы совпадают с просмотром ARH11_B 1.3–1.4 (F5c к P5½ шоковые 1 % дат: dev −4,60 %, full −3,15 %; ×1,10 → 0,6013)
EVIDENCE: 30.11 18:26–18:31: `lens --write` `записан`; `lens check: ок`; `LENS_h5.csv`: `lens,dev,F5c,shock_dates,12,-4.595304989`, `lens,full,F5c,shock_dates,23,-3.154296028`, `sens,full,P5,k=1.1,65,0.6012935665`; `repg11 --write`/`--check` `ok`; `C11B_G.md` создан

G9 — Г-пара В2 (`T4C11V2H22.G`) и отчёт `C11V2_G.md`: sha 10 скриптов и 10 выходов `diag/out` сверяются с записью реестра по id.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c11v.repg11 --check
EXPECT: `ok`; подмена числа в выходе меняет sha (тест)
EVIDENCE: 30.11 18:31: `ok (только проверка)` (обе группы, B и V2); тест `test_repg_v2_number_substituted_in_output_is_caught_by_params_sha` (подмена одного символа в `d4_hyp.txt` → `Drift`), `test_repg_mutation_script_changed_after_registration_is_refused`; `C11V2_G.md` создан

G10 — тесты листа целиком, без записи в боевой реестр.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c11v_*.py
EXPECT: все passed
EVIDENCE: 30.11 18:31: `78 passed in 20.21s`; после тестов `grep -c "^reg,T4C11" REESTR.csv` = 14 (боевой реестр тестами не писался: заглушка `no_real_registry_writes`)

G11 — запреты: нет чтения `.env`, `test_locked/`, `data/fwd*`, `data/dre_fwd/`, дат ≥ 2026-03-02; нет heredoc/`sed -i`/`python3 -c` в листе; файлы кода ≤ 500 строк; модуль не называется `steps.py`.
CHECK: grep -nE "test_locked|dre_fwd|data/fwd|\.env\b" models_v2/gl3v/t4c11v/*.py; wc -l models_v2/gl3v/t4c11v/*.py
EXPECT: только строки-сторожа; все файлы ≤ 500 строк
EVIDENCE: 30.11 18:31: grep — 0 совпадений; наибольший файл `lens.py` 203 строки, `full11.py` 222, всего 1808 строк в 13 файлах; кадр full: даты ≤ 2025-12-30, tp ≤ 2026-01-29 (< 2026-03-02); `steps.py` нет
