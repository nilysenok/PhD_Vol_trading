# GATES — W3 команда L (онлайн-распознавание смены режима, BOCPD в памяти C-K), исследователь-разработчик, 16.11.2026 03:21–03:35 по `date`

`<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w3/l`. До «зарегистрировано» потерь, QLIKE, λ, G на реальных целях t⁺ D_M нет; в `data/regen/harj_struct/W3/L/` ничего не пишется. Реальная RV использовалась только во вложении G7 (воспроизведение сохранённого `rck.parquet`). Гиперпараметры BOCPD — по входам c, p до 2018-01-03 (не цели).

## Стадия А — карточка и манифест

## G1 — карточка записана, ≤ 130 строк
CHECK: `wc -l docs/otchety/harj_struct/W3/L/CARD.md`
EXPECT: ≤ 130
EVIDENCE: `72` (03:33)

## G2 — адресная проверка новизны: пути J, TA, X1/NTP, X3, CLD/H6, ZB/ZE, Калман E5, W1-E, W2-I
CHECK: `grep -c "wj_walk.py\|ta_core.py\|de_e1_state.py\|v4_ntp_state.py\|de_e3_core.py\|v4_cld_brk.py\|v4_h_feat.py\|x1_z_fit.py\|x1_ze_walk.py\|v4_e_kalman.py" docs/otchety/harj_struct/W3/L/CARD.md`
EXPECT: ≥ 7 (строк с путями)
EVIDENCE: `7` (03:33)

## G3 — манифест: 4 строки, роли main, abl (`kind` = `retrain`), ctrl, ctrl; `card_sha256` = sha CARD.md; сухой прогон регистрации
CHECK: `shasum -a 256 docs/otchety/harj_struct/W3/L/CARD.md`; `python3 -W ignore -m models_v2.s18.w1_reg --wave W3 --dry-run L`
EXPECT: sha = `card_sha256` REG.json; `N 1005, N_wide 3715`, `строк 4`, `боевые файлы не тронуты: True -> ok`, rc 0
EVIDENCE: `c4d05b58e8a6f540425a61699a32aa21a8bdf98195f53254e8409c93ab574d31` = REG.json; `сухой прогон L: строк 4; n_base 981, n_wide_base 3667 -> N 1005, N_wide 3715` / `10 отказов до записи, регистрация на копии, check, подмены; боевые файлы не тронуты: True -> ok`, rc 0 (03:34)

## G4 — до регистрации нет выходов команды L
CHECK: `ls data/regen/harj_struct/W3`
EXPECT: каталога нет
EVIDENCE: `ls: data/regen/harj_struct/W3: No such file or directory` (03:35, после всех проверок стадии В)

## Стадия В — реализация и проверки до счёта (`models_v2/s18/wl_bocpd.py`, `wl_walk.py`, `wl_chk.py`)

## G5 — входы: даты D_M = sha пакета, окно M = rck; апостериор нормирован, масса на R_MAX пренебрежима; гиперпараметры до 2018; средняя скорость L1a = L1 до 2018 (≤ 2 %); z конечен на d D_M
CHECK: `python3 -W ignore -m models_v2.s18.wl_chk --inputs`
EXPECT: `inputs: … True`, `ok`, rc 0
EVIDENCE: c — H 1/10, v0 0,6478, |ΣP − 1| ≤ 1,6e-15, масса на R_MAX ≤ 3,7e-92, скорость до 2018 post 0,1722 / const 0,1746 (+1,39 %); p — H 1/5, v0 0,1488, скорость 0,2437 / 0,2451 (+0,55 %); corr(z_post, z по X_m) на d D_M 0,889 / 0,811; `inputs: даты = sha пакета, окно M = rck, гиперпараметры до 2018, z конечен: True`, rc 0 (03:34). **Отступление до регистрации:** сетка H расширена {1/22…1/252} → {1/3…1/252}: максимум свидетельства был на границе (CARD разд. 3, обе таблицы свидетельства там же).

## G6 — вложение: память X_m без изменений ⇒ проход = rck.parquet побитно; апостериор := P̄ ⇒ L1a побитно, := argmax ⇒ L1b побитно; признаки отличаются только c_m, p_m, Data — только zc, zp
CHECK: `python3 -W ignore -m models_v2.s18.wl_chk --nest`
EXPECT: все `True`, rc 0
EVIDENCE: `nest c/p: апостериор := P̄ ⇒ const побитно: True; … argmax ⇒ map побитно: True`; `nest: память X_m без изменений ⇒ проход = rck.parquet побитно: True`; `признаки отличаются только c_m, p_m; Data — только zc, zp: True` (03:35, в составе `--all`)

## G7 — PIT памяти: порча c, p после d0 (3 даты) не меняет память ≤ d0 в 4 режимах, H, v0, P̄; мутанты «сглаживание на шаг», «v0 по всей выборке», «P̄ по всей выборке» пойманы; сдвиг L1c без переноса (известный ответ), мутант с переносом отличим
CHECK: `python3 -W ignore -m models_v2.s18.wl_chk --pit-feat`
EXPECT: все `True`, rc 0
EVIDENCE: 2019-01-03, 2022-06-01, 2025-01-03 — `True`; три мутанта — `пойман: True`; `сдвиг L1c без переноса (известный ответ): True; мутант «сдвиг с переносом» отличим: True` (03:35)

## G8 — PIT прохода на синтетической цели: порча целей t⁺ > D не меняет месяц (L1, L1c × 3 месяца); мутант «закрыто + 1» пойман; путь — боевой `r_walk.fit_month`
CHECK: `python3 -W ignore -m models_v2.s18.wl_chk --pit-walk`
EXPECT: все `True`, rc 0
EVIDENCE: 2020-08-03, 2020-09-01, 2020-10-01 × W3-L1, W3-L1c — `True`; `мутант «закрыто + 1» пойман: True`; `путь — боевой r_walk.fit_month (14 вызовов), подмены сняты: True` (03:35)

## G9 — известный ответ (синтетика, σ 1, 100 повторов, H 1/10): после ступени и после всплеска L1 ближе к истинному уровню, чем L1a, на j = 5, 10; r̂ следует за ступенью (j = 0 → 1, j = 10 ∈ [8; 12]); на шуме СКО L1 ≤ 1,5·L1a и < L1b; фильтр прямой
CHECK: `python3 -W ignore -m models_v2.s18.wl_chk --known`
EXPECT: `ok`, числа печатаются, rc 0
EVIDENCE: ступень j = 5 / 10: post −0,584 / −0,407, const −1,382 / −1,001; медиана r̂ [1 2 3 6 11]; всплеск j = 5 / 10: post 0,107 / −0,021, const 0,242 / 0,078; шум СКО post 0,332, const 0,260, map 0,595; `фильтр прямой … True` (03:35)

## G10 — `--run` до регистрации отказывает до записи, без каталога выходов; CLI без аргументов — отказ; проверки только читают (sha складов, контролей, файла ключей и реестра до/после)
CHECK: `python3 -W ignore -m models_v2.s18.wl_chk --code`
EXPECT: `code: … True …`, `archive: … True`, rc 0
EVIDENCE: `code: guard (W3, реестр) до записи: True; CLI без аргументов — отказ (rc 1): True; --run незарегистрированного W3-L1 — отказ без каталога выходов: True; выходы L (0) — только зарегистрированные id: True`; `archive: … (11 файлов) … True` (03:35)

## G11 — изоляция команды L
CHECK: `python3 -W ignore -m models_v2.s18.w1_guard --wave W3 --team L`
EXPECT: `team L: ok`, rc 0
EVIDENCE: `team L: ok`, rc 0 (03:35; первый запуск 03:31 — 5 нарушений: литералы имён файла ключей и реестра, `np.roll` в мутанте; исправлено — пути через `w1_reg`, мутант через `concatenate`)

## G12 — все проверки одной командой через очередь
CHECK: `python3 -W ignore -m models_v2.s18.w1_queue run --wave W3 --team L --threads 1 -- python3 -W ignore -m models_v2.s18.wl_chk --all`
EXPECT: `wl_chk --inputs --nest --pit-feat --pit-walk --known --code: ok`, rc 0
EVIDENCE: `… : ok`, rc 0, 70 с CPU (03:35; вывод — `<sp>/chk_all.txt`)

## Стадии Г–Д — после «зарегистрировано» (03:46, координатор; `w1_reg --wave W3 --check L` — `ok: N 1005 / N_wide 3715; файлов в выходах: 0`, rc 0, 03:47)
## G13 — 4 ряда посчитаны, d, t_plus, rv = rck побитно, F > 0
CHECK: `OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.s18.wl_walk --run <id>` (× 4; без очереди по разрешению координатора: < 2 мин CPU, 1 поток)
EXPECT: 4 × «записано 2198 строк» (запись только после `check_frame`)
EVIDENCE: W3-L1 10 с, W3-L1a 10 с, W3-L1b 9 с, W3-L1c 9 с — `записано 2198 строк` (03:47); sha `310e09d1…`, `ecb7873e…`, `e8db2ad3…`, `38c31c48…`

## G14 — предварительная строка единым оценщиком
CHECK: `python3 -W ignore -m models_v2.s18.w1_eval --wave W3 --team L`; `… --wave W3 --check L`
EXPECT: таблицы `W3/L/EVAL_*.csv` записаны; `--check` ok
EVIDENCE: `W3 L: таблицы записаны (6), статус «посчитано, предварительно»`, rc 0; `L: N 1005 / 3715; H-L1 Δ +0.0608 %, p Холма N 1 …; H-L2 Δ +0.1309 % …` / `W3 eval --check: ok`, rc 0 (03:48); `w1_guard --wave W3 --team L` — `team L: ok` (03:49)
