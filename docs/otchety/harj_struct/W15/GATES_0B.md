# GATES — W15 раздел 0b (варианты 06–10 и общая основа), arhitektor B, 19.11.2026

Задание: `docs/zadaniya/2026-11-19_w15_paket.md` (разд. 0, 0b); блок Ж-300 `docs/zadaniya/2026-11-19_harj_10_proverok_blok.md`. Гейты записаны в 16:13 по `date` до первой правки результата; CHECK заполнены после записи карт. Все команды запускаются из корня репозитория. `$S` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15b`. Прогон CHECK — 19.11.2026 16:26–16:31 MSK.

**Своя ошибка (первой строкой отчёта).** Четыре команды с запрещёнными формами: `2>&1` — дважды (листинг каталогов, проверка venv); `python3 -s -c 1` — проверка интерпретатора; `2>/dev/null` — дважды (grep по репозиторию). Все только читали, ничего не записали. Дальше использовались скрипты в scratchpad.

## G1 — 06: семь пунктов и фактический порядок операций `ws_model.final`
CHECK: `for v in 06 07 08 09 10; do awk -v s="^## $v " '$0 ~ s {f=1; next} /^## / {f=0} f && /^[1-7]\. \*\*/' docs/otchety/harj_struct/W15/KARTA_06_10.md | wc -l; done; grep -c "ws_model.py:29\|wk_walk.py:121-122\|ws_model.py:21-24" docs/otchety/harj_struct/W15/KARTA_06_10.md`
EXPECT: 7 пунктов у каждого варианта (у 06 — тоже); ≥ 3 строк со ссылками на шаги 4, 5, 7 порядка операций
EVIDENCE: 06 7; 07 7; 08 7; 09 7; 10 7; ссылок 3 (rc 0)

## G2 — 07: вывод «нужного архива нет» с перечнем просмотренного
CHECK: `python3 $S/meta.py data/regen/HARX_h5_val.parquet data/regen/B_xgb_h5_val.parquet data/fwd/models/new/k1.parquet data/fwd/models/new/k23.parquet; grep -c "нужного архива нет" docs/otchety/harj_struct/W15/KARTA_06_10.md`
EXPECT: h = 5 главы 3 заканчивается не позже 2025-12-30; архивы гибрида — h = 1, t⁺ до 2026-11-10; вывод в карте ≥ 1
EVIDENCE: HARX_h5_val — date до 2025-12-30; B_xgb_h5_val — до 2024-12-30; new/k1 — target_date до 2026-11-10, d до 2026-11-09 (h = 1); new/k23 — t_plus до 2026-11-10; «нужного архива нет» — 4 вхождения (rc 0)

## G3 — 08: 16 бумаг без SBER, пути и sha баров совпадают с картой; ссылки на разведку рынка и аналоги
CHECK: `K=docs/otchety/harj_struct/W15/KARTA_06_10.md; m=0; for t in AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM TATN VTBR; do a=$(shasum -a 256 data/iss_check/bars_10m_full/$t.parquet | cut -c1-12); b=$(shasum -a 256 data/fwd/mkt_m10/${t}_m10_fwd.parquet | cut -c1-12); grep -q "| $t | $a | $b |" $K || { echo "MISS $t"; m=1; }; done; echo "miss=$m"; grep -c "w12dx_feat.py:85-109\|N15_AUDIT.md:110-120\|W8_SPEC.md:177-196" $K`
EXPECT: miss=0; 3 ссылки (DX G4, N1.5, W8-G)
EVIDENCE: miss=0; 3 (rc 0)

## G4 — 09: пары длин окон из действующих протоколов со ссылками; предшественники O и ME
CHECK: `grep -c "последних 250 закрытых парах" docs/otchety/harj_deep/E3_REPORT.md; grep -c "750 / 1000 / 1250 / 1500" docs/otchety/harj_deep/E4_REPORT.md; grep -c "W4/O/CARD.md:13\|W12/ME/CARD.md:22-27" docs/otchety/harj_struct/W15/KARTA_06_10.md`
EXPECT: 1; 1; ≥ 1
EVIDENCE: 1; 1; 2 (rc 0)

## G5 — 10: процедура R и отбор по прошлым блокам — где определены блоки
CHECK: `sed -n 33p models_v2/s18/r_walk.py; grep -c "250 последних закрытых пар против расширяющегося\|2 из 3" docs/otchety/harj_struct/W15/KARTA_06_10.md`
EXPECT: строка с `126, 3, 630, 2`; ≥ 2
EVIDENCE: `LAMS, VAL, NB, MIN_POOL, MIN_W = RL.GRID, 126, 3, 630, 2`; 4 (rc 0)

## G6 — OSNOVA п. 1: даты и цель рядов = T_SHA / P_SHA / rv rck; Q взяты из таблиц
CHECK: `OMP_NUM_THREADS=1 python3 $S/dates.py | grep -c "T=True P=True rv=rck:True"; grep -c "0,211397999293\|0,21881225506450977\|0,219519591778944\|0,234620204628\|0,264508042301\|0,22019431118485502" docs/otchety/harj_struct/W15/OSNOVA.md`
EXPECT: 7 (6 рядов + окно M с K1, K2, K3, cfg8); ≥ 6
EVIDENCE: 7; 6 (rc 0). Полный вывод `dates.py`: в каждой строке F > 0 True; cfg8 архив + новые = колонка C окна M побитно True

## G7 — OSNOVA п. 2: пороги полной точности и сверка с блоком
CHECK: `python3 $S/thr.py | grep "общий min" | cut -d';' -f3; grep -c "0,204812411540\|0,202617215622\|0,200422019704" docs/otchety/harj_struct/W15/OSNOVA.md`
EXPECT: 0.204812411540 / 0.202617215622 / 0.200422019704 (до 2·10⁻⁸ от 0,2048124 / 0,2026172 / 0,2004220); 3
EVIDENCE: общий min 0.204812411540; 0.202617215622; 0.200422019704; |Δ к блоку| 1,15·10⁻⁸ / 1,56·10⁻⁸ / 1,97·10⁻⁸; 3 (rc 0)

## G8 — OSNOVA п. 3: текущие N, N_wide и последний ключ регистрации
CHECK: `python3 $S/ckpt.py docs/otchety/harj_x1/CHECKPOINT.json | grep "S.W12"; python3 $S/ckpt_key.py docs/otchety/harj_x1/CHECKPOINT.json S.W12.AG.registered | grep -o "'registered_at': '[^']*'"`
EXPECT: n 1059, n_wide 3850 у трёх ключей W12; последний — AG 18.11.2026 15:23:27
EVIDENCE: S.W12.AG 1059/3850 rows 4; S.W12.CL 1059/3850 rows 2; S.W12.ME 1059/3850 rows 3; 'registered_at': '18.11.2026 15:23:27' (rc 0)

## G9 — OSNOVA п. 4: свободные тысячи seeds (W15 исключён из скана)
CHECK: `python3 $S/seeds_scan.py $PWD | sed -n '1p;$p'`
EXPECT: предложенные 84000–85999, 88000–90999, 95000–96999 — среди свободных
EVIDENCE: «файлов просмотрено: 1873»; «тысячи без единого вхождения: 41000–41999, 42000–42999, 49000–49999, 50000–50999, 84000–84999, 85000–85999, 88000–88999, 89000–89999, 90000–90999, 95000–95999, 96000–96999» (rc 0)

## G10 — OSNOVA п. 5: инфраструктура синтетики; порог 0,40; таблица применимости на 10 вариантов
CHECK: `sed -n 56p models_v2/s18/wx_chk.py; sed -n 60p models_v2/s18/wag_fix.py; awk '/^\| вариант \| нулевой мир/{f=1;next} f && /^\| [01][0-9] /{n++} /^Для 09–10 блок/{f=0} END{print n}' docs/otchety/harj_struct/W15/OSNOVA.md`
EXPECT: B8_MAX 0,50, NZ_MIN 0,40 в обоих модулях; 10 строк таблицы
EVIDENCE: `B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25`; `NZ_MIN, SD_MIN, B8_MAX = 0.40, 0.25, 0.50`; 10 (rc 0)

## G11 — OSNOVA п. 6: протокол DM, бутстрапа, поправки; одновременные границы
CHECK: `sed -n 26p models_v2/s18/a_eval_stat.py; grep -c "Одновременные нижние границы относительно порога — в проекте не найдены" docs/otchety/harj_struct/W15/OSNOVA.md`
EXPECT: B 10000, блок 20, seed 0; 1
EVIDENCE: `B, MEAN_BLOCK, SEED, ALPHA, MCS_ALPHA, LAG_REF = 10000, 20, 0, 0.05, 0.10, 5`; 1 (rc 0)

## G12 — владение: реестр и CHECKPOINT не изменены; каталога данных W15 нет; записаны только три файла листа
CHECK: `shasum -a 256 docs/otchety/harj_x1/ALL_TRIALS.csv docs/otchety/harj_x1/CHECKPOINT.json | cut -c1-16; test ! -e data/regen/harj_struct/W15 && echo "data W15 absent"; ls docs/otchety/harj_struct/W15`
EXPECT: ca1eadeea2c81e22 и ca6a0349ac07ddf0 (= sha до работы, 16:14); «data W15 absent»; мои файлы — KARTA_06_10.md, OSNOVA.md, GATES_0B.md (KARTA_01_05.md, GATES_0A.md — arhitektor A, не трогались)
EVIDENCE: ca1eadeea2c81e22, ca6a0349ac07ddf0; data W15 absent; GATES_0A.md, GATES_0B.md, KARTA_01_05.md, KARTA_06_10.md, OSNOVA.md (rc 0). Ручная часть: git не различает авторов (`docs/otchety/harj_struct/` не отслеживается в этой ветке). Файлы A мной не открывались на запись, только `grep` на пересечение seeds — совпадений нет.

## ABANDON
(нет)

## Реестр
закрыто 12 из 12; ABANDON: 0; pending: 0
