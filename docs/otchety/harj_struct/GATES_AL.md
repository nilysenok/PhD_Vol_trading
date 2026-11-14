# GATES — листы этапа AL (Ж-270): адресная доработка обучения К2 — тай-брейк по Ḡ, план 2 × 2, настройка, допуск, пилот на D_M

Спецификация — `S_AL_SPEC.md` (разд. 3 — правило, 5 — синтетика, 6 — критерии, 7 — реестр, 8 — листы и мутации). Составил архитектор 14.11.2026. EVIDENCE заполняют исполнители листов; до запуска — `pending`. `--check*` только читают: sha256 выходов, `CHECKPOINT.json`, `ALL_TRIALS.csv` до и после (AL-M9). CLI-проверки идут боевым путём: `al_rule.walk2`, `al_world.ctx` (№ 182 в).

## C.G1 — правило К1: вложение и известные ответы
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-rule`
EXPECT: `--check-rule: ok`:
- `decide_al(G, "large")` = `r_walk.decide(G, "blocks")` побитно на 10 000 случайных G;
- `decide_al(G, "gbar")` = `al_spec_chk.decide_ref(G, "gbar")` на тех же G;
- без ничьей новое = старое;
- известные ответы: ничья w → меньший Ḡ; точное равенство Ḡ → больший λ; A = ∅ → 0;
- мутанты AL-M1, AL-M11, AL-M12 (копии через `AL_MUT_DIR`) пойманы;
- sha выходов до и после равны; код 0.
EVIDENCE: pending

## C.G2 — общий проход: старая процедура = r_walk побитно
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-nest`
EXPECT: `--check-nest: ok`, код 0. На синтетике (настроечный сид r = 0, S-mem), ряды AM, AMT, AMP, месяцы {первый активный, средний, последний}:
- `walk2(...)["old"]` = `r_walk.walk_variant(spec=("CK","R","blocks"))` и `r_walk.fit_month` побитно (все поля словаря);
- G новой ≡ G старой;
- в месяцах без ничьей "new" ≡ "old" побитно;
- мутант AL-M2 пойман.
EVIDENCE: pending

## C.G3 — мир синтетики: признаки своего вида, уровень и доверие не тронуты, реальная RV не читается
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-world`
EXPECT: `--check-world: ok`, код 0:
- `READ_LOG` без rv; явный запрос rv отклонён;
- `al_world.ctx(k, y)`: признаки = `AM/feat_<k>.parquet` побитно (k ∈ AM, AMT, AMP); lnf0 = W5-G-формула побитно; rv = Y; метки NaN;
- `al_world.g_s("mem")` = 0,0027506422160194213 побитно; g_s("int"), g_s("weak") = числам `S_AL_SPEC.md` разд. 5.2 (10⁻¹²);
- мутанты AL-M3 (чужие признаки, m := 1, π не заморожен) и AL-M7 (сторож снят, rv не заменён, `am_walk.ctx`) пойманы.
EVIDENCE: pending

## C.G4 — PIT общего прохода
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-pit`
EXPECT: `--check-pit: ok`, код 0:
- порча Y на парах с t⁺ > D месяца не меняет λ*, w, G, θ, C новой и старой процедур этого месяца — через `walk2`, не через внутренние функции;
- мутанты AL-M6 («закрыто + 1» в пуле, блоках, c, m) и AL-M14 (проверка в обход `walk2`) пойманы.
EVIDENCE: pending

## N.G1 — настройка AL-TUNE записана: Н.1 технический на всех месяцах всех проходов
CHECK: `python3 -W ignore -m models_v2.s18.al_tune --check`
EXPECT: `--check: ok`, код 0:
- пересчёт 16 настроечных повторов (`AL_SLOW=1`; быстрый режим — r = 0, 1) побитно = `S_AL_TUNE.csv` и ключу `S.AL.TUNE`;
- Н.1 выполнено; сиды — [20261114, 270, 1, r];
- sha CSV и CHECKPOINT до и после равны.
EVIDENCE: pending

## N.G2 — Н.2 и Н.3 выведены кодом из таблицы по объявленным правилам
CHECK: `python3 -W ignore -m models_v2.s18.al_tune --check-rules`
EXPECT: `--check-rules: ok`, код 0:
- d̄, lo, hi Н.2 с t = 1,753 = таблице;
- R = наименьшее из {16; 32; 64; 96} с 1,645·ŝd/√R ≤ 0,075, ŝd по настроечным повторам;
- известный ответ на построенных ŝd;
- мутанты AL-M5 (R по проверочным) и AL-M19 (R по прохождению, z ≠ 1,645, порог ≠ 0,075) пойманы.
EVIDENCE: pending

## N.G3 — настройка не трогала проверочный набор
CHECK: `python3 -W ignore -m models_v2.s18.al_tune --check-iso`
EXPECT: `--check-iso: ok`, код 0: шпион `iv_syn.noise` за весь прогон AL-TUNE видел только сиды [20261114, 270, 1, r], r < 16; AST — `al_tune` не ссылается на набор `"valid"`.
EVIDENCE: pending

## Y.G1 — допуск AL-SYN: сиды, R, предпосылки
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check-pre`
EXPECT: `--check-pre: ok`, код 0:
- Z проверочных r < R не равны ни одному Z настроечного набора и серий [20261113, 268, r], [20261114, 269, r], 9000 + r;
- R = `S.AL.TUNE.R`; есть `S.AL.TUNE` с n1_ok ∧ n2_ok;
- мутанты AL-M4, AL-M20 пойманы; sha до и после равны.
EVIDENCE: pending

## Y.G2 — допуск пересчитывается и выводится кодом по разд. 5.6
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check`
EXPECT: `--check: ok`, код 0:
- пересчёт R повторов (`AL_SLOW=1`; быстрый — r = 0) побитно = `S_AL_SYN.csv` и ключу `S.AL.SYN`;
- admitted = (а) ∧ (а′) ∧ (в), выведено кодом;
- мера e — против F* своего сценария, на F;
- мутанты AL-M5, AL-M14, AL-M17 пойманы.
EVIDENCE: pending

## Y.G3 — синтетика не читает реальную RV
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check-iso`
EXPECT: `--check-iso: ok`, код 0:
- `READ_LOG` за прогон без rv;
- AST — `al_syn`, `al_tune`, `al_world` не импортируют `am_walk.ctx`, `x1_w3_core.load`, `cm_layers.inputs`;
- мутант AL-M7 пойман.
EVIDENCE: pending

## Y.G4 — расход и разброс раскрыты
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check-report`
EXPECT: `--check-report: ok`, код 0: в CSV есть с. о. по повторам, полуширины интервалов, wall_sec, диагностики (г)–(з); полуширина share_e (а) ≤ 0,075 или флаг «разброс выше расчётного» из Н.3.
EVIDENCE: pending

## R.G1 — регистрация до прогона, отдельная, с пометкой Ж-270
CHECK: `python3 -W ignore -m models_v2.s18.al_reg --check`
EXPECT: `--check: ok`, код 0:
- 5 строк S-AL, S-ALT, S-ALP, S-ALO, S-ALOT с одной меткой `registered_at`, позже `S.AL.SYN.written_at` и раньше mtime любого `AL/*.parquet`;
- ключ `S.AL.registered` (n 882, n_wide 3469 или текущее + 5 / + 10; note «предложено после диагностики AMD (Ж-269), Ж-270»);
- первые prior_bytes реестра — sha prior_sha256; строки `S-AM*` не изменены;
- мутант AL-M13 пойман (отказ до первой записи).
EVIDENCE: pending

## R.G2 — вложение S-ALOT ≡ S-RCK; S-RCK не тронут
CHECK: `python3 -W ignore -m models_v2.s18.al_run --check-nest`
EXPECT: `--check-nest: ok`, код 0:
- λ* и w по 106 месяцам S-ALOT = `rck.parquet` строго; F, C, π ≤ 10⁻⁸ отн. на всех 2198 датах (не только активных);
- sha `rck.parquet` 97d6fff21834f09e до и после;
- мутанты AL-M10, AL-M18 пойманы.
EVIDENCE: pending

## R.G3 — на реальных данных модификация действует только в ничьих; ряды получают признаки своего вида
CHECK: `python3 -W ignore -m models_v2.s18.al_run --check`
EXPECT: `--check: ok`, код 0:
- в месяцах без ничьей C и θ S-AL = S-ALO и S-ALT = S-ALOT побитно;
- признаки каждого ряда = своему `feat_<kind>.parquet`; S-ALP ≠ S-AL;
- d, t_plus, rv всех рядов = `rck.parquet`; до 2020-08-03 все ряды ≡ S-RCK побитно;
- мутант AL-M3 пойман.
EVIDENCE: pending

## R.G4 — прогон воспроизводится
CHECK: `python3 -W ignore -m models_v2.s18.al_run --check-repro`
EXPECT: `--check-repro: ok`, код 0: пересчёт пяти рядов побитно = `AL/*.parquet`; sha выходов до и после равны.
EVIDENCE: pending

## E.G1 — оценка: Холм своей регистрации, ключ до таблиц с p
CHECK: `python3 -W ignore -m models_v2.s18.al_eval --check`
EXPECT: `--check: ok`, код 0:
- N, N_wide из `S.AL.registered`; m = 11;
- ключ `S.AL.eval` записан раньше таблиц с p;
- пересчёт QLIKE, Δ, DM, бутстрапа, SPA, MCS = таблицам;
- мутанты AL-M8, AL-M9 пойманы.
EVIDENCE: pending

## E.G2 — взаимодействие и решение выведены кодом
CHECK: `python3 -W ignore -m models_v2.s18.al_eval --check-dec`
EXPECT: `--check-dec: ok`, код 0:
- I = [Q(AL) − Q(ALT)] − [Q(ALO) − Q(ALOT)] пересчитана независимой функцией;
- AL-DEC — по порядку разд. 6.6 из таблиц;
- мутант AL-M16 пойман.
EVIDENCE: pending

## E.G3 — тождества срезов
CHECK: `python3 -W ignore -m models_v2.s18.al_eval --check-years`
EXPECT: `--check-years: ok`, код 0: Σ вкладов лет = Δ (10⁻¹²) для каждой базы и для I; половины, 2026 F, Δ_trim согласованы.
EVIDENCE: pending

## O.G1 — отчёт: вердикты сверены с Δ и p, первые строки
CHECK: `python3 -W ignore -m models_v2.s18.al_doc --check`
EXPECT: `--check: ok`, код 0:
- первая, вторая и третья строки — по разд. 6.5; «да» только при AL-DEC-1;
- нет «полезен» при одном превосходстве над S-ALP; нет «эквивалентно», «независимое подтверждение», замены S-RCK;
- числа отчёта — из таблиц; мутант AL-M15 пойман при согласованном sha.
EVIDENCE: pending

## O.G2 — отчёт воспроизводится и не пишет при проверке
CHECK: `python3 -W ignore -m models_v2.s18.al_doc --check-repro`
EXPECT: `--check-repro: ok`, код 0: сборка отчёта из таблиц побитно = `S_AL_REPORT.md`; sha до и после равны.
EVIDENCE: pending

## V.G1 — независимая проверка
CHECK: ручной гейт (проверяющий): `S_AL_VERIFY.md` с вердиктом; пересчёт правила К1, share_e допуска и Δ своим кодом; перезапуск одного повтора AL-TUNE и AL-SYN; мутации в памяти
EXPECT: вердикт «годен» или «годен с оговорками» с перечнем; расхождения возвращены авторам листов
EVIDENCE: pending

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 0 из 21; ABANDON: 0; pending: 21
