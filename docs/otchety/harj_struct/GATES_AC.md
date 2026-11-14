# GATES — листы S-AC (Ж-271 пп. 3–6): согласованная синтетическая проверка памяти внутри гибрида, 2 × 2 на реальных данных

Спецификация: `docs/otchety/harj_struct/S_AC_SPEC.md` (разд. 9 — листы, владение, мутации AC-M1…AC-M24). Составил архитектор 14.11.2026; EVIDENCE заполняют исполнители листов. Гейт закрыт, только если CHECK выполнен, rc = 0 и вывод совпал с EXPECT (`polnota.md` п. 10).
Общее: синтетические модули — под сторожем `amd_guard` первой строкой (после `import torch`); `--check` любого листа только читает (sha256 своих выходов, `CHECKPOINT.json`, `ALL_TRIALS.csv` до и после); тесты пишет тестировщик, мутанты — копии через `AC_MUT_DIR` (класс № 181); проверочный набор `[20261114, 271, 2, r]` до листа AC-SYN не вызывается ни разу (журнал вызовов шума `ac_world.CALLS`).

## W.G1 — генератор истины: F* — побитная неподвижная точка рабочих слоёв над C*, PIT
CHECK: `python3 -W ignore -m models_v2.s18.ac_world --check-fixed --check-pit`
EXPECT: для S-mem′, S-int′, S-null′, S-rob′ на настроечном r = 0: `ac_world.generate` сошёлся (≤ 400 итераций) и `cm_layers.layers(x[rv := F*·Z], C*, gap).F == F*` (0 несовпадений из 2198); порча Z пар с t⁺ > D (×7 и перестановка) на 6 датах D не меняет F*, π*, β* дней d ≤ D побитно; мутанты AC-M1 (истина с архивными π, β — как AL), AC-M2 (Y следующей пары в состоянии дня d) пойманы; READ_LOG без rv; rc 0
EVIDENCE: pending

## W.G2 — вложение уровней: при C = C* уровень Б = F* побитно, уровень А = F* ≤ 1e-12; базовый уровень потери L⁰(Y) — слои над cfg8 по Y
CHECK: `python3 -W ignore -m models_v2.s18.ac_world --check-nest`
EXPECT: Б: `r_walk.assemble` над частями с C = C* даёт F == F* побитно (S-mem′, S-int′, S-null′); А: max |F_A(C*)/F* − 1| ≤ 1e-12; e(F_or,AM) = 0 точно; `ctx.lnf0` уровня Б совпадает с ln L⁰.F ≤ 1e-12; на S-null′ L⁰.F ≡ F* побитно; мутанты AC-M3 (слои уровня А пересчитаны), AC-M17 (уровень потери Б — архивные `x1.pi`, `w5g.beta`) пойманы; rc 0
EVIDENCE: pending

## W.G3 — ряд получает только свои признаки, Z один на повтор, путь прохода — `al_rule.walk2`
CHECK: `python3 -W ignore -m models_v2.s18.ac_world --check-path`
EXPECT: `ac_world.ctx(kind, level, w)` для AM, AMT, AMP читает только `AM/feat_<kind>.parquet` (класс № 184); Z истины и всех рядов повтора — один массив (id совпадает); проход — только `al_rule.walk2` (мутант AC-M18 «CLI минует walk2» пойман, № 182 в); `am_walk.ctx` в синтетике не вызывается; rc 0
EVIDENCE: pending

## O.G1 — оракул лучшей календарной памяти θ_T^or по объявленному правилу, на настроечном наборе
CHECK: `python3 -W ignore -m models_v2.s18.ac_or --check`
EXPECT: пересчёт из сохранённых `AC/or/*.npz` воспроизводит θ_A, θ_NM, θ_T^or, ḡ_full побитно; θ_T^or — минимум ē_Б из {θ_A, θ_NM, θ*, 0}; проверка ±0,05 по координатам — снижение ≤ 1 % ḡ_full (иначе второй НМ по правилу разд. 5.4); вызовов шума проверочного набора 0; мутанты AC-M5 (g по C или на уровне А вместо F уровня Б), AC-M14 (оракул на проверочном наборе) пойманы; ключ `S.AC.OR` слиянием; rc 0
EVIDENCE: pending

## O.G2 — предпроверка доступного преимущества и правило замены сценария выполнены до проверочного набора
CHECK: `python3 -W ignore -m models_v2.s18.ac_or --check-pre`
EXPECT: для S-mem′, S-int′, S-rob′: среднее g_full > 0 и нижняя граница 90 % (t, 15 ст. св.) > 0 — «годен», иначе замена по правилу разд. 5.3 (порядок k объявлен) и повтор предпроверки; итоговые θ* записаны в `S.AC.OR.scen`; если положительный сценарий не годен ни в одной замене — `S.AC.OR.verdict = "AC-DEC-0п"` и AC-SYN отказывает; rc 0
EVIDENCE: pending

## N.G1 — настройка AC-TUNE: Н.1 (технический) и правило R на настроечном наборе
CHECK: `python3 -W ignore -m models_v2.s18.ac_tune --check`
EXPECT: Н.1 (`al_tune.n1_check`) без замечаний во всех проходах; ŝd = max(sd share_new(AM; F_Б) на S-mem′ и S-int′, ddof = 1) с ḡ_full из `S.AC.OR`; R = наименьшее из {16; 32; 64; 96} с 1,645·ŝd/√R ≤ 0,075 (`al_tune.pick_R`); ключ `S.AC.TUNE` (R, ŝd, флаг) — после `S.AC.OR`; мутанты AC-M7 (R по проверочному), AC-M19 (z ≠ 1,645, порог ≠ 0,075) пойманы; rc 0
EVIDENCE: pending

## F.G1 — заморозка: коммит и sha исполняемых модулей до проверочного набора
CHECK: `python3 -W ignore -m models_v2.s18.ac_freeze --check`
EXPECT: ключ `S.AC.FREEZE`: git-коммит, sha256 каждого модуля замыкания импорта `ac_syn` (список разд. 7), sha спецификации, сиды, пороги, R, θ*, ḡ_full, θ_T^or; рабочее дерево по этим файлам чистое (`git diff --quiet` и `git ls-files` — все в индексе); текущие sha = записанным; мутант AC-M10 (модуль изменён после фиксации) пойман; rc 0
EVIDENCE: pending

## Y.G1 — допуск AC-SYN запускается только после OR, TUNE, FREEZE; сиды проверочного набора новые
CHECK: `python3 -W ignore -m models_v2.s18.ac_syn --check-pre`
EXPECT: отказ без `S.AC.OR` (предпроверка «годен» у обоих положительных), без `S.AC.TUNE`, без `S.AC.FREEZE`, при R ≠ `S.AC.TUNE.R`, при sha модулей ≠ FREEZE; Z проверочного набора не равны настроечным и сериям 268–270, IV, 9000 + r (мутант AC-M6 пойман); rc 0
EVIDENCE: pending

## Y.G2 — допуск решает уровень Б, мера — на конечном F против F* своего повтора
CHECK: `python3 -W ignore -m models_v2.s18.ac_syn --check`
EXPECT: пересчёт производных строк из поповторных строк `S_AC_SYN.csv` побитно; admitted = (а) ∧ (а′) ∧ (в) по уровню Б; уровень А — только строки «диагностика»; мутанты AC-M4 (уровень А в допуске), AC-M5 (мера по C), AC-M21 (разные Z у рядов повтора), AC-M15 (запуск без пройденной предпроверки) пойманы; rc 0
EVIDENCE: pending

## Y.G3 — исполняемые модули не менялись во время расчёта
CHECK: `python3 -W ignore -m models_v2.s18.ac_syn --check-freeze`
EXPECT: sha модулей в `S.AC.SYN.sha_before` = `sha_after` = `S.AC.FREEZE`; mtime модулей раньше `S.AC.SYN.started_at`; при несовпадении `--write` отказал до записи CSV (мутант AC-M10 на боевом пути пойман); rc 0
EVIDENCE: pending

## Y.G4 — проверки AC-SYN только читают
CHECK: `python3 -W ignore -m models_v2.s18.ac_syn --check-iso`
EXPECT: sha256 `S_AC_SYN.csv`, `CHECKPOINT.json`, `ALL_TRIALS.csv`, `data/regen/harj_struct/AC/` до и после `--check*` равны (мутант AC-M12 пойман); rc 0
EVIDENCE: pending

## R.G1 — регистрация до прогноза, отдельной меткой, с пометкой Ж-271
CHECK: `python3 -W ignore -m models_v2.s18.ac_reg --check`
EXPECT: 4 строки S-AC, S-ACT, S-ACP, S-ACO одной `registered_at`, пометка «предложено после результатов AL (Ж-270, AL-DEC-0д), Ж-271»; ключ `S.AC.registered` (n, n_wide по ветке разд. 8.1); время позже `S.AC.SYN`, раньше любых `AC/{ac,act,acp,aco}.parquet`; отказ до первой записи при нарушении (мутант AC-M20 пойман); прежняя часть реестра побайтно та же; rc 0
EVIDENCE: pending

## R.G2 — S-RCK и архивные прогнозы неизменны; угол «календарь × старая» — S-RCK без пересчёта
CHECK: `python3 -W ignore -m models_v2.s18.ac_run --check`
EXPECT: sha256 `rck.parquet` 97d6fff21834f09e, `rcd.parquet` 88b6b8e2e25fc3dc, `w5g.parquet` 0ae40e1bcc7691e1 до и после прогона; S-ACOT не считается; в S-ACT месяцы без ничьей — λ*, w строго равны `rck.parquet`, F ≤ 1e-8 отн. (вложение К1 ⊃ R); мутанты AC-M13 (S-RCK перезаписан), AC-M22 (угол пересчитан) пойманы; rc 0
EVIDENCE: pending

## R.G3 — ряды реальных данных получают только свои признаки, прогон после регистрации
CHECK: `python3 -W ignore -m models_v2.s18.ac_run --check-inputs`
EXPECT: S-AC, S-ACO — `feat_am`; S-ACT — `feat_amt`; S-ACP — `feat_amp`; процедура: S-ACO старая (`tie = "large"`), остальные новая; до 2020-08-03 все ряды ≡ S-RCK побитно; RV t⁺ читается только после `ac_run.gate()`; rc 0
EVIDENCE: pending

## E.G1 — Холм с N своей регистрации, ключ оценки до таблиц с p
CHECK: `python3 -W ignore -m models_v2.s18.ac_eval --check`
EXPECT: N, N_wide — из `S.AC.registered` (не максимум по `S.*.registered`, № 178; не число строк, № 103); m = 11; ключ `S.AC.eval` записан до таблиц с p; пересчёт таблиц побитно; мутант AC-M11 пойман; `--check` не пишет; rc 0
EVIDENCE: pending

## E.G2 — разложение 2 × 2: эффект обучения и добавочный эффект часов раздельно, взаимодействие с углом S-RCK
CHECK: `python3 -W ignore -m models_v2.s18.ac_eval --check-2x2`
EXPECT: Δ(S-ACT − S-RCK), Δ(S-AC − S-ACO) — эффект обучения; Δ(S-ACO − S-RCK), Δ(S-AC − S-ACT) — эффект часов; I = [Q(S-AC) − Q(S-ACT)] − [Q(S-ACO) − Q(S-RCK)]; известный ответ на синтетических рядах потерь; мутант AC-M22 (знак или угол I) пойман; rc 0
EVIDENCE: pending

## D.G1 — отчёт: формулировки выводятся кодом из таблиц, код решения AC-DEC с конкретным результатом и следующим шагом
CHECK: `python3 -W ignore -m models_v2.s18.ac_doc --check`
EXPECT: первая строка — «исследовательский результат на изученной истории, не независимое подтверждение; эксперимент предложен после результатов AL (Ж-270, AL-DEC-0д), Ж-271»; код AC-DEC и его текст (разд. 8.4) совпадают с выводом `ac_eval`/`ac_syn`; «лучше» только при Δ < 0, «подтверждено» только при p Холма < 0,05 и p SPA < 0,05; запрещённые формулировки (разд. 8.3) отсутствуют; мутант AC-M19 пойман; rc 0
EVIDENCE: pending

## V.G1 — независимая проверка (proveryayushchiy)
CHECK: РУЧНОЙ — независимый пересчёт своим кодом; результат — `docs/otchety/harj_struct/S_AC_VERIFY.md`
EXPECT: неподвижная точка и PIT генератора на ≥ 2 повторах проверочного набора боевым путём; ḡ_full, share и admitted пересчитаны из CSV; правило К1 и заморозка sha подтверждены; при пилоте — Δ и p Холма пересчитаны; вердикт первой строкой
EVIDENCE: pending

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 0 из 18; ABANDON: 0; pending: 18
