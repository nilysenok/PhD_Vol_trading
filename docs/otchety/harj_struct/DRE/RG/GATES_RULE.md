# GATES_RULE — пилот RG, листы K1 (`drg_rule.py`) и регистрация (`drg_reg.py`), автор `kodir`, 22.11.2026

Записано до кода. Задание: `docs/zadaniya/2026-11-22_rg_paket.md`, `RG/CARD.md` разд. 2, 3, 9, `RG/STAT_PLAN.md` разд. 4, Ж-305. Владение: `models_v2/s18/drg_rule.py`, `models_v2/s18/drg_reg.py`, этот файл, scratchpad.
`SCR` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rgr`. Команды — из корня репозитория, интерпретатор `python3 -W ignore` (pandas стоит в пользовательском site-packages, режим `-I` его не видит — первоначальная запись гейтов с `-I` исправлена до запуска).
На реальной RV ряды не строятся (регистрации нет — `--run` отказывает); боевые CHECKPOINT / ALL_TRIALS не меняются (sha до и после — G12: CHECKPOINT 73903aac…, ALL_TRIALS 1a1aecf2…).
Статус: разведочный пилот на изученной истории; правило выбрано после просмотра Ж-304. Все проверки — на синтетике и на копиях во временном каталоге.

## G1 — метки: известный ответ на коротком ряду
CHECK: `python3 -W ignore $SCR/g_labels.py`
EXPECT: «G1 ok»: ряд 72 даты с ручным ответом — равенство порогу → не «верх», пропуск RV_d → «нет RV_d», история 59 → «мало истории», 60 → считается, дата без пары t⁺ = d → «нет RV_d», RV_d строго выше порога → «верх»; история не содержит RV_d; независимый оракул (словарь + ручная интерполяция) на 3 случайных рядах с разрывом и пропуском; t⁺ не возрастает, NaN/inf в истории, длины, пусто → отказ
EVIDENCE: «G1 ok», rc 0 (22.11)

## G2 — метка = признак f Ж-304 побитно (только в проверке, `drg_rule` его не импортирует)
CHECK: `python3 -W ignore $SCR/g_vs_dx.py`
EXPECT: «G2 ok»: на 5 синтетических массивах (случайные RV, разрывы, равенства, пропуск) «верх» = (`dre_dx_feat.features`["lab"]["f"] == «RV_d верх»), «мало истории», «нет RV_d» и «низ + сред = не верх» совпадают
EVIDENCE: «G2 ok верх: 511 равенств порогу: 24», rc 0 (проверка не пуста: есть и «верх», и случаи равенства порогу)

## G3 — `switch`: побитная копия без арифметики
CHECK: `python3 -W ignore $SCR/g_switch_shift.py switch`
EXPECT: «G3 ok»: F = выбранный вход на битовом уровне (значения, отличающиеся последним битом); src по меткам; несовпадение длин, не-bool метка → отказ
EVIDENCE: «G3 ok», rc 0

## G4 — `shift`: без переноса, первые k → False, k = 252 по умолчанию
CHECK: `python3 -W ignore $SCR/g_switch_shift.py shift`
EXPECT: «G4 ok»: top_s[i] = top[i − k] при i ≥ k, иначе False; i_src = i − k или −1; ряд, где «верх» только в хвосте, даёт пустую метку (np.roll дал бы перенос); n ≤ k → все False; k = 251 / 253 даёт иной результат
EVIDENCE: «G4 ok», rc 0

## G5 — `build`: вложения, колонки, сверка строк
CHECK: `python3 -W ignore $SCR/g_build.py`
EXPECT: «G5 ok»: DRe = DRr = W9 → три ряда = W9 побитно; RV ≡ const (равенство порогу) → W9 везде; метка «верх» → RG-e = DRe, RG-r = DRr; RG-s: первые 252 строки = W9, d_lab = NaT, далее метка строки i − 252; колонки как CARD разд. 3 (+ d_lab); `series_bad` пуст; подмена бита F, src, d, rv и сдвиг 251 → непустой; F ≤ 0, NaN, длина → отказ
EVIDENCE: «G5 ok», rc 0

## G6 — `require`: сторож регистрации до чтения рядов
CHECK: `python3 -W ignore $SCR/g_require.py`
EXPECT: «G6 ok» на копии корня: нет ключа / нет id в ALL_TRIALS / reg_sha256 ≠ sha REG.json / нет ADMIT / admitted = false / admit_sha256 ≠ sha ADMIT / ids ключа неполны — отказ; полная регистрация — проходит; `run()` отказывает до вызова `load` (загрузчик — бомба)
EVIDENCE: «G6 ok», rc 0

## G7 — `run`: все проверки до первой записи, запись tmp + replace, повторная запись
CHECK: `python3 -W ignore $SCR/g_run.py`
EXPECT: «G7 ok» на копии корня и подставленных данных: реальный счёт DX_T4 на синтетике не сходится → отказ, файлов нет; `dx_bad` проходит на данных со счётами 528 / 384 / 60 / 2 и ловит +1 «верх» и −1 активный; подмена F в ряду, rv склада ≠ RV_d на один бит, нет сессии склада, NaN в F, чужой DX_T4 → отказ без файлов; запись создаёт три .parquet и RG_SERIES.json; повтор тем же — без изменений; иным — отказ с неизменёнными файлами; недостающий ряд дописывается
EVIDENCE: «G7 ok», rc 0

## G8 — `check` только читает
CHECK: `python3 -W ignore $SCR/g_check.py`
EXPECT: «G8 ok»: ряды есть — пустой список; подмена строки файла → сообщение; неполный набор → сообщение; build, пишущий в CHECKPOINT, ловится снимком; без рядов — синтетика W0 seed 42100 (`wdr_walk` + `wk_syn.null`) проходит, снимок равен
EVIDENCE: «синтетика W0 42100: 1 с, замечаний 0», «G8 ok», rc 0 (на синтетике: 1549 дат DRe ≠ W9, «верх» 569, «мало истории» 60, «нет RV_d» 2 — `g_synsanity.py`)

## G9 — `drg_reg --dry-run` ничего не пишет
CHECK: `python3 -W ignore $SCR/g_reg.py dry`
EXPECT: «G9 ok»: три строки и ключ `S.RG.registered` (n 1098, n_base 1095, n_wide 3953, n_wide_base 3927); sha CHECKPOINT и ALL_TRIALS до и после равны; без ADMIT.json печатает «до допуска запись откажет»; CLI с неверным аргументом rc 2
EVIDENCE: «G9 ok», rc 0

## G10 — `drg_reg --write`: отказы до любой записи
CHECK: `python3 -W ignore $SCR/g_reg.py refuse`
EXPECT: «G10 ok» на копиях: нет ADMIT / admitted = false / ADMIT с чужим v / ключ уже есть / id уже в реестре / REG.json с чужим card_sha256, ролью, id, пустым полем, чужим v, отсутствующий / в выходах RG уже есть файл / чужой формат CHECKPOINT / S.W15.* с n ≠ 1091 / нет S.W15.* / нет строки DRE-FWD — отказ (функция и CLI), sha обоих файлов не изменён, .tmp нет
EVIDENCE: «G10 ok», rc 0 (16 вариантов)

## G11 — `drg_reg --write`: дописывание и сохранение остального
CHECK: `python3 -W ignore $SCR/g_reg.py write`
EXPECT: «G11 ok»: ALL_TRIALS — прежние байты + три строки (6 колонок, одно время); CHECKPOINT — все прежние ключи побитно, новый `S.RG.registered` (n 1098 = n_base 1095 + rows 3, n_wide 3953, ids, roles, reg_sha256, card_sha256, plan_sha256, admit_sha256, code_sha256, registered_at, prior_bytes, prior_sha256); формат indent 1 / sorted keys; `drg_rule.require` принимает эту регистрацию; повторный `--write` — отказ
EVIDENCE: «G11 ok», rc 0

## G12 — боевые файлы не тронуты, точка входа, сканирование, размер
CHECK: `python3 -W ignore $SCR/g_final.py`
EXPECT: «G12 ok»: sha боевых CHECKPOINT / ALL_TRIALS / rck = до работы; `python3 -W ignore -m models_v2.s18.drg_rule --run` на боевом корне отказывает до чтения RV (rc ≠ 0, текст про регистрацию), каталога выходов нет; без аргументов rc 2; `drg_reg --write` на боевом корне отказывает; `drg_rule` не импортирует `dre_dx*`, `drg_syn*`, `drg_eval*`; оба файла ≤ 500 строк, функций > 40 строк нет; py_compile rc 0
EVIDENCE: «drg_rule.py 322 строк; drg_reg.py 122 строк; функций > 40 строк: []», «G12 ok», rc 0; sha боевых CHECKPOINT 73903aac…, ALL_TRIALS 1a1aecf2…, rck 97d6fff2… равны исходным

Реестр: закрыто 12 из 12.
