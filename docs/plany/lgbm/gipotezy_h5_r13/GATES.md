# GATES — В22-H5LIN: h5 — линейные листья (H5-70) и случайность в дереве (H5-71); kodir, 05.12.2026 (записан до первого обучения кандидата; регистрация 17:10:37 MSK, EVIDENCE — 17:12–17:18 по `date`)

Все команды — из корня `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`; `R=/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`; пакет `python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R <режим>`. `--gate` не запускается (в CLI — отказ rc 2). Потоков LightGBM 2, процессов ≤ 2.

## G0 — карточки H5-70, H5-71 и PORYADOK зарегистрированы (sha256, время) до первого обучения кандидата; файлы не менялись
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --check-order
EXPECT: «order: OK», rc 0
EVIDENCE: «order: OK», rc 0 (до обучений 17:12:49 и после 17:17). Регистрация 17:10:37 (`REGISTR.md`); первый файл первого запуска кандидата 17:13:08 (H5-70, seed 42, якорь 2017; серия позже отбракована и переобучена, см. G5); итоговая серия 17:16:01–17:16:07.

## G1 — только t⁺ ≤ 31.12.2021: отказ в коде на строке t⁺ 2022-01-03; у контроля N в оценке (2017+) нет строк без соседа
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --check-guard
EXPECT: «guard: OK», rc 0
EVIDENCE: «guard: max t⁺ в парах 2021-12-30, max дата 2021-12-23; guard: OK», rc 0.

## G2 — первая строка счёта: М17 dev GF175 0,3693627562 и H5-7.SREZ 0,361472 (± 5e-7); путь листа с выключенными новыми параметрами воспроизводит шаги B0 (якорь 2019 и якорь 2017, зерно 42) побитно (max |Δ ln f| ≤ 1e-9)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --known
EXPECT: «known: DONE», rc 0
EVIDENCE: «М17 dev GF175 0.3693627562 (ref 0.3693627562); H5-7 0.361472 (ref 0.361472); якорь 2019 / зерно 42: max |Δ ln f| = 0.0; якорь 2017 / зерно 42: 0.0; known: DONE», rc 0 (Δ = 0; запускался до и после правки `fit.py`).

## G3 — судья на B0 воспроизводит числа круга 2 (+2,14 %, 4 года, 11 бумаг, p DM 0,0068; допуск 0,005 п. п.)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --check-judge
EXPECT: «judge: OK», rc 0
EVIDENCE: «эффект 2.136 %, лет 4, бумаг 11, p DM 0.0068 расхождения: нет; judge: OK», rc 0.

## G4 — контроль «чужая бумага» собран верно на реальных данных: матрица = признаки соседней по алфавиту бумаги на ту же дату (выборка 500 строк), своих признаков нет, строк без соседа ≤ 27 и все до 2017
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --check-control
EXPECT: «control: OK», rc 0
EVIDENCE: «строк без соседа 27 (последняя 2015-01-19); расхождений в выборке 0; доля строк, где вход соседа = своему: 0.0000; control: OK», rc 0.

## G5 — все обучения готовы: H5-70, H5-70.N, H5-71, H5-71.N, B0.N по 9 шагов; 45 моделей; ключи Д5 текущие
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --status
EXPECT: «всего моделей бустинга 45 из 45, устаревших 0», rc 0
EVIDENCE: «всего моделей бустинга 45 из 45, устаревших 0», rc 0; обучение 0,1–0,3 с на модель. ↺ Первый запуск (17:13) остановился на H5-71.N: у контроля на чужих признаках LightGBM вправе остановиться раньше (нет разбиения с приростом), утверждение «число деревьев = 175» было строгим для всех; исправлено только для контроля (кандидаты и база — строго), ключ кода сменился, вся серия переобучена (17:16); отбракованная серия (37 шагов) сохранена в `data/regen/gl3v_lgbm/h5n/zabrakovano_v1/`, сверка с переобученной: 37 пар, max |Δ ln f| = 0.0.

## G6 — вердикт по (i)–(vii) для 4 строк приёма посчитан, таблицы записаны, пересборка `--check` совпадает; чтения только разрешённые
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --judge && python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --check && python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --check-reads
EXPECT: «check: OK», «reads: … OK», rc 0
EVIDENCE: «check: OK», «reads: чтений 1; OK», rc 0. Все 4 строки — отказ по (i)–(vii); принятых нет (`tablitsy/STUPENI.csv`: H5-70 сама +0,035 % «отказ (i) (iv) (v)», ½ +0,019 % «отказ (i) (iv)»; H5-71 сама −0,905 %, ½ −0,302 % «отказ (i)–(vii)» / «(i)–(vii)»). `--judge` запускался один раз.

## G7 — тест 2019: код протокола на своём B0 даёт 0,404545 / 0,386889; у непринятых тест не считается (отказ в коде)
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --check-t19 && python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --t19
EXPECT: «t19: OK», rc 0; у принятой — число против планки 0,3794; у непринятых — «принятых строк нет — тест 2019 не считался»
EVIDENCE: «GF175 0.404545 (ref 0.404545), H5-7 0.386889 (ref 0.386889), max |Δ ln f| к t19 0; t19: OK», rc 0; `--t19`: «принятых строк нет — тест 2019 не считался», rc 0.

## G8 — что принятая строка делает на 85 строках хвоста и на MTLR — описательно; если принятых нет — «описание не требуется»
CHECK: python3 -W ignore -m models_v2.gl3v.lgbm_h5n --data-root $R --tail
EXPECT: rc 0
EVIDENCE: «tail: принятых строк нет — описание не требуется», rc 0.

## G9 — тесты на синтетике и мутанты: параметр дошёл до модели (линейные листья в дампе, `extra_trees`, `feature_fraction_bynode`); мутанты «параметр не передан» (3); путь без параметров = GF175 побитно; известный ответ «линейные листья вне диапазона обучения»; NaN у линейных листьев; контроль N (сосед, дата, дыры); PIT-мутант; ключ Д5; возобновление; порядок регистрации; CLI
CHECK: python3 -m pytest tests/test_gl3v_lgbm_h5n.py -q
EXPECT: passed, 0 failed
EVIDENCE: «28 passed», rc 0 (≈ 2 с). Мутации, которые тесты ловят: параметры не переданы (H5-70, H5-71), `linear_lambda` не передан, передан один из двух параметров H5-71, обучение с t⁺ после границы якоря, дыра у соседа в окне оценки, число пропусков соседа больше допустимого, ключ при подмене λ / входа / кода, непринятая строка в тесте 2019, `--gate`.

## G10 — существующие пакеты, их тесты и VOROTA.csv не изменены; `git add` не делался
CHECK: git status --short -- models_v2/gl3v/lgbm_h5a models_v2/gl3v/lgbm_h5b models_v2/gl3v/lgbm_h5c models_v2/gl3v/lgbm_h5l models_v2/gl3v/lgbm_h5t models_v2/gl3v/lgbm_h5v tests/test_gl3v_lgbm_vorota_sha.py docs/plany/lgbm/VOROTA.csv; python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q
EXPECT: пусто; passed
EVIDENCE: пусто; «17 passed», rc 0 (17:17).

## G11 — готовность принятой ступени к воротам full названа (правило: не хуже H5-7.SREZ 0,620229); если принятых нет — «не применимо»
CHECK: ручной (принятых строк нет, `--t19` / `--tail`)
EXPECT: «не применимо»
EVIDENCE: не применимо — принятых строк нет; ряд full не строился.

## G12 — раньше ли считались linear_tree / extra_trees на h5 (R14 и лестницы)
CHECK: ручной (grep по `docs/otchety/gl3v/OTCHET_R14.md` и `T3/C2`, `T3/C5`, `KARTA_BUST`)
EXPECT: названо что и с каким результатом
EVIDENCE: `OTCHET_R14.md` — ни linear_tree, ни extra_trees не содержит. В лестницах T3: C2/RG3 (extra_trees + min_child_samples ×2) на h5 — +2,24 % к F1, принято R2, R6 не пройдена (плато 4,64 %, размах зёрен 1,63 %), `T3/C2/C2_DEV.md`; C5/LT1 (linear_tree, λ = 10, h1) −2,94 %, C5/LT22 (h22) −3,65·10⁶ %, `T3/C5/C5_DEV.md`; linear_tree на h5 — не считался.
