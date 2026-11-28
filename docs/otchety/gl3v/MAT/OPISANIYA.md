# OPISANIYA — математические описания моделей главы 3 (лист Р5-MAT, 28.11.2026)

Формулы выведены из кода и карточек, не по памяти; у каждой — ссылка `файл:строка` (проверка существования: `MAT/scripts/check_refs.py`). Модели — как закреплены в `FIX/FIX_h{1,5,22}.json` (рекомендованные и «точные» версии). Обозначения: $i$ — бумага (17), $t$ — дата прогноза, $h\in\{1,5,22\}$, $y_{i,t}=RV_{i,t+h}$ — цель, $F_{i,t}$ — прогноз уровня RV, $\varepsilon=10^{-10}$.

Оговорка об источнике «текста диссертации»: файла диссертации в репозитории нет; сверка идёт по `DISS/ISHODNYE.md`, столбцам «первоначальное» таблиц `TAB/CH2/` (значения из docx правки_5) и цитатам аудитов в `PROTOKOL.md`/`TAB/MET_SPEC.md`. Строки «расхождение:» — только то, что так подтверждается; остальное не утверждается.

## 0. Общее: панель, цель, шкала О, схема переобучения
- Панель — строки бумаги (торговые дни бумаги); окна считаются в строках бумаги: `models_v2/gl3v/common/data.py:5-6`. Цель $y=RV_{t+h}$ = `rv.shift(-h)`, дата цели $t^+$ = `date.shift(-h)`; также окна $RV^{(5)}_t,RV^{(22)}_t$ кончаются днём $t$: `models_v2/gl3v/common/data.py:67-77`. Пары без цели отброшены: `models_v2/gl3v/common/data.py:141-150`.
- RV — столбец `rv` features_all, $RV=\sum_k r_k^2$ по 10-минутным барам дня, $r=\ln(c_k/c_{k-1})$: `docs/otchety/gl3v/PROTOKOL.md:15` и `docs/otchety/gl3v/TAB/CH2/2_6_priznaki.csv:2`; $BV=\frac{\pi}{2}\sum|r_k||r_{k-1}|$, $J=\max(RV-BV,0)$: `docs/otchety/gl3v/TAB/CH2/2_6_priznaki.csv:10-11`.
- Скользящий контроль — годовой шаг $Y$ (2017–2025, 2026 в full), 2016 — прогрев. Режим `purged`: обучение — пары с $t^+\le 31.12.(Y-1)$; режим `diss`: обучение — пары с годом даты $t<Y-1$, валидация — год $Y-1$, тест — год $Y$: `models_v2/gl3v/common/wf.py:31-68`. Месячные/квартальные подшаги — `models_v2/gl3v/common/wf.py:57-68`.
- Шкала О (основная): `docs/otchety/gl3v/PROTOKOL.md:12-20`; разработка = $Y\le 2021$ (scope dev), full — один раз по замороженной спецификации: `docs/otchety/gl3v/PROTOKOL.md:22-25`.
- Заполнение NaN медианой обучающей части (даты ≤ 2017-12-31, все бумаги), только режим `diss`: `models_v2/gl3v/common/data.py:80-90`.

расхождение: PROTOKOL (`docs/otchety/gl3v/PROTOKOL.md:15`) определяет RV как $\sum r^2$ по всем барам дня (с ночным разрывом в первом баре); текст диссертации (по `docs/otchety/gl3v/PROTOKOL.md:20`, п. 2.1.1) называет RV основной сессии 10:00–18:40 с фильтром ≥ 42 баров — реализована шкала О по первому определению, второе — шкала С (только пересчёт зафиксированной спецификации).

расхождение: состав выборки. В docx 7 бумаг из 17 расчёта (AFLT, HYDR, LSRG, MTLR, OGKB, PHOR, RTKM) в табл. 2.1 нет, а GAZP есть, но в расчёте её нет: `docs/otchety/gl3v/TAB/CH2/2_1_vyborka.csv:19`, `docs/otchety/gl3v/PROTOKOL.md:14`.

## 1. HAR-J (FINAL, простая K6x0, S1)
**Информационное множество (К1, d0).** $RV^d_t=RV_t$, $RV^w_t=\frac15\sum_{j=0}^{4}RV_{t-j}$, $RV^m_t=\frac1{22}\sum_{j=0}^{21}RV_{t-j}$ — окна кончаются днём $t$; при $RV\le 0$ подставляется последнее положительное значение бумаги: `models_v2/gl3v/t1/feat.py:18-24`, `models_v2/gl3v/t1/feat.py:27-39`. Окна полные (`rolling(5)`, `rolling(22)` без неполных): первые 4 и 21 строки бумаги не пригодны (`ok`), в тесте это assert: `models_v2/gl3v/t1/engine.py:99-101`.

**Блок скачков К0 (5 столбцов).** $\ln J_t,\ \ln J^{ann}_t,\ \ln J_{t-1},\ \ln J_{t-5},\ \ln J_{t-22}$ с $\ln(\cdot)=\ln\max(x,10^{-10})$ и `nan_to_num`: `models_v2/gl3v/t1/feat.py:8-15`, `models_v2/gl3v/t1/feat.py:42-53`.

**Уравнение (FINAL = К1 + К5a, 8 наклонов + 17 свободных членов = 25 входов).**
$$\ln(RV_{i,t+h}+\varepsilon)=\alpha_i+\beta_d\ln RV^d_{i,t}+\beta_w\ln RV^w_{i,t}+\beta_m\ln RV^m_{i,t}+\sum_{k=1}^{5}\gamma_k\ln J^{(k)}_{i,t}+u_{i,t},$$
$\ln RV^\bullet=\ln\max(RV^\bullet,\varepsilon)$ (`models_v2/gl3v/t1/feat.py:75-84`). Оценка — МНК по пулу 17 бумаг, общие наклоны, свой свободный член бумаги (дамми, `lstsq`): `models_v2/gl3v/t1/fit.py:55-60`; цель в обучении $\ln(y+10^{-10})$: `models_v2/gl3v/t1/engine.py:92`. Прогноз $F=\exp(\hat\alpha_i+X\hat\beta)$, поправки нет ($F$-множитель = 1): `models_v2/gl3v/t1/fit.py:75-84`, `models_v2/gl3v/t1/engine.py:126-161` (К3 в FINAL не входит: `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:14`). Конфигурация FINAL = `{timing: d0, het: fe}`: `models_v2/gl3v/t1/full.py:28-40`, `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:18`.

**Схема переобучения.** Расширяющееся окно, раз в год, режим `diss`: обучение — год даты $t<Y-1$ (год $Y-1$ в обучение HAR-J не входит), тест — год $Y$; шаги 2016 (прогрев) + 2017…: `models_v2/gl3v/t1/engine.py:72-108`, `models_v2/gl3v/common/wf.py:47-56`, `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:15`.

**Простая K6x0 (h = 1, 5; 20 входов).** $\ln RV^d,\ln RV^w,\ln RV^m$ без блока скачков, свободные члены бумаг сохранены: конфигурация `jump: none`: `models_v2/gl3v/t1/feat.py:42-46`, `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:51`.

**S1 (h = 1, рекомендована, 4 параметра + КЛ1).** Те же три регрессора, один общий свободный член ($\alpha_i\equiv\alpha$, `het: pool`): `models_v2/gl3v/t1s/s_calc.py:26-31`, `models_v2/gl3v/t1s/s_calc.py:34-52`, `models_v2/gl3v/t1s/s_spec.py:18-19`, `models_v2/gl3v/t1s/s_spec.py:48-51`.

**Гетерогенность (альтернативы цикла, не в FINAL).** `tick` — потикерный МНК (≥ 30 наблюдений); `eb` — сжатие $\beta_{ik}=\bar\beta_k+\gamma_{ik}(\beta^{OLS}_{ik}-\bar\beta_k)$, $\tau^2_k=\max\{0,\sum(\beta_{ik}-\bar\beta_k)^2/(m-1)-\sum v_{ik}/m\}$, $\gamma_{ik}=\tau^2_k/(\tau^2_k+v_{ik})$: `models_v2/gl3v/t1/fit.py:21-45`.

расхождение: в диссертации (по `docs/otchety/gl3v/PROTOKOL.md:56-57`, К0/К1) HAR-J строится на столбцах `rv_d, rv_w, rv_m` — RV дня $t-1$ и окна $t-5..t-1$, $t-22..t-1$, с общей константой; в FIX закреплены окна, кончающиеся днём $t$ (К1), и свои свободные члены бумаг (К5a), без обучения на годе $Y-1$: `models_v2/gl3v/common/data.py:24-25`.

## 2. HAR-C (h = 5, точная и рекомендованная)
$C_{i,t}=RV_{i,t}-J_{i,t}$ ($J$ — `jump`, пропуск → 0; $RV$ после подстановки Д4); окна кончаются днём $t$: $C^d=C_t$, $C^w=\frac15\sum_{j<5}C_{t-j}$, $C^m=\frac1{22}\sum_{j<22}C_{t-j}$ — среднее ряда $C$, затем логарифм: `models_v2/gl3v/t1/feat.py:62-72`, `models_v2/gl3v/t1c3/c3_feat.py:12-15`, `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:30-32`.
$$\ln(RV_{i,t+5}+\varepsilon)=\alpha_i+\beta_d\ln C^d_{i,t}+\beta_w\ln C^w_{i,t}+\beta_m\ln C^m_{i,t}+u,\qquad F=\exp(\hat\alpha_i+X\hat\beta).$$
3 наклона + 17 свободных членов = 20 входов; доли $S=J/RV$ строятся в `k6d_block`, но отрезаны (`X[:, :3]`): `models_v2/gl3v/t1c3/c3_feat.py:15`. Оценка, шаги, $F=\exp(\ln\hat y)$ — как у FINAL (МНК, `het: fe`, режим `diss`, расширяющееся окно): `models_v2/gl3v/t1c3b/cb_engine.py:46-69`, `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:34-36`. При $C\le 0$ логарифм ограничен снизу $10^{-10}$ ($\ln\approx-23$): `models_v2/gl3v/t1/feat.py:13-15`.
База «без проверяемого блока» для контролей — K6x0: `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:51`.

расхождение: HAR-C в тексте диссертации отсутствует (в таблицах 3.1–3.9 только HAR-J: `docs/otchety/gl3v/DISS/ISHODNYE.md:23-30`); это модификация HAR-J (HAR-CJ без $J$-члена): `docs/otchety/gl3v/T1/C3B/SPEC_HARC.md:47`.

## 3. XGBoost
**Цель и потеря.** Обучается регрессия $\hat f(x_{i,t})\approx\ln(RV_{i,t+h}+\varepsilon)$ по квадратичной потере `reg:squarederror` (умолчание `XGBRegressor`); прогноз уровня $F=\max(\exp\hat f,\varepsilon)$: `models_v2/gl3v/t2/ctx.py:60-78`, `models_v2/gl3v/t2/steps.py:58-62`, `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:12`. Варианты цели `rel` ($\ln RV-\ln RV^m$) и `avg` в FIX не используются.

**Признаки (234 = 23 + 99 + 80 + 32).** Собственные акции 23 (RV, RSV±, RV утро/день/вечер, объём, close, BV, jump, rskew, rkurt, годовые RV/BV/jump, rv_d, rv_w, rv_2w, rv_m, rv_q, jump_lag1/5/22); секторные индексы MOEX 11×9 = 99; глобальные активы 10×8 = 80; макро 8×4 = 32: `docs/otchety/gl3v/TAB/CH2/2_5_bloki.csv:2-6`, `models_v2/gl3v/common/data.py:28-32`, `models_v2/gl3v/common/data.py:42-53`. Режим `mix`: 23 собственных из features_all + 211 внешних из PIT-матрицы `features_pit_v3`, родные NaN остаются NaN, $\pm\infty\to$ NaN: `models_v2/gl3v/common/data.py:93-138`, `models_v2/gl3v/t2/ctx.py:40-49`. Простая версия (8 входов `HARJ_D0`): $\ln$-признаков нет, подаются в уровнях $RV^d,RV^w,RV^m,J,J^{ann},J_{t-1},J_{t-5},J_{t-22}$: `models_v2/gl3v/common/data.py:24-25`, `models_v2/gl3v/t2/ctx.py:35-37`.

**Схема переобучения (спецификация `p1`, ранняя остановка).** Шаг $Y$: обучение — пары с $t^+\le 31.12.(Y-2)$, блок ранней остановки — пары года $Y-1$ с $t^+\le 31.12.(Y-1)$, деревьев $n=\text{best\_iteration}+1$ по RMSE на $\ln$-шкале, patience 50, потолок = `n_estimators` json диссертации (h1: 764) или 1000; дообучения нет: `models_v2/gl3v/t2/ctx.py:85-90`, `models_v2/gl3v/t2/steps.py:18-20`, `models_v2/gl3v/t2/steps.py:65-69`, `models_v2/gl3v/t2/steps.py:118-136`. Шаг $Y$ предсказывает все строки года $Y$. Три зерна 42, 43, 44; многозерновая версия — среднее потерь по зёрнам: `models_v2/gl3v/t2/spec.py:10-11`, `docs/resheniya/tolkovaniya.md:1048-1049`. Порядок строк — как у оригинала (влияет на `subsample`): `models_v2/gl3v/t2/ctx.py:1-5`.

**Гиперпараметры.** h = 1, 22 («точная»): json диссертации (`hp=json`, `max_depth` 8 при h1, lr 0,0301, `subsample` 0,552, …): `models_v2/gl3v/t2/steps.py:37-39`, `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:3-13`. h = 5: $H_0$ = `{max_depth 6, lr 0,04, subsample 0,7, colsample 0,6, min_child_weight 20, reg_alpha 0,1, reg_lambda 1, gamma 0}`, деревья по ранней остановке с потолком 1000 (`es1000`): `models_v2/gl3v/t2/spec.py:12-13`, `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:3-16`. Куб LHS-40 (X4b, переподбор внутри шага 40→15→6 по блокам) — диапазоны `models_v2/gl3v/t2/spec.py:44-46`, процедура `models_v2/gl3v/t2/search.py:31-45`; в FIX не закреплён (spec с `hp=x4b` для full не допускается: `models_v2/gl3v/t2/full.py:37-38`).

**Спецификации FIX.** h1 точная `T2-FULL` (234, p1, json, es_json) + КЛ2; простая `T2H.Kv` (8 входов, та же схема) + КЛ1; h5 простая `T2U.Kv.r2` (8 входов, $H_0$, es1000, p1) + КЛ1; h22 `T2U.Kv`/`T2-FULL` (p1, json, es_json), КЛ0: `docs/otchety/gl3v/T2/FIX/FIX_READY.md:5-34`, `docs/otchety/gl3v/T2/FIX/FIX_READY.md:8-12`, `models_v2/gl3v/t2/full.py:27-39`, `models_v2/gl3v/t2h/simp.py:1-3`.

**Поправка уровня (не в FIX XGBoost, класс S1–S4):** $F=k\cdot F_0$, $k_{S1}=\exp(\mathrm{Var}(e)/2)$, $e=\ln(y/F_0)$ по последнему блоку: `models_v2/gl3v/t2/level.py:27-39`. В FIX уровень задаёт слой КЛ (разд. 8).

расхождение: таблица 2.6 диссертации называет метрикой отбора QLIKE на валидации; в коде ранняя остановка идёт по RMSE (умолчание `reg:squarederror`) на $\ln$-шкале: `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:13`, `models_v2/gl3v/t2/steps.py:65-69`.

расхождение: `n_estimators` 500–2000 (docx) против потолка 764 (h1) / 1000 (h5) и фактических 52–207 деревьев; `reg_alpha`, `reg_lambda`, `min_child_weight` вне диапазонов docx (h1: `reg_lambda` 7,9e-06): `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:3-11`.

## 4. LightGBM
**Цель и потеря.** $\hat f\approx\ln(RV_{t+h}+\varepsilon)$, L2 (`regression`, умолчание `LGBMRegressor`); $F=\max(\exp\hat f,\varepsilon)$: `models_v2/gl3v/t3/core.py:68-76`, `models_v2/gl3v/t3/eng.py:127-129`, `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:28`. Параметры базы — json диссертации + `boosting_type`, `random_state`, `n_jobs=1`, `deterministic`: `models_v2/gl3v/t3/core.py:42-50`.

**Схема переобучения `P` с ранней остановкой (`esy=1`).** Для шага $Y$: обучение — пары с $t^+\le 31.12.(Y-2)$; блок ранней остановки — пары года $Y-1$ с $t^+\le 31.12.(Y-1)$ (в обучение не входит); `early_stopping(50)` по L2 на блоке; без дообучения; тест — год $Y$: `models_v2/gl3v/t3/eng.py:89-108`, `models_v2/gl3v/t3/eng.py:132-171`. Три зерна 42–44: `models_v2/gl3v/t3c5/fit.py:24`.

**Признаки.** Режим `mix_nan`: 23 собственных + 211 внешних из PIT-матрицы (234), NaN остаётся NaN (нативная обработка), $\pm\infty\to$ NaN; имена HAR-J запрещены: `models_v2/gl3v/t3/eng.py:53-73`, `models_v2/gl3v/t3/core.py:61-65`. Версия «23 признака»: `own_idx` (23 собственных): `models_v2/gl3v/t3c5/fit.py:59-63`.

**Гиперпараметры по шагам (S4, переподбор внутри шага).** Диапазоны LHS: `num_leaves` 4–255 (log), `min_child_samples` 5–200 (log), `learning_rate` 0,02–0,2 (log), `colsample_bytree` 0,4–1, `subsample` 0,5–1, `reg_alpha` 1e-3–10 (log), `reg_lambda` 1e-3–30 (log); LHS-100, отсечение 100→25→6, внутренние фолды $V=Y-1$ и $Y-2$, оценка QLIKE; выбор шага 2018–2021, 2017 — база: `models_v2/gl3v/t3/s4.py:1-6`, `models_v2/gl3v/t3/s4.py:21-30`. Для $Y\ge 2022$ — покомпонентная медиана выборов 2018–2021 (медиана лог для листьев, `min_child`, lr, $\lambda$): `models_v2/gl3v/t3/s4.py:95-105`, `models_v2/gl3v/t3c5/fit.py:33-40`.

**h = 1, `T3c5.F2f`.** Спецификация RG4 цикла 2 + поправка K1p: листьев вдвое меньше, `min_child_samples`×2, lr×0,5, `n_estimators`×2 относительно эффективных HP шага; $F=c_Y\cdot F_0$, $c_Y=\exp(\hat\sigma^2_{Y-1}/2)$, $\hat\sigma^2_{Y-1}=\mathrm{Var}_{ddof=1}[\ln(y/F_0)]$ на блоке ранней остановки шага $Y-1$ (при отсутствии — 1): `models_v2/gl3v/t3/c2core.py:116-131`, `docs/otchety/gl3v/T3/C2/chain_h1.json:65-66`, `models_v2/gl3v/t3/post.py:20-32`, `models_v2/gl3v/t3/post.py:52-60`. Ряд — геометрическое среднее зёрен $\exp(\overline{\ln f_s})$ (одно определение — среднее потерь, `docs/resheniya/tolkovaniya.md:1048-1049`): `models_v2/gl3v/t3/c2final.py:36-42`, `models_v2/gl3v/t3c5/fit.py:147-153`.

**h = 5, `US.L4` (рекомендована, 23 признака).** Спецификация S4b `T3-FULL` ($Y\ge2022$ — медианы HP), но 23 собственных признака вместо 234 (U5), и число листьев каждого шага $\to\max(2,\mathrm{round}(n/16))$: `models_v2/gl3v/t3c5/fit.py:43-50`, `models_v2/gl3v/us/lgbc.py:20-32`, `models_v2/gl3v/us/spec.py:22-24`, `models_v2/gl3v/t3c6/fit.py:36-41`; затем КЛ1.

**h = 22, `T3c3.F3` (NOES).** Ранняя остановка не используется: одна модель на шаг с $n=n_{json}$ деревьев (`ntrees=[n_json]`), обучение — пары по $P$-делению, блок $Y-1$ не участвует; ряд — геометрическое среднее зёрен: `models_v2/gl3v/t3c3/fit.py:45-46`, `models_v2/gl3v/t3/eng.py:137-146`, `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:88`. КЛ0.

расхождение: в таблице 2.6 (docx) метрика отбора — QLIKE на валидации, в F2f и US.L4 ранняя остановка идёт по L2 (`metric: l2`); QLIKE (пользовательская метрика) — только у NOES h22 по метаданным: `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:28`, `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:58`, `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:88`.

расхождение: у `US.L4` число признаков 23 (docx: 234) и параметры по годам (`num_leaves` 6–9, а не 31–127): `docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv:55`.

## 5. GJR-GARCH(1,1,1) (основная строка GJRZ = `M7z.GJRS`)
**Модель на 10-минутных барах.** $r_k=10^4\ln(c_k/c_{k-1})$ (б.п.), ночной разрыв оставлен; бар с $|r|>20000$ б.п. (IRAO 2015-01-20) $\to r:=0$: `models_v2/gl3v/m7/gjr.py:16-30`. Слот $s_k$ — «G» у первого бара даты, иначе «ЧЧ:ММ»; профиль $\bar s_{slot}=\overline{r^2}_{slot}/\overline{r^2}_{all}$ по обучающим барам (слот с < 100 наблюдений: 1); нормировка $\tilde r_k=r_k/\sqrt{\bar s_{slot(k)}}$: `models_v2/gl3v/m7z/gjr_close_fit.py:15-23`, `models_v2/gl3v/m7z/gjr_close_fit.py:30-42`. Нулевое среднее, нормальное распределение:
$$\tilde r_k=\sigma_k z_k,\quad \sigma^2_{k+1}=\omega+(\alpha+\gamma\,\mathbf 1[\tilde r_k<0])\,\tilde r_k^2+\beta\,\sigma^2_k,\quad \pi=\alpha+\tfrac{\gamma}{2}+\beta,$$
`models_v2/gl3v/m7/gjr.py:33-40`, `models_v2/gl3v/m7/gjr.py:56-58`.

**Подгонка.** Один раз на шаг $Y$ по барам даты ≤ 31.12.$(Y-1)$ (`arch`, maxiter 500, расширяющееся окно); допустимое решение: сходимость, решение ≠ старту, $\alpha,\alpha+\gamma,\beta>10^{-4}$, $\omega>10^{-6}\mathrm{Var}$, $\pi<0{,}999$; 4 попытки (старт `arch` + три объявленных $(\pi_0,\alpha_0,\gamma_0)$), при отказе — параметры последнего допустимого шага бумаги (`fallback`), иначе прогноза нет (`none`): `models_v2/gl3v/m7z/gjr_close_fit.py:53-96`, `models_v2/gl3v/m7z/gjr_close_fit.py:108-136`, `docs/otchety/gl3v/M7/GJR_CLOSE.md:9-13`. Внутри года параметры фиксированы, фильтр дисперсии причинный: `models_v2/gl3v/m7/gjr.py:76-77`.

**Прогноз дня $t+h$.** На закрытии дня $t$ (последний бар $N$): $\tilde\sigma^2_{N+1}$ из рекурсии, $E\tilde\sigma^2_{N+j}=V+\pi^{j-1}(\tilde\sigma^2_{N+1}-V)$, $V=\omega/(1-\pi)$. Типовой день — $K$ слотов, присутствующих в ≥ 50 % сессий года $Y-1$:
$$F_{i,t}^{(h)}=\frac{1}{10^{8}}\sum_{k=1}^{K}\bar s_k\,E\tilde\sigma^2_{N+(h-1)K+k}$$
(без калибровки уровня): `models_v2/gl3v/m7z/gjr_close_fit.py:45-50`, `models_v2/gl3v/m7z/gjr_close_fit.py:99-105`, `models_v2/gl3v/m7z/gjr_close_fit.py:126-135`, `docs/otchety/gl3v/M7/GJR_CLOSE.md:9-13`. Базовая версия `m7/gjr.py` — без сезонности, $\hat n$ = медиана числа баров 5 сессий: `models_v2/gl3v/m7/gjr.py:43-53`, `models_v2/gl3v/m7/gjr.py:80-84`.

**Упрощённые строки закрытия:** симметричный GARCH(1,1) ($o=0$) и дневной GJRD: `docs/otchety/gl3v/M7/GJR3_CARD.md:7-9`.

расхождение: диагностика «как печатано» — прогноз дня $t$ = $\sum\sigma^2$ баров дня $t$, одинаков для всех $h$, флаг сходимости не проверялся; основной ряд — прогноз вперёд с сезонностью (проверка шага 2019 — сверка с печатным рядом): `docs/otchety/gl3v/M7/GJR_CLOSE.md:24-25`.

## 6. LSTM и GRU
**Вход и цель.** Для бумаги $i$ и даты $t$ — последовательность $Z_{t-21..t}\in\mathbb R^{22\times21}$ стандартизованных признаков (21 признак: rv, rv_d0, rv_w0, rv_m0, bv, jump, rsv_pos, rsv_neg, rskew, rkurt, rv_morning, rv_midday, rv_evening, rv_IMOEX, rv_RVI, vix, sp500, brent, gold, key_rate_cbr, fed_rate); пропуск — последнее известное, начало — 0; среднее и $sd$ — по строкам до последней обучающей пары: `models_v2/gl3v/m7/spec.py:19-22`, `models_v2/gl3v/m7/nn.py:29-31`, `models_v2/gl3v/m7/nn.py:86-89`. Цель $\ln RV_{t+h}$, стандартизованная по обучению: $\tilde y=(\ln(RV+10^{-10})-\mu_y)/s_y$: `models_v2/gl3v/m7/nn.py:90-92`.

**Архитектура.** 2 слоя LSTM (или GRU), скрытых 64, dropout 0,2, затем $\mathrm{Linear}(64\to1)$ на последнем шаге: $\hat y=W h^{(2)}_{t}+b$: `models_v2/gl3v/m7/nn.py:19-26`. Потеря — MSE, Adam, lr $10^{-3}$, пакет 32; у LSTM — `ReduceLROnPlateau(patience 5, factor 0,5)` и обрезка градиента 1,0; до 50 эпох, ранняя остановка по MSE на валидации (patience 10), лучшие веса: `models_v2/gl3v/m7/nn.py:46-78`, `models_v2/gl3v/m7/spec.py:16-18`.

**Схема переобучения.** Одна модель на (бумагу, $h$, шаг $Y$, зерно): обучение — пары с $t^+\le 31.12.(Y-2)$, валидация — год $Y-1$ с $t^+\le31.12.(Y-1)$ (не входит в обучение), прогноз — все даты года $Y$: `models_v2/gl3v/m7/nn.py:34-43`, `models_v2/gl3v/m7/nn.py:81-101`. Итог по зёрнам 42–44: $F=\exp\!\big(\tfrac13\sum_s\hat y_s\,s_y+\mu_y\big)$ — среднее в логе: `models_v2/gl3v/m7/run.py:112-114`. Упрощённая версия — 32 скрытых нейрона вместо 64: `docs/otchety/gl3v/M7/NN3_CARD.md:7`.

расхождение: максимальное число эпох — 100 в docx, 50 в коде (`docs/otchety/gl3v/TAB/CH2/2_9_rnn.csv:8`, `models_v2/gl3v/m7/spec.py:16`); обрезка градиента и планировщик $LR$ — только у LSTM в коде, в docx — у обеих моделей (`docs/otchety/gl3v/TAB/CH2/2_9_rnn.csv:9-10`).

## 7. Гибрид (команда 4)
**Каналы и B0.** Три калиброванные самостоятельные модели горизонта: $H$ (HAR), $X$ (XGBoost), $L$ (LightGBM); $B0=\arg\min_{k\in\{H,X,L\}}M17^{dev}(k)$ — сильнейший калиброванный канал (выбор по М17 dev, D1 рядом): `models_v2/gl3v/t4c2/ladder.py:17-21`, `docs/resheniya/tolkovaniya.md:1039-1042`. h = 1: $H$=`T1U.K6x0`+КЛ1, $X$=`T2H.Kv`+КЛ1, $L$=`T3c5.F2f` (КЛ0); принят $B0=L$: `docs/otchety/gl3v/T4/C2/C2H1_CARD.md:7`, `docs/otchety/gl3v/T4/C2/C2H1_FULL_SPEC.md:7`.

**Шкала С и перевод.** Ступени считаются на шкале С (RV основной сессии 10:00–18:40, ≥ 42 бара); каналы переводятся множителем $L1$: $c=\ln\overline{(y/F)}$ по закрытым парам ($t^+<$ начала месяца), ≥ 126 сессий: $\ln F^{C}=\ln F+c$: `models_v2/gl3v/t4/c1_fit.py:47-48`, `models_v2/gl3v/t4/c1_stage.py:1-8`, `models_v2/gl3v/t4/c1_stage.py:76-86`, `docs/otchety/gl3v/T4/C2/C2_CARD.md:24`.

**Ступень D1 (принята на dev цикла 2, h = 1).** Состояние дня $d$ (по барам ≤ закрытия $d$): $D=10^4(\max_k H_k-\min_k L_k)^2$ — квадрат внутридневного размаха; $x_D=E_{\pi}[D]/RV$ — матожидание по 1000 перестановкам баров 2…K (бар 1 на месте): `models_v2/gl3v/t4/c1_m10.py:80-95`, `models_v2/gl3v/t4/c1_m10.py:131-138`. Поправка к базе $F^0$ ($=B0$):
$$h_{i,t}=\gamma_0+\gamma_1\tilde x_D,\quad \tilde x=\mathrm{clip}\Big(\tfrac{x-\mu}{s},-4,4\Big),\quad \gamma=\arg\min\ \overline{\Big[U e^{-h}+h\Big]}+\lambda\gamma_1^2,\ U=\tfrac{y}{F^0},\ \lambda=10^{-3},$$
$$\ln A=\mathrm{clip}\big(h;\min_T h,\max_T h\big)-\ln\overline{e^{\mathrm{clip}(h_T)}},\qquad \ln F=\ln F^0+\ln A.$$
$T$ — обучающие закрытые пары; $\mu,s$ (ddof = 1) по обучению; оператор $S$ нормирует среднюю поправку на обучении к 1: `models_v2/gl3v/t4/c1_stage.py:89-115`, `models_v2/gl3v/t4/c1_fit.py:55-87`, `models_v2/gl3v/t4c2/chain.py:32-33`. Месячные шаги `wf.walk(freq='M')`, поправка — после ≥ 252 закрытых сессий, иначе база: `models_v2/gl3v/t4/c1_stage.py:19-36`. Контроль D1r — $x=D/RV$ без перестановок: `models_v2/gl3v/t4c2/chain.py:15`.

**Цепочка и проверка.** Слоты P → X → R → W → N → D → G; ступень принимается правилом R1 по М17 dev (а)–(е); цепочка h = 1 — `['D1']` над $B0=L$: `models_v2/gl3v/t4c2/chain.py:14-18`, `models_v2/gl3v/t4c2/ladder.py:30-80`, `docs/otchety/gl3v/T4/C2/C2_CARD.md:54`, `docs/otchety/gl3v/T4/C2/C2H1_FULL_SPEC.md:7`. Итог full: М17 0,3689 на 39 488 ключах, цель 0,300 не достигнута: `docs/otchety/gl3v/T4/C4/C4_FULL.md:7`.

**Правило резерва.** Цикл 4 — последний; на h = 5 и 22 ступени не приняты ($F\equiv B0$), строка гибрида — «резерв = F последнего цикла» (h5: HAR-C, h22: LightGBM `T3c3.F3`, B0 по dev); резерв в достижения не входит, статус гипотез о гибриде при резерве — «недостаточно данных»: `docs/resheniya/tolkovaniya.md:1039-1042`, `docs/resheniya/tolkovaniya.md:1058-1066`, `docs/resheniya/tolkovaniya.md:1067-1068`, `docs/otchety/gl3v/STAT/DMF_CARD.md:25-31`.

расхождение: в диссертации «гибрид» — лучшая из ансамблевых конструкций V1–V7 (на рисунках 3.7–3.9 — V2/V6/V7 из `strategies_v3.csv`, прогнозов в репозитории нет); в расчёте главы 3 это B0 + ступень D1 на h = 1 и резерв на h = 5, 22: `docs/otchety/gl3v/DISS/ISHODNYE.md:50-52`, `docs/otchety/gl3v/T4/C4/C4_FULL.md:7`.

## 8. Калибровки КЛ0–КЛ6b и Λ1
**Общее.** $e=\ln(y/F)$; закрытая пара для прогноза с датой $d$ — пара с $t^+\le d$; до 60 закрытых пар $c=1$; итог $F_{cal}=c\cdot F$: `models_v2/gl3v/kal/pit.py:1-12`, `models_v2/gl3v/kal/pit.py:26-37`, `docs/otchety/gl3v/KAL/PROTOKOL_KAL.md:7-19`. Пары с $y\le 0$ не входят: `models_v2/gl3v/kal/pit.py:16-19`.

| вариант | множитель $c$ | группа |
|---|---|---|
| КЛ0 | 1 | — |
| КЛ1 | $\exp(s^2/2)$, $s^2=\mathrm{Var}_{ddof=1}(e)$ | все бумаги, свой $h$ |
| КЛ2 | $\overline{\exp(e)}=\overline{y/F}$ (Дуан) | все бумаги |
| КЛ3 | $\overline{y/F}$ (оптимум QLIKE по постоянному $c$) | все бумаги |
| КЛ4 | как КЛ3 | каждая бумага (<60 пар → 1) |
| КЛ5 | как КЛ3 по пулу трёх горизонтов | все бумаги, $h=1,5,22$ |
| КЛ6 | $\exp(m_d)$, $m_d$ — EWMA $e$, вес $0{,}5^{(k(d)-k(t^+))/126}$ | все бумаги |
| КЛ6b | EWMA самого $y/F$ с теми же весами, без экспоненты | все бумаги |

Реализация: КЛ1 `models_v2/gl3v/kal/pit.py:53-61`; КЛ2/КЛ3 `models_v2/gl3v/kal/pit.py:40-50`; КЛ4 `models_v2/gl3v/kal/pit.py:89-94`; КЛ6/КЛ6b `models_v2/gl3v/kal/pit.py:64-79`; диспетчер `models_v2/gl3v/kal/pit.py:82-96`; ячейки (модель × $h$ → допустимые варианты, «поправка уже включена») `models_v2/gl3v/kal/spec.py:38-56`; выбор варианта — на dev, толкование (30)/(24)/(31): `docs/resheniya/tolkovaniya.md:1102-1107`. Полураспад КЛ6 — 126 сессий, не подбирается: `docs/otchety/gl3v/KAL/PROTOKOL_KAL.md:19-21`.

**Λ1 (слой уровня гибрида C5, толкование (78)).** Функция `c8_level`, вариант A1: $c=\exp(\hat\sigma^2/2)$, $\hat\sigma^2=\mathrm{Var}_{ddof=1}(e)$ по закрытым парам ($t^+\le d$) с $t^+$ в последних 252 сессиях сетки дат (дат ряда ∪ $t^+$), < 60 пар → 1; применяется отдельно по бумаге (кадр бумаги) к ряду $G=\ln F$ последним; ряд с уже включённой КЛ Λ1 не получает: `models_v2/gl3v/t1c8/c8_level.py:18-35`, `models_v2/gl3v/t4c5/lam.py:1-31`, `docs/resheniya/tolkovaniya.md:1102-1107`.

расхождение: (78) и `t4c5/lam.py` говорят «252 последним закрытым парам»; в `c8_level.factor` окно — 252 сессии сетки дат (`k − window`), число пар в окне зависит от $h$ и пропусков: `models_v2/gl3v/t1c8/c8_level.py:23-30`.

расхождение: КЛ2 и КЛ3 — один и тот же множитель $\overline{y/F}$ ($\exp\ln(y/F)=y/F$), различаются только порядком операций с плавающей точкой: `models_v2/gl3v/kal/pit.py:45-50`; КЛ1 (расширяющееся окно) и Λ1 (252 сессии) — разные определения (толкование (78) оставляет КЛ1 в `t3c8` «как есть»).

## 9. Метрики и статистика
**QLIKE.** $\ell_{i,t}=r-\ln r-1$, $r=RV/F$, требуется $RV>0,F>0$ (4 строки с $RV\le0$ исключаются у всех): `models_v2/gl3v/common/evalq.py:24-27`, `models_v2/gl3v/common/evalq.py:30-63`, `docs/otchety/gl3v/PROTOKOL.md:17`. Строгое выравнивание рядов по ключам (иначе `KeyMismatch`): `models_v2/gl3v/common/evalq.py:41-57`.

**D1 и D2 (способ диссертации).** $D1=\frac19\sum_{Y=2017}^{2025}\overline{\ell}_Y$ — среднее годовых пулов строк; $D2$ — пул строк 2017–2025: `models_v2/gl3v/common/evalq.py:66-79`. Относительное преимущество $\Delta=(1-Q_A/Q_B)\cdot100\,\%$: `models_v2/gl3v/common/evalq.py:99-101`.

**М17 (основная агрегация Ж-312).** $M17=\frac1{17}\sum_{i=1}^{17}Q_i$, $Q_i=\frac1{n_i}\sum_{t\in W}\ell_{i,t}$ — средняя потеря бумаги за окно $W$; бумаг ровно 17, иначе отказ: `models_v2/gl3v/common/m17.py:20-34`, `models_v2/gl3v/common/m17.py:12`. Окна: dev 2017–2021, full 2017–2025 (t⁺ до 2026-02-27 по (60)): `models_v2/gl3v/common/m17_table.py:27`, `docs/resheniya/tolkovaniya.md:1044-1049`. Зёрна усредняются в потерях: `docs/resheniya/tolkovaniya.md:1048`.

**RMSE и MAE (таблица 3.8).** На уровнях RV, пул строк общих ключей, $\times10^{4}$: $RMSE=10^4\sqrt{\overline{(RV-F)^2}}$, $MAE=10^4\,\overline{|RV-F|}$; зёрна усредняются в потерях: `models_v2/gl3v/tab3/metr.py:45-54`, `docs/otchety/gl3v/TAB/MET_SPEC.md:16-19`. Диагностика RMSE по $\ln RV$ — `models_v2/gl3v/tab3/metr.py:57-60`.

**DM, основной тест (толкование (45)).** Ряд $D_t=\sum_i(\ell^b_{i,t}-\ell^a_{i,t})/(17\,n_i)$, $\sum_tD_t=M17(b)-M17(a)$ ($a$ — новая, $b$ — база): `models_v2/gl3v/stat/core.py:47-60`. Лаг $L=h-1+\lceil4(T/100)^{2/9}\rceil$; $\hat\gamma_k=\frac1T\sum(x_t-\bar x)(x_{t-k}-\bar x)$, $\widehat{LRV}=\hat\gamma_0+2\sum_{k=1}^{L}(1-\frac{k}{L+1})\hat\gamma_k$; $DM=\bar D/\sqrt{\widehat{LRV}/T}$; поправка HLN $\sqrt{(T+1-2h+h(h-1)/T)/T}$; $p_1$ — одностороннее «новая лучше» по $t_{T-1}$: `models_v2/gl3v/stat/core.py:63-98`, `docs/otchety/gl3v/STAT/DMF_CARD.md:7-9`.
**DM, справочные способы.** Простое $t$ по пулу строк (как в диссертации), Ньюи–Уэст с лагом $\max(h-1,1)$ по дневному ряду средней разности (нормальное $p$), Дрисколл–Края: `models_v2/gl3v/common/stats.py:18-75`; одностороннее $p_1=1-\Phi(t)$: `models_v2/gl3v/common/stats.py:13-15`.

**Бутстрап.** Совместный стационарный (Политис–Романо), единица — дата целиком, средняя длина блока $\max(22,2h)$, циркулярно, $B=9999$, seed 2811; $p=(1+\#\{\bar D^*-\bar D\ge\bar D\})/(B+1)$; $\Lambda^*=100(M17^*_a/M17^*_b-1)$: `models_v2/gl3v/stat/boot.py:15-33`, `models_v2/gl3v/stat/boot.py:48-75`. Не меньшая эффективность (42): $\Lambda\le0{,}5\,\%$ и 90-й процентиль $\Lambda^*\le1{,}0\,\%$: `models_v2/gl3v/stat/boot.py:78-86`. Старый блочный бутстрап $D2$ с блоком $\max(h,10)$: `models_v2/gl3v/common/stats.py:78-103`.

**Холм.** $p^{adj}_{(j)}=\max_{i\le j}\min\{1,(m-i+1)p_{(i)}\}$, $m$ — объявленное число гипотез семейства (не число строк): `models_v2/gl3v/common/stats.py:106-122`. Семейства $m$: основное 9, расширенное 9, «новая против первоначальной» 12: `models_v2/gl3v/stat/final_stat.py:13`, `docs/otchety/gl3v/STAT/DMF_CARD.md:25-31`. Статус «подтверждена» — оба $p<0{,}05$ (Холм и бутстрап): `models_v2/gl3v/stat/family.py:20-23`. MCS (Хансен) — справочно: `models_v2/gl3v/common/stats.py:125-153`.

расхождение: в диссертации DM — простое $t$ по пулу строк без поправки на зависимость между бумагами и перекрытие горизонтов (`docs/otchety/gl3v/PROTOKOL.md:31`); основной тест программы — по дневному ряду $D_t$ с лагом Ньюи–Уэста и HLN: `models_v2/gl3v/stat/core.py:63-98`.

расхождение: в тексте диссертации (п. 2.2.7) MSE/MAE определены на логарифмах, таблица 3.9 восстановлена только на уровнях RV ($\times10^4$); в программе принята версия на уровнях: `docs/otchety/gl3v/TAB/MET_SPEC.md:7-13`, `models_v2/gl3v/tab3/metr.py:45-54`.

расхождение (внутри программы, не с диссертацией): два определения DM — `common/stats.dm` (лаг $\max(h-1,1)$, нормальное $p$, $\hat\gamma$ с ddof = 1) и `stat/core.dm_from_d` ((45): лаг $h-1+\lceil\cdot\rceil$, HLN, Стьюдент, $\hat\gamma$ с $1/T$); протокол (`docs/otchety/gl3v/PROTOKOL.md:31-32`) описывает первое (бутстрап блок $\ge\max(h,10)$, 2000 повторов), итоговая статистика — второе ($\max(22,2h)$, 9999): `models_v2/gl3v/common/stats.py:28-37`, `models_v2/gl3v/stat/core.py:68-76`, `docs/otchety/gl3v/PROTOKOL.md:31-32`. В `models_v2/gl3v/stat/family.py:9` осталось `h1x: 3` против 12 в `models_v2/gl3v/stat/final_stat.py:13`.
