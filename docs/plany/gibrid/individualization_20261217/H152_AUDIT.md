# H152_P22: структурная индивидуализация 51 задачи

Аудит по G006_INDIVIDUALIZATION_20261217.md. Только код, карточки и ранее опубликованные source passports; новых forecast/target/metric/parameter arrays, сертификатов, full/test2019/OOS данных не читалось. Никакого обучения, подбора или изменения принятой модели. Числа ниже — константы алгоритма, не результаты оценки.

## Точная формула и роль имени P22

Исполнимый источник: `models_v2/gl3v/gibrid/krug150_152.py`, `inputs:15–28`, `sums:37–50`, `estimates:53–86`; карточка `kartochki/K153_155_krugi150_152.md`. Принятый объект — ветвь **n=152, k=22**. P22 обозначает общую силу стягивания k=22 среди зарегистрированных P5/P22/P63. Это не число индивидуальных параметров и не окно 22 наблюдения. Отдельно в его state input действительно используется окно оборота N22; совпадение числа не объединяет эти две роли.

Пусть F0=M L+D, K=f_harj, r=Y/F0, a=M(K−L)/F0. Все суммы ниже используют только ранее созревшие ответы **tp<t**, отдельно для каждой пары (branch,h); `sums` сортирует по tp и использует `searchsorted(...,side='left')`. История расширяющаяся, без decay/window. T2019 запускается с нуля, не из full (карточка, строки 5–7).

- g=clip(r−1,−1,7) a; H=a². Общий W=clip(Σg/(17+ΣH),0,1).
- Индивидуальный вес w_i=clip((Σ_i g+22W)/(Σ_i H+22),0,1).
- e=clip(r,1/8,8). G=(170+Σe)/(170+n), G_s=(17G+Σ_s e)/(17+n_s).
- U_i=(22G+Σ_i e)/(22+n_i); B_is=(22 U_i G_s/G+Σ_is e)/(22+n_is).
- **H152_P22=(M[(1−w_i)L+w_i K]+D) sqrt(B_is).** В коде `C=sqrt(B_is)`; буква B здесь не raw-RV baseline и не LightGBM field B upstream.

Это не независимая оптимизация 51 моделей: w_i и B_is — различные по бумаге, h, branch и времени причинные оценки, связанные общими W/G/G_s и одинаковыми priors. Они могут численно совпадать, например на пустой истории. Потенциально на каждую (i,h) есть один текущий w и до восьми state-specific calibration states, но **не девять свободных fitted coefficients**: все получаются фиксированными формулами из накопленных статистик. `C` не обязан быть 1 при пустой личной истории, если общая история уже накоплена; стягивание переносит информацию других имён.

## Что действительно индивидуально, а что принудительно общее

| Слой | Область оценки/данных | Свободная индивидуальная настройка? |
|---|---|---|
| Σ_i g,Σ_i H → w_i | ticker × h × branch × issue time | Индивидуальная online оценка веса, но общие k=22, pooled prior W и clip [0,1] |
| Σ_i e,n_i → U_i | ticker × h × branch × issue time | Индивидуальная калибровка с общим G, без собственного k/окна |
| Σ_is e,n_is → B_is | ticker × h × branch × state × issue time | Индивидуальная state-калибровка, одинаковые восемь состояний и sqrt |
| W,G | h × branch × issue time; все имена | Не ticker-specific; история других имён влияет на прогноз i |
| G_s | h × branch × state × issue time; все имена | Общая реакция состояния, не независимый личный коэффициент |
| State bit 1 | собственный последний known jump/RV ≥0.5 | Разные данные, общий признак/порог; не индивидуальная оценка threshold |
| State bit 2 | собственный turnover score N22 ≥ln2 после market median | Собственная нормировка и данные, общие окно/порог/market adjustment |
| State bit 4 | D_i,h,t>0 | Событие имени/горизонта; общая логика, не fitted private event coefficient |
| k, pooled priors, clips, sqrt, feature/state family | Все 51 задачи | Принудительно общие 22; 17/170; [−1,7]/[1/8,8]/[0,1]; sqrt |
| Архитектурный выбор n=152, P22 | Все 51 задачи | Один выбранный вариант, не 51 отдельных выбора архитектуры/HP |

На уровне H152 нет learned name-only коэффициента, общего для всех h: собственные накопления разделены по h. Name-only past features (собственная RV/jump/оборот/цена/DPS) — не такие коэффициенты. Нет отдельного learned horizon-only статического коэффициента H152: есть отдельно накопленные pooled W/G/G_s для каждого h и одинаковые constants. `parameter_scope.csv` содержит все 17×3 структурных строки; это инвентаризация наличия механизма, не значения θ.

## Наследуемые M, D, признаки и закрытые опоры

1. `inputs:17–24` берёт M/L из H147–149_W75, проверяет их точное совпадение и заменяет D=0.75 mean(J147,J148,J149). Вложенные J147/J148 — две календарные комбинации, J149 — среднее четырёх (`krug147_149.py:14,25–41,59–65`). Поэтому итоговые веса четырёх календарей **не равны**: первые две получают 0.75×5/12, остальные 0.75×1/12. Это фиксированные веса, общие для всех имён/h, не четыре обученных личных cash-response коэффициента.
2. D использует собственные dated cash/record сообщения и строго прошлую цену (`krug147_149.additions`, `krug39_41_core.attach_prices:36–40`). Календарные weekday/fixed-holiday варианты и shift h одинаковы для всех имён; разные события/цены дают разные D. География source/версия сообщения не подбирается по имени в H152. Source completeness/clock ограничения сохранены; данный аудит не создаёт нового допуска.
3. M наследуется из H135_E8. `krug135_137.scales:21–35` усредняет **9** M из n132–134×K2/K4/K8. `krug132_134.calculate:37–52` строит stress z=V*T*R/baseline: T — среднее девяти n105–107×L1/L2/L5; R — среднее трёх n108×N5/N22/N63. Константы caps, root/tanh формы и равные mixture weights общие, не выбираются по (i,h). V и старый D приходят из `krug120_122.layers:45–59` ← n87–89, а V ← n84–86×A/G/R. Старый D из этой цепи **заменяется** DVCA D в H152, но его другие upstream роли не следует стирать из графа.
4. Market/RVI inputs общие по датам; personal B/price/turnover, projected calendar и baseline ratio делают M различным по имени/h. Это входная гетерогенность, не доказательство индивидуального оптимального kernel/window. `krug120_122.SPANS` имеет horizon-specific наборы; ветвь levels этих кругов не вызывается при `krug132_134.layers`, поэтому нельзя приписать эти SPANS принятому M по одному импорту. В graph принятого M нужны фактически вызванные функции, а не все функции импортированного модуля.
5. Turnover bit: `krug141_143.daily:11–25`, `score:41–47` — доля денежного оборота после 17:30, log ratio к собственной lagged rolling median(22), затем contemporaneous market median при ≥12 имён, clip [0,ln4]. Для state используется Z141_N22, но **не** множитель exp(Z/8) прогноза H141_N22. Jump bit через `state66.design:66–83` имеет strictly observed<t. Общие thresholds и source fields; отдельного отбора признаков по 51 задачам нет.
6. **K=f_harj — закрытый HAR-J K14**, не новый собственный kernel XP. Source passport `source_closed_forward/REPORT.md:7–8` задаёт ID HARJ_K14.L6250.J5-6-8-10-12.W62.U125. Sibling `harj_centr/ct_spec.py` задаёт общие λ=.625, jump lags(5,6,8,10,12), окно62 месяца, k_up1.25, annual cadence12, N_MIN250. `ct_dvizhok.fit_ticker:58–74`, `forecast:93–117`, `run_test:122–140` оценивают OLS **отдельно по ticker,h,fit anchor/branch**; при этих пяти jump lags 10 коэффициентов (constant+RV1/5/22+J_current+5lags). Training extrema/mean для фильтра также индивидуальны. Общие архитектурные HP не становятся личными от того, что OLS coefficients личные. Код просмотрен, фактические coefficients/архивы не читались.
7. **L — закрытый LightGBM**, field B из H44, для h22 **non-k1** (`K138_140_krugi135_137.md:7–8`, `krug135_137:38–46`). Параметры деревьев/offset/gates нельзя назвать 17 отдельными моделями по наличию ticker-feature. В просмотренных h1/h22 producer `lgbm_nh1.steps.tr_step`/`lgbm_nh22.fit.fit_step` модель обучается на общей panel mask, без отдельного loop-fit по тикерам; h5 имеет seed ensemble (`lgbm_nhry.build:16–25`). Гиперпараметры, feature selection и layers зависят от branch/h/version. Полный каталог всех внутренних LG layers, per-name deviations/HP не восстановлен здесь: **UNKNOWN**, не утверждение, что вся закрытая модель полностью shared или полностью personal. Это требует отдельного code-only owner audit, без переобучения/открытия closed θ.
8. XGBoost не входит в численную формулу H152; его наличие в старой общей panel/universe selection не делает его третьим weighted component H152. Роль legacy selection/domain не равна роли прогностического слагаемого.

## Не смешивать H152 и новые DEV обозначения

`pair591.query:115–147` определяет **DEV B** как собственную mean22 положительных past RV при полном окне, иначе expanding positive mean; known-invalid IRAO исключён из mean, но не из ordinal keys. Это не LightGBM field B старого H44, не B_is калибровки H152 и не H152 forecast. На DEV B не является смесью закрытых компонент.

Собственный DEV **XP** — state/filter forecast `revisions596`→`repeat601.features`; **T0** — learned level correction XP через queue816; **C_J/L_J** — разные selected contrasts queue819 поверх T0. Буква J здесь код penalty mode, а не «HAR-J». `own_lj_core:97–124` строит B→XP→T0→L_J из own raw process/immutable mature teachers; **L_J НЕ closed HAR-J K14, НЕ LightGBM L**. `queue819.SETS['L']=O+[13,17]`; это конкретный private contrast design. Native quarterly/annual version clocks не тождественны clocks закрытых опор.

F835 — target-native kernel forecast, обученный на Y_h/L_J,h (`screen835.response:15–18`, `run:59–87`); это не новое имя H152. `a1_quality_io840.load:12–16` и `options_quality_refs841.OLD_RULES:8–10` дают B/XP/T0/C_J/L_J/.../F835/.../A1. **H152_P22 в списке 24 DEV quality rules841 отсутствует.** Поэтому проверка 841 против B/L_J не является проверкой против accepted H152 на DEV и не доказывает переносимость индивидуализации на H152. Данный аудит устанавливает различие формул, а не считывает новые значения/метрики этих рядов.

## Ограничения и следующий исполнимый вывод

H152 уже частично индивидуализирована по всем 51 задачам: closed K14 OLS coefficients, online component weights и state error calibration. Но selection architecture, priors, shrinkage, clips, state taxonomy, feature families, calendar combinations и их weights общие. Иерархия делает partial pooling явно; нельзя объявить его полезным/вредным каждому имени по одному исходнику. Для такого вывода нужны разрешённые DEV абляции/неподсмотренная проверка, а не новые цифры из закрытых рядов.

Не доказаны из source-only аудита: оптимальность общих constants; необходимость полностью отдельного fit; причинность каждого closed HP-selection clock; отсутствие всех personal LG gates; достаточная ранняя coverage всего H152 graph; новый final-допуск. UNKNOWN не заполняется current fit. Последующие существенные архитектуры описывает отдельный `ARCHITECTURE_SCOPE.md` (architecture owner).

Проверка результата: CSV содержит ровно 51 уникальную пару ticker×h, fixed17 и h∈{1,5,22}; каждая строка имеет одинаковую структурную схему, но не одинаковые значения параметров. Научные tests/quality/цели данным audit не пересчитывались.
