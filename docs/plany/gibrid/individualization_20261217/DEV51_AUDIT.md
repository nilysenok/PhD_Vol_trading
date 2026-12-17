# DEV-аудит 51 личной задачи: выпущенный опыт841

Область: только уже допущенные outer DEV2016/2018 таблицы опыта841. Новые
raw/source/NPZ/Y, отдельный тест2019 и закрытые метрики не открывались.
Новых fit, прогнозов, гиперпараметров и проверок значимости нет. Это полный
срез 17×3 данного опыта, а не ревизия всех прежних моделей/H152.

## Полная таблица и мера

[DEV51_841.csv](DEV51_841.csv) содержит ровно51 строку: каждый тикер × h1/5/22,
для обоих периодов и всех A841/LJ, L841/A841, S841/L841, S841/K841.
Сохранены n, W, взвешенный вклад, обычный средний личный QLIKE gain и
пара знаков2016→2018. Плюс означает снижение потери candidate относительно
control; минус — увеличение. Знаки по точному выпущенному числу, без нового
порога/селектора; эти описательные знаки не заменяют критерии допуска.

Источник gain — вклад имени в M17: W=1/17, g_i=(mean L_control−mean L_candidate)/17.
Поэтому личный gain=g_i/W=17g_i, а M17 gain=Σ_i g_i. В разных h исходные
числа наблюдений различаются: 2016 —251/247/230; 2018 —253/249/232.
Внутри каждого периода/h все17 имён и все7 контрастов имеют одинаковые n/W.
Проверены714 уникальных source rows, exact17×3×2×7, одинаковые samples и
телескопирование ALJ+LA+SL=SLJ для каждого имени. Суммы выбранных4контрастов
согласованы с обеими origin/target_date outer_totals (48 проверок, ≤1e−11).
Горизонты не суммируются в новую потерю; 51 задачи не считаются независимыми
статистическими наблюдениями одного эпизода.

## Что именно сравнивается

Здесь A841 — прежняя ordinary-head A опыта841, не новый state-space проект A.
У A/L/S личны3 KGE slopes β_i; intercept/calendar общие. L добавляет общий
level-spline и взаимодействия с календарём; S — одну общую shape slope.
K — тот же fit S с query shape u=0. Все используют одну paired-known
учебную меру и общие source/mask ограничения; cap применяется на выдаче.
У них нет личных CBOE slopes. β_i по h/cut индивидуальны, но shared block
и форма/штраф принудительно общие. Это описание frozen MATH_DRAFT/HEAD.

L/A и S/L включают переоценку β_i/shared nuisance: их gain не является
чистым source effect или эффектом pooling. S/K same-fit изолирует действие
замены текущего u в этом законе (включая cap/readiness), а не причинную
полезность источника. Ни один из четырёх контрастов не является matched
pooled-versus-independent обучением; causal ответ «sharing помогает»
по этим таблицам не идентифицирован.

## Личные выигрыши по горизонту

Медиана/min/max — средний QLIKE gain одного имени (не делён на17).
M17 — агрегат ровно данного h/периода.

| Контраст | Год | h | Лучше/хуже из17 | M17 gain | Медиана личного gain | min…max |
|---|---:|---:|---:|---:|---:|---:|
| ALJ | 2016 | 1 | 9/8 | +0.00027101 | +0.00119178 | -0.02850548…+0.01551004 |
| ALJ | 2016 | 5 | 11/6 | +0.00274306 | +0.00067854 | -0.02459744…+0.01995096 |
| ALJ | 2016 | 22 | 11/6 | +0.00889158 | +0.01643495 | -0.05956456…+0.04979785 |
| ALJ | 2018 | 1 | 3/14 | -0.01612134 | -0.01163536 | -0.05439482…+0.00402958 |
| ALJ | 2018 | 5 | 2/15 | -0.02836113 | -0.02213130 | -0.09043037…+0.00472725 |
| ALJ | 2018 | 22 | 3/14 | -0.02704975 | -0.01648477 | -0.10822888…+0.00870224 |
| LA | 2016 | 1 | 17/0 | +0.00177236 | +0.00183921 | +0.00022949…+0.00411403 |
| LA | 2016 | 5 | 6/11 | -0.00037180 | -0.00048276 | -0.00280674…+0.00197888 |
| LA | 2016 | 22 | 2/15 | -0.00315612 | -0.00427912 | -0.00911469…+0.00826819 |
| LA | 2018 | 1 | 2/15 | -0.00402592 | -0.00420012 | -0.01075165…+0.00141528 |
| LA | 2018 | 5 | 0/17 | -0.00629860 | -0.00416870 | -0.02494887…-0.00135150 |
| LA | 2018 | 22 | 4/13 | -0.00604588 | -0.00650065 | -0.02741477…+0.02388670 |
| SL | 2016 | 1 | 16/1 | +0.00031243 | +0.00034687 | -0.00000267…+0.00057451 |
| SL | 2016 | 5 | 16/1 | +0.00009684 | +0.00010180 | -0.00008105…+0.00023955 |
| SL | 2016 | 22 | 8/9 | -0.00000030 | -0.00000942 | -0.00048640…+0.00034750 |
| SL | 2018 | 1 | 17/0 | +0.00066249 | +0.00063812 | +0.00011602…+0.00131696 |
| SL | 2018 | 5 | 15/2 | +0.00074661 | +0.00070925 | -0.00007727…+0.00266345 |
| SL | 2018 | 22 | 2/15 | -0.00001889 | -0.00001703 | -0.00006842…+0.00001693 |
| SK | 2016 | 1 | 16/1 | +0.00034092 | +0.00040036 | -0.00002415…+0.00065105 |
| SK | 2016 | 5 | 16/1 | +0.00012305 | +0.00012789 | -0.00010272…+0.00030973 |
| SK | 2016 | 22 | 8/9 | -0.00001407 | -0.00003177 | -0.00059657…+0.00040161 |
| SK | 2018 | 1 | 15/2 | +0.00079133 | +0.00076858 | -0.00006166…+0.00169602 |
| SK | 2018 | 5 | 15/2 | +0.00096236 | +0.00078926 | -0.00024621…+0.00398124 |
| SK | 2018 | 22 | 3/14 | -0.00001894 | -0.00001576 | -0.00008147…+0.00003076 |

## Перенос знака каждой задачи2016→2018

++ — улучшение в обоих периодах; +− — улучшение сменилось ухудшением.
−+ и −− аналогично. Нулевых gains среди этих408 ячеек нет.

| Контраст | h | ++ | +− | −+ | −− |
|---|---:|---:|---:|---:|---:|
| ALJ | 1 | 1 | 8 | 2 | 6 |
| ALJ | 5 | 1 | 10 | 1 | 5 |
| ALJ | 22 | 2 | 9 | 1 | 5 |
| LA | 1 | 2 | 15 | 0 | 0 |
| LA | 5 | 0 | 6 | 0 | 11 |
| LA | 22 | 0 | 2 | 4 | 11 |
| SL | 1 | 16 | 0 | 1 | 0 |
| SL | 5 | 14 | 2 | 1 | 0 |
| SL | 22 | 1 | 7 | 1 | 8 |
| SK | 1 | 14 | 2 | 1 | 0 |
| SK | 5 | 14 | 2 | 1 | 0 |
| SK | 22 | 1 | 7 | 2 | 7 |

## Вывод для индивидуализации

A841/LJ: в2016 лучше31/51 задач, в2018 лишь8/51. Агрегат A841 лучшеLJ
на всех3 h2016 и хуже на всех3 h2018; одновременно личные исключения
есть в каждом h. Общего победителя по всем именам/горизонтам здесь нет.
L/A: h1 в2016 улучшает17/17, в2018 —2/17; h5 в2018 ухудшает17/17.
При этом h22 MGNT2018 имеет положительный личный gain около0.02389,
а MTLR — отрицательный около−0.02741. Одинаковая добавка не даёт
одинакового результата, даже когда M17 отвергает её.

S/L: h1 улучшает16/17 в2016 и17/17 в2018; h22 —8/17 и2/17.
S/K: h1 иh5 имеют устойчивое улучшение14/17 задач в обоих годах,
но h22 —лишь1/17; на h22 семь задач меняют плюс на минус.
Это свидетельство зависимости эффекта от горизонта/имени/эпохи в данном
выпущенном классе. Оно не даёт права hindsight выбирать лучшую head
по каждой из51 строки или объявлять источник универсально полезным.

Практическое ограничение следующего дизайна: явно различать личные
параметры, общие блоки и перенос информации; сравнивать sharing только
при matched training measure/source clock/control и личных результатах.
Нынешний полный51 срез следует использовать как аудит против глобального
предположения, не как обучающую таблицу будущего selector. Все старые
глобальные критерии качества и независимой проверки остаются в силе.

## Источники и проверка

Прочитаны только два released CSV и frozen текст постановки841; код не
декодировал NPZ/панели. Нового model admission или достижения целей нет.
- `docs/plany/gibrid/deep_841/compact_report/outer_names.csv` SHA256 `a1abefde631a30a6dc542d10d68ea4275703b6affcd5f7449e73ebb75e7e5da0`.
- `docs/plany/gibrid/deep_841/compact_report/outer_totals.csv` SHA256 `09025c43d994839f75935f548c54eff3beaac13cbe0703dc4c1db27b2cbacf74`.
- Frozen semantics: `prospective_841/MATH_DRAFT.md`, `HEAD.md`, `DEEP_PLAN.md`.

## Отдельный metadata-only H152 reader: static/pure ACK

`h152_metadata2018.py` и его toy проверены без настоящих payload reads.
Default deny действует до digest/reader; exact3 body SHA проверяются до
Parquet footer/projection; scanner запрашивает только ticker/date/tp.
Predicate и повторная проверка требуют2018 origin<target2018. Нет producer,
forecast/RV/parameter/loss projection; schema — лишь имена/типы полей.
Root flag и exclusive directory/intent сохраняют STOP/запрещают overwrite.
Primary toy PASS; независимый fake scanner с NaN/Inf numerical-poison
колонками подтвердил exact3 metadata columns и all-SHA-before-reader.
Это подготовительный ACK для root commit/run, не value-purpose grant и
не доказательство09:00 knownness H152. Общий LATE decision-time логически
возможен; исторический timestamp источника остаётся отдельным вопросом.
`h152_metadata2018.py` SHA256 `5d7f17224d83678d970f243886dc3031fd0c3dbfb78e66d783a4c9f553655aa5`.
`h152_metadata2018_toy.py` SHA256 `77bdc4959c7bc0eae72fc996e2a5cdc7b04659ad719642ac77f66140e6b5b562`.

## Bounded H1522018 values: static/pure ACK

Подготовка PASS: defaultdeny/exclusiveintent; обе metadata и все6 source/native SHA до numerical decode; Arrow predicate2018 до Python materialization, exact5 projected fields и finite native whitelist.
Primary toy и независимый fake authorized-flow PASS: future2019 NaN/Inf poison не возвращается, all8 SHA до projection/np.load, distincth/target/unit/key joins точны, повтор останавливается без overwrite.
Ни настоящие Parquet/NPZ, ни численные значения этим review не открывались; нет metric/producer вызовов. Это CURRENT_BYTES_ONLY identity purpose, не историческая signature или quality-допуск.
Общий LATE conditional benchmark не означает H15209. Backend page/decompression isolation не заявлена; интерфейс выдаёт только разрешённую проекцию2018.
Проверенные SHA256: h152_values2018.py=155ba5dedef6643bdb54ab359267f42bf07b4796c7bf5d550ae987fcf0480e23; h152_values2018_toy.py=d6568a7c65e99ed0608661ca79d3616c6e67f57d5ee0cf1c2d6aa2dc8b65ecfd; H152_VALUE_READ_PLAN.md=f9805d22822bf6a1fcadc47158196f62698691345b3c123c9133172929483c23.

## H152 descriptive2018: static/pure ACK

Формулы PASS: независимые NumPy sums на invented unequal-n подтверждают scalar QLIKE, equal17M17, per51 и явно pooled RMSE/MAE, три несуммируемых hindsight oracle classes. Строки не фильтруются по ошибке; исходный valid grid неизменен.
Fake full-flow PASS: defaultdeny, все5 SHA до numerical CSV parsing, exposure+flush до каждого из3 metrics, exclusive/nooverwrite и receipt3/51. Найденные4 ResourceWarnings устранены двумя with-чтениями; независимый повтор -Werror без warnings, формулы/пороги неизменны.
Actual values/metrics reviewer не читал. CURRENT archive full2018 не T2019-validation/09MSK; historical accepted signature не подтверждена. Нельзя выбирать A hyperparameters/families по этому full-result; formal admission/progress false.
Учёт: 3 новых descriptive baseline evaluations, candidate procedures0, counter228542→228545 только через receipt; старые841 receipts неизменны. Готово для root commit/одного actual run, не нового source/fit purpose.
Проверенные SHA256: h152_descriptive_math.py=064eeafc3c22d33a26eb5b2a7a5e5f6623e6c4f1dc633ee17fe54f2a6e954352; h152_descriptive2018.py=62c9ef3e8b3497cad370b0211c4cbc608e78c35fe82bad41f29084a6edaceb7c; h152_descriptive_toy.py=1fa7360b7d05baaccb01a7f8a83587f3a54b9ec238c941e7a71e5e05e9e0cdc0; H152_DESCRIPTIVE_PLAN.md=3e61b597a059aa62f12ff3228d8586935ccf49021d83f54aafd0b9406a14d403.

## Independent actual descriptive ACK

После freeze `255c5f403` root однократно выполнил мой `h152_descriptive_independent.py --actual-root-authorized`: EXIT0/PASS3 summary/51 per-name/oracles/receipt+counter; STOP/retry не было. Proof: `H152_DESCRIPTIVE_INDEPENDENT.json`. Повторных actual reads reviewer не делал; replay increment0, новых predictive procedures0.
На этом current-archive2018 H152 QLIKE ниже опубликованной LJ на h1/h22 и выше на h5; это не2019, не formal T-validation и не общий09 benchmark. Historical accepted byte signature и availability09 не установлены; нельзя выбирать гиперпараметры/семейства A по этому full2018 сравнению.
Annual name-constant и dynamic-origin oracle имеют разную гибкость и видят будущие исходы. Даже небольшой первый резерв не ограничивает весь динамический личный сигнал; больший второй не доказывает предсказуемость общего уровня или causal pooling benefit. Эти резервы несуммируемы и не задают достижимый выигрыш закрытого периода.
