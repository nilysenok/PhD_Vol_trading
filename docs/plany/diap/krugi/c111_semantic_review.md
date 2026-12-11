# C111 — fresh semantic review, только определения

Вердикт: GO только к подготовке полной prospective карточки с
root-selected E/Q/R policies ниже. НЕ code/R/V GO. Исходный research
в нынешнем составе 2 scientific candidates нельзя объявлять полным
кругом с 3 новыми идеями. До final prereg нужны пункты раздела 7.

Review не меняет design/старые карты/цели/ворота. Цены, actualN,
labels, fit, R/V и implementation source не читались/не запускались.
Сведения об aggregate R failures видны только внутри заданного
research; отчёты/их ссылки не открывались и для выбора не использованы.

## 1. Входы и граница доказательства

Полностью прочитаны CLAUDE/polnota/otbor_statistika и:
- research, 254 строки, SHA256
  99ba77124ea50bbabd13d7f413906e3c5ae083149e706622ddd61214db92fe7f;
- research GATES, 66 строк, SHA256
  ebbeb216c7c0ed7772670c07cd7533b5b09723e3b505c442b05ede2d4e64c13f;
- FINAL C109, 477 строк, SHA256
  facac10d9433279b300c43ace7af2e8699714a8feba0aed580bbee0bfdf860f0;
- FINAL C110, 406 строк, SHA256
  7e361f3e098c88d8b1951dc5d31760f44342388eb00f40f9fa4377e269eb1111.

Дополнительный prospective выбор root в этой сессии: три objective
policies на SAME joint/RETURN snapshots; шанс именно положительного
campaign surplus, не postratio>tau; fixed-goal ratio без удаления A0.
Это semantic addendum ДО карточки/counts/fit, не изменение design-файла.
Новизна проверена только против разрешённых определений109/110 и
явно раскрытого родства в research. Отсутствие повторов всех99кругов
не доказано; экономическая новая премия не установлена.

## 2. Sparse joint law и RETURN согласованы

При N>=1000 и exact count conservation суммы Nk=N, Nck=Nc,
Nick=Nic дают sumP0=sumPc=sumPic=1. Lambda>0 делает cell/ticker-cell
denominators положительными даже при пустой cell. Все массы>=0.
Это нормированная fitted empirical/shrinkage predictive law;
без отдельной вероятностной модели её не называть калиброванным
Bayesian posterior/confidence либо истинной условной вероятностью.

Support — union всех eligible observed(W,A); нельзя усекать A,
выкидывать zero-net active dates или заменять joint парой means.
Неизвестный будущий state имеет predictive mass0, но остаётся в
actual книге и следующем eligible train. Это риск модели, не censoring.
N0/COLD не вычисляет P0 или m0 через0; mean/law нужны лишь VALID.
Defined bad Y/W/A/price/numerics после strict purge =>ERROR до cold.
Все N/IDs/order/cutoff у histogram и RETURN должны совпасть.
Theta — exact rational mean Yticks после fees/TRUE RF; никакого
дополнительного вычета fee/RF на входе. W/A читают NOMINAL n/e,
а не excess, pooled17 net, profitable trades или Ucount.

## 3. Causal actual state и wholebook equivalence

Каждая actual policy имеет собственные wi,ai по FULL financial dates
строго<signal-date. Это не paper2014 seed, не текущий intraday знак,
не annual reset и не общее состояние E/Q/R. Snapshot alias разрешён,
actual state/book alias запрещён: разные admissions дают разные дни.
Завершённость даты означает весь own raw day, включая denominator
mean_ALLownbars, DPS/fees и carry; history/GLOBALK не reset.

No-sameday-reentry обязан опираться на ACTUAL observed exit-date,
а не на planned deadline/предполагаемый обычный следующий день.
Если старый overdue cap исполнился через gap/weekend в d, новые
entries в d запрещены. Source firstevent всё равно потреблён до
model/active/div/current guards; позднего replacement нет.

Доказательство wholebook: перед новой entry-date прошлый actual
campaign полностью закрыт на более ранней дате. Значит, ни одна
financial date нового campaign не содержит позиции/fees/DPS старого;
перед первым баром новой даты actual x_prev=0, как у isolated paper.
При SAME raw opens/closes/prevclose/div/GLOBALK/nextfill/B0 exit
совпадают x по всем own bars, затем n_d и нелинейный e_d=max(...).
Отсюда совпадают active/win indicators, W/A и Y по этим датам.
Missing own dates дают n=e=0 в обеих траекториях. Периоды кампаний
по financial dates непересекающиеся; поэтому counts аддитивны.
Overlapping TRAIN papers этим свойством не обладают и не складываются
в actual W/A. Общий source ID не означает executed actual campaign.

Это аналитическое доказательство под перечисленными условиями,
а не проверка существующего executor. В карточке и листе кода нужны
независимые knownanswers/mutations для gaps, cap, first observed exit,
v0, currentday leakage и whole-day reference; до R они должны пройти.
Нельзя объявить equivalence
эмпирически доказанным без них. Контрпример old net−.004 и new net
+.003 одной даты из research верно опровергает shortcut без запрета.

## 4. Prefix algebra и допустимые интерпретации

Определить ratio(w,a)=w/a при a>0, иначе0. Тот же zero-denominator
convention нужен и D diagnostic при ai=A=0, без epsilon/renormalize.
При ai>0 и tau=ri=wi/ai:
(wi+W)/(ai+A)−ri=(W−ri*A)/(ai+A).
При ai=0,ri=0 равенство также верно с ratio(0,0)=0.
Следовательно J=D при ri<=p только под fitted law и wholebook
условиями. Это finite cumulative prefix от actual start, не тождество
для каждого annual/report window и не guarantee long-run mean17.

При ri>p: J=D+(ri−p)*E[A/(ai+A)]. Поэтому J>0 допускает D<0.
Это сознательный goal-centred surrogate, не actual ratio-improvement
promise. D сохраняется диагностикой, не новым veto/подбором.
Ограничение tau=min(ri,p) является prospective policy, а не исправлением
основной метрики. Theta>150000 обязателен при любом покрытии/ri.
Даже true-model conditional expectation не гарантирует realized
RETURN/Sharpe/DD или simultaneous targets, тем более fitted law.

## 5. Три root-selected policy hypotheses

Во всех трёх один SOURCE/B0/X4/teacher/pool, lambda100, same rational
Pic/theta и SAME support/snapshot/current guards; RETURN theta>150000.
Goal p — точный decimal-percent CSV:289/500 S5,307/500 S6.
Это не три настройки порога и не три экономических источника:

E: принять при J=E[(W−tau*A)/(ai+A)]>0, zero denominator term0.
Q: принять при q=sumPic*1[ai+A>0 AND W−tau*A>0]>1/2.
   Равенство surplus0 не успех. Это шанс положительного ТОГО ЖЕ
   surplus. При ri<=p — own prefix-ratio improvement probability;
   при ri>p — goal-centred surrogate. НЕ P(postratio>tau).
R: принять при R=sumPic*ratio(W,A)>p. A0 mass остаётся с вкладом0;
   нельзя условно перенормировать распределение на A>0.
   Это expected campaign ratio, не current-prefix gain/mean17.

Различимость без рынка/fit/counts: следующие ровно заданные toy laws.
Обе прежние p принадлежат(.5,.7); во всех строках предполагается
отдельно положительный RETURN gate, не новая финансовая метка.
T1 ai10,wi5: (4,4) с2/5; (0,2) с3/5.
T2 ai10,wi5: (3,4) с3/5; (0,4) с2/5.
T3 ai20,wi10: (2,2) с16/25; (0,4) с9/25.
T4 ai20,wi14: (2,2) с2/5; (2,4) с3/5.

case     J          q      R       E/Q/R
T1       1/140      2/5    2/5     +/−/−
T2      −1/70       3/5    9/20    −/+/−
T3      −1/1100    16/25  16/25    −/+/+
T4-S5   83/11000    2/5    7/10    +/−/+
T4-S6   29/11000    2/5    7/10    +/−/+

Проверка T4: J=(19−30p)/220. T3:
16/(25*22)−18/(25*24)=−1/1100. Это точные рациональные тождества,
не доказательство observed support, calibration или profitability.
Попарно objectives дают разные действия при фиксированных исходах
и входных состояниях. Считаю их достаточно различными как ТРИ
prospective policy-гипотезы в данной ограниченной novelty scope.
Они могут оказаться сильно коррелированными; старый corr gate
применяется без waiver, после R их нельзя слить/переименовать в один
кандидат для уменьшения N. Успех одной не доказывает независимую alpha.

## 6. Schedule, controls и конечный бюджет

Jan1 selected eligibility/purge, затем defined validation, затем N.
JanVALID frozen и July request запрещён. Только чистый JanCOLD N<1000
даёт единственный Jul1 cutoff: JulVALID frozen, JulCOLD no-entry до
следующегоJan1; ERROR не cold/rescue ни при каком N. Lazy execution
использует именно Jan/Jul IDs, даже если первый callback появился
позже обоих cutoffs; не cutoff=первый event и не поздний добор1000.
Entry сохраняет exact cutoff/modelID/hash; новые fits не переписывают
actual историю/открытую кампанию. Exits неизменный B0, не learned.

E/Q/R, RETURN-only и B0matched имеют один VALID/COLD/error mask и
current/source/div/position/nextfill guards. В ablation отключается
predicate, не support/validation. COLD_NO_ENTRY во всех трёх типах,
не C110 COLD_B0. Это новое prospective schedule109+source110,
не repair/relabel старого110. Legacy PRIMARY views не меняются.

Исходный research8callbacks/14books корректен только для2science.
Если включить E/Q/R×S5/S6, первая prospective волна должна иметь:
6science +2uniqueRETURN-only +2uniqueB0matched +2legacy callbacks
с4views каждый =12callbacks/18books. RETURN-only и B0matched общие
для трёх objectives внутри стратегии: exact-ID aliases, не6клонов.
Четыре matched diagnostics не reserve winners при primary failure.

Новых fit bundle×3 нет: same pool/moments/IDs/cutoffs позволяют
один joint+RETURN snapshot на strategy/cutoff/lambda. <=28 central
requests за2strategies*7years*2cutoffs (включая cold requests);
JanVALID уменьшает число. Lambda50/200 onlysurvivors дают <=84
unique requests всего centre+2lambda values. Matched policies не
refit. Actual policies/books/attempts считаются отдельно: до12extra
neighbour science books при6survivors, не collapse из-за model reuse.
Все random/transfer/mechanism callbacks и ошибки — отдельный учёт
по прежнему протоколу; fake arithmetic не является measured N/DSR.

73 buckets=1pooled+4cells+68ticker-cells; каждый paper обновляет
3hist counts и3RETURN sums. Sparse support<=eligible N; grouped-A
J=sum(Ma−tau*a*Qa)/(ai+a) exact, Q/R тоже exact на полном support.
<=36000papers/strategy и calendar A-bound из research — loose bounds,
не подтверждённая поддержка/runtime; heavy exact-denominator toy
feasibility и sparse/no-tail-clipping обязательны перед R.
Cache создаётся после START owning callback; aliases не скрывают
политики/books. Selected bad invalidates bundle, не только неудобный
objective. Арбитрарные целые/доли должны сохраняться losslessly.

## 7. Что требуется ДО карточки и чего этот review не разрешает

1. Включить именно E/Q/R×S5/S6 в конечную карточку: exact6IDs,
   strict predicates/zero conventions/goalCSV hashes/one-axis neighbours,
  12callbacks18books и same snapshot/diagnostic alias protocol.
   Иначе прежний2candidate research не закрывает owner>=3newideas.
2. Termination и peer-context из старого списка не выдавать за два
   новых источника: они отвергнуты/родственны. Рассмотрение трёх
   направлений не равно выполненному round. Новизна E/Q/R — objective
   policies общей семьи; если найден точный прежний эквивалент,
   раскрыть его до prereg, не считать новым за счёт другого имени.
3. Перенести explicit wholebook/no-sameday-reentry proof и mandatory
   независимые synthetic mutants/references в карточку/лист кода.
   Pure implementation требует отдельного prereg/codeleaf; R требует
   пройденных synthetic/root CHECK и отдельного GO. Этот review
   ничего из этого не разрешает. Данные 111/actual counts/fit не открывать.
4. Не менять primary/secondary: size1, Sharpe>=1.5, все годы>0,
   мера/DD против прежнего normalized CUT fullraw PRIMARY, W5.7/1,
   corr<.7 во всех3видах/без.9waiver, обе secondparts>=1.2,
   random<=2/20, plateau/transfer/fulladmission прежние.
   Matched policies не заменяют primary и не становятся запасными
   кандидатами при отказе. После обоих разрешённых cold snapshots
   неизбежный full-cold год =>structural primaryFAIL до дорогого RUN.

После этих prospective текстовых условий математических блокеров
для подготовки карточки не нахожу. Это НЕ завершённый C111круг,
НЕ проверенная экономическая гипотеза и НЕ разрешение code/R/V.
Ни одна финансовая мера/основная цель не заменена surrogate objective.

## 8. Четыре прохода и полнота

1. Полное чтение/identity: отдельные bounded chunks, без truncation
   в окончательном чтении; source/data/implementation0.
2. Expert algebra: normalization/shrinkage/sameIDs, D/J равенство,
   abovegoal decomposition, currentday exclusion и disjoint-day proof.
3. Counterexamples: same-day fee contamination, E/Q/R toy divergence,
   cold/ERROR/lazycutoff и snapshot-vs-policy-state alias различия.
4. Clean reread: root chance event зафиксирован; бюджет12/18 и84
   не противоречит inherited gates; исходный research не выдан за
   выполненный круг/3источника. Нерешённых математических вопросов
   для стадии подготовки карточки нет; её конечный текст ещё нужен.

Закрыто7/7 semantic-review gates. Только2owned prose files изменены.
Новых implementation/tests/рыночных данных/actual N/fit/R/V/коммитов
не было; выполнены только документальные semantic и metadata CHECK.
