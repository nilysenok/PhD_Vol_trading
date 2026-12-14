# C113 — genuine stock-day background, future design only

Три causal hypotheses × S5/S6, общий новый background teacher.
Не карточка/prereg, не разрешение code/count/labels/fit/R/V.
Чисел поддержки/alpha/runtime не получено и не обещается.
C112 результаты не нужны/не читались; C111 frozen structural NO_GO
не исправляется: здесь другая prospective teacher population.

## 1. Входы, неизменное и ограничение новизны

Полностью прочитанные FINAL110/111 definitions reused по совпавшимSHA:
110:7e361f3e098c88d8b1951dc5d31760f44342388eb00f40f9fa4377e269eb1111;
111:5da765a1dd81f3b0b9c538802a622c4d717174626112300a93dc0161424eaa1c.
Sealed support report c111_support_from_c110.md прочитан целиком:
SHA48ec5cbd4c7a23a87669b0beed29085d43408c4dae701c0c1112fbb42c36f108.
Он установил native-only support failure; новых counts не извлекалось.
Его HASH/metadata не является проверкой будущей background поддержки.

Actual SOURCE/B0/X4,17long,x/17,source-first quota,common guards,
IRAO/rate/div actions,raw/full-day I/P/ST/.0005|delta x| точно110.
S5 R3-cross/volume2 и S6 zone-cross/volume3 не расширять ради entry.
Actual next OWN open, same signal date,<18,div-ban/v0/cap priority,
no reentry on actual exit-date/rightmark и B0 deadlines сохраняются.
Ни background покупок в actual портфеле, ни нового stop/exit/rank/
перевзвешивания. Рынок price-exogenous как в существующей книге.
2014 только features/paper; actual fresh2015 без позиции/pending2014.
R bounded2015–30.12.2021; actual2022+/V/holdout по старым воротам.

Source-only repeat screen:110M2 уже mean shrinkage native events;
111R уже campaign ratio gate; их не называем новыми премиями.
Новое общее предположение — transport generic overnight response
к rare native opportunity из иной, заранее выбранной population.
H1/H2/H3 ниже проверяют разные переносимые свойства/interaction,
не триlambda и не три новые economic sources. Точных синонимов
вне разрешённых110/111 definitions не исключаем; новой литературы нет.

## 2. Один PRE-DAY background clock, UNIQUE physical day

Universe — exact17 ticker FINAL110, case-sensitive ASC Unicode
codepoint order, индекс i=0…16; эта mapping immutable в manifest.
d — Moscow signal-date110. ordinal(d)=Python date.toordinal:
proleptic Gregorian, 0001-01-01=1; не Unix epoch/номер торгового дня.
На Mon–Fri дату d до её торгов известны ordinal(d),i и clock sets:
S5 start slots11:00,11:10,…,17:40 (K=41);
S6 start slots11:00,11:10,…,16:50 (K=36).
k=(ordinal(d)+i)modK; scheduled signal start s=11:00+10k minutes,
availability T=s+10min. Никакого seed/search/выбора по рынку.
Clock sets выведены из существующих signal windows110, не результата.
Даты с отсутствующим scheduled own bar или v<=0 пропускаются,
без replacement/поиска более удобного времени этой даты.
Один stock-day/strategy даёт максимум1 background opportunity/paper.

BG исключает native cross/volume2/3 как admission filter, но требует
тех же известных common A20/Q0/positive prices и readiness для X4
(A14/Vbar20/Wstd и прошлые standard даты). Undefined=>excludedreason,
defined corrupt=>ERROR. Не использовать будущую native opportunity,
её отсутствие, успешность, fillprice/наличие future fill при выборе s.
Следующий OWN raw open>=T,same d,<18 иdiv-ban как у native paper;
нет fill=>unexecuted, не loss/0label. На v0 open fill разрешён.

BG ID=(BGv1,strategy,ticker,d,scheduled_s). Physical support key=(ticker,d)
ВНУТРИ каждой strategy. Raw N=число UNIQUE closed physical stock-days,
каждый вес1. Nrows=Nphysical; clones/несколькоclocks на день ERROR,
не silentlydedup и не fractionally duplicated rows дляminimum.
Нет native additions/oversampling и объединения S5+S6 ради1000.
Selected order=(signal_time,ticker,BGID); canonical typed IDs,
c — tuple4 strict integer bits, z — strict integer bit (bool не int).
Сходные/перекрытые labels между датами/стратегиями зависимы;
1000rawdays НЕ обещает effectiveN1000 или confidence/независимость.
Pre-day schedule детерминирован, не равновероятный randomized sample.
Никакого importance factorK или постфактум веса по ликвидности.

## 3. ОДИН executable target definition at its OWN T

Каждый BGpaper — isolatedunit1 от своего next-own-open до B0:
S5 next Mon–Fri10:30,S6 next Mon–Fri10:10,hard6 прежний110.
Срок по actual BG entry-date; first observed open>=deadline,
через raw gaps/weekend,без future-calendar selector. Price rules нет.
Native paper той же стратегии в момент t имеет ТОЧНО ЭТУ ЖЕ
функцию holding/accounting, но другой entry/label, если t!=T.
Нельзя присвоить native сделке noon/BG payoff той же даты,
перенести fees/обрезать день или retime label к native bar.

Whole original entrydate…observed-exitdate INCLUDED, prevclose/x/DPS
и GLOBALK не reset. n=nominal I-net price+DPS−actualfees,RF вnнет;
e=max(mean_ALLownbars_date|x|,|lastownx_before_date|),missingown n=e=0;
Y=sum(n−e*corrected_rate/365*GLOBALcal),unit без/17;
a=1[e>0],w=1[a AND n>0],A=sum a,W=sum w,activezero не win.
Yticks=round_even(binary64(Y/1e−8)); W/A exact integers как111.
No sigma/variance/volume forecast, inverse-risk weights или new money.
Pending/unfilled/rightmark не closed0; label_end=следующая00:00
после OBSERVED exit-date. Future signal>=cutoff исключён ПЕРВЫМ,
потом strict label_end<cutoff,defined validation и rawNminimum.
Selected defined bad=>ERROR before cold, не skip/target imputation.

Все3механизма используют SAME BG IDs/order/targets/strictcutoffs.
Context features на каждом BG/native T — только closedprefix<=T,
не параметры backgroundclock, переиспользованные в иной native момент.
Новые targets никогда не вычисляются по старой actual trade выборке.

## 4. Малые fixed cells и известный holding context

На каждой opportunity X4 EXACT110 относительно собственного T/L*:
native levelsR3 либоWstd+.6A14 и causal prefix,не futureday VWAP.
Два прежних бита:v4=1[X4[1]>=4],d05=1[X4[0]>=.5].
Добавляем ТОЛЬКО заранее известные clock/calendar признаки:
h=1[signal_start−11:00>=window_length/2],
window_lengthS5=410min,S6=360min,равенствоlate;
f=1[nextMonFri(d)−d>1calendar day] (Friday),безfutureholidays.
Cell c=(v4,d05,h,f):16fixed groups. Полный X4 сохраняется, но
x2/x3 не fitted predictors здесь. Нет learned bins/group search.
Это контролирует известную часть lifetime/entryday exposure;
внутри-cell timing/market-regime differences всё ещё не устранены.
Rowweights1,без ticker intercept/stock ranking/дневного reweight.

Дополнительный H3 flag z_native(T)=1 ТОЛЬКО если SOURCE110
выбрал FIRST volume-qualified sourceID именно на этом closed bar T.
Считается known-prefix stream BEFORE model/current guards.
Если quota сгорела ранее, repeatedcross не z1. Если native event
появится позже в эту дату, z(T)=0; дневное HAS_NATIVE нельзя ставить
вместо z. Никакой дополнительной native teacher row в train.
На actual native opportunity с прошедшими guards z=1 по определению.

## 5. Три finite causal hypotheses, не threshold family

Во всех global rawN_BG>=1000 UNIQUE closed stock-days/strategy,
fixedλ100,same joint+RETURN bundle,никакого native-only head n<1000.
λ—prior strength,НЕ100 новых наблюдений. Ни minimum1000,
ни существующийtree minleaf100 не снижаются: здесь НЕТ деревьев.
Subcells могут быть пустыми по определению hierarchical estimator,
как110M2; это не fit отдельного native estimator с ослабленнымmin.

Exact moments: n,S=sumYticks и sparse joint countsK=(W,A) global/c;
native flag counts n_cz,S_cz дополнительно. Определённые всеselected
Y/W/A/c/z валидируются доsupport для всехmechanisms/matched policies.
m0=S/N; m_c=(S_c+100*m0)/(n_c+100).
P0(K)=N_K/N; Pc(K)=(N_cK+100P0(K))/(n_c+100).
m_cz=(S_cz+100*m_c)/(n_cz+100).
Fractions exact/reduced, arbitrary integers; no target rounding кромеticks.
Empty c=>global prior;empty z1=>m_c. N<1000=>no mean/no entry,
не fictitious rows/no stale model. Native new state mass0 не censoring.

H1/S5-1,S6-1: pooled context RETURN transport. На native вход
iff VALID/common AND exact m_c>150000. Предположение: часть
generic overnight response переносится после X4/time/calendar cells,
хотя BG не отбирался по native событию. Native gate остаётся реальным
предусловием торговли, не claimed information-free broad strategy.

H2/S5-2,S6-2: distribution of profitable/active dates transport.
Та же m_c>150000 И R_c=sumPc(W,A)*ratio(W,A)>p,ratio(0,0)=0,
p289/500 S5,307/500 S6. A0 mass остаётся,не ratioofmeans/renorm.
КонтрпримерH1: одинаковые Y и разные nominal win/active patterns
не меняют m_c, но меняютR. Это background-transfer версия111R,
не новый primary/гарантия mean17; coverage может ухудшиться.
No actual-prefix feedback/новогоτ здесь,не весь111E/Q переносится.

H3/S5-3,S6-3: native/background domain interaction partial pooling.
На native iff VALID/common AND m_c,z=1>150000. Предположение:
first breakout/zone transition несёт conditional effect сверх тех
же cell snapshots; редкие совпадения native с PRESELECTED BGclock
калибруют interaction с shared global prior. No new signal/tickerhead.
При actual z=1 разность m_c1−m_c=(S_c1−n_c1*m_c)/(n_c1+100).
При фиксированном m_c разные TRAIN c1 moments могут дать разное
решение H3; current already-burned bar не actual native comparator.
Если n_c1=0, H3=H1 по определению; это отсутствие идентификации,
не доказательство event alpha. Не добавлять native labels/другойclock
после обнаружения пустоты. Report inactive mechanism/duplicatecurve;
старыйcorr gate может отвергнуть H3 без waiver.

## 6. Clock/weights/ошибки — одинаковые для всех policies

Jan1 snapshot, strict closed BG labels сsignal>=2014; validation
до rawN. Только cleanJanCOLD получает единственный Jul1 cutoff;
JanVALID frozenгод/noJuly;JulCOLD no-entry доnextJan; ERROR неrescue.
Genericcaller years/None>=2015/fake2022,actual reader end30.12.2021.
Сначала позднего lazycallback всё равноFIXED Jan,затемеслинужноJul,
не cutoff=dateпервогосигнала. Snapshots/entry IDs immutable.
Все actual science/constant/ablated/B0matched имеют один VALID/COLD/
error/currentfeature mask. Cold=>NO_ENTRY,не sourceB0 fallback.
Background остаётся гипотетическим, не фактической exposure дляP.
Actual книги независимы, прежнийno-sameday-reentry обязателен;
сумма overlappingBG W/A/Y не является actual portfolio результатом.

## 7. Distribution shift: фиксированная past-only проверка

Target function одинакова atT, но P_BG(X,T,z)!=P_NATIVE(X,t,z=1).
Clock rotation не обеспечивает exchangeability,униформностьценовых
состояний или поддержку за краями c. Даже positiveBGmean может
стать negative native conditionalmean. Не обещаем alpha/поддержку.
Изменение native по времени/разреженностьz1/разная доляFridays и
неодинаковая доступностьstocks — обязательные disclosures.

Два transport diagnostics: models из immutable Jan2018 иJan2019
BGsnapshots, frozen на native blocks2018–21/2019–21 соответственно.
Если JanCOLD — diagnostic unsupported,не Julподмена/новыйfit.
Те же snapshots уже входят в main schedule; дополнительныхfits0.
На ВСЕХ defined executable NATIVE/B0 opportunities блока, не только
actual trades: unit eval weight1/paper, не macro17/active-day weighting.
Единая маска closed finite wholeteacher/X4; undefined/unfilled/rightmark
исключены с причиной, defined corrupt=>ERROR, не silent drop.
L_Y(m)=sum_j(m(c_j)−Yticks_j)^2/n_eval: exact Fraction, ticks².
H1 m=mc,H3 m=mc1,baseline=m0. No mixing raw Y and tick predictions.
L_R(R)=sum_j(R(c_j)−rho_j)^2/n_eval, rho_j=W_j/A_j if A_j>0 else0;
H2 R=Rc,baseline=sumP0*ratio; обе величины dimensionless Fractions.
Каждый native label собственноеT/wholeB0/label_end; rightmark exclude,
никакого переиспользования BGtarget при другомT или futurelabels вfit.
Это диагностика переноса, не основной P loss/новый кандидат.
Empty ticker не добавляет нулевой loss; n_eval=0 либо JanCOLD =>
UNSUPPORTED block, не pass/fail/equality. Strict smaller loss=>improved,
equal=>no improvement. Нужны улучшения на ОБОИХ supported blocks:
H1 vs m0; H2 RETURN vs m0 И ratio vs globalratio; H3 vs m0 И vsH1.
Иначе transport/increment не confirmed; это descriptive attribution,
НЕ новый primary gate. Blocks перекрываются, не независимые replicates
или CI. Малый N/uncertainty явно; не новый head сmin<1000.

Нелёрненные matched controls: B0 при том жеBGvaliditymask;
constant backgroundm0 (H2такжеglobalratio). Mechanism-offH2/H3=H1,
не отдельные reserve candidates. Fixed cyclic shift целогоinputtuple
(c,z) поclosedtrain rows ВНУТРИ ticker/sortedphysicaldates:
row j получает tuple row (j+17)mod n_i; targets/IDs/weights unchanged.
При n_i=0 нет rows/modulo; n_i=1 или17mod n_i=0 => только этот
ticker no-power, не весь null; n_i=18 => shift17. Refit только
этогоnegativecontrol,same cutoffs. Это НЕ causal feature для торговли,
а predeclared null; все rows доступны кfitcutoff,не future test rows.
Inference всегда ORIGINAL current native(c,z=1), без permutation,
future native labels или новых input rows. Joint/RETURN same mapping.
Если все непустые ticker mappings identity, весь null no-power;
иначе no-power раскрывается отдельно по каждому ticker, lag неизменен.
Нельзя выбиратьlag/clock/λ по diagnostic loss. Старые20random controls
дляfinancial gates остаются дополнительно,не заменяются этимshift.

## 8. Конечный бюджет, без claims actual N/runtime

Все ceilings ниже PER ROLE; BOTH=2×, без shared labels/teacher/fit.
Первая волна6science+2legacycontrols×4views=8callbacks/14books.
Survivors only: до2B0matched+4constant books+6shifted science books;
H2/H3mechanismoff=ужеH1. Верх20 financial callbacks/26 books.
Transport: ONLY если у стратегии есть central primary survivor,
один diagnostic callback/strategy, оба blocks внутри: <=2/role,
НЕ входят в20; core ledger <=22 callbacks/26 books PER ROLE,
BOTH<=44/52. START ДО первого native teacher/label-cache read/loss.
Нет survivor=>NOT_RUN/no attempt/no teacher; отдельное разрешение
target reads всё равно обязательно. Это не hidden pre-run.
Можно reuse qualified110 native wholepaper cache exact-ID/factSHA
по своей роли, только после отдельногоразрешенияtarget reads;
иначе отдельный заранееучтённый teacher. Не подменять им BGtrain.

Calendar upper BG<=8*262*17=35632physical stock-days/strategy,
<72k unique labels дляS5/S6 вместе; не гарантия eligible/closed1000.
Native diagnostic ceiling тоже<72k labels,но NOTfit observations.
СовпавшиеT/entry/exit/facts можноalias; разныеT всегда разныеtargets,
но physicalBGsupport не удваивается. Каждомуlabelсвойfullcontext.
Один shared bundle/strategy/cutoff/λ:<=28central requests,
same moments дляH1/H2/H3; no×3fits. NeighboursТОЛЬКОλ50/200,
общийλ обоихshrink levels,толькоsurvivors:<=84unique genuine bundles.
Shift controls centreλ100:<=28extra bundles =><=112total/role.
Constant/transport snapshots reuse, дополнительныхfitsнет.
Financial secondparts используют existing SAME annual bundles,
не frozen diagnostic Jan model вместо inherited secondpart policy.
<=12 secondpart callbacks/books (2×6); neighbours<=12 (2×6).
Итого этот staged ledger<=46 callbacks/50 books PER ROLE (BOTH92/100),
включая2 transport, но ДО random/transfer/robustness admission stage.
Последний сохраняет inherited gates: отдельный prospective полный
ledger/stress-loop budget в FINAL card ДО их запуска, не разрешён здесь;
не притворяемся, что22/46 — upper всего последующего исследования.
Это loose request bounds включаяCOLD,не measuredmodels/ETA.
49RETURN buckets=1+16c+32cz;17joint buckets=1+16c,
3RETURN count/sum и2joint updates/row, sparse support<=N.
Huge denominators/bitgrowth/time/peak проверяются наtoy BEFORE R.
Every owningcallbackSTART доteacher/cache/fit, aliases прозрачны,
каждый actualpolicy отдельный countedbook/attempt; no silentreuse.

## 9. Самый маленький path, проверки и неизменные gates

Не universal platform: один BGclock/sampler adapter к qualified110
wholeB0teacher; маленький exactcounter bundle49/17buckets;
три admission functions; существующий native runner/book/artifact IO.
Использовать qualified C111 exactvalue/fraction/codec guards где
совпадают semantics; не импортироватьWIP/менять frozen111/110.
Independent author/checker не делят fit/teacher/executor/book;
общие ETL/facts только раскрыто. Новыеsource<=500,function<=60.

Доcard: freshsemantic review3hypotheses/clock/shift/targets/budget.
Далее root prereg→purefixtures→authorized METADATA support count:
uniqueBGdays Jan2015/Jul2015; оба<1000 =>structuralrefusal,
без сменыclock/minimum/подмешиванияrare native IDs. Только затем
послеindependent/rootCHECK отдельныйRGO,никакого разрешенияздесь.
Fake>=1000uniqueclosed BGdays→truecounterfits→nativeall6nonzero
actions→bothrole8/14savedfullverify,безmock/labelclones.
Mutants:futureeventdefinesclock/z,HAS_NATIVEday,multiclockinflatesN,
missingbarreplacement,BGtargetreusedatnativeT,samebarfill/currentday,
wholeentryday/RF/fee doublecount,τ/Wratio renorm,shiftfuturelabels,
cutoffequality/ERRORcold/cachedsnapshot/no2014actualinherit.
Lossless chosenclock/physical IDs/moments/targetday components/
sourceflags/selectedcutoffs/rationalpredictions/aliasprovenance saved.

Main goals6metrics/years/мера/DD/W5 и allprimarysize1 gates110/111
НЕ ослаблены;corr<.7 все3вида/no.9waiver,обеsecondparts>=1.2,
20random<=2/20,plateau/transfer/fulladmission,старыйwinnerselection.
При primaryFAIL нет новых спасательныхточек/neighbours. Диагностики
не резервные winners; native/broad support не гарантирует эти gates.
Holdout02.03–10.11.2026 закрыт,вgl3-v/диссертацию ничего не пишется.

## 10. Четыре прохода и статус

1. Teacherpopulation/physicalsupport/knownclock/endalignment закрыты.
2. Expert: native vsBG distribution,knownclock/lifetime cells/weights,
   optionalprior неminwaiver иsameIDs/no newnative heads.
3. Counterexamples: laternativeflag/earlierquota,entrytimepayoff,
   emptyz1,overlappinglabels/currentday/missingclock/undefinedfit.
4. Clean reread:3differenthypotheses,49/17buckets/28-112requests,
   selecteddefinedERROR иoldgates unchanged; no support/alpha claims.
Первый draft282 SHA4e05e592… сохранён в fresh review ca29f4d6…;
исправлены B1–B4/C1/C2: loss/null/budget/epoch/attribution, без данных.
Design только к freshreview,не finalcard/code/count/fit/R/V GO.
