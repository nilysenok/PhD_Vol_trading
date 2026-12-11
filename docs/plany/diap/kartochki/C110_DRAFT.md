# C110 DRAFT — RETURN исходного события и оборот после ночи

DESIGN ONLY. Ровно3гипотезы × S5/S6, шесть центров.
Не final prereg: fresh semantic review/root-коммит ДО source.
Source110/tests/рынки/labels/fit/actual N/R/V здесь0.
Автор знает прежнюю R-only работу; полной R-слепоты нет.
Root сообщил слабость107 и support-долг108; собственных новых
результатов/пулов107–109 не читали и по ним числа не выбирали.
Все новые числа ниже авторские prospective, не литература.

## 1. Что именно возвращаем и чего не заявляем

Исходное СОБЫТИЕ, а не произвольный noon snapshot:
S5 confirmed R3-cross с volume2; S6 вход above-VWAP zone сvolume3.
Полный1734 —20компонентный портфель,355 — max3/delayed18/
второе отскок-правило. Они НЕ воспроизводятся этими центрами.
C110 — standalone source-event adapters, не точная модификация
полного legacy portfolio. Immediate next-open/fresh2015/fullraw/
units/rates/firstevent ниже — явные собственные policy решения.
Сохранение силы полного1734/355 НЕ обещается.
B0 — только заранее заданный контроль этого НОВОГО семейства;
его сила неизвестна, показатели1734/355 ему не приписываются.

M1 проверяет whole RETURN и распределение nominal net по датам
именно после source-event. M2 калибрует тот же event RETURN
малой иерархической shrinkage вместо сложной partition.
M3 освобождает позицию после наблюдаемого утреннего оборота
и проверки принятия исходного уровня, не по будущему среднему.
Ни новый pool, ни estimator/выход не доказывают новую премию.

Finite scope: FINAL C105–109 и research107; source c_signaly.py,
c_dvizhok.py,c_urovni.py,c_urovni_dop.py, чтение без import/run.
S5_1734_ROUTING.md и только id/hash/opisanie его R-config.
Реестр cel/reestr.csv: HEADER проверен отдельно, V-колонок нет;
v — версия схемы. Однократный definition-only screen выводил
только nomer/hash/opisanie/sha_koda; Rmetrics не выводились.
Старые C110s/V/razbor/test_locked не читались.

Близкие определения:355 first-zone/top3/18entry;371/382 уже
window exits;867 отбор по прошлому результату,868 ATR-weight;
876 partial exit.1734 содержит relativeindex/отбор/delay/рост-выход.
Поэтому простые часы, volume filter, window и predictor сами
по себе новизной НЕ являются. М1 родственен109M2/C25filter;
М2 — pooled/ridge109M3 и C28/29 из прежнего контекста;
М3 — оконным/событийным выходам и известным volume-clock
классам, включая C102 из прежнего контекста, не свежего чтения.
Нового exhaustive поиска99кругов нет; синонимы не исключены.
Whitelisted R-reports не использованы для настройки механик.

## 2. Главная книга и frame FINAL109 без изменения

17прежних бумаг, long-only x_i∈{0,1}, вес x_i/17, сумма<=1.
Без leverage/adds/topK/перераспределения отказавшего веса.
R2015-01-01…2021-12-30;2014 causal warmup/paper, actual2014=0,
fresh2015 не наследует pending/позиции paper2014.
Financial/execution — все bounded observed raw M10;
reader timestamp<31.12.2021, synthetic bars запрещены.
Standard=Mon–Fri10:00–18:59; история только завершённых дат<d.
IRAO forward units и C105 corrected effective-rate view прежние:
post20.01.2015 OHLC/DPS/100,volume*100; raw не менять.
New6 и normalized controls corrected; original refs legacy rates.
Четыре control versions и causal warmup-cut FINAL109 неизменны.

Fee .0005*abs(Δx) КАЖДОГО фактического изменения; tax/div/cash/
ставка/I/P/ST/6metrics/DD/мера/whole-series W5 без замены.
DD — п.п. накопленного contract net, не loss cash NAV.
Цели1.28/2.06;income1.8/3.7%;DD−1.9/−4.7;дни57.8/61.4%.
Teacher ticks не округляют actual книгу/первичные показатели.
P/S1/S2/R1/R2,A20=mean20TR,Q0=median20standard volumes как109;
21прошлая цена дляA20, zero-volume даты остаются, missing нет.
Common admission для B0, всех трёх actual policies и B0teacher:
finite A20>0,Q0>0 и цены finite>0. Это ПОСЛЕ выбора source,
не часть native readiness/поиска первого event в разделе3.
Сначала native stream выбирает и гасит первый volume-qualified
sourceID даты независимо от common A20/Q0/X4; затем окно,
common admission и явно нужные policy feature-guards.
Если A20/Q0 ещё undefined или равны0 — нет entry/executedpaper,
ID остаётся погашенным; поздний event не заменяет его.
Defined nonfinite/corrupt input — ERROR, не прогрев/новый поиск.
B0/cold не обходят common admission и current NO_FEATURE.

## 3. Native source-event: точные отдельные величины

Source view — STANDARD бары, не raw утро/вечер. Все OHLC v0
в source daily HLC/prevclose; volume не удаляет financial бар.
H,L,C — прошлый завершённый standard день, P=((H+L)+C)/3.
R3=H+2*(P−L), именно klass/den из c_urovni_dop.
Native A14=mean14previousTR, TR со второго дня; первый A14
на16-й наблюдавшейся standard-дате. Это НЕ A20 контекста109.
Vbar20=sum(previous20daily volume)/sum(previous20daily nbar),
не mean дневных средних, не Q0, не объём того же времени.
Определённые source volume должны быть finite>=0, не silentlyclip;
предсчётная synthetic сверка с native на этом домене обязательна.
SourceVWAP Wstd=Σstandard p*v/Σstandard v от начала даты,
p=((Hbar+Lbar)+Cbar)/3; текущий closed бар входит, v0 weight0.
Native reductions/sourceSHA/numpy/pandas versions фиксируются.

S5 raw long event: Cprev<=R3_current И C>R3_current.
S6 zone_t=[C_t>=Wstd_t+.6*A14_t]; raw event=zone_t&&!zone_prev.
prev — ПРЕДЫДУЩИЙ имеющийся STANDARD бар, даже прошлой даты,
как source arrays; S6 prevzone использует ЕГО Wstd/A14, не
пересчитанный сегодняшний W. На самом первом source bar event нет.
Неопределённая по прогреву previous zone даёт False, как native
NaN comparison; defined повреждённые inputs всё равно ERROR.
Readiness требует finite R3/Wstd/A14/Vbar20, A14,Vbar20>0.
S5 volume_t>=2*Vbar20; S6 volume_t>=3*Vbar20; текущий v>0.
Long only; short event не существует, повторный long не exit.

Источник quota = ПЕРВЫЙ ready volume-qualified raw event даты
на standard view. Он гасит день также до окна/при active/div/
NO_FEATURE/cold reject/unfilled; позднего replacement нет.
Простой cross без нужного volume не source event этого pool.
S5 окно signal-start[11:00,17:50), S6[11:00,17:00), какdescriptors;
не расширять включением последней границы. Один ID/бумага/день,
не каждый бар пребывания выше уровня, не repeatedcross samples.

НЕ переносим1734 portfolio/relativeindex/отбор/индексный фильтр,
не переносим355 top3/18entry/vtoroe; это явная граница адаптации.
Общий fixed нелёрненный B0 определяется ниже, не выбран по R.
Corr применяется самый строгий existing<.7, waiver.9 нет.
Единственный owner exception minute→window к этому не относится.

## 4. Availability, B0 holding и источники labels

МСК. Бар[s,s+10min); availability T=s+10min после close.
Все simultaneous closes T публикуются до решений/opens T.
Intent next existing OWN raw open>=T, same signal date и<18:00.
Нет такого fill/div-ban на actual fill-date =>cancel без fee;
не использовать будущую цену/наличие fill как source selector.
Не filled paper не label0; pending/rightmark не closed label.
На v0 open pending/cap исполняется; v0 close не price-event.
По одной позиции/бумагу; после полного exit новая лишь новой датой.

B0: принять первое допустимое source-event, x=1; без stop/target/
противоположного события/learned exit. Deadline S5=10:30,S6=10:10
ПЕРВОЙ следующей Mon–Fri даты строго после actual entry-date.
Это календарная инструкция без праздников/будущих OHLCV;
first observed own open>=deadline закрывает полностью.
При дыре следующий день до10:30 тоже может быть>=старого deadline:
его первый open исполняет cap, не выбирается будущий удобный слот.
Отличие от legacy «следующий фактически торговый день» раскрыто.
Hard6=10:00 шестой следующей будни; deadline=min(primary,hard6).
Даты deadline известны при entry; OHLCV их не передвигает.
На open cap отменяет entry/закрывает остаток, затем прочие exits,
затем entry. Цена гэпа не selector/fill по уровню; H/L не fills.
Правая граница — mark, без искусственного exit за2021.

M1/M2 используют один immutable SOURCE/B0 paper pool на стратегию.
Paper ID=(B0,strategy,ticker,signal_time), x=1 от исполненного
paper entry до observed exit-open EXCLUSIVE. Independent от actual
позиции/прогноза; каждый eligible source даёт максимум1paper,
политики/heads/соседи не создают клонов train ради minimum.
Все source/price/time/div/nextfill guards совпадают с actualB0;
firstevent не зависит от model readiness/прогноза.

## 5. Whole financial teacher, без новых денег

Наследуется точный isolated teacher FINAL109, не gross(logOout/Oin):
g_t=x_prev*ln(O/Cprev)+x*ln(C/O)+.87*x_prev*preparedDV_t.
n_d=canonical I nominal day net price+DPS−.0005*Σday|Δx|;
RF внутри I-net НЕТ. Полный own entry/exit financialday и prepared
prevclose/x/DPS context не reset на локальном window.
e_d=max(mean_ALLownbars_date|x|,|lastownx_before_date|).
GLOBALK union всех17rawdates; cal_d=d−prevGLOBALdate, first Kdate1,
не reset на entry/year. Missing own day: n=e=0 как P._okno.
s_d=(corrected_annual_rate_d/365)*cal_d;
Y=Σentrydate…exitdate INCLUDED(n_d−e_d*s_d), unit без/17.
Order/product/subtraction/reductions ровно109; ticks только teacher.

a_d=1[e_d>0],w_d=1[(n_d>0)&a_d]; U=Σ(2*w_d−a_d).
Active zero/negative net дают−1, positive+1, inactive0.
U — signed COUNT, не primary mean17 wins/active ratio и не
обещание57.8/61.4%. Actual неперекрытые кампании/P считают
свой aggregate net, не сумму overlapping paper labels/forecast.

Whole label_end=00:00 следующей календарной даты ПОСЛЕ observed
exit-date, когда полный financialday закрыт. M1 Y/U SAME IDs/end.
Pending cap/rightmark не закрывают label. Annual cutoff Jan1Y00:00:
signal>=2014-01-01,label_end<CUTOFF, строго; equal исключён.
Сначала structural eligibility/purge, потом вычисление/finite
validation только eligible defined samples. Будущая bad метка
не может испортить прошлый snapshot. Undefined warmup samples
excluded с причиной, не0target/добор; selected defined bad=>ERROR.
Order(signal_time,ticker,sourceID); pooled17 отдельно S5/S6.

## 6. X4 и numerics; без forecast-vol/peers/новой информации

Для первого source-event C=closed signal price,L*=R3 дляS5,
L*=Wstd_signal+.6*A14_signal дляS6; L* frozen на кампанию.
X=( (C−L*)/A14, volume_signal/Vbar20,
     (C−previous_standard_day_close)/A14, (C−Wstd_signal)/A14 ).
Нет raw-noon clock/C60/peers/rank/ticker/year predictor.
Пары X/Y формируются по наблюдаемому событию, не по old trades.
bin=#edges STRICTLY<value; equality в нижний bin.
Signed features0/2/3 edges(−2,−1,−.5,0,.5,1,2);
volume feature1 edges(0,1,2,3,4,6,8); восемь bins.
Нет fit bins/CV/quantiles/clipping/volatility targets.
SourceATR14 только past scale/zone, не прогноз σ/variance/risk.
Undefined current feature =>NO_FEATURE/no entry, не cold backoff.
Defined nonfinite/invalid price/overflow =>ERROR, не coerce/skip.

Yticks=round_even(binary64(Y/1e−8)), Uticks=1000000*U exact.
Signed rational round_even half ties к чётному; arbitrary integers,
никакого int64 wrap/epsilon/округления основной I/P/ST книги.

## 7. M1/S5-1,S6-1: RETURN + финансовая day-utility исходного event

Два обязательных heads на SAME source/B0 IDs,X4,cutoff: Y иU.
32squared-residual trees,depth2,shrink1/4,minleaf100 ACTUAL rows;
Ntrain>=1000 whole papers, не duplicated weighted copies/nodes.
F0=round_even(Σticks/N); stage residual=ticks−Fprevious frozen.
Node split fASC,k0…6,bin<=k vs>k,оба child n>=100.
Max G=SL²/nL+SR²/nR,strict G>Sparent²/nparent; рациональное
cross-multiplication; tie smaller f,then k. BFS root,left,right.
Leaf update round_even(Sleaf/(4*nleaf)); predictions обновить
после целого дерева; все32/zero-trees сохранить, no early-stop.
Не sklearn/sharedfit; checker делает свой arbitrary-int predictor.

VALID_PAIR entry iff FY>150000 И FU>0; .0015 margin УЖЕ ПОСЛЕ
actual paper fees/RF, повторно .001 не вычитать. B0 holding frozen.
Centre θU=0, единственные соседи−.25/+.25 expectedday:
FU>−250000 / >250000, Ymargin/support/holding неизменны.
Родство109M2 очень близкое: те же два targets/гейт, но единица
возможности — исходный vol-qualified breakout вместо noon recovery.
Это проверка переноса двухголового отбора к другому eventfamily,
не новый алгоритм/доказанная независимая премия.
Контрпример109: нет noon-C<P, но есть позже R3+volume event;
109RECOVERY не покупает, C110 может. Это лишь отличие policy.

## 8. M2/S5-2,S6-2: shrinkage event RETURN, не ещё одно дерево

Гипотеза: magnitude/volume original breakout несут переносимый
RETURN response, а raw per-paper means слишком нестабильны.
Калибруем pooled prior→eventcell→paper-cell, не ищем лучшиебумаги.
Cell c=(1[volume/Vbar20>=4],1[(C−L*)/A14>=.5]), четыре клетки.
Это известные signal primitives, fixed thresholds доR.
N>=1000 whole closed B0 papers стратегии; N/selected IDs те же,
что M1, Yticks те же. U не участвует в этой модели/решении.
Global m0=S/N, S=ΣYticks. Для cell n_c,S_c и ticker-cell n_ic,S_ic:
m_c=(S_c+λ*m0)/(n_c+λ);
θ_ic=(S_ic+λ*m_c)/(n_ic+λ), centre λ=100.
Все sums exact integers, m/θ exact reduced rationals denominator>0.
Пустая cell/paper-cell даёт свой prior по ОПРЕДЕЛЕНИЮ estimator;
не подстановка stale model/no-fit/искусственных observed rows.
Не claim minleaf100: у этого собственного estimator нет дерева;
все существующие tree min1000/leaf100 НЕ меняются.

VALID entry iff exact θ_ic>150000; B0 holding, одинаковые fees/RF.
λ100 — pseudo-strength shrinkage, не100 observed labels/эмитентов.
Соседи ТОЛЬКО λ50/200, Ymargin/cells/Nmin прежние. Moment sums
можно reuse с exactID alias, но каждый neighbouring policy учитывается.
Коэффициенты/priors fixed до следующего годового cutoff.
Нет historical winning-paper selection/group ranking/pool enrichment.
Родство C25/C28/29 и ridge109 названо; не новый source по estimator.
Контрпример: перестановка labels между двумя тикерами при сохранении
pooled X/Y меняет θ_ic, но не pooled107/109tree на том же X/Y.
Это проверяет partial pooling, не доказывает переносимость премии.
12transfer: unknown ticker n_ic=S_ic=0, использовать m_c того же
frozen snapshot, не refit/new group; прежний diagnostic weight protocol.

## 9. Prospective cold-only B0 backoff, M1/M2

Один scheduled fit-state/стратегию/центр/year Jan1; generic years
caller-supplied, years=None observed years>=2015, включая fake2022.
R producer только2015…2021, реальные2022+ закрыты воротами.
Ленивый fit на первом callback>=cutoff использует ТОЛЬКО Jan1 IDs.
Нет July rescue/refit/per-event добора1000 в этом новом C110.
VALID Jan1 frozen год; текущий n не меняет policy посреди года.

Сначала purge/defined-validation всех выбранных rows, затем support.
Пустой defined pool валиден для классификации COLD, mean не считать.
Только чистый N<1000 =>COLD_TRAIN: fixed B0 entry без ML gate,
при ВСЕХ source/time/feature/div/position/nextfill guards выше.
Не reuse прошлый learned fit и не снижать1000/leaf100.
Для M1 SAME IDs обоих heads: COLD_PAIR одновременно, один B0 intent,
не blended learned/cold head. Divergent counts =>ERROR.
ПриN>=1000 numerical/defined-data error =>ERROR и propagate,
не B0; current undefinedX=>NO_FEATURE, не B0; ошибки до support
также не получают backoff. Invalid files/labels не «cold».

Каждый entry сохраняет effective mode COLD_B0/VALID_PAIR/VALID_SHRINK,
cutoff/modelID/sourceID/hash; actual exits B0 не зависят от нового
no-fit/Jan1. Model absence2015 больше не означает forced cash year,
но положительный год не гарантирован: сам fixed B0 может проиграть.
Это НОВОЕ prospective изменение policy110, не repair107/108/109.
Научный риск: до достаточного N результат в основном B0 и не
удостоверяет пользу ML. Режимы/даты/entrycounts раскрывать отдельно;
primary/gates не менять, cold gain не объявлять learned alpha.

## 10. M3/S5-3,S6-3: освобождение после наблюдённого утреннего оборота

Нелёрненный policy, Ntrain/model/cold не требуются. Вход как B0,
L* и Q*=Q0 frozen на signal. q=.10*Q*, соседи ТОЛЬКО.05/.20.
Основная гипотеза: eventlevel должен быть принят встречным новым
оборотом после ночи; время фиксированного утреннего выхода не
показывает, успел ли этот обмен произойти. No forecast daily volume.

На первом observed own RAW дне строго после actual entry-date
начать отдельные V=Σv+,S=Σp*v+ с первого его rawбара; не signalday
и не позже выбранного удобного утра. Weekend raw тоже наблюдение.
RAW означает все имеющиеся00:00–23:59, не standard10–18.
На entry V=S=0, clock_start_date unset; первый postentrydate open
задаёт дату clock без использования ещё не закрытого OHLCV.
Reset только при полном закрытии/новой кампании, не ежедневно.
На последующих raw датах accumulator НЕ reset; лишь cap ниже.
Positive close после entry увеличивает V/S по фактически прошедшим
postentry-nextdate bars; v0 вес0 и перехода не создаёт.
Суммы binary64 LEFT-TO-RIGHT raw timestamp; defined nonfinite
V/S/p/ratio =>ERROR, не false-acceptance/fallback/обнуление.
At first positive close V>=q проверить acceptance:
C>=L* И S/V>=L*. Если false — полный next-own-open exit.
Если true — ACCEPTED; этот close не выполняет вторую ветку.
На СЛЕДУЮЩЕМ positive close после acceptance:
если C<L* ИЛИ V>=2q — полный next-own-open exit;
иначе держать до следующего такого close/cap. РавенствоC=L* держит,
но V=2q даётexit. Один исходный бар/одно решение, overshoot не
делить на виртуальные сделки; если V>=2q уже на первом тесте,
принятая позиция ждёт следующего positive close или cap.
После signal-entryday volume НЕ попадает в morning accumulator.

M3 deadline=18:00 первой следующей Mon–Fri даты после entry,
hard6 тот же; first own open>=deadline закрывает до close/clock,
даже v0/через календарную дыру. Нет future total-day volume.
Первый postentry бар уже просроченного cap — сразу exit поopen,
не проверять acceptance его ещё неизвестным close.
Entryday нет price-stop/target, как B0; капитал ограничен x=1.
Это conditional inventory-release, не guaranteed execution VWAP:
exit по следующему реальному open, не по S/V/цене L*.
Release known-as-of именно close_end наблюдённого теста; cap
известен с entry. Кроме Mon–Fri арифметики внешнего/будущего
календаря и условия «завтра есть торги» нет.

Родство оконным371/382 и volume-duration классам очевидно.
Не тот же сдвиг часов: одинаковый clock/lastC и разные уже прошедшие
volume/S дают разные exit; future volume не участвует. Независимость
от старых volume-clock источников НЕ доказана данным whitelist.
Новая литературная атрибуция/доходность не заявляется.

## 11. Controls/ablations, допуск неизменный FINAL109

Первый R только6центров+2legacy controls×4views:8callbacks/14views.
Все6metrics/years/R1/R2/W5/мера/primary conditions сохранять.
PRIMARY normalized-cut-fullraw corrected size1, не старый scaledpair.
Все simultaneous size1: SharpeEW>=1.5,каждый2015–2021>0,
мера<=PRIMARY,DD не глубжеPRIMARY,W5Sharpe>=.7S5/1S6.
Fail=>никаких neighbours/ablations/спасательных pool/model/часов.

Survivors: corr<.7 daily net,W-FRI net,daily total+rate со всеми
разрешёнными описаниями только R. Исключения.9 нет даже если
сигнал похож на старую базу. Secondparts2015–18→2019–21 и
2015–17→2018–21 каждая Sharpe>=1.2;20random лучше<=2/20;
neighbours Sharpe>=.85centre,все годы>0,мера<=centre+.05;
12transfer>=половиныSharpe,прежние W5/plateau/fulladmission.
Random same entrycount/бумага/год и holding, без refit forecast;
exit±1bar только стресс, не выбираемый кандидат. No survivor=>Vнет.
Выбор min прежняя мера,tie lexicographic ID; новые waiver не вводить.

Matched ablations доR: для M1 выключить BOTH learned predicates,
M2 выключить shrinkage predicate, M3 заменить exit на B0 deadline.
Во ВСЕХ случаях один и тот же B0 artifact/strategy, не три новые
идеи/не три вычисления; выполнять лишь после survivor, counted once
с прозрачным reuse/IDalias. Он не reserve-кандидат при primary fail.
Сравнение с B0 нужно для атрибуции, не новая primary льгота.

## 12. Feasibility и доказательства до любого вычисления110

Только calendar arithmetic:2014 имеет261Mon–Fri, максимум4437
ticker-days;1000разных закрытых papers требуют>=59полных dates
даже при17signals/день. Реальные crosses/volume/окно/closure уменьшают
поддержку; нижней гарантии1000нет. Не считать repeated bars/nodes
от одного source для искусственного прогрева. Actual support0reads.
Общий2014–2021 loose upper8*262*17=35632<36000/strategy;
два уникальных B0teachers<72k whole labels, не4heads-клона.
M1 annual2heads×2strategies×7=28fit requests; M2=14small momentfits;
M3=0. Requests включают COLD, не обещание реальноtrained models.
M1 upper28*32*2*4*36000=258048000hist updates, не ETA/actualN.
B0nextweekday cap: conservative<=5ownfinancialdays/window и721
ownM10 с prevcontext; two teachers<=51912000bar-visits upperbound.
Все bound не получены из рынка и не обещают profitability/support.

Source context/prefixes once; teacher window/full-history isolated
reference EXACT Y/U/ticks на toy gaps/div/tax/carry/max-exposure.
No fullmarket I-run/копии whole arrays на каждый label. Cache после
START первого owning callback, immutable IDs/SHA reuse во втором;
each centre свой START/actual book, не hidden pre-run B0strategy.

Перед source: fresh semantic review firstevent/native A14 vsA20/
volume mean/zoneprev/overnight deadline/M1/COLD/shrinkage/M3clock
и root prereg. Перед R independent known-answer models/actions/book,
fake>=1000labels через настоящие обаfits,integer ties/longtails,
cellprior/n0/nonfinite/error-not-cold,generic2022/annualstrictpurge,
future OHLCV/labels/vol/rate/action не меняют past X/fit/positions;
M3firstbar/overshoot/v0/missing/cap priorities/nextfill без futureVWAP.
Both-role8/14 production fake→saved-only no-repair проверка всех
source IDs/selectedwholelabels/cutoffs/modes/n/moments/trees/
predictions/clock/V/S/acceptance/pending/fills/fullpositions/book/
rate/ranking/reduceddays/metrics и exact identities/branch decisions.
Current source/facts/goalCSV/units/rates/libraryenv SHA freeze,
root CHECK/commit/separate GO до любого probe/fit/R; errorsfsync,
durable START/counting,immutable partial outputs,никаких silentrepairs.
N/DSR не поддерживаются этим design-листом. Старые109/source/цели
не меняются; source1100,R1100,V0. Это проект для review, не открытие.
