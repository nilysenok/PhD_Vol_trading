# C108 DRAFT — единица RETURN, цена капитала, KEEP против EXIT

Только документальный проект root:3 механизма × S5/S6, шесть центров.
Никаких данных/actual pool counts/fit/моделей/стратегий/R/V/кода.
Не разрешение реализации или RUN. После draft — fresh semantic
review, root prereg commit, независимая синтетика, отдельный GO.
Новые числа ниже собственные prospective константы, не результаты
подбора и не литературные параметры. Прогнозы σ/variance/volatility,
tail-risk и quantile-risk запрещены во всех шести центрах.

## Governing definitions и ограничение новизны

Прочитаны final C107, c107_nonlinear_return_research.md,
определения C105/C106. Старые C108s/razbor/V, широкие поиски,
котировки/сохранённые fits/results не читались. Нового finite screen
старых сеток нет; наследуется честная ограниченная граница C107:
ранние1–9 не покрыты, отсутствие синонимов не доказано.
Источник алгоритмической формы — только уже сохранённая full-text
запись GKX2020 в research note107. Новые первичные источники,
доходность/параметры/теоремы литературы здесь не присваиваются.

M1 меняет размерность mean RETURN и наблюдаемый cost context,
а не источник премии patient recovery107. M2 переоценивает цену
контрактного занятого капитала сегодня на прежней fixed policy,
а не предсказывает будущую ставку/риск. M3 оценивает paired
добавочную стоимость уже открытой кампании; это не fresh-investment
rank107 и не Bellman-optimal continuation105. Новое feature/label
не объявляется доказанной независимой премией. C106 exp-pastbooks
также не равнозначен прогнозу наших paired future action outcomes.

## Деньги/данные/единицы: C107 без ослаблений

17 прежних бумаг, long-only x_i∈{0,1}, вес x_i/17,
Σx_i/17<=1, без доливок/leverage/short/перенормировки после reject.
2014 только features/виртуальные labels, real x/pending2014=0;
fresh real2015 не наследует paper позиции/заявки2014.
Основной R2015-01-01–2021-12-30, full observed raw M10;
standard Mon–Fri10:00–18:59, завершённые даты строго<decision-date.
P/S1/S2/R1/R2, mean20TR A с21 завершённой датой, Q0 median20
с сохранением zero-volume дат, preparedDPS/GLOBALK как C107.
IRAO forward units/C105 corrected effective rates и четыре control
views точно прежние; original refs остаются legacy, не alias.
Action/audit/policy/source/goalCSV/номинальные+calendar rate SHA
фиксируются до R. Rate/unit изменение не смешивать в «чистый unit effect».

Главная книга I/P/ST, fee .0005*abs(Δx), dividend/tax/cash/RF,
серии/W5/годы/6метрик/DD/мера не меняются и не округляются.
DD — накопленный contract net, не потеря cash NAV.
Цели1.28/2.06;income1.8/3.7%;DD−1.9/−4.7;дни57.8/61.4%.
Teacher ticks только для обучения, не замена финансовой книги.

## Clock и общие price policies

Каждая fresh opportunity — own positive-v raw11:50 Mon–Fri,
доступный12:00. Missing/v0 =>нет сегодняшней opportunity,
не переносить clock. Max1paper/бумага/день/политика и1actual intent.
После actual0→positive→0 новая actual кампания лишь новой датой.
Paper pool независим от actual позиции, fitted scores и покупки;
разные paper IDs могут перекрываться, но никогда не суммируются.
Guard/no-fit/div/cancel погашает opportunity, второго события нет.

Next existing OWN open>=decision_time, same signal date и<18:00;
нет fill =>unexecuted, не0label. Div-ban на actual fill-date.
Выходы/cap исполняются на v0 open/любую raw дату. На positive-v
entry-close уже проверить stop/target; gap entry за барьер не отменяет
реальный fill и не даёт выдуманную цену. H/L не выбирают порядок.
Cap отменяет entry/закрывает остаток раньше других fills;
forced price exit на close раньше learned exit/нового entry.
На каждой общей availability T публикуются ВСЕ закрывшиеся бары,
потом peers/features/decisions, потом допустимые opens T.

H-deadline=18:00 H-й следующей Mon–Fri даты строго после entry-date;
hard-cap6=10:00 шестой следующей будни; deadline=min обоих.
Нет праздников/будущего расписания/выбора ликвидной даты.
Первый observed own open>=deadline исполняет cap через любую дыру.
Right mark/pending cap не closed label. Новые A/Q не нужны для
frozen hard exits. Реальная позиция всегда одна unit на бумагу.

Policy RECOVERY: S5 Z=P, S6 Z=Wsignal; guard Csignal<Z;
freeze target=Z,lower=Csignal−A*,A*=A на signal, H=3.
Policy ACCEPT: S5 Z=P, S6 Z=Wsignal; guard Z<Csignal<Z+2A*;
freeze target=Z+2A*,lower=Z−.5A*, H=2.
Обе закрываются positive close<=lower или>=target следующим open,
иначе deadline/cap6. Это ровно price/holding policies107 M1/M2;
никаких дополнительных price/volume guards. C,Z,A конечны,
C,Z,A>0; нижний барьер не фильтровать новой проверкой lower>0,
которой в этих policies107 нет. Если lower<=0, положительные цены
его не достигают; target/cap продолжают работать, без clipping.

## X: наблюдаемые признаки и fixed bins

Pointwise X8 C107 без M3 relative-centering: zP=(C−P)/A,
zW=(C−W)/A,r=(C−C60)/A,q=prefixv+/Q0,b=mean sign(Cj−Pj),
q−median(qj),r−median(rj),(P−W)/A; порядок0…7 неизменен.
W по closedraw prefix текущей даты,p=((H+L)+C)/3,
v+=max(v,0), LEFT-TO-RIGHT binary64 sums;>=6positive bars.
Все raw closed bars до availability T входят в prefix, v0 вес0.
C60 — последняя positive quote as-of T−60min той же даты,
age к T−60<=20min. Для fresh T12 это C107 as-of11.
CONT ниже использует ту же формулу на своём T, не noon value.

Peers — ВСЕ другие primitive-ready,>=8, не выбранные восемь.
Каждый имеет own past P/A/Q0,positive quote as-ofT same-date
age<=20min,C60 as-ofT−60 same-date age<=20min,>=6positive prefix.
Peer prefix доT, не до последней positive quote; readiness не
рекурсивна. b из целой суммы signs/ticker ASC; median binary64
с (vL+vR)/2 для чётного n. Missing не заполнять будущим.
Ни общий фактический clock всех17, ни rank/topK не требуются.

8bins/#edges СТРОГО меньше value; equality идёт в нижний bin.
Signed0,1,2,5,6,7 edges(−2,−1,−.5,0,.5,1,2);
q3 edges(0,.25,.5,1,2,4,8); b4(−.75,−.5,−.25,0,.25,.5,.75).
Никакого fit edges/quantiles/clipping/winsorization/CV.
Past standard semantics/source versions точно C107/c103_inputs;
nonfinite defined sample invalid/no-fit, no-dropna/no добор.
Undefined warmup/readiness не label0 и не bin0.

## Финансовые whole labels и availability

Каждый paper ID=(policy,strategy,ticker,signal_time) независим.
Unit ledger начинается original actual paper entry-open, x=1
до observed policy exit-open EXCLUSIVE, иначе0. Original entryfee
и exitfee реальные, DPS/tax как I. Prepared previous own close/x
и весь own financial day context не reset на локальном window.

n_d=I nominal net price+DPS−fees, RF внутри n_d НЕТ.
e_d=max(mean_ALL_ownbars_date |x|,|x_prev_before_date|), как I.
GLOBALK — union observedraw dates всех17. cal_d=d−prevGLOBALdate,
first full K date=1; не reset на entry/новый год/локальный window.
Missing own dayrow: n_d=e_d=0 по P, не calendar interpolation.
True effective nominal rate k_d и s_d=(k_d/365)*cal_d.
Whole UNITEXCESS y=Σ(n_d−e_d*s_d) entrydate…exitdate INCLUDED,
без/17; actual portfolio mapping/округление book как C107.
Сумма LEFT-TO-RIGHT GLOBALdate, product/subtraction в порядке107.

label_end=00:00 календарного дня ПОСЛЕ observed policy exit-date,
когда весь финансовый dayrow закрыт. Pending/rightmark не closed.
AnnualY fit только signal>=2014-01-01,label_end<01.01.Y00:00;
равенство cutoff исключает строку. ВСЕ defined closed samples,
без sampling/sign/profit/model/actual-position filters.
Order fresh=(signal_time,ticker,centreID); CONT=(signal_time,
ticker,paperID,node_time). Фиксировать этот порядок до fit.
CONT signal_time — исходный noon signal paper, не node_time.
Overlapping papers/nodes коррелированы; не объявлять их iid.

Каждый head отдельно pooled17, expanding annual fit(Y),minimum1000
своих selected rows,minleaf100. Generic policy/heads/continuation/
snapshots API принимает caller years; years=None берёт наблюдаемые
годы входного calendar>=2015, включая synthetic2022+.
Для ЛЮБОГО Y strict label_end<01.01.Y и entry-year snapshots
обязательны, не hardcoded только на семь исследуемых лет.
R producer ЯВНО задаёт years2015…2021, семь fits на head,
70basefits всего и reader cutoff30.12.2021. Это не расширение
reader/gates: V producer/API здесь не создаётся, реальные2022+
рынки/fit закрыты до отдельных ворот. Короткий fake2022 fixture
для purge/старого active snapshot обязателен до freeze.
Все heads RETURN/DURATION-means: прежний107 binary200+200
не применяется к непрерывным targets, не заменяется sign-balance.
Без1000/валидного target или X =>no-fit текущего года, без stale
fit для НОВЫХ entries. Финансовое исключение ERROR, не no-fit.
Active хранит entry-year snapshots, новый no-fit их не заменяет.
Ticker/year/calendar encoding и будущие ставки не predictors.

## Один fixed predictor: integer32-stage depth2 C107

Ровно32stages,shrink1/4,minleaf100,depth2; noCV/early-stop/seed.
Для каждого head свой target_ticks и свой residual tree, не сумма
SSE targets разных единиц. F0=round_even(sum ticks/N), residual
ticks−Fprevious; произвольные целые, не silent int64 overflow.
Split f ASC,k0…6,bin<=k; children>=100; G=SL²/nL+SR²/nR;
только strict gain над Sparent²/nparent; рациональное exact cross
multiplication; tie smaller f then k; BFS root,left,right.
Leaf update round_even(Sleaf/(4*nleaf)), residual внутри stage
не обновляется между узлами; prediction update после целого дерева.
Zero-tree сохранять, все32stage обязательны. Half-to-even signed
rational integers как107, никакого sklearn-fit/shared author fit.
Financial-book не округлять. Float→ticks: binary64 division,
затем round_even; overflow/nonfinite =>ERROR/no-fit как107,
не coerce/cast/drop row. Checker сам scalar bins/targets/splits.
Размеры F=10 M1,F=8 M2/freshM3,F=12 CONT заданы ниже.

## M1 — RETURN в наблюдённой cost-dimensional единице

S5-1/S6-1 используют RECOVERY H3 без изменения pool/holding.
a=binary64(A*/Csignal)>0, оба известны на signal, не entry-open.
a — наблюдённый прошлый scale, НЕ prediction σ и не размер позиции.
Teacher z=binary64(y_UNITEXCESS/a), ticks=round_even(z/1e−8).
X10=X8 плюс feature8=a и feature9=fcost=binary64(.001/a).
.001 — известный unit roundtrip fee; label уже ПОСЛЕ всех actual
fees и TRUE RF, fcost только predictor, не второй вычет комиссии.
a edges(0,.005,.01,.02,.04,.08,.16);
fcost edges(0,.0125,.025,.05,.1,.2,.4), те же8bins/equality policy.
fcost — детерминированная функция a, не независимая информация.
Normalized squared-loss меняет вес ошибок nominal RETURN; малый
observed a может получить непропорциональное влияние, не гарантию.
a/fcost finite; nonfinite defined sample не drop/замена старым,
а invalid/no-fit или numerical ERROR по общему контракту.
Нет прогнозируемого variance/range; future a не teacher/feature.

Decode: mean_return=(1e−8*F32)*a; display binary64, action EXACT:
сохранить as_integer_ratio a=p/q; entry iff F32*p>150000*q.
Это postcost .0015 margin в RETURN, не порог .0015 в z.
Target ticks округлены в z-единице; обратная action использует
точное рациональное значение уже наблюдённого binary64 a.
Negative F не clipping; fees/RF не вычитать второй раз.
Forecast frozen на signal, actual только target/lower/H, не rescore.
Соседи ОДНА ось margin .00125/.00175:125000/175000 вместо150000,
те же fitted heads/labels/features/policy. Новых holding точек нет.
Ablation: обычный wholeEXCESS ticks1e−8 и X8, decode не нужен,
entry F>150000. Это matched107M1, не ещё один новый источник.

Гипотеза root: один и тот же fee имеет разный вес относительно
наблюдённого движения; нормированная RETURN-регрессия и явный
cost context могут устойчивее отделять восстановление от шума.
Контрпример: одинаковый Fscaled и разные known a дают разные
decoded mean RETURN/entry; неизменный107 unscaled F не обязан
иметь эту эквивариантность. Это не доказанная независимая премия.

## M2 — N и занятые capital-days по сегодняшней цене капитала

S5-2/S6-2 используют ACCEPT H2; whole pool фиксирован той же
price policy, не взят из actual107/108 сделок. Из КАЖДОГО closed
paper получить пару N=Σn_d и D=Σ(e_d*cal_d), тот же horizon,
обе суммы binary64 LEFT-TO-RIGHT ascending GLOBALdate;
для D сначала binary64 product e_d*cal_d, затем addition.
GLOBALK/own-day context. D — contract occupiedcapital-days,
не variance/σ, не календарный возраст позиции и не forecast риска.
N уже после fees/DPS, RF отсутствует. TRUE effective rates остаются
в actual I/P/ST и диагностическом wholeEXCESS, не в N/D targets.

Два mean heads на ТОЧНО SAME IDs/order/X8/cutoff:
N_ticks=round_even(N/1e−8);D_ticks=round_even(D/1e−6 day).
No-fit/invalid любого head блокирует новый entry этого центра.
Nhat=1e−8*FN,Dhat=max(0,1e−6*FD); clamp только score duration,
не training ticks/residuals; N не clipping.
r_known=prepared effective rate предыдущей КАЛЕНДАРНОЙ даты d−1,
fraction/year. Нет finite prevdate value =>нет actual score/entry;
это не дополнительный фильтр closed N/D paper-label pool.
current/future rate не подменять. Это conservative proxy, не
непроверенное заявление о часе публикации решений ЦБ.
r не feature/head target; r_bps=round_even(binary64(10000*r_known)).

Score=Nhat−r_known/365*Dhat (display). Action с quantized r EXACT:
36500*FN−r_bps*max(0,FD)>36500*150000.
Отчёт показывает raw-known rate и bps; actual RF не quantize.
Умножение целых произвольной точности, без float tie/overflow.
Это constant-known-rate projection, НЕ forecast будущего RF/
гарантия EXCESS. .0015 margin уже ПОСЛЕ nominal fees и projected
capitalcharge; дополнительные .001 не вычитать.
Entry-model frozen, actual target/lower/H2 без forecast exit.
Соседи margin .00125/.00175: заменить150000 на125000/175000,
те жеN/D models/pool/holding. Ablation r_bps=0 только score,
TRUE financial RF неизменен; ОБА fit/support gate сохраняются.

Контрпример: при одинаковых FN/FD>0 смена УЖЕ известного r
меняет entry без нового fit. Старый107 EXCESS-fit или binary p
прошлых rates на тех же features такого механического recomposition
не имеет. Премия ACCEPT старая; новый способ оценить её цену не
объявляется новым независимым источником. D может предсказываться
плохо; выдумывать σ correction/снимать primary gates нельзя.

## M3 — paired value уже удерживаемой кампании KEEP против EXIT

S5-3/S6-3 используют ACCEPT H2 для passive paper и hard exits actual.
Fresh head target whole UNITEXCESS той fixed policy, ticks1e−8,
X8,noon price-guard как ACCEPT; entry Ffresh>150000, без rank/topK.
Actual x=1 каждого прошедшего flat ticker, без замены/reweight.
Fresh и CONT snapshots ОБА valid/support1000, иначе новых entries нет.

Каждый passive paper (включая warmup2014) независимо actual policy
даёт nodes: entry-date fixed close_end13,14,15,16,17;
каждая ПОСЛЕДУЮЩАЯ observedraw календарная дата close_end12…17.
Поздние nodes допустимы и weekend, если реально наблюдены;
новые paper/actual entries остаются Mon–Fri noon.
Нужен собственный exact raw :50 positive-v bar, actual paper
entry ужеfilled, node_time>entry_time, passive x active и нет
pending/текущего forced price exit/overdue cap. Нет точного бара =>
node отсутствует; не сдвигать час. Hard stop/target на том же
close/cap на open выше node. No features =>excluded undefined
train node, actual только hardrules; это не target0/продажа по0.

KEEP — тот же original entry+вся история до node, затем ORIGINAL
passive barriers/cap до observed teacher exit. EXIT — ОБЩИЙ
original entry/история до node, полный exit на next own open.
Это НЕ новая покупка на node и не повторный entryfee.
Оба ledger unit и horizon до passive teacher exit-date INCLUDED;
EXIT после своего exit имеет n/e0, кроме канонического exit-day e.
Оба получают свои whole n/e/DPS/fees/TRUE RF по I/P conventions.
yCONT=binary64(EXCESS_KEEP−EXCESS_EXIT), ticks round_even(yCONT/1e−8).
Sunk entryfee/общая первая часть cashbook алгебраически сокращаются,
но e=max(mean_ALLbars x,prevx) не упрощать до времени/целого дня.
На carry exit-day e_EXIT может1 и RFcharge тот же, что KEEP;
на entryday изменяется fractionalmean, не просто число часов.
Если next EXITopen=KEEP capfill, обе траектории могут совпасть:
yCONT0 — валидная метка. Pending/rightmark не label0.

Availability ВСЕХ nodes paper: teacher label_end=00:00 после
passive teacher exit-date, strict annual purge; EXITраньше не
делает label известным до KEEP. Незавершённый KEEP не train.
CONT namespace не зависит от actual learned exits/новых fits;
нет model recursion/backward max/выбора удачных nodes после исхода.
N_CONT1000 — selected closed node rows, Nfresh1000 — closed papers;
не подменять одно другим, не добавлять balance/sign-фильтры.

CONT X12: Aentry:=A* на ORIGINAL signal, не ATR нового fill/node.
Текущий pointwise X8 на node T плюс
8 (Cnode−lower*)/Aentry;9 (target*−Cnode)/Aentry;
10 (deadline−T)/86400sec;11 (T−original_entry_open_time)/86400sec.
Это известные frozen уровни/календарные сроки, НЕ future labels.
8/9 edges(0,.25,.5,1,1.5,2,2.5);
10 edges(0,.25,.5,1,2,3,4);11 edges(0,.125,.25,.5,1,2,4).
Same8bins/equality; текущий X8 использует CURRENT past A/Q,
state distances только original frozen Aentry. Не reanchor barriers.

Actual active на тех же exact nodes берёт entry-year CONT snapshot;
FCONT<=0 =>полный next-open exit, иначе KEEP до следующего node/
hard exit. Undefined features =>только hardrules, не stale features.
Смена года/no-fit новых моделей не меняет active snapshots.
Соседи ОДНА ось CONT exit threshold−.00025/+.00025:
FCONT<=−25000 /<=25000, entry threshold и fits те же.
Ablation: отключить learned CONTexit, только passive hardrules,
при том же fresh/support обоих heads. Не выбирать срок по R.

Контрпример: одинаковый currentX и fresh forecast, но разные
original entry/frozen barriers/remainingcap дают разные paired
KEEP−EXIT и statefeatures. Fresh-rank107 этого не представляет;
выход здесь не от сравнительного места среди17. В105 использованы
R1 paper/node transitions и backward Q=max(0,mean(g+Vnext));
здесь прямой paired fixed-policy target, без оптимальной рекурсии.
Actual ранние exits меняют payoff относительно passive teacher:
это myopic stopping heuristic, не Bellman guarantee/новая премия.

## Feasibility ДО R, без фактических N

Календарная верхняя граница fresh/политику <36k
(8×262будней×17), не оценка фактической поддержки. Четыре passive
policies: RECOVERY/ACCEPT ×S5/S6; ACCEPT ledger можно immutable
reuse для M2 N/D и M3 fresh/paired, сохраняя namespace IDs.
Shared label cache создаётся внутри первого owning callback после
durable START, не тайный финансовый pre-run. Другие центры имеют
собственные START/fit/actualbook и ссылки с SHA. No actual samples
и trial-number здесь не считались; схема кэширования не новый fit.

ACCEPT при2business-day cap имеет максимум29 nodes/paper:
5entrydate+4следующие calendar dates×6. Throughcap gap не добавляет
nodes: first next observedopen закрывает до close. NCONT<1.044m
на стратегию — только аналитический upper bound29×36k.
Только для R years2015…2021 head fits: M1 14,M2 28,
M3 fresh14+CONT14=28; всего70 annualfits, не generic API bound.
Worst hist updates O(32×2×F×N): <12.322b bin-updates для70,
до24.644b count/sum additions. Это НЕ measured runtime/actualN.
Нужно separate toy feasibility/memory CHECK до R и exact-equivalence
оптимизация hist/int, не уменьшать32/100/1000/clock после результата.

Whole KEEP n/e/RF по каждому paper считаются один раз. EXIT node
может reuse IDENTICAL previous financial-day prefix и пересчитать
только свой полный exit financial-day I-row с original context;
ALL ownbars дня/prevclose/prevx/GLOBALcal/DPS обязательны.
YEXIT включает общий prefix и exit-day; далее нулевые dayrows до
KEEP horizon. Нельзя заменить cash book log(exitKEEP/exitEXIT)
или RF×hours. Любой prefix shortcut обязан exact target-tick proof
против whole-history isolated BOTH trajectories на синтетике.
Не fullmarket I-run на каждый node и не копии whole arrays на label.
Хранить selected raw/units/rates/GLOBALK once, papers и nodes ranges,
parent IDs/barriers, financial day n/e/N/D/RF/paired labels/ticks,
selected annual IDs/bin/model structure; replayable saved-only.

## Неизменные ворота и дальнейший порядок

Сначала6 centres +2legacy controls×4views:8callbacks/14moneyviews.
No-fit year не спасать старой моделью/другим threshold. Primary
одновременно size1: SharpeEW>=1.5;все2015–2021>0;
мера<=normalized-cut-fullraw correctedcontrol;DDне глубжеcontrol;
W5Sharpe>=.7S5/1S6. Не прошёл =>никаких соседей/ablations/новыхR-точек.
Survivors: прежние corr<.7/plateau/secondparts>=1.2/random<=2/20/
12transfer/W5/fulladmission, без ослабления. Выбор min прежняямера,
tie lexicographic ID; никто не прошёл — V не открывать.
Все6 pointwise: transfer без rank, с теми же17 reference peers
и fixed diagnostic-book weights прежнего протокола, без нового fit.
Нейтральные margin/CONTthreshold соседи reuse same fitted heads;
feature/target ablation M1 требует matched models только survivor.
Random/exit-shift не переобучают, параметры/holding/pool не спасать.

Обязательная независимая synthetic/int/checker до истории:
unit ATR/C equivariance и fee-no-doublecount; exact a_ratio action;
N/D units и36500predicate (inclhalf-even rate/duration negatives);
TRUE effective-rate financialbook против known-projection score;
paired common entryfee/exitgap/DPS/carry max-exposure/entrydayfraction;
closedteacher+1day annual strictpurge, no actual-policy label feedback;
CONT hour/missing/v0/forcedexit/cap/2014warmup/noinherit/Jan snapshots;
all bin/tie/targetticks32trees exact независимой scalar реализации;
future OHLCV/rate/labels mutation не меняет прошлые fits/decisions;
no fit/undefined vs nonfinite error не маскируют данные нулём.
Затем root prereg/source/goal/viewSHA и отдельный execution GO.
Этот draft не утверждает успех или независимость трёх премий.
