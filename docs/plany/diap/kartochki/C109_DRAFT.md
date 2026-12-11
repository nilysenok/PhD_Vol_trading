# C109 DRAFT — давность, прибыльные даты, перенос RETURN

DESIGN ONLY / NO GO. Ровно3 prospective механизма × S5/S6.
Не final prereg, не разрешение реализации, probes/fit/R/V.
Новых source/tests/рынков/actual pool counts/моделей здесь0.
Параметры собственные, априорные до109R; ни CV, ни подбор по эффекту.
Текущие частичные C107 результаты/модели/пулы сами не читались;
переданные root прежние support counts раскрыты в разделе5.
Автор знает прежнюю R-only работу; полной R-слепоты не заявляет.
V/holdout/razbor/старые C109 не использованы для этого проекта.

## 1. Конечный whitelist и граница новизны

Полностью прочитаны только определения C105.md,C106.md,C107.md,
C108.md и krugi/c107_nonlinear_return_research.md; polnota.md.
Дополнительно по прямому заданию root прочитана финансовая формула
scripts/diap/c_pokazateli.py, без запуска/данных, для M2 ниже.
Отдельное расследование legacy CHECK касалось его callpath/метаданных,
не поиска идей и не чтения результатов. Широкого поиска сеток нет.
Это ограниченная novelty scope105–108, НЕ проверка всех99кругов.
Ранних определений/синонимов вне whitelist отсутствие не утверждается.

M1: допускает устаревание conditional mean, меняет только календарный
вес закрытого RETURN-train; не fixed-unweighted mean107 и не
exp прошлых экспертных книг106. Источник patient recovery родственен.
M2: предсказывает баланс прибыльных/неприбыльных финансовых дат
той же кампании при обязательном ожидаемом postcost EXCESS;
не profitable-trade probability107, не N/D108 и не forecast риска.
M3: переносит коэффициенты RETURN с заранее исключённой группы
бумаг, а не ranking107, mixture106 или paired CONT108.
Ни изменение loss, ни pooling сами по себе не новая премия.
Все три — гипотезы улучшения прогноза/отбора, не заявления успеха.

Прежние HMM/Bellman105, два контакта/экспертная смесь106,
fixed32tree unweighted mean/binary/rank107, costunits/N-duration/
pairedCONT108 здесь не переименовываются в новые источники.
Holding price policies сознательно сохраняются как контроль опыта.
Новая литературная атрибуция отсутствует. Research note107 сообщает
только проверенную форму squared-residual boosting GKX2020.
Weights,day utility,group exclusion,ridge,все числа и численный
контракт ниже — авторские устройства, не параметры/теоремы статьи.

## 2. Неизменные данные и главная книга

Те же17бумаг, long-only x_i∈{0,1}, вес x_i/17, сумма<=1.
Никаких short/leverage/adds/topK/перевзвешивания после reject.
2014 только causal features/paper labels; actual x/pending2014=0,
fresh2015 не наследует paper позиции/заявки2014.
R2015-01-01…2021-12-30; full observed raw M10, timestamps<31.12.2021.
Утро/вечер/реальный weekend carry включены, synthetic bars запрещены.
Standard=Mon–Fri10:00–18:59, только завершённые даты<signal-date.
P=(Hprev+Lprev+Cprev)/3,S1=2P−Hprev,S2=P−Hprev+Lprev,
R1=2P−Lprev. A=mean20TR,21полная прошлая standard-дата;
Q0=median20дневныхv+, нулевые суммы сохраняются, missing не замещать.
OHLC v0 входят в прошлые дневные уровни. A,Q0 должны finite>0.

IRAO forward units/C105 corrected effective-rate view неизменны:
post20.01.2015 OHLC,DPS/100,volume*100; source/raw не переписывать.
New6 и normalized-standard/full PRIMARY — corrected rate;
original-unmasked/cut-standard refs — legacy rate, без alias objects.
Четыре control versions и causal warmup-cut ровно C107/C108,
дескрипторы E прежние, size1. Selection отдельно в каждом view;
unit/rate/frame разница не объявляется торговой alpha.

Основная I/P/ST книга не меняется: комиссия .0005*abs(Δx) при
каждом фактическом изменении, dividend/tax/RF/cash прежние.
Обучающие ticks не округляют actual финансовые показатели.
DD — п.п. накопленного contract net, не потеря cash NAV.
Цели Sharpe1.28/2.06, income1.8/3.7%, DD−1.9/−4.7п.п.,
прибыльные дни57.8/61.4%; мера прежняя max4отставаний, не новый loss.
Exposure/trades/year сохраняются как ещё2основных показателя.

## 3. Clock, квота, next-open, holding

Все часы/cutoffs/календарные даты — МСК.
Fresh clock только own raw11:50 Mon–Fri, positive-v, доступный12:00.
Missing/v0 =>нет этой opportunity; позднего replacement clock нет.
Максимум1paper/бумага/день/price-policy и1новый actual intent
на (centre,ticker,signal-date), не общий top1 на17.
Guard/no-fit/active/div/неисполнение погашает день, retry нет.
Paper pool не зависит от fitted forecast/actual позиции/покупки.
Перекрытые paper IDs отдельные; actual их не суммирует.
После actual полного закрытия новая кампания лишь следующей датой.

Все simultaneous closes T публикуются до features/решений и opens T.
Открытие next existing OWN raw open>=12, same signal date и<18:00.
Не ждать будущего общего fill всех17. Нет fill =>unexecuted, не label0.
Div-entry ban на actual fill-date; reject одного не меняет другие веса.
На open cap отменяет pending-entry и закрывает остаток, затем
ранее поставленные exits, затем допустимый entry. v0 open исполняет
pending/cap; v0 close не создаёт ценовой event/price-exit.
На close forced price-exit выше нового entry; внутри H/L порядок
барьеров не угадывать. Gap-open за барьер не отменяет fill:
первый positive entry-close уже может поставить следующий exit.

H-cap=18:00 H-й следующей Mon–Fri даты строго после actual entry;
hard6=10:00 шестой следующей будни; deadline=min(H-cap,hard6).
Нет праздников/будущего расписания/volume для даты срока.
Первый observed own open>=deadline исполняет приказ через дыру.
Правый mark/pending cap не observed exit и не closed label.
Новые A/Q/fit не нужны для frozen exits, активная позиция не
закрывается только от январского no-fit/undefined fresh features.

RECOVERY: S5 Z=P, S6 Z=Wsignal; guard Csignal<Z.
Freeze target=Z,lower=Csignal−A,H=3. ACCEPT: Z=P/S6 Wsignal;
guard Z<Csignal<Z+2A; freeze target=Z+2A,lower=Z−.5A,H=2.
Для обеих finite C,Z,A>0; новой проверки lower>0 нет, как108.
Положительная цена может не достигнуть отрицательного lower,
но target/cap работают. Positive close<=lower или>=target даёт
полный next-own-open exit; иначе исходный deadline.
Никаких forecast-exits/learned CONT/динамического target/reanchor.

|Centre|Policy|Training/action|
|---|---|---|
|S5-1/S6-1|RECOVERY|calendar-weighted RETURN|
|S5-2/S6-2|RECOVERY|RETURN and financial-day utility|
|S5-3/S6-3|ACCEPT|leave-group-out RETURN coefficients|

## 4. Восемь только наблюдаемых признаков

Pointwise X8 C107/C108, без relative-centering/rank. На T12 C=own
close11:50; p=((H+L)+C)/3; v+=max(v,0).
W=Σp*v+/Σv+,q=Σv+/Q0 по ВСЕМ closed raw барам даты<=T;
нужно>=6positive bars. v0 weight0, пропуски не достраивать.
Новые prefix sums binary64 LEFT-TO-RIGHT raw timestamp; не fsum/
parallel reassociation. Past levels/reductions inherited107,
sourceSHA и версии numpy/pandas фиксируются до first R.
C60 — last positive quote close_end<=11 той же даты, age<=20min.
r=(C−C60)/A. Peer j primitive-ready без рекурсии: finite positive
past P/A/Q0,>=6positive prefix,last positive quote same-date
close_end<=12/age<=20min и собственный C60 as-of11/age<=20min.
ВСЕ другие ready peers, минимум8; не выбирать удобные восемь.
Peer W/q prefix до12, не до последней positive quote.
b=mean(sign(Cj−Pj)) через integer sign sum ticker ASC/count;
u=median(qj),v=median(rj), чётная median=(vL+vR)/2 binary64.
X=( (C−P)/A,(C−W)/A,r,q,b,q−u,r−v,(P−W)/A ), порядок0…7.
Past A только известный scale, не прогноз σ/variance/risk.

8bins, equality edge идёт в нижний bin: число edges<value.
Signed0,1,2,5,6,7 edges(−2,−1,−.5,0,.5,1,2);
q3 edges(0,.25,.5,1,2,4,8); b4(−.75,−.5,−.25,0,.25,.5,.75).
Нет fit bin edges/quantiles/clipping/winsorization/CV/ticker encoding.
Undefined warmup/readiness не label0/bin0. Nonfinite defined scoring
=>ERROR, не fallback; выбранные defined bad X/y invalid whole fit,
не dropna/замена старыми. Финансовое исключение ERROR и пробросить.

## 5. Whole paper teacher, exact availability, generic years

ID=(price-policy,strategy,ticker,signal_time). Isolated unit x=1
от paper entry-open до observed exit-open EXCLUSIVE, иначе0.
Fills/div-ban/nextopen/price/cap как actual, независимо forecast.
No executable entry =>unexecuted, не проигрыш/0.2014 paper допустим.
Prepared previous OWN close/x, полный own financial-day context,
GLOBAL union raw dates K и dividend context не reset на window.
g_t=x_prev*ln(O/Cprev)+x*ln(C/O)+.87*x_prev*preparedDV_t.
n_d=canonical I-day nominal price+DPS−.0005*Σday|Δx|;
RF внутри I-net НЕТ. e_d=max(mean_ALLownbars_date|x|,
|lastownx_before_date|), включая полный entry/exit день.
cal_d=d−previousGLOBALdate; first full K date=1, без entry reset.
Missing own day n=e=0, как P._okno. s_d=(annual_rate_d/365)*cal_d.
Y=UNITEXCESS=Σentrydate..exitdate INCLUDED(n_d−e_d*s_d), unit без/17.
Порядок product/subtraction/LEFT-TO-RIGHT dates exactly107/108.
Индивидуальный P-minus-allcash algebraically Y/17; actual P прежний.
Overlapping IDs имеют СВОИ entry/exitfees/DPS/RF, не shared ledger.

label_end=00:00 следующей календарной даты ПОСЛЕ observed exit,
когда известен весь exit financial day; equality strict cutoff исключён.
Rightmark/неисполненный cap не closed; никакого label по signal price.
Base annual fit(Yyear): signal>=2014-01-01,label_end<01.01.Yyear00:00.
Все eligible defined closed samples, sort(signal_time,ticker,centreID).
Нет filters по будущему знаку/actual trade/поздней ликвидности.
Каждый target/head сохраняет selected IDs/end/purge/exclusions/order.
Minimum1000selected rows на fit/head; minleaf100 actual rows у деревьев.
Никакого minimum по положительному результату/200classes: все targets
непрерывные средние. Нулевые Y/U валидны и остаются в train.
Недостаток/invalid =>no-fit, без stale fit для новых
entries. Для M2 нужны ОБА fit; для M3 нужен fit своего heldout-group.
Active хранит exact entry-fit-date/hash/барьеры/cap; no-fit их не заменяет.

Prospective root cold-start amendment ДО109prereg/code/R:
root сообщил прежние C107 saved2014 counts919/970/933/966 и
структурный NO-GO108:1000minimum может сделать весь2015 cash,
заранее провалив all7years>0. Эти числа не воспроизводились здесь;
109N/данные не читались. Решение связано с ИЗВЕСТНОЙ prior-R
поддержкой, не полностью слепое; это engineering start, не премия.
Minimum1000/leaf100/primary tests/остальные числа НЕ снижать.
Для КАЖДОГО mandatory head/group Jan1 сначала validation selected
defined X/targets, затем support. Только чистый cold_train(N<1000)
получает РОВНО ОДИН rescuefit cutoffJul1 00:00 того же года,
strict label_end<cutoff, те же expandingpast/алгоритм/параметры.
Jan1valid =>Jul1 НЕТ refit/перевзвешивания. Invalid/nonfinite/
numerical/error/undefined не спасать. ЕслиJul1такжеcold, нет fit
до следующегоJan1; позднего добора1000/другого clock не искать.
Fit выполняется лениво на первом callback>=своего cutoff, но
выбор labels/weights привязан ИМЕННО к cutoff, не callback-date.
M2 heads имеют SAME IDs/cutoff/общую validation: оба Jan1cold
=>paired Jul1 request; Jan1valid pair frozen. Нельзя обновлять
valid head ради другого. Divergent support classes при same IDs
есть evidence ERROR, не способ совместить разные cutoffs.
Любая numerical/defined-invalid часть пары блокирует новые entries,
не получает rescue. M3 группы классифицируются независимо.
Freshentry требует ВСЕ mandatory fits своего group/bundle valid.
Active сохраняет (year,fit_cutoff,model_id), не year-only snapshot;
Jul1/Jan1 не переписывают открытые кампании или прошлые решения.
Это НЕ четвёртая гипотеза/ось neighbour или обещание поддержки.

Generic policy принимает caller years; years=None observed years>=2015,
включая synthetic2022+, strict cutoff применяется к ЛЮБОМУ году.
R driver ЯВНО задаёт2015…2021 и bounded reader<=30.12.2021.
V producer не создаётся; реальные2022+ закрыты отдельными воротами.
Для любого года Jan1/Jul1 rules те же. До freeze нужны fake2022
оба strict cutoffs/invalid-no-rescue/mixed-active snapshots fixtures.
Параметры общие
по годам; ни уменьшения minimum, ни добора pool после результата.

## 6. Общий integer predictor деревьев M1/M2

32residual stages,depth2,shrink1/4,minleaf100; фиксированные bins8.
Не shared sklearn-fit; independent scalar arbitrary-int reference.
Yticks=round_even(binary64(Y/1e−8)); financial Y/book не округлять.
Nonfinite/overflow при conversion =>явная ошибка; silent casts нет.
Uticks=1000000*U exact integer, единица1e−6 ожидаемой даты.
Signed half-to-even S/D: nearest integer, точная половина к чётному.

Для положительных integer weights w: W=Σw, S=Σw*target_ticks;
F0=round_even(S/W). Residual ticks−Fprevious frozen на весь stage.
Split f ASC,k0…6; left bin<=k,right>k; оба child ACTUAL n>=100.
S_L=Σw*residual,W_L=Σw (аналог R); выбрать max
G=S_L²/W_L+S_R²/W_R, strict G>S_parent²/W_parent.
Рациональные gain сравнивать arbitrary-int cross multiplication;
tie smaller feature,then boundary. BFS root,left,right; depths0,1,2.
Нет улучшения =>leaf; leaf=round_even(S_leaf/(4*W_leaf)).
Prediction update только после целого дерева; все32/zero-trees сохранить.
M2 weights1, M1 календарные ниже. Никаких EM/smoothing/rewrite.
Final score целые ticks, probability/risk interpretation отсутствует.

## 7. M1 — conditional RETURN с ослабевающей памятью эпохи

Экономическая гипотеза: восстановление уступки зависит от текущего
способа размещения inventory; старые завершённые кампании полезны,
но не должны навсегда доминировать над недавними. Это гипотеза
drift conditional mean, не доказанный structural break/vol regime.
RECOVERY H3/все барьеры/pool/X/Y ровно выше, не новая ночь.

На fit cutoff T (Jan1/eligible Jul1), age_q=(T−signal_date_q).days.
Centre L=730 calendar days, соседи L=365/1460; ТОЛЬКО эта ось.
h_q=floor(age_q/L); B=max_selected h_q; integer w_q=2^(B−h_q).
Сначала support guard; при empty/<1000 no-fit, max(empty) не вычислять.
Положительны все selected weights, строки не выкидываются.
Это СТУПЕНЧАТОЕ calendar block-halving: каждые L календарных дней
вес стареющей vintage делится на2, не гладкая exp daily half-life.
До следующего bucket одинаковый вес; не выдавать за e-folding fit.
Signal-vintage, не label_end определяет возраст: долгие exits не
получают искусственно молодой вес. Eligibility всё равно closed strict.
Common factor2^B не меняет means/argmax/strict-gain decisions;
сами численные G масштабируются общим фактором, его не скрывать.
W не заменяет raw minimum1000/minleaf100; effective-N gate не вводить.
Valid fit frozen до следующегоJan1; ещё не закрытый paper не входит.
Entry iff F32>150000: expected UNITEXCESS>.0015 после fees/RF.
Никакой повторной платы fee/.001 при scoring; active только hardrules.

Контрпример: одинаковый multiset(X,Y) двух эпох при перестановке
их signal vintages оставляет unweighted107 модель той же, но меняет
weighted sums/fit/entry. Это лишь различие правила, не премии.
Новые weights могут забыть полезное и увеличить ошибку; no-fit и
первичные gates не отменяются. Ablation w=1, same pool/32trees,
RECOVERY/return margin. Это matched107M1, не reserve candidate.

## 8. M2 — ожидаемый вклад прибыльных финансовых дат

Точная сверка unchanged P: c_pokazateli.po_bumagam задаёт
akt=(eksp>0), W_i=Σ[(net>0)&akt], A_i=Σakt;
primary days%=mean17[100*W_i/A_i], при A_i=0 доля этой бумаги0.
Это NOMINAL I-net, не EXCESS, не total с RF и не знак общего
портфеля. Cash-only/inactive даты не входят в A_i; нулевой net
ACTIVE даты входит в знаменатель, но не W_i. P не изменять.

На КАЖДОМ closed RECOVERY paper из тех же n_d/e_d:
a_d=1[e_d>0], w_d=1[(n_d>0)&a_d];
U=Σentrydate..exitdate(2*w_d−a_d)=wins−active_nonwins.
Active n_d=0 даёт−1; active negative−1; active positive+1;
missing/inactive0, даже если financial window содержит cash bars.
Никакого epsilon/sign clipping/переноса fee или DPS на соседнюю дату.
Полный entry/exitday e=max(mean,carry) тот же. Early exitday не
искусственно целиком объявляется прибыльным по trade итогам.
Labels BOTH (Y,U) известны только в ОБЩИЙ whole label_end,
не после первого удачного дня; same IDs/order/features/cutoff.

Два unweighted mean heads: expected Y ticks1e−8 и expected U
ticks1e−6;32trees каждый. Entry только F_Y>150000 И F_U>0.
Centre utility threshold θ=0; соседи θ=−.25/+.25 expectedday,
то есть F_U>−250000 / >250000. RETURN margin>.0015 НЕ менять.
Утилита не profitable-trade probability107 и не forecast variance,
quantile/tail-risk. Это expected signed COUNT, не sign observed trade.
Большая winning-day utility не компенсирует отрицательный predicted
RETURN: обе ветви обязательны; forecast error всё ещё может дать loss.
Entry snapshot frozen, holding RECOVERY H3, learned rescore-exit нет.

Важное НЕТОЖДЕСТВО: U — count surplus над50%, НЕ primary ratio
57.8/61.4%, НЕ mean17 ratios и не обещание их улучшить. Длинные
papers имеют больший вес счётчика; overlapping train papers не iid.
Actual неперекрытые позиции/их daily net aggregation дают другой
набор active дней; P считает ИХ канонический net/exposure, не сумму
paper U или среднее forecasts. Деноминатор/порог целей неизменны.
Это отдельный RETURN-gated surrogate гипотезы: растянутое
восстановление ценности может распределять net лучше по датам,
чем один редкий большой rebound. Само улучшение ещё не доказано.

Toy contrast, не рынок: nominal days(−2,−2,5)*.001 и(2,2,−3)*.001
имеют равную sum+.001 и одинаковую RF при одинаковых e/cal,
но U−1/+1. Whole-return target107 не различает эту разметку,
а U head различает. Это не новое разнесение существующей прибыли:
даты/комиссии уже заданы I, teacher их только читает.
Ablation отключает ТОЛЬКО U predicate; оба support/model gates
сохраняются, RETURNhead/fees/holding те же. Не новый кандидат.

## 9. M3 — перенос общих RETURN-коэффициентов без своей группы

Гипотеза: часть принятия новой Pivot/VWAP оценки переносима
между бумагами. Excluding own predeclared group из coefficients
может убрать запоминание повторных исходов её эмитентов и оставить
общий price/volume RETURN response. Это не causal-effect estimate,
не независимость peer цен и не гарантия cross-entity exchangeability.
Используется ACCEPT H2/pointwise X8/Y, без rank/CONT/mixture.

Фиксированные instrument groups по ticker ASC индексу mod3:
G0=AFLT,IRAO,MGNT,MTSS,PHOR,TATN;
G1=ALRS,LKOH,MOEX,NVTK,RTKM,VTBR;
G2=HYDR,LSRG,MTLR,OGKB,SBER.
Это арифметическое разбиение6/6/5, НЕ отрасли/найденные peers.
Для group g Jan1/eligible Jul1 train eligible ACCEPT samples NOTIN g.
Для i использовать только snapshot исключающей G(i) модели.
Ни своих/согруппных labels/intercept/correction/fallback в ней нет.
Текущие as-of quotes всей17 в X по-прежнему разрешены: исключаются
LABELS группы из fit, не причинно известный рыночный контекст.
Minimum1000 на selected complement, invalid selected =>whole no-fit;
bad sample исключённой группы не портит этот конкретный fit.

Не32tree: ridge9coefficients, vector v=(1,2*b0−7,…,2*b7−7),
target t=Yticks. Нет ticker/group/year feature или perentity offset.
J(β)=Σ(t−v·β)^2+4*N*Σj=1..8 β_j², intercept не penalize.
λ=4 фиксирован до R, не neighbour/CV. Это регуляризация оценки
RETURN, не прогноз риска/матрица covariance активов.
M=Σvvᵀ+4*N*diag(0,1,…,1), g=Σv*t; Mβ=g.
Все sums/products arbitrary integers; каждый selected sample ровно1.
При N>0 матрица positive definite по penalty+constant column,
обнаруженный nonpositive pivot =>ERROR, не pseudo-inverse/fallback.

Canonical exact rational LDLᵀ в order0…8: Ljj=1,
D_j=Mjj−Σk<j Ljk²Dk;
Lij=(Mij−Σk<j Lik*Ljk*Dk)/Dj для i>j.
Суммы ascending k, forward Lz=g, Dr=z, backward Lᵀβ=r.
Rationals reduced gcd, denominator>0; independent Gaussian solution
допустим для proof только при точном равенстве всех β fractions.
Prediction F=round_even(β0+Σj=1..8 βj*(2*b[j−1]−7)), exact rational.
Entry iff F>150000; соседи margin125000/175000, одна ось.
Стоимость комиссии/RF уже в target, их повторно не вычитать.
Actual frozen ACCEPT target/lower/H2; learned coefficient exit нет.

Контрпример: произвольная смена завершённых labels G0 не меняет
model-for-G0/её forecasts при fixed observed X; обычный pooled107
или fullpool ridge может измениться. Это exclusion invariance,
не заявление о полной статистической независимости train от group.
Transfer12: без refit; для НОВОЙ бумаги score среднее трёх
неокруглённых rational group forecasts, затем ОДНО round_even;
нужны ВСЕ3valid snapshots этого года, иначе diagnostic no-entry,
не среднее оставшихся/stale fit. Primary требует только свой group fit.
тот же margin/X/17reference peers и прежний diagnostic weight protocol.
Исходной17 менять group ради улучшения transfer нельзя.
Ablation full17 pooled ridge λ4 с теми же X/Y/ACCEPT, без exclusion;
Jan1 и максимум1cold rescue/year/strategy, только survivor.

## 10. Censoring не четвёртая гипотеза и не risk target

Отдельные max(Y,0)/max(−Y,0) mean-heads могли бы складываться в
expected RETURN, но при одной линейной partition разность просто
восстановит signed fit, а два nonlinear fit добавят сложности без
нового источника. Поэтому в этот draft НЕ включаются как кандидаты.
Никаких censored samples по будущему успеху/удаления больших losses,
прогноза downside quantile/variance/VaR/risk-target вместо RETURN.
M2 заменяет это предложение наблюдаемым financial-day count teacher.

## 11. Инженерная конечность и независимое воспроизведение

Frame/20TR/20Q/32trees/depth2/quarter/1000/100/δY/holding/fee/
margin.0015 унаследованы107/108, не подобраны109. Собственные:
L730=2*365calendar days, соседи365/4*365;
θ±.25 — четверть expected signed financial-day вокруг0, не goal ratio;
δU1e−6 — deterministic mean-count precision, не financial tick.
3groups дают заранее6/6/5 и лишь3small fits; λ4 — fixed slope
regularization в координатах−7…7, не оценка по R/литературе.
Ни эти числа, ни minimum/split support не пересматривать по данным.

Не actual N: calendar upper fresh/policy<=8*262*17=35632<36000.
Четыре unique passive books RECOVERY/ACCEPT ×S5/S6,<144klabels;
RECOVERY Y/U и unweighted ablation можно reuse с immutable ID aliases.
Cache создаётся ПОСЛЕ START owning callback, не скрытый financial run.
Each centre всё равно own START/fit/actualbook; cache/sourceSHA в manifests.
H<=3/hard6: conservative<=8ownfinancialdays/window и<=1153ownbars
с previous context, даже при calendar gap. <=166032000 teacher
bar-visits upper bound; не fullmarket I-run/копия arrays на label.
Source OHLC/DPS/rate/GLOBALK once, paper/day ranges и Y/U components.

Для R explicit7years Jan1: M1 14weighted,M2 28mean,M3 42ridge,
84scheduled fits; с maximum1cold-only July/head/group <=168,
то есть<=28weighted+56mean+84ridge, не обещание actual fit count.
Это upper-bound requests/fit-state records, включая no-fit; собственно
обучение лишь при valid support. Число callbacks/центров остаётся8/6.
Tree worst32*2*8*N:84fits дают<=1548288000 histogram updates;
weighted node хранит raw count,W,weighted residual sum. Integer
числа/множители явные; версия/scalar proof до optimization обязательны.
M3 full9x9 Gram+9rhs:<=84*90*36000=272160000 integer product
accumulations плюс84малых exact9x9solves. Sparse/symmetric reuse
разрешён только после exact equivalence/purge/source proof.
Binary64 finite ticks конвертируются в arbitrary int, не int64wrap;
toy feasibility включает long integer tails, не только small normal data.
Это конечные operation bounds, НЕ ETA/измеренный runtime/actualpool.
До R toy timing/memory обеих ролей+positive >=1000 real-toy labels
through genuine fits/actions/book/savedCHECK; параметры не сокращать
из-за исторического результата. Shared sklearn-fit не независимый fit.

M1 neighbours максимум56extra fits с cold-only rescue, только survivors.
M2 threshold/M3 margin neighbours reuse same immutable models.
Ablations только survivors; duplicate unweighted RECOVERY reuse явно,
не дважды считать как разные hypotheses. Random/exit-shift без refit.
Array causal prefixes/noon snapshots, не per-M10 pandas peer scan.

## 12. Неизменные gates, proof, последующее решение

Сначала6 centres+2legacy controls×4views:8callbacks/14moneyviews.
Каждому simultaneously size1: SharpeEW>=1.5,все2015…2021>0,
мера<=corrected normalized-cut-fullraw control,DDне глубжеcontrol,
W5Sharpe>=.7S5/1S6. Fail =>никаких соседей/ablations/спасательныхточек.
Independent replay и exact позиции/все6metrics/years/R1/R2/W5/gates
сохраняются и для refusals; исключения/незавершённые попытки учитываются.
Survivors: все прежние corr<.7/plateau/secondparts>=1.2/
random<=2/20/12transfer/W5/fulladmission, без ослабления.
Corr три вида: daily net,W-FRI net,daily total со ставкой,
со всеми разрешёнными описаниями только на R; waiver.9 нет.
Secondparts2015–18→2019–21 и2015–17→2018–21 каждая Sharpe>=1.2.
Neighbours Sharpe>=.85centre,все годы>0,мера<=centre+.05;
12transfer сохраняет>=половиныSharpe.20random по прежнему
протоколу105/107 со same entrycount/бумага/год и holding,
не re-fit forecast; exit±1bar только стресс, не выбираемый кандидат.
Выбор min прежняя мера,tie lexicographic ID; no survivor=>Vнеоткрывать.
Новые primary thresholds/denominator/rate/долю wins после R не двигать.

До кода: fresh semantic review трёх hypotheses/utility≠primary/
group complement/weighted objective/exact constants и root final prereg.
Затем independent pure knownanswers/mutations: block age boundaries,
weighted/duplicate-row means и gains на FIXED legal node совпадают,
но duplicated count НЕ заменяет actual-row minleaf100 при search;
allweights1, integer ties/zero trees; U activezero/inactive/fees/DPS/
carry/gap/entry-exitday against actual P nominal masks, no reassignment;
Y mandatory gate; excluded group label mutation invariance/ridge solve;
strict Jan1/Jul1 cutoffs/selected nonfinite/zeros/cold-only rescue;
Janvalid never refit/Julcold never retry/exact fit-date active snapshots;
future OHLCV/action/rate/labels mutation не меняет past X/fit/intents.
Actual nextopen/v0/cap/partial portfolio/2014flat/units/rates/mainbook
и matched teacher-window/fullreference/P-minusbenchmark обязательны.

Both-role production8/14 toy→fullsavedverify, complete source/facts/
environmentSHA freeze, root CHECK/commit и отдельный ROOT GO ДО R.
Facts: final C109 и governing105…108,celi_chestnyj.csv,
c103_unit_actions.json,C105_RATE_VIEW.md,c105_rate_actions.json,
key_rate_2014_2017_primary.csv; nominal/calendar original/adjusted
rate SHA/viewID. Code closure обеих ролей+tests, все library versions.
Durable START перед каждым учтённым callback, errors propagate/fsync;
all model selected IDs/end/weights/group/moments/coefficients/trees/
predictions/clock/entries/fullpositions/daybook/rates/ranking/reduceddays
сразу immutable на постоянный диск, saved-only no-repair verifier.
Для M2 persist n/e/active/win/U by ORIGINAL date; для M3 selected
complement и excluded groups; для M1 vintage bucket/raw n/W/S.
Source/tests/старые результаты не менять; никакого109implementationGO.
