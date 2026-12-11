# C107 DRAFT — восстановление уступки, принятие оценки, конкуренция капитала

Только reviewable design, НЕ prereg/implementation/R GO.
Новых рынков, probes, train, fit, кода и тестов здесь0.
R105 продолжает свой frozen RUN независимо от этого документа.
Автор знает прежние R-only C103 и сохранённые R105 controls;
полная слепота не заявляется. V/holdout/razbor не открывались.
Ниже ровно3 механизма × S5/S6, шесть prospective центров.
Никакие прогнозы σ/variance/volatility/quantile-risk не разрешены.

## Покрытие и происхождение

Прочитана `krugi/c107_nonlinear_return_research.md`.
Её finite screen: точные161имя whitelist C105, C100–105,
буквальные задания C34s/C28s/C29s. Не новый широкий поиск результатов.
Дополнительно прочитаны все определения C106, включая смесь книг
и её численный контракт. Ранних1–9точных сеток нет; полнота не заявлена.
Новые ключевые слова/другой estimator не доказывают новую премию.

C25 уже regression tree depth3 на net прежних сделок с expanding
годовым train; C103 уже hourlyreturn, C105 — continuation stopping.
C106 — past-only смесь закрытых экспертных trade-books/cash.
Ни GBRT, ни длинный срок сами по себе новизной здесь не называются.

Литературная граница — только уже FULL_TEXT_VERIFIED дизайнером
GKX2020, RFS33,2223–2273, DOI10.1093/rfs/hhaa009, §1.6:
residual squared-loss trees + shrinkage. Используется запись полного
источника в research note, не abstract Friedman и не новая
непроверенная литературная цитата. Полный primary<=2021:
[GKX2020 PDF](https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/Empirical-Asset-Pricing-in-Machine-Learning.pdf).
Оттуда НЕ переносятся горизонты, признаки, long-short portfolio,
гиперпараметры, Sharpe или гарантия. Все grid/числа/политики и
integer numerical contract ниже — собственные адаптации ДО R.
Новых литературных утверждений сверх этой проверенной записи нет.

## Неизменные деньги и данные

Те же17бумаг, long-only, x_i∈{0,1}, вес x_i/17,
Σx_i/17<=1; без leverage/short/доливок/перенормировки после fill.
2014 только features/виртуальные labels; real x/pending2014=0.
R2015-01-01–2021-12-30; full observed raw M10 без синтетических баров.
Standard: Mon–Fri10:00–18:59, завершённые даты строго<signal-date.
P/S1/S2/R1/R2, mean20TR A и median20 volume Q0 прежние;
A требует21завершённую standard-дату, A,Q0 конечны>0.
OHLC v0 входят в дневную историю; missing даты не достраиваются.

IRAO forward units и corrected C105_CBR_EFFECTIVE_2014_V1 прежние.
New6 и normalized-standard/full PRIMARY corrected;
original-unmasked/cut-standard refs — base rate. Не alias objects.
Original/normalized legacy selection пересчитать раздельно после GO,
его неизменность не предполагать; difference не чистый unit-effect.
Action/auditCSV/addendum, nominal/calendar base/adjusted SHA и viewID
в provenance/saved-only evidence, без внешнего rateCSV при verify.

Основная I/P/ST книга не меняется. Fee0.0005*abs(Δx_i) на каждое
фактическое изменение; ставка/dividend/tax/cash прежние.
Forecast-label не wealth/FIFO и не сумма экспертных PnL.
DD — п.п. накопленного contract net. Мера и цель не переопределяются.
Targets Sharpe1.28/2.06, income1.8/3.7%, DD−1.9/−4.7п.п.,
positive days57.8/61.4%; exposure/trades также сохраняются.

## Общий наблюдаемый clock и независимые исполнения

Decision pool фиксирован: только raw бар11:50 датыd Mon–Fri,
доступный12:00. Бар отсутствует/v0 — своей opportunity сегодня нет;
не ждать более удобный последующий бар. Это инженерное разрежение
пула до R, не гипотеза премии noon или выбор часа по эффекту.
Не более1paper example/бумага/день/центр и1реального нового intent.
M3 требует общий наблюдаемый17-stock clock, описанный отдельно.

Feature/signal date — barstart.normalize(); availability — close_end.
Все peer inputs имеют close_end<=12:00, positive quote той же даты
не старше20мин. Никаких будущих fillbars/цен/объёмов для выбора пула.
Entry — next existing OWN raw open, не раньше12:00, same date,
строго раньше18:00, actual div-ban проверяется на fill-date.
Нет такого fill — отмена безfee, не переносить entry через ночь.
Возможности при active position/guard/no-fit/div/cancel погашены;
нового clock/cross этого дня не искать. Initialization не покупка.
После actual полного закрытия новая кампания не ранее новой даты.

На open cap отменяет pending-entry и закрывает остаток; затем
ранее поставленные exits, затем допустимый entry. На close active
price-exit приоритетнее события. v0 не создаёт ценовой event/exit;
уже поставленный pending и timer могут исполниться на v0 open.
Gap entry за target/stop не отменять: fill по реальному open,
первый positive entry-close ставит exit на следующий own open.
H/L не задают внутрибара порядок. Правый край — mark, не exit-label.

H-business-day deadline:18:00 H-й следующей Mon–Fri даты строго
после actual entry-date, без праздников/будущего расписания.
Общий hard-cap6:10:00 шестой следующей будни; deadline=min обоих.
Выход — первый существующий own open>=deadline, даже через дырку.
Missing/v0/future volume срок не меняют. Никаких пакетов исполнения:
неfilled одна бумага не отменяет другие и не увеличивает их веса.
В12:00 сначала атомарно опубликовать ВСЕ simultaneous11:50 closes,
затем primitive readiness/features/scores/ranks/выходы/entry-intents;
лишь затем все допустимые12:00 opens. Ticker order не меняет signals.

## Восемь причинных признаков и fixed bins

В decision t=12:00 C — close11:50, p=(H+L+C)/3.
W=Σclosedraw(p*v+)/Σclosedraw(v+) от начала raw-даты;
q=Σclosedraw(v+)/Q0. Нужно>=6positive bars префикса.
C60 — последняя positive quote с close_end<=11:00 той же даты,
возраст к11:00<=20мин; r=(C−C60)/A. Дыры не сжимать в six-bars.
P,A,Q0 из прошлой standard истории, не текущего полного дня.

Primitive peer-ready НЕ зависит от features других peers:
есть past P/A/Q0 (finite P>0,A>0,Q0>0),>=6positive prefix,
Cj=last positive quote close_end<=12 той же даты, age<=20мин,
и собственный C60 as-of11 той же даты/age<=20мин. Нужные цены finite.
Peers — ВСЕ другие primitive-ready, минимум8; не любые8.
Wj,qj используют ВЕСЬ closedraw prefix<=12, а не конец quote_j;
v0 входит как бар, его weight0. rj=(Cj−C60j)/Aj, без рекурсииready.
b=mean(sign(Cj−Pj)); flat sign0. u=median(qj), v=median(rj).
Вектор в неизменном порядке:
0 zP=(C−P)/A;1 zW=(C−W)/A;2 r;
3 q;4 b;5 q−u;6 r−v;7 (P−W)/A.
Для M3 первые два признака заменить на zP−median(zPj),
zW−median(zWj); остальные те же. Это relative opportunity features.
Исторический A только scale, не прогноз волатильности/риска.
Нет squared-return/RMS/variance/vol-state/quantile target.

Для signed0,1,2,5,6,7 edges=(-2,−1,−.5,0,.5,1,2).
Для q3 edges=(0,.25,.5,1,2,4,8).
Для b4 edges=(−.75,−.5,−.25,0,.25,.5,.75).
Получается8bins: равенство edge идёт в нижний bin, то есть
bin=число edges, СТРОГО меньших значения. Внешние bins открыты,
clipping/winsorization/fit границ/quantile-binning по R нет.
Median — сортировать binary64; при чётном n (vL+vR)/2.
Формулы subtraction/division в указанном порядке binary64.
Новые prefix Σp*v иΣv: binary64 LEFT-TO-RIGHT raw timestamp;
p=((H+L)+C)/3. Никаких fsum/parallel reassociation. Mean sign:
целая сумма sign в ticker ASC /целый count; median как выше.
Past P/S/R/A/Q точно по inherited c103_inputs.standard_days,
его sourceSHA и pandas/numpy versions зафиксировать, не менять
rolling/dropna/reduction semantics. Нужна exact bin/action mutation proof.
Undefined warmup =>no opportunity; nonfinite при уже defined scoring
=>явный ERROR, не bin0/coerce. Неопределённый17clock =>no rank-decision.
Undefined warmup/lag/peer readiness — feature undefined, не label0.
Nonfinite в выбранном defined sample не удалять с добором старого.

## Бумажные labels и годовой expanding cutoff

Каждый центр имеет СВОЙ counterfactual namespace и собственные
unit-paper campaigns; не actual positions/PnL и не C25 old trades.
Pool строится независимо от actual позиции, fitted score и покупки.
Известный centre price-guard M1/M2 определяет paper action до исхода;
M3 явно использует более широкий counterfactual pool ниже.
последующий own fill/div/cancel выполняется теми же правилами.
No executable entry => unexecuted, не profit/loss/нулевая метка.
Labels не отбираются по знаку/успеху/наличию actual сделки.

Teacher — UNIT EXCESS contribution, не nominal I-net/не wealth.
Один isolated paper ledger: x_t=1 от entry-open до exit-open EXCLUSIVE,
иначе0. x_prev — его x на предыдущем OWN баре; C_prev — подготовленный
causal close предыдущего own бара, не signal price. δ_t=ΣDPS/C_prev
из прежнего preparedDV. Для long tax multiplier.87:
g_t=x_prev*ln(O_t/C_prev)+x_t*ln(C_t/O_t)+.87*x_prev*δ_t.
n_d=I-day reduce(g_t)−.0005*Σday|Δx| — NOMINAL price/div/fee net;
RF/funding ВНУТРИ I-net НЕТ. e_d=max(mean_ALL_ownbars_day|x|,
|x_last_ownbar_before_day|), как I.v_dni, без сброса day context.
K — GLOBAL union observedraw dates всех17 bounded input;
cal_d=d−previousGLOBALdate, first fullselectedK=1, НЕ reset наentryday.
При отсутствии own dayrow n_d=e_d=0, как P._okno. s_d=(k_d/365)*cal_d,
k_d — corrected nominal annual rate. P даёт для одной unit/17
excess=(n_d−e_d*s_d)/17 относительно all-cash benchmark.
Поэтому label y_exc=Σ_{entrydate…exitdate INCLUDED}(n_d−e_d*s_d),
без /17. Это exposure opportunity-cost из P, не заимствование в I.
Все OWN бары entry/exit финансовых дат включены, до/после fills x=0;
соседние cash DATEdays не прибавляются. На exit-date e_d может
быть1 по carry/max правилу даже после раннего exit; конвенцию сохранять.
n/e — canonical inherited I.v_dni source/version; y_exc складывать
LEFT-TO-RIGHT ascending GLOBAL dates, с указанным порядком s/product.
Алгебраический mapping не обещает тождества битов cash-cancellation
после /17; позднее matched fixture(P-minusbenchmark)*17 обязателен.
Overlapping paper IDs — отдельные x/fees/DPS/RF, не aggregate x,
не sharedfee. Real x никогда не сумма paper positions.

Label availability консервативна: label_end=00:00 следующей
календарной даты после actual exit-open-date, после закрытия
всей financial-day записи. Нужен действительно наблюдённый exit;
pending-cap/right-mark не closed label. Порча будущего exit/day
не должна менять прошлый fit. Нет рекурсивных forecast labels.

Refit один раз в годY: first logical callback использует только
signal-date>=2014-01-01 и label_end<01.01.Y00:00.
Фиксированный expanding train ВСЕХ defined closed pool samples,
сортировка(signal-time,ticker,centreID); случайного subsampling нет.
Весь2014 — только warmup. Метка2014, закрывшаяся2015, попадёт
лишь в последующий годовой fit после strict cutoff, не задним числом.
Модели отдельно для6 центров, каждая pooled на17бумаг;
ни fits по отдельным17, ни monthly/perbar refits.
Ticker ID/year/calendar sine не predictors; строки имеют ID для trace.

Minimum train1000; для binary M2 дополнительно>=200 y=1 и>=200 y=0.
Меньше => no-fit на текущий год, без прошлого fit для нового входа.
Выбранный defined X/y nonfinite => invalid/no-fit, no-dropna/no добор.
Исключение финансового расчёта не подавлять: ERROR и пробросить.
Каждый год сохраняются selected IDs/label_end/порядок/причины exclusion,
полные coefficients/tree structure и no-fit reason. Active кампании
всегда сохраняют entry-year snapshot; новый fit/no-fit их не заменяет.
У M1/M2 действуют frozen barriers/caps; у M3 frozen forecast snapshot
используется для будущего rank-exit, как определено ниже.

## Самостоятельно воспроизводимый predictor

Не shared sklearn-fit. Fixed-grid depth2 squared-residual boosting:
32stages, shrink1/4,minleaf100, ровно8описанных features/bins.
Константы собственные инженерные, не «параметры GKX».
Одна и та же архитектура для всех6, без CV/early-stop/seed/подбора.

Чтобы независимые splits/ties не зависели от библиотечного SSE,
forecast arithmetic фиксирован в integer units δ=1e−8 contract net.
Financial-book/primary metrics НИГДЕ не округляются.
M1/M3 target ticks=round_even(binary64(y_exc/δ)); M2 target ticks
равны0 или100000000 для индикатора(y_exc>0), ноль — не успех.
Overflow/nonfinite target conversion =>явная ошибка, не silentcast;
nonfinite selected train X/y остаётся invalid/no-fit, no-dropna.
Это численная аппроксимация обучения, не обещание неизменности
сигналов относительно непрерывного GBRT. Она фиксирована до fit.

Canonical arithmetic — произвольные целые; overflow невозможен.
F0=round_even(sum(target_ticks)/N), одинаковый всем samples.
В начале stage m residual_i=target_i−F[m−1](X_i), целые.
В каждом node для split(feature f,bin boundary k), k=0…6,
left:bin<=k,right:bin>k; оба child n>=100.
Суммы residual S, counts n целые. Выбрать максимум
G=S_left²/n_left+S_right²/n_right; сравнивать точным рациональным
cross-multiplication. Split допустим лишь G>S_parent²/n_parent.
Tie => меньший feature-index, затем меньший boundary-bin.
Node order BFS root,left,right; rootdepth0,childdepth1,leavesdepth2.
Если нет улучшающего допустимого split, node остаётся leaf.

Для leaf сохранить a=round_even(S_leaf/(4*n_leaf));
F_m(X)=F[m−1](X)+a_leaf. Residuals внутри stage не обновляются
между root/child; обновление predictions только после всего дерева.
Все32stages выполняются; zero-tree сохраняется, не early-stop.
round_even рационального S/n: ближайшее целое, ровно половина —
чётное, знак симметричен. F0 и leaf updates используют это правило.
Предсказание mean_unit_excess=δ*F32; для M2 p=clip(δ*F32,0,1) только
на scoring, не при residual-train. p — score модели, не доказанная
калиброванная вероятность. Loss не variance и не forecast риска.

Checker пишет свою scalar/int реализацию, сам bins/hist/splits,
не вызывает author fit/sklearn. Compare exact selected IDs,
target ticks,node membership,split/tie,leaf ticks,F32,action masks.
Оптимизация через array/hist разрешена лишь после доказательства
точной эквивалентности integer reference; финансовая книга прежняя.
Никаких EM/backward smoothing/перезаписи прошлых решений.

## M1 — стоимость терпеливого восстановления уступки

S5-1: Z=P прошлой standard-даты. S6-1: Z=Wsignal текущего префикса.
Paper/real price-guard Csignal<Z; иначе clock погашен.
Frozen target=Z,lower=Csignal−A. Ни target, ни A не reanchor.
Exit: первый positive close>=target или<=lower =>next-own-open,
иначе H-business-day18:00/hard-cap6. Centre H=3, соседи H=2/4.
Виртуальные labels следуют именно этому правилу до observed exit.
Classifier здесь нет: fit target y_exc, entry только F32>150000,
то есть mean_unit_excess>0.0015 в заданных ticks, без float tie.
Это ДОПОЛНИТЕЛЬНЫЙ margin.15% УЖЕ ПОСЛЕ fee и RF cost;
не «fee.1%+buffer.05%». Для nominal gross нужно примерно.25%+RF
при двух unit fills, но forecast не гарантирует покрытие гэпа.
Forecast/барьеры frozen на сигнале, intraday rescore-exit нет.

Гипотеза автора: объёмная уступка при слабом относительном движении
содержит восстановимую inventory-компоненту, которой требуется
несколько сессий; nonlinear q×signed displacement/peer context
отделяет её от продолжающейся переоценки. Это предположение,
не эмпирический факт/не тождество highvolume→reversal.
Holding имеет конкретный предмет — восстановить Z; H страховка
от длительного владения, не добавленная second-night премия.

Родство: C25 net-tree,C103 price-return,C105 relative Pivot/stop.
Отличие: новый model-owned noon pool, net whole-campaign target,
patient восстановление immutable оценки, не прежние E-event trades
и не hourlylabel/Bellman продолжение. Контрпример к base filter:
clock при C<P без нового R1/S1-cross может купить по прогнозу;
фильтр C25 не создаёт отсутствующий E-entry. C105 Q<=0 может выйти,
здесь frozen entry-fit остаётся до target/lower/H, не rerefit Q.
Это доказывает различие политик, не независимость премии.
Ablation: убрать q и q−peer-median-q, заменить их const0; прочее то же.

## M2 — вероятность прибыльного принятия новой оценки

S5-2 Z=P; S6-2 Z=Wsignal. Price-guard Z<Csignal<Z+2A.
Freeze lower=Z−.5A,target=Z+2A; expiry2business-days18/hard-cap6.
Exit positive C<=lower илиC>=target =>next-open; иначе expiry.
Это отдельный paper campaign outcome, не labels M1/oldE.
Train target indicator(y_exc>0): положительный EXCESS послеfee/RF,
не вероятность nominal price-up. Centre entry p>=.65,
соседи threshold .60/.70; все барьеры/2days/train постоянны.
Ветвь entry сравнивает целые F32>=65000000 (соседи60000000/70000000),
без floating probability threshold; p нужен для отчёта.
Entry-model frozen; после входа probability не обновляет stop/target.

Гипотеза автора: смещение выше текущей оценки иногда означает
принятие нового reservation price, иногда лишь краткую уступку
встречной ликвидности. Совместное signed r−peer-r и q−peer-q,
а не один price-cross, должно различать эти случаи до покупки.
Удержание проверяет жизнь НОВОЙ оценки за несколько сессий;
lower привязан к прежней Z, target к заданной repricing-величине.
Высокая вероятность positive-excess НЕ гарантирует его положительный mean:
редкие большие убытки/гэпы могут её обнулить. Никакой forecast
tail-risk/variance для исправления этого не добавляется; primary
допуск остаётся полным и может отвергнуть этот центр.

Родство: momentum/acceptance/C25 classification-like filters,
C103 S5-2 Bernoulli касания. Здесь обучается прибыльность полной
net long campaign после observation-clock, не first-passage частота
S1→P и не fixed hidden-sign posterior C105. Контрпример: два дня
с одинаковым числом завершённых S1 experiences и отсутствием
нового VWAP-cross имеют разный residual impact/peer-q; модель
может выбрать только один. Старые event-only правила не создают
clock-entry, а p частоты S1 у них одинаков. Это не доказанная премия.
Ablation: r−peer-r иq−peer-q заменитьconst0; прочее без изменений.

## M3 — opportunity cost между ожидаемыми net long returns

S5-3 paper stop=S2 прошлой standard-даты; S6-3 stop=Wsignal−A.
Нужен finite stop>0; expiry3business-days18/hard-cap6, target отсутствует.
Обе paper populations включают ВСЕ ready noon prices на общем
observed17-stock clock ниже, в том числе
вне actual entry-зоны; это counterfactual long action для rank,
не исполняемая стратегия/фильтр по будущему успеху.
Actual S5 guard S2<Csignal<P; actual S6 guard W−A<Csignal<W.
Это concession opportunity entry, не отбор по последующему возврату.
Train target y_exc
своей fixed paper campaign; только closed собственные labels,
не требуется будущего joint fill/label всех17.
Relative predictors первые2features центрированы по peers.

Один общий decision12:00 требует фактические positive11:50
и definedfeatures ВСЕХ17бумаг. Иначе нет нового rank-intent сегодня;
existing own stop/caps действуют на своих observed bars.
Не ждать будущий общий clock. Это жёсткий observable coverage guard,
не проверка завтрашней исполнимости. Все17scored одним snapshot
текущего года, включая occupied; rank по integer F32 DESC,ticker ASC.
Среди price-guard admissible и F32>150000 взять первые K,
centre K=3, соседи K=2/4. Occupied topK не заменяются rankK+1.
Каждый flat eligible получает unit intent x_i=1, portfolio weight1/17;
missing/div/late fill отменяет лишь его, без замены/reweight.

Для active campaign snapshot её entry-year сохранён. Каждый
следующий доступный общий12:00 пересчитать все17scores тем же
entry-model на ТЕКУЩИХ closedfeatures; exit, если её F32<=0
или rank>8 среди всех17, без нового price-guard для exit.
Если общего clock/features нет, rank-exit undefined, no fallback;
собственный frozen S2/Wsignal−A и первоначальная expiry обязательны.
Rank8 фиксирован, не сосед и не текущий topK; вход/выход не симметричны.
Разные entry-year snapshots могут жить одновременно через Jan1;
новый no-fit не заменяет старый active model. При fresh same-year
rank всё равно own campaign frozen model. No partial changes/adds.
Из-за удержания rank<=8 actual позиций может быть>K, но<=17
и gross<=1; K — квота НОВЫХ лучших opportunities, не leverage.

Гипотеза автора: выгоден не весь общий сдвиг оценки, а размещение
ограниченной фиксированной доли в лучшем forecast net-объекте;
выход происходит при потере comparative opportunity, а не только
при возврате price к VWAP. Это не market-neutral hedge: даже лучшие
могут потерять деньги, а conditional mean forecast может ошибаться.
Paper target — passive3day net со своим anchor-stop; actual rank-exit
меняет holding. Это forecast СВЕЖЕЙ инвестиции, не value оставшегося
срока старой позиции/её sunk fees. Active старые stop/expiry не
подменяются. Heuristic competition не объявляется Bellman-optimal.

Отличие C106 mixture: прогнозируются будущие own campaign returns,
а не exp прошлой прибыли двух экспертов; actual vectors binary,
не convex mixture. Отличие C105 debt: rank зависит от fitted
whole-net return, не от текущего median Pivot/VWAP расхождения.
Контрпример: own features/score одинаковы, peerscores меняются;
бумага rank3 получает intent, rank4 нет. Pointwise C25 filter
старой сделки с неизменными own features этого не делает.
Ablation: K17 иrank-exit17, те же positive-score/guards/stop/expiry;
это диагностирует competition, не дополнительный кандидат.

## Константы, стоимость и review gates

Все числа до R. Noon pool/annual42fits — инженерное ограничение;
32trees/depth2/quarter-shrink/minleaf100/8bins — малый interaction
model, не параметры статьи. δ1e−8 — deterministic training precision,
не стоимость tick/сдвиг финансовой метрики. Minimum1000/200+200 —
root prospective support до prereg/R: depth2 имеет<=4leaf×minleaf100,
1000=2.5×400. Это не фактический pool-count и не ослабление
all-years/primary gates; исходный2000 мог запрещать первый fit
при сужении price-guard training-пула. Ни N, ни результаты не считались.
H3(2/4),p.65(.60/.70),K3(2/4) — ровно1ось/2соседа на центр.
Stop1A/S2/W−A/.5A,target2A,rank8,buffer.0015 не калибруются.
Размер3day выбран как несколько сессий для amortization fees,
не «выигрышная ночь»; прибыльность этого предположения неизвестна.

Максимум pool17×числобудней2014–2021, строго<36krows/модель
(даже8×262будней×17),
без чтения рынков для фактического n. Base fit6×7=42 ежегодных
модели, а не monthly×17×всеM10. One fit O(32×2×8×N)
histogram integer updates + O(32×3×8×7) split comparisons.
При N<=36k верхняяbaseграница774144000 bin-updates для42fits;
каждый обновляет count/sum, то есть до1.55b integer additions.
Это счёт операций, НЕ измеренный runtime. Реальный expanding
суммарныйN меньше этой worst-case границы; ETA не заявляется.
До R: toy timing/memory + independent exact fit, документированный
feasibility CHECK, не owner timebox/остановка цели. Если реализация
слишком дорога — до R оптимизировать ТОТ ЖЕ алгоритм/labels с proof,
не сокращать trees/train после научного результата.

Labels также ограничены:<=216kbase campaigns, не fullmarket I-run
на каждую метку. Working window: ALLownbars entryday…exitday плюс
каузальный предыдущий bar/day context, исходные preparedDPS и GLOBALK;
никакого reset prevclose/e/cal при локальном вычислении.
При H<=4 и uniqueM10<=144bars/day — <=8ownfinancialdays до/включая
first observedcapfill date, даже если календарная дырка длитсямесяцы;
междуdeadline иегоfirstfill дополнительных ownбаров нет.
<=1153ownbars/window спредыдущимконтекстом; base<=249048000
bar-visits верхнейграницей, помимо O(Nraw) общихprefixes/actual book.
Window I-reducer обязан совпасть с whole-history isolated reference
наsyntheticcarry/gap/div/entry/exit-dayfixtures; prefix optimization
только с тем же y/ticks proof, не новая финансовая формула.
Хранить selected raw OHLC/DPS/rate/GLOBALK один раз, каждый paperID
ссылается наentry/exit/range иfrozenbarriers; отдельно day n/e/RF,
price/div/fee totals, source SHA иunitnet/excess/ticks. До8dayrows/label,
не копировать overlapping fullrawframes длякаждогопроба. Полнота
replayable изsavedarrays, no models/rawloader needed дляlabelbookCHECK.
Actual6fullarrays/14moneyviews ипрочие обязательныежурналы сохраняются.

Model matrices — causal prefix arrays, fixed12snapshots;
не per-bar pandasSeries/16peer loops на1.88mM10, как узкое место105.
Precompute pastlevels/prefix/time-index once, timestampgates exact.
K/p neighbours reuse fitted forecasts, не новые fits.
H-neighbours требуют собственныхlabels/fits только surviving M1;
max28extra annual fits, если оба M1 прошли. Feature ablations
только survivors, максимум42extra fits; это не reserve centres.
Random/exit-shift не переобучают модели и не становятся кандидатами.
12transfer без дообучения: исходные17 — reference peers;
дляrank диагностическая новая бумага сравнивается с17reference
forecasts, rank среди18, тот жеK/rank8/weights diagnostic-book.
Состав12/ихgate прежний, не искать лучшие transfer instruments.

Primary прежний одновременно: SharpeEW>=1.5, все2015–2021>0,
мера<=своего normalized-cut-fullraw control, DDне глубжеcontrol,
W5Sharpe>=.7S5/1S6. Сначала6центров+2контроля×4views,
8callbacks/14moneyviews; отвергнутым НИКАКИХ соседей/ablations.
Survivors — все прежние correlation<.7/plateau/secondparts>=1.2/
random<=2/20/12transfer/W5/полныйadmission, без ослабления ворот.
No survivor => V не открывать; последующее открытие не новый OOS.

До счёта: свежий semantic review экономического различия M1/M2/M3,
допустимости return-label/отсутствия forecast-risk, exact trees/ties,
вычислительной независимости, availability и actual teacher mismatch.
Затем root prereg commit, independent synthetics/mutations, root GO.
Сохранять selected IDs/end/purge/bin/leaf/model/clock/rank/pending/
fills/fullbarbook/closed campaign/rate/W5ranking/reduceddays/6metrics.
Source+goalCSV+unit+rate facts SHA, durableSTART beforecallback,
failure propagation, immutable output, saved-only no-repair verifier.

DESIGN CHECK1: bounded prior definitions/research note/C106 read PASS.
CHECK2:6centres,labels/holding/closedcutoff/nofit/oneaxis explicit PASS.
CHECK3:sourcealgorithm vs own numerical/policy adaptation disclosed PASS.
CHECK4:independent semantic/complexity review PENDING; no permission.
Документ не утверждает успех, независимую премию или полноту новизны.
