# C106 DRAFT — структура разворота, память контактов, смесь книг

Статус: проект архитектора до fresh semantic review/фиксации.
Рынки/R/fit/финансовый счёт не запускались. Не разрешение RUN.
Ровно6 центров:3 механизма × S5/S6. Эксперты смеси — переиспользуемые
определения первых двух центров, не дополнительные выбранные идеи.
Источники/покрытие: `krugi/c106_literature_shortlist.md`.
Литературные алгоритмы и наши правила ниже различаются явно.

## 1. Новизна с ограниченным покрытием

Применён конечный whitelist C105:161 точная сетка10–99,
диапазоны полностью записаны в shortlist, плюс карточки100–105.
Ранних1–9 точных имён нет; полнота по ним не заявляется.
Никаких V/razbor/holdout. Случайные R-таблицы в сетках не
использованы для параметров. Keywords не доказывают отсутствие
синонимов; review должен повторить смысловое сопоставление.

М1 родственен C104 S5-1/confirmed extrema: IHS вместо ascending
triangle, failed new-low вместо rising lows. М2 родственен
C103 S5-2 Beta first-return, C101 static corridor и C102 VWAP cycle;
здесь нет обучения вероятности, важны два РАЗРЕШЁННЫХ контакта
одной неизменной зоны. Простую замену S1 на VWAP новой не считаем.
М3 родственен C28/29 групповым весам и C102 inventory: это online
mixture разных причинных векторов, не новое имя размера базы.
Литература не доказывает независимость источников/достижение цели.
ORB/late30min/volume shock/calendar/sectorpairs не предлагаются.

## 2. Неизменные данные, деньги, цель

17 прежних бумаг, только long. Базовый контракт C104/C105:
full observed raw M10, standard будни10:00–18:59,
onlypast уровни Pivot/A/Q из завершённых standard-дней;
2014 только прогрев, основной R2015-01-01–2021-12-30.
Никаких новых инструментов, данных2022+, моделей волатильности.
Уровни: P=(H+L+C)/3,S1=2P-H,R1=2P-L предыдущего дня.
A — mean20 прежних TR, нужно21 завершённое close;
Q0 — median20 завершённых дневных сумм v+=max(v,0).
HLC дня включают v0; missing даты/бары не достраивать.
Новая кампания: finite A>0,Q0>0, нужные цены/уровни finite>0.
Выход уже открытой кампании не зависит от новой готовности A/Q.

Корпоративные единицы/forward IRAO, warmup-cut и4 fixed control
views как утверждённый C104/C105. Real position/pending-entry2014=0.
До первого R root фиксирует точный input/source/code/goalCSVSHA.
Rate-view уже принят root61cffcbd7/C105_RATE_VIEW, ждать владельца
не требуется: `C105_CBR_EFFECTIVE_2014_V1`, annual_fraction,
base `CBR_DECISION_DATES_V1`. Не переписывать C105 source/raw.
Derived correction только25–27.04.2014:7.5→7.0%,
25–27.07:8.0→7.5%,11.12:10.5→9.5%; effective28.04/28.07/12.12
сохраняют новые уровни. После2014 ставки побитно прежние.
Все6 центров и normalized-cut-standard/fullraw PRIMARY corrected;
original-unmasked/cut-standard refs legacy. Units+rates совместно,
не называть разницу исключительно корпоративной нормализацией.
Action `krugi/c105_rate_actions.json` SHA256:
50b64a1b82cfc3ef01da0ca7136b78c6d17bc6c36bb886bc3fb417a68b3995df.
Audit `krugi/key_rate_2014_2017_primary.csv` SHA256:
188004d51c7e42a9e54adf57a92b72cee25620f03327cab964180e079bcd449b.
Policy `kartochki/C105_RATE_VIEW.md` SHA256:
de7df044162ea8139fbebb47557a68bdad2ba41aff88b93fd44620f9a007b8c4.
Provenance: action/audit/policy, nominal original/adjusted selected
SHAs, calendar/rate tables/viewID. Проверить base/units/границы,
double-adjustment запрещён; original/normalized не alias.

Основная книга poz/net и первичные финансовые формулы неизменны:
x_i — доля контрактной позиции бумаги, портфельный вес x_i/17.
0<=x_i<=1, Σx_i/17<=1; без плеча. Комиссия0.0005*abs(Δx_i)
на КАЖДОЕ фактическое изменение; агрегирование/ставка/dividend/
цель/мера/6 показателей — прежние I/P/ST, не wealth/FIFO замена.
Мера в отчёте% =100*storedfraction. DD — накопленный contract net.
Никакой повторной нормировки экспозиции после наблюдения результата.

## 3. Общая доступность и исполнение

Бар [s,s+10min); OHLCV доступны в close_end=s+10min.
На close одна итоговая заявка x_target, fill next available raw open,
не раньше close_end. Новые покупки только same signal date.
Signal-start будни11:00–17:50. Пропущенный fill не переносит
первичную покупку через ночь. Entry>=18:00 отменён без оборота.
Cap18=18:00 дня entry, инструкция известна заранее и независимо
от будущих OHLCV ждёт первый имеющийся open>=deadline.
v0 не создаёт/не продвигает ценовое событие или price-exit;
pending/cap исполняются на v0 open. На raw clock gaps не сжимать.
Здесь все6 центров intraday, отдельного6weekday cap нет.

На open центров1/2 и shadow: cap>полный exit>частичное изменение/entry.
Для mixture actual действует специальный single-net-transition
порядок раздела6: shadow exit не создаёт промежуточный actual0,
если одновременно разрешён surviving/new другой вклад; cap создаёт.
На close активная цена <=stop либо >=target даёт полный next-open
exit у центров1/2 и их shadow experts. Центры3 не имеют единого
агрегатного price-stop/target: их actual выход — погашение expert
вкладов/cap, как раздел6. Если entry-open уже за барьером,
fill не отменять: первый
positive-v entry-close проверяет известные барьеры и ставит exit.
Intrabar H/L не определяют порядок fills; правый край — mark,
открытые кампании не объявляются закрытыми.
Div-entry ban как прежний engine; exits не запрещать.
После actual0→positive→0 новая actual кампания не ранее новой даты.

Для центров1/2 первый дневной potential-event погашает квоту даже
до11, при guard/div/занятой позиции/нет следующего same-day fill.
Инициализация/arm — не event. Нельзя искать более позднее удачное
событие. Crossing использует предыдущий имеющийся positive-v close
того же raw-дня; отсутствие предыдущего значения не создаёт cross.
Особый common contract crossing здесь зафиксирован заранее:
v0 цена входит в дневной HLC, но не становится prev positive close.

## 4. М1: inverse head-and-shoulders, структурный failed new-low

Источник LMW2000:5 экстремумов,1.5% симметрия плеч/впадин,
Gaussian kernel,35+3 дня и bandwidth0.3*CV. Здесь kernel/дневное
окно НЕ воспроизводятся: используем подтверждённые M10 экстремумы,
как собственную адаптацию. Никаких литературных net-гарантий.

Общий stream: raw positive-v close c_j — strict local min/max в
окне j-m…j+m из непрерывных10min слотов одной даты; каждый v>0.
Строгие неравенства исключают ties. Доступность j+m close_end.
Compressed alternating list: одинаковый тип заменяется лишь более
экстремальным, равенство оставляет старый; будущая замена не меняет
прошлые события. На callback сначала поступают confirmations,
затем анализируется текущий latest5: L1,H1,L2,H2,L3.

IHS: L2<L1,L3. Для u=(L1+L3)/2 обе |Lk-u|<=0.015*u;
для v=(H1+H2)/2 обе |Hk-v|<=0.015*v. Цены конечные>0.
На каждой новой causally qualifying latest5 confirmation
пересчитать B=max(H1,H2). После arm паттерн/B/stop/target frozen;
используется ПЕРВЫЙ qualifying pattern дня, не лучший постфактум.
Если arm-close<=L2, сразу cancel дня; нового паттерна не искать.
Иначе arm не покупает; ждать первый ПОСЛЕДУЮЩИЙ positive-v close cross
Cprev<=B<C, либо отмену C<=L2/cap18. Cancel приоритетнее cross.
Событие — cross даже если последующий entry-guard не выполнен.

S5-1 centre m=2. Qualifying требует L2<S1<=min(L1,L3),
B<P; Pivot/S1/P фиксируются при arm. Target=P,stop=L2.
Entry guard B<Csignal<P. То есть восстановление от S1 ещё
не достигло центральной Pivot-оценки; покупка next raw open.
При cancel до cross новых паттернов в этот день не искать.

S6-1 centre m=2. W_j=Σ[p_k*v+]/Σv+ по закрытому raw префиксу
дня, p=(H+L+C)/3. Нужен положительный знаменатель и минимум6
positive-v баров в префиксе на центральном L2. Исторический W_L2
сохранён на close L2, не пересчитан на confirmation сегодняшним
объёмом. Qualifying: B<W_L2. Target=W_L2,stop=L2.
Entry guard B<Csignal<W_L2. Структурный разворот покупается
до восстановления стоимости прежнего реально прошедшего оборота.
W target после arm не движется; это не price-cross текущего VWAP.

Соседи обоих m=1/3, прочие параметры/правила не меняются.
На новой raw дате pattern list/arm/cancel/quota и дневные VWAP
префиксы reset; actual позиция/frozen barriers/pending cap не reset.
Она закрывается по прежней инструкции, даже при дыре через ночь.
Ablation каждого: сначала arm-cancel C<=L2, затем на surviving
первом qualifying arm немедленно potential-event без ожидания
neckline-cross. Прежние price guards применяются к arm-close,
барьеры/cap/next-open. Это отдельный diagnostic, не новый кандидат.

Контрпример: lows100,98,100 разрешают IHS, запрещают C104
rising-lows triangle;100,101,102 — наоборот. Это не котировки.
Замена extrema method/таймфрейма — адаптация, а не новый источник.

## 5. М2: два разрешённых контакта frozen зоны

Источник Chung–Bellotti2021: min/max зоны, freeze при контакте,
count bounces и Beta(n_b+1,n_pen+1); ширина по full-series.
Здесь НЕТ Beta/logit-fit и future-width. Собственный автомат
проверяет повторную поддержку одного Pivot/VWAP-центра.

До даты d выбрать20 последних наблюдавшихся завершённых
standard-дат, строго<d, включая даты с v0/без positive пар.
В каждой выписать ТОЛЬКО standard M10 (10:00–18:59) positive-v
close normalized input в порядке timestamp; утро/вечер не входят.
для соседних имеющихся positive баров той же даты взять |ΔC|.
γ_d=Σ|ΔC|/N_pairs; через ночь не соединять, цены дыр не выдумывать.
Нужно20 дат и N_pairs>0 В СУММЕ, не по паре на каждую дату.
Дата без пар даёт0, не заменяется более ранней positive датой.
Соседние positive closes могут перескочить временную дырку.
Если нет20 дат/N_pairs либо γ<=0/nonfinite — новая зона запрещена.
Это past realized price-step, не прогноз σ. γ freeze на весь день.

S5-2 centre k=2: центр Z=P предыдущего дня; upper=Z+γ,
lower=Z-γ,target=R1 предыдущего дня. Нужно lower>0,upper<R1.
S6-2 centre k=2: первый positive-v raw close дня, на котором
W определён с>=6positive наблюдениями и ready γ/A/Q,
фиксирует Z=Wsnapshot; upper/lower=Z±γ,target=Z+3γ.
На этом initial close state=WAIT_ABOVE,n=0; нет ни arm, ни
контакта/event, независимо от C. Только создание frozen зоны.
У S5 первый ready positive-v close также только initialization.
Уровни неизменны до конца дня; нельзя искать anchor по будущему
минимуму/максимуму или сдвигать его после нового объёма.

Одинаковый автомат; со СЛЕДУЮЩЕГО positive-v close одна ветка/bar:
WAIT_ABOVE: C>upper→ARMED, иначе остатьсяWAIT_ABOVE, даже нижеlower.
ARMED: C>upper→ARMED; lower<C<=upper→INSIDE;
C<=lower→penetration,CANCELLED весь день.
INSIDE: lower<C<upper→INSIDE; C<=lower→CANCELLED;
C>=upper→завершённый bounce,n+=1.
Вход и bounce не могут быть на одном баре; верхнее равенство
разрешено для отдельного exit контакта. При n<k возврат в ARMED,
если C>upper, иначе WAIT_ABOVE. Неразрешённый контакт не счётчик.
При n=k этот bounce — первый дневной potential-event.
Entry guard upper<=Csignal<target; иначе день погашен.
Покупка next-open; stop=lower,target frozen; cap18.
Пропуск timestamp не является выходом из зоны; v0 не двигает state.
После penetration/bounce-event повторного arm дня нет.
Новая raw дата reset initialization/zone/n/contact/quota/cancel,
не открытые actual/shadow позиции/frozen exits/pending cap.

Соседи k=1/3. Ablation repeat-memory=k1 — ТОТ ЖЕ артефакт,
что соседk1, не ещё одна точка/повторный счёт. Это прямой тест,
нужна ли история второго контакта сверх первого подтверждения.

Отличие C103 S5-2: нет learned Bernoulli ожидаемого payoff от
первого касания S1; покупка после двух фактически разрешённых
контактов текущего immutable уровня. C101 corridor acceptance
следил за пребыванием, а здесь ordered exits/reentries/count.
Но это то же широкое семейство SR-memory; corr обязательна.

## 6. М3: past-only смесь двух trade-books и cash

Blum–Kalai1997/1999: uniform смесь CRP на simplex, веса по прошлой
multiplicative wealth с собственной моделью комиссии. Здесь НЕ CRP:
наша конечная смесь причинных стратегических книг, без теоремы
источника. Финансовая цель/linear log-net не меняются.
Состав экспертов выбран ДО R, без ранга исторических результатов:
для S5: E1=S5-1(m2),E2=S5-2(k2),E0=cash;
для S6: E1=S6-1(m2),E2=S6-2(k2),E0=cash.
Параметры соседей/ablations в эксперты не попадают.
E0 всегда0, score0; E1/E2 shadow x∈{0,1} каждой бумаги.
Один immutable causal potential-eventstream каждого из4 правил
исполняется ДВУМЯ независимыми состояниями: real_standalone2015
(fresh real execution с2015,2014position/pending=0, pending2014
отменены; ни entry2014, ни shadow carry не наследуются и не
блокируют его новый2015 event; cut-to-observed0 здесь НЕ применяется),
shadow_warmup2014 (виртуальные entries с2014-01-01 разрешены).
Cut-to-observed0 остаётся только для legacy controls и запрета
mixture contribution старой shadow серии через participation a=0;
это не маскирование или изменение execution standalone.
Отдельные state/positions/pending/campaign IDs/firstevent/div/cap
и hashes. Общий source event ID=(rule,ticker,signal_time),
execution ID дополняет имя state. Score только shadow-state;
метрики центров1/2 только standalone-state. Они не взаимозаменяемы.
Sharing4 определений не означает тождество исполненных positions.
Prefix-proof по immutable events и обоим state обязателен.

На дате d, ОДИН РАЗ логическим calendar hook ДО любого open/fill
этой даты и до первого close (лениво на first observed open,
если не было callbacks, не используя его OHLCV),
для каждого e взять ВСЕ полностью закрытые shadow campaigns,
начавшиеся не ранее2014-01-01 и имеющие exit_open_time<d00:00.
Stable ID=(expert,ticker,signal_time). Незаполненные заявки,
right-mark/незакрытые серии/метки будущего дня в score не входят.
Отбор по actual entry-time после entry-fill, не по предполагаемому.
2014 shadow разрешён только как causal прогрев; real2014=0.

Для закрытой unit campaign q с fills Oin,Oout:
g_q=ln(Oout/Oin)-0.0005*Σactual_shadow|Δx|.
Unit эксперт не частится: комиссия обычно0.001, но считать
её по журналу fills. Это gross price score minus execution fees,
без dividend/rate/funding, не финансовый результат проекта.
G_e(d)=(1/17)*Σ g_q по доступным whole campaigns; G0=0.
S_e=exp(β*G_e), α_e=S_e/(S0+S1+S2); centre β=1.
Numerical softmax вычитает max(0,βG1,βG2); состояние равноформульно.
IEEE754 binary64, deterministic orderE0,E1,E2; без epsilon/clipping.
Underflow exp к0 разрешён и сохраняется явным zero-alpha в журнале;
denominator>=1 после вычитания max. Ни деления на0, ни reranking.
Нет обучаемых коэффициентов, порога fit или отбора экспертов.
Если доступных campaigns нет, α0=α1=α2=1/3, не invalid fit.
Nonfinite g/G — явный STOP данного центра/data-error, не fallback.
Frozen α действует на всю дату; новых intraday updates нет.
Закрытие ровноd00:00 не входит; pending cap не закрытая метка.
Позиция может реально carry через дырку cap. Но на первом open
новой даты её просроченный cap закрывает раньше нового target.
Поэтому daily-alpha reweight ещё активной actual серии НЕДОСТИЖИМ
и не заявляется. Новую ночь/holding ради этого не добавлять.

S5-3/S6-3 — соответствующие смеси. Для каждого e,i,campaign ID
есть participation a∈{0,1}, initial0; только actual-admitted новый
shadow entry-fill может поставить1. Старый shadow x=1 при a=0
не присоединяется от другого entry/нового α/следующего close.
Shadow exit/cancel/cap обнуляет его a; actual cap/fullclose
обнуляет все a бумаги. Отклонённый campaign ID остаётся a=0
до собственного exit навсегда; нового intent для него не создавать.
Actual2014 a/x/pending=0. Contribution shadow-серии с entry2014
в2015 также0 до её observed exit; score этой серии после exit
может быть использован только по общему cutoff.

На каждом close сначала обе shadow-машины получают один и тот же
closed bar и создают directives HOLD/EXIT/ENTRY. Pending содержит
эти directives, campaignID, original signal date/time, причины
eligibility, admission-intent и cap; НЕ unconditional число y.
Вся группа potential-events с одинаковым decision_time обрабатывается
атомарно, без зависимости от порядкаE1/E2. Первый UNION timestamp
дня погашает quota даже до11/при reject/div/нетsame-day fill.
Если actual flat, admission-intent возможен только для НОВЫХ
shadow entries этой первой группы, при отсутствии actual-block
после закрытия. Все eligible члены одной группы допускаются
совместно: reject одного не отменяет другого eligible same-time.
Если эта группа не дала actual entry, более поздняя группа дня
не открывает серию. Если actual уже active, eligible новый entry
другого expert может получить intent внутри серии, не второй вход.
Старый уже active shadow при a=0 не получает intent ни в том,
ни в другом случае. α_e=0 запрещает новое участие этого campaign;
quota при этом погашена, последующего восстановления без entry нет.

Next-open действия, с target на основе директив, а не новых цен:
1. Calendar hook α; затем просроченные actual/shadow cap закрывают
остатки. Actual cap/fullclose ставит blocked до конца даты,
очищает a и отменяет новые actual intents. Shadow ведётся дальше.
2. Shadow pending exits, затем допустимые entry fills; same-date,
окно/cap/div-entry check на фактическую дату fill. Отменённый
shadow entry не может дать actual participation или stale y.
3. Предложить a_new=1 только для успешно filled shadow ENTRY
с сохранённым intent, actual not blocked, entryyear>=2015,
α_e>0 и соблюдёнными common guards. Сначала применить обязательные
a_reset от закрытых shadow campaigns. Новые intents рассмотреть
одной группой. Open-price служит лишь ценой fill, не selector.
4. Пусть u_e — уже исполненный shadow x этой бумаги. Raw target
y=Σ[e=1,2]α_e*a_proposed_e*u_e. Проверить actual div ban на
ЛЮБОЕ y>current_actual_x, а не только открытие из0. При запрете
отклонить ВСЕ новые a_new этой группы, не меняя прежние surviving
a; пересчитать y. Обязательные уменьшения/exits всё равно выполнить.
Это может дать полный exit, если старый expert закрылся, а новый
потребовал запрещённого увеличения. Старый x не хранить вне a.
Нет retry отвергнутого участия на следующих барах без нового entry.
Если при отсутствии новых a пересчитанный y всё ещё увеличивает
x на div-date, это invariant FAIL, не fallback/тайная покупка.
5. Ровно одна actual смена к filtered y; actual fee0.0005*abs(Δx).
Если current_actual_x>0 и y=0, сразу clear всех a и blocked
бумаги до конца этой даты; открытие позже этого же дня запрещено.
Все pending directives погашены, HOLD не оживляет отклонённое a.
На close shadow HOLD создаёт лишь новую явную HOLD-directive,
допустимую к исполнению следующим open, не новый admission intent.

Нет next same-date open/entry-time>=18 — отмена entry у обоих
уровней без fee; exits/cap ждут first available open>=deadline,
включаяv0/следующий день. Без новой директивы target не меняется,
кроме известного календарного cap. No-repeat actual действует
и при carry-exit на следующей дате: blocked на дату такого exit.
0<=y<=1, Σy/17<=1 на intermediate fills, cash=1-Σactual_x/17>=0.
Непринятый/неактивный вес остаётся cash, не renormalize α.
Фактические cash accrual/rate/DPS прежние, cash score0 не ставка0.
Same-time opposing shadow flows net в actual; actual fee не сумма
shadow fees. Полные shadowfees/actualfees/netting/a/intents journals.
При actual0→positive→0 — одна серия; после её полного закрытия
новой actual покупки сегодня нет, даже если shadow ещё активен.

Нельзя фактический net строить суммой expert net или exp(G).
Фактические OHLC/fills/x/absΔx/rate/DPS идут в прежние I/P/ST.
При x>0 частичные изменения остаются одной позиционной серией
для без5%; ranking/reduced-days удаляют whole actual0→...→0.
Shadow score не заменяет основные6метрик/доход/год/меру.
Перед R требуется независимый вывод position-unit/cash/turnover
на known-answer fixtures и явное согласование reviewer.

Контрпример неколлинеарности: E1=(1,0),E2=(0,1),cash=(0,0)
на двух из17, остальные0. При прошлых G1!=G2 итоговый
(α1,α2) не кратен equal-mixture(1,1); одинаковая gross exposure
при перестановке G даёт другой состав и другой turnover.
Это логический пример, не рынок/доказательство прибыльности.
Если actual trace окажется scalar старой базы, новизна провалена.

Соседи β=0.5/2. Ablation β=0: постоянные α=1/3;
те же экспертные события, actual caps/netting/комиссия.
Не менять экспертов/β после просмотра R или их shadow результата.

## 7. Что разрешено считать после review и отдельного GO

Сначала только6 центров и2 fixed size1 legacy controls×4views,
с прежними fullraw/cut/units;8 callbacks,14 view results.
Sharing4 определений/events, но ОБА execution states сохранять
в callback соответствующего центра: standalone2015 и shadow2014.
Смеси используют только shadow-state, без новых callbacks/RUN
и независимого кандидатского статуса. Нужен общий inputSHA.
Primary control — normalized_cut_fullraw своего S5/S6.
Все6метрик/годы/R1/R2/W5/мера/даты/число наблюдений сохранять.

Первичный допуск каждого центра одновременно:
Sharpe EW>=1.5; каждый2015–2021 Sharpe>0; мера<=control;
DD не глубже control; без лучших5% Sharpe>=0.7 S5 /1.0 S6.
Ни cash доминирование, ни partial positions не оправдывают waiver.
При провале primary — STOP центра, соседи/ablations не запускать.

Лишь прошедшим: фиксированные2соседа и1ablation, reuse k1;
все дальнейшие условия C104/C105 без расширения исключений:
трёхвидовая corr<0.7, вторые части>=1.2, random<=2из20,
прежнее плато/без5%/дополнительные12 и полный admission.
Ничего не выбирать по V; при нулевом primary-pass не делать
новые clock/width/target/score варианты для спасения числа идей.

## 8. Синтетика/деньги/causality до исторического счёта

Независимый checker: six known-price events и противопримеры;
confirmation availability/ties/gaps/v0/firstevent/div/latefill;
frozen B/W/γ и historical W_L2 без reanchor; repeat-contact
count/penetration; nextopen+entry-close/cap priorities; no2014inherit.
Порча future OHLCV/labels не меняет прошлые events,x,G,alpha,
pending/fills/calendar instructions; closed_score cutoff strict.
Проверить labels, закрывшиеся ровно00:00: не входят в этот fit-day.
Отдельно два simultaneous shadow flows, actual netting/fees,
недостижимость daily-alpha reweight под cap (включая дырку),
изменение expert-вкладов внутри дня, cash/nonnegative/gross<=1 на каждом
open, whole-series без5% и actualbook≠sum shadowbook.
Known prices independent money reducer, rates/DPS/commission,
6metrics/years/R1/R2/W5 exactIDs/measure сравнить с I/P/ST.

Durable START до каждогоcallback, полные events/decisions/fills/
positions/trades/dni/rate/ranking/reduced-days/alpha/shadow/netting/a,
immutable inventory/provenance/targetCSVbytes и artifact-only CHECK.
Missing evidence=>FAIL, не reconstruct посредством третьего RUN.
Текущий статус: design draft, не semantic PASS и не synthetic GO.
