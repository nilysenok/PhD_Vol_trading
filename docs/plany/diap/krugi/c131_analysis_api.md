# C131. Обязательные свёртки первой волны

Основания [вход](c131_api.md) 71d77e597a6f, [анализ](../kartochki/ANALIZ_C131.md)
0399fff67efb §§1–2, [ответ](revision_time_resolution.md) §§3–5,
[контракт](revision_time_contract.md) §§3–6, [гейты](revision_time_stats.md) §1.
Только договор. Два самостоятельных analyse(saved_views), каждая роль
передаёт свои проверенные 8 ID и 11 книг по §1 входа. Без market,
импортов другой роли, нового исполнения и дополнительного callback.

## Формат

Словарь ровно schema='C131.analysis.v1', status, tables. Последнее
словарь DataFrame ниже. Скобки задают уникальный ключ и сортировку
по возрастанию, затем остальные столбцы по порядку. Сохранять
схемы и пустые клетки. Время МСК datetime64[ns] без зоны, даты
в полночь, деньги binary64, целые int64, признаки bool, категории
строки, отсутствие значения null соответствующего типа. Ключи без
null. Счётчики и суммы пустого множества 0, среднее null.
p — короткое имя из входа, i — тикер, d — дата, r=R1,R2 по
2015–18 и 2019–21 на непрерывном пути. R означает обе части вместе.
Семь primary образуют P. Q={BASE,LEFT,RIGHT,OLD}, H=Q∪{T}.
Новые суммы math.fsum по дате, тикеру, времени. Деньги до
деления на 17, метрики из scores в исходных единицах.

## Доступ и исполнение

```text
flow(p i at) source route g free occupied sold spent active prev_sell first own legacy entry exit cap end wait_signal wait_open gap delay held
loss(p r first) n
hours(r hour mask) reached ready discount anchor missing zero cold nonpositive
night(p i d) slice own ref result cause
```

flow по всем events из P в R, at=signal_time. source=source_id.
Флаги и обе метки заявки по входу, none без заявки. prev_sell
последняя фактическая продажа строго до at. first равен reason
решения при отказе, иначе own_status. end=exit_status либо none.
entry, exit, cap фактические времена и срок продажи. wait_signal,
wait_open в секундах до покупки от at и начала окна, delay до
продажи от cap, held от покупки до продажи. Все четыре длительности
целые секунды. gap безразмерный binary64, равен math.log(open
покупки/close сигнала). При отсутствии исполнения поля,
зависящие от него, null. loss по дневным событиям каждой книги
H и DAY отдельно, все first из filter, occupied_or_closed_day,
spent, div, expired, pending, filled. Добавить для каждого
достигнутого day_hours в R без прогрева и без якоря по одному первому исходу
not_ready, no_discount, hole в этом порядке по ready,discount,
m_mask. Это счёт часов, сопутствующие причины сохраняет вход.
hours по общим day_hours в R после проверки равенства во всех
H и DAY. Часы 11…16, mask=0…255 по m_mask, дополнительно −1
по всем маскам. Числа достигших, истинных флагов и указанных
reason. Взаимную занятость обеих сторон показывает pair.

night для p∈H против REF118 на каждой будней дате общего
raw календаря R с барами хотя бы одной бумаги, у каждой бумаги.
slice=NO_SLICE при отсутствии
evening либо missing/zero, NO_SIGNAL при none/rejected, иначе
SIGNAL для accepted. Проверить тождество S. own,ref — own_status
вечернего приказа или none. result=BOTH,P_ONLY,REF_ONLY,NEITHER
по покупкам для SIGNAL, иначе строка NA. cause по §3 ответа при REF_ONLY
с приоритетом day_closed,day_open,day_div,day_expired,day_pending,
sold,held_late,held_due,held. Для P_ONLY только последние четыре
причины со стороны REF. Занятость и продажи на 17:50 до open.
Продажа в 17:50 ещё не состоялась. У прежней позиции held_late
при cap<17:50, held_due при равенстве, held при cap>17:50.
Иначе cause строка NA.
Необъяснимое расхождение ERROR. DAY в night отсутствует.

## Отбор

```text
pair(p i at) ft fp gt gp bt bp e side
member(p r side i d) at regime net
cell(p r side hour regime) n dates tickers total mean both
joint(p d) nu nv union_n sum_u sum_v
```

pair для Q на каждом общем τ в R даже при блокировке. F,g,B,E
и side=U,V,NONE строго §4 ответа. Проверить общность якорей,
исполнений и цензуры. member по U,V и дополнительно p=DAY,
side=D все дневные покупки DAY. d по покупке, net из trades.rezultat.
regime строки -1,0,1,NA строго REVISION_MARKET_A §§2,7 по общей
сырой сетке из positions с 2014, последнему собственному close
без заполнения дыр. cell по всем 18 спискам, декартово
hour=0,11…16 (0 все), regime=ALL,-1,0,1,NA. Числа покупок,
разных дат и бумаг, подписанная сумма и среднее net. both означает
обе стороны непусты в этой клетке, null для DAY. Ровно 18
итоговых строк hour=0, regime=ALL. joint для Q
по всем общим raw датам R, мощности множеств бумаг U,V и их
объединения, суммы net. Все пустые списки видны в cell.

## Книги и сравнения

```text
daily(p i d) buy route net fee exp rf x negatives inside sync
risk(p i) peak bottom dd positive negative sync moved
trade(p i d) route entry exit net fee rank removed k x1 x2
amount(p r route state) buys net fee k x
match(p i d) kind removed_t removed_p dk_common k_t_other k_p_other
delta(p r) dx dk common other_t other_p
```

Первые четыре таблицы на P. daily на всех 17 и всех финансовых
датах. buy дата покупки затрагивающей кампании, route=DAY,NIGHT
от входа по продажу включительно либо до края, оба null вне её.
net,fee,exp из dni, rf и x=net−rf строго §5 ответа и по правилам
пустых дат REVISION_MARKET_A §2. negatives по всему портфелю
до отбора интервалов. inside по собственной (peak,bottom], sync
равно net при inside и negatives≥3, иначе 0. risk по §§4,6,7
MARKET_A на последовательном накоплении dni.net без стартового
нуля. dd подписанная разность накоплений дна и пика в единицах
net. При dd=0 обе даты null. positive и negative подписанные
части sync. moved по изменению пары дат против REF118, у REF
false. trade на каждую покупку d, route=DAY,NIGHT, exit null при цензуре.
Официальные rank и removed полной книги, k=net при сохранении,
иначе 0. x1,x2 из daily по финансовым частям, не по покупке.
Сверить деньги, комиссии и соответствие пути каждой кампании.

amount для R,R1,R2 × DAY,NIGHT,ALL × CLOSED,OPEN,ALL по конечному
статусу кампании. buys,net,fee,k по trade.d, x по daily.d для
того же маршрута и статуса, включая переходы. Для match и delta
p∈P кроме T, T минус p. match на объединении ключей trade.
kind=T_ONLY,P_ONLY,COMMON,DAY_NIGHT,NIGHT_DAY по §5 ответа,
при замене маршрута первым указан маршрут T.
Флаги снятия null при отсутствии стороны. Последние три поля
точно три слагаемых разложения ΔK, k_p_other без минуса,
неприменимое 0. delta для R,R1,R2, разности полных x,k из amount,
суммы последних трёх полей match по дате покупки. Проверить
dk=common+other_t−other_p и общие пути до классификации.

## Гейты и передача

```text
gate(id test) lhs rhs diff oriented_diff op bound status reason
```

Числа diff=lhs−rhs, op строки GE,LE,GT против bound. oriented_diff
равна −diff для LE, иначе diff. Для абсолютного
порога rhs равен самому порогу, bound=0. Точные ID §1 статистики,
подстановки p,r как там. Полный состав test

* C131:PRIMARY:T-S6 — sharpe,years,mera,dd,w5 по §5 контракта,
  years минимум семи годовых Sharpe после проверки конечности,
  mera и dd против normalized_cut_fullraw. GE, кроме years GT
  и mera LE. Сверить с внешним primary_screen.
* C131:TARGET:T-S6 — sharpe,return,dd,days GE относительно
  2,06, 3,7, −4,7, 61,4 по порядку. Отдельная цель.
* PAIR — dates_U,tickers_U,dates_V,tickers_V GE минимумов 20,5
  по полным cell, mean (μU против 0), spread (μU против μV).
  DAYLEG для DAY дополнительно dates,tickers по списку D.
* DAYLEG обоих путей — x,k дневные ALL против 0. FULL без
  сравнения — x,k общие против 0, со сравнением — против p.
  Для FULL против REF118 также return,days,dd,sync,x_R1,x_R2.
  sync сумма risk.sync. Метрики return,days,dd из dohodnost_pct,
  dolya_pribylnyh_dnej_pct,prosadka_pct, sharpe из sharpe_ew,
  w5 из without_best5.

Все дополнительные денежные условия GT при bound=2e−12 кроме
dd,sync против REF118 GE при −2e−12. Недобор списков и зависимые
mean,spread при нём INCONCLUSIVE. Неопределённый обязательный
операнд null, обе разности null, INCONCLUSIVE. Иначе PASS или FAIL
по каждому условию, без раннего выхода. Общий status без TARGET
по приоритету INCONCLUSIVE, FAIL, PASS. Это результат условий,
допуск ещё требует внешней проверки CTRL, привязки C118,
журналов и обеих ролей. reason по порядку under_support, undefined,
inequality, met. Для средних числители total и знаменатели n из
итоговой cell, для официальных метрик обязательны привязки к
исходным scores и таблицам расчёта. Отсутствие обязательного
доказательства или нарушение целостности вызывает исключение
и внешний ERROR, пропущенная свёртка NOT_RUN.

До взаимной сверки каждая роль публикует весь выход и отдельный
результат с SHA на каждого p из match по §2 ANALIZ_C131.
Внешние manifest по одному на контраст с SHA входов и полного
выхода. Предикат на таблицы с p — строки двух имён T и сравнения,
hours целиком, gate общие PRIMARY,TARGET,FULL без сравнения,
DAYLEG для T и данного p при наличии, PAIR и FULL против данного p.
Свёртки и отчёты вне закрытых деревьев. Сверять схемы, ключи,
порядок, статусы,
флаги, знаки и NA точно, деньги и метрики ≤2e−12, rtol=0.
Последующие испытания, F169 и разбор §3 ANALIZ_C131 отдельно
после фиксации собственных входов и полномочий.
