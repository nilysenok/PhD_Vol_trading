# Known-answer и отрицательные фикстуры48 до source/API

Это маленькие математические примеры, не финансовые варианты/прогоны.
Граничные alpha0/1 и малые окна для доказательства оператора НЕ входят
в сетку. Независимые авторы закрепляют собственные executable fixtures
до producer API/code. Никаких записей рынка для этих чисел нет.

1. A, три выбранные активные бумаги, m1: v1=(1/3,1/3,1/3), Q=(1,0,0).
Rotate v2=(1/2,0,0), cash v2=(1/3,0,0). Alpha1/3:
rotate u=(7/18,2/9,2/9), sum5/6;
cash u=(1/3,2/9,2/9), sum7/9.
Alpha2/3: rotate=(4/9,1/9,1/9), sum2/3;
cash=(1/3,1/9,1/9), sum5/9. Stock≤.5, sum≤1 везде.
Такой контраст проверяет реальные веса, не только названия режимов.
Эти дроби — аналитические доли; bitwise-ожидание строится описанным
native affine оператором, а не переупорядоченным выражением над v.

2. A, Qalltrue: обе native книги n1/n2 построены прежним одинаковым
порядком веса и равны. Разность n2−n1=0; s=n1+alpha*0 побитно равна
допустимому C02 для фактических alpha1/3,2/3. Нельзя вместо этого
использовать (1−alpha)*n1+alpha*n2: для n1=n2=17/3 иalpha1/3
оно может отличиться на1ulp. Этот измеренный RED сохраняется. Qallfalse: u=(1−alpha)v1, остаток cash, не переносится
и не renormalize. На бумажных днях с одним фазовым множителем знак net
может остаться C02: не выдавать масштабирование за новый успешный день.

3. A, alpha0/unit-valid⇒КОПИЯ nativeC02; alpha1/rotate/unit-valid⇒
КОПИЯ nativeB60q50. Никакой affine арифметики на этих fixture endpoints:
n1+1*(n2−n1) не всегда побитно n2 (n1=8.5,n2=17/6 — контрпример).
Несопоставимые старые C02 деньги не обязаны копироваться. Эти фикстуры
не разрешают обход unit guard или старые небезопасные деньги.

4. Квалификатор: полные60 r=0 дают D=.5 и известный допуск; неполные
или unit-invalid60 нулей НЕ дают .5. Для r=(+a,−a), ненулевой a,
D=.5; квадратная мера не RSI и не количество растущих дней. Допуск
равенства сохранён без округления/epsilon. Для теста60 дополнить нулями.

5. Q назначен на raw core risingedge по данным строго до неё. Улучшение
D позже во время этой rawфазы не разрешает поздний вход; потеря/возврат
места не меняют Q/m. Дивиденд не добавлен в r сигнального рынка.

6. B, малый оператор L2/R2 и closes4,3,2,1,2,3,4,5,4,3:
первые3 наблюдения warmupflat; состояния на индексах3…9:
0,0,1,1,1,1,0. На5 вход после закрытого H4, не на предыдущем/будущем.
Состояние держится между crossings; ежедневной majoritymask нет.

7. B equality F=S: прежнееknownlong остаётсяlong, knownflat остаётсяflat,
UNKNOWN остаётсяUNKNOWN. После invalidunit окна known F>S восстанавливает
long, F<S flat. При raw holding invalidunit needed comparison даёт
whole-point typed refusal, не молчаливый выход/выдуманное удержание.

8. B смешанный slow-window через известную unitboundary обязан вызвать
UNKNOWN даже при численно убедительном F>S. При полной истории будущие
закрытия не меняют старое сравнение. Текущий незавершённый ownD изменение
не влияет на H4close/SMA до момента соответствующего закрытого H4.

9. Новый B m2: если indexflag нижеSMA100 на risingedge и выше уже на
следующем H4, m2=.5 до rawexit. Seatloss/месяц не reset; новый rawentry
после exit получает новый snapshot. Core m1 от этого не меняется.

10. C, последние последовательные logreturns +.02,−.01,−.02,+.04, L2:
RSI для последних пар:66.666…→0→66.666… . При Q10 или20 возникает
новый входной crossing на0. При уже подготовленных200 history/seat/flags
вход — первый ownH4 следующей сессии, не сам Dclose. Exit кнейтрали —
первый ownH4 после следующего завершённого D с66.666… . Между ними
положительный день/STup для входа НЕ требовались.

11. C плоское валидное окно даёт RSI50; еслиholding, это knownexit, если
flat — неentry. RSI==Q неentry, прежнийRSI==Q и новый<Q — crossing.
RSIprevUNKNOWN/newlow не crossing. Missing/unitUNKNOWN не50 или0.
После полного L valid returns показатель снова известен естественно.

12. C entry после crossing: firstevent безместа/ownSMA200false/WPAfalse
⇒discard. Появление допуска позже той же сессии или низкий RSI завтра
не оживляют старый crossing. Требуется новый дневной crossing.

13. C таймер: entry сессия0; следующие observed ownH4-даты1,2,3,4,5.
При RSI20 всё время exit на первом H4 сессии5. Выходной без собственной
котировки не считается сессией. У close/next один targetanchor, финансовый
лаг только source M. No future lastbar/session-length knowledge.

14. C known seatloss или timer5 вместе с RSIUNKNOWN: exit по известному
правилу, не вычислять ненужный RSI. Иначе holding+UNKNOWN needed RSIexit
⇒typedrefusal. Flat+UNKNOWN setup/gate⇒skip с причиной. Generic schema/
NaN/cap/sink ошибки не превращать в unitblocked.

15. C таймерный exit и потенциальный setup однимkey не дают exit+reentry.
После выхода просто низкий RSI остаётся старым состоянием; нужен новый
crossing. OwnSMA200 после входа не новая выходная маска. Unit-cut не reset
таймер, m или ключ использованного события.

16. Деньги: первая книга(.5,0), вторая(0,.5), обе с весом.5. При взаимной
перестановке итоговые u=(.25,.25) неизменны: комиссия сΔитога0, не сумма
двух книжных комиссий. Один cm/один p/pp/xc и divbook; fixed17/3, не17/6.

17. Все семейства: обе книги только изодного месячного top3; perbook≤3,
union≤3; нельзя скрывать это старым singlebookassert или считать6 мест.
Desired и actual p/pp caps проверены отдельно, corporate cm не crop.

18. Prefix fixtures: continuous full-source warmup обязателен. Запуск заново
наhalf/годе меняет часть исходных состояний и должен дать RED. Future
OHLC/index/rate/divmutation не меняет прошлые s/G/C; ownD indicators только
strict completedD, H4SMA только current closedH4/прошлые наблюдения.

19. Точные24 имён/order/2×2degree2/raw-dvраздельность. A modecash↔rotate —
ровноодин заранее названный neighbour-axis. Missingneighbor не удаляется,
UNKNOWN K не0; весь family только если8реальных dv+rawcompleted.

20. Частичные отказы: A8complete,B8blocked,C8complete⇒24attempts/16rows,
A/C старыйдопуск, BUNKNOWN/NONE. Status без собственного neededness proof
не принимается. Неизвестная ошибка после5started⇒failed/noappend/nochoice,
5попыток вcensus; при allblocked реальные rows0, не24нулевых кривых.

21. Стабильный численный оператор общий для всех48: сначала source-native
n1/n2 без cm/лага, затем delta=n2−n1, weighted=alpha*delta, s=n1+weighted
тремя отдельными float64 операциями. alpha0/1 возвращают копиюendpoint.
Для одинаковых positive native n=17/3 иalpha1/3/2/3 итогexact n;
неправильное развёрнутое выражение обязано дать измеренный RED fixture.
После этого ровно один source cm/lag/fee. Это порядок арифметики ДО
публикации, а не новая доля, цель, tolerance, нормировка или вариант.
