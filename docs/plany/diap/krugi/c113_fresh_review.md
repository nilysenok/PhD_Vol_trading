# C113 fresh semantic review — NO_GO к FINAL draft

Область: только определения. Design282lines SHA
4e05e592cdf123a8602bf6d98ed1967dad1d13e8f3e4d3bc76d0d44a6ec9e50c.
Проверены полный background task/design и полные FINAL110/111;
новых чтений цен/counts/labels/R/V/source-fit/кода/отчётов нет.
Review не утверждает восстановленную R-слепоту: reviewer ранее
делал другие разрешённые листья; их результаты здесь не использованы.
Чужой дизайн не менялся. Автор исправляет собственный текст.

Итог: направление содержательно допустимо, но четыре обязательных
уточнения B1–B4 пока открыты. NO_GO даже к FINAL draft до правки.
Никакого разрешения implementation/count/fit/R/V этот review не даёт.
G1/G4 закрыты2/4; G2/G3 OPEN из-за указанных недоопределённостей.

## Что формально согласовано

1. Есть три разные проверяемые гипотезы одной transport-семьи:
H1 meanRETURN background→native; H2 добавляет nominal W/A law;
H3 оценивает native interaction через partial pooling. Это не три
значенияlambda и не три доказанные economic premia. Повторы110M2/
111R названы; отсутствие синонимов во всей истории не доказано.

2. Новый support — физический (ticker,date) внутри каждой стратегии,
не heads/clockrows/oversampled native IDs. Один pre-day clock,
missing/v0 без replacement, unit weight1, global rawN>=1000.
S5/S6 не объединены ради minimum. Calendar upper не гарантирует
usable/effective N. Fixed deterministic rotation не случайная выборка.

3. BG и native используют ОДНУ B0 holding/accounting функцию,
но каждый label имеет СВОИ T/entry/exit/whole financial dates.
Иная T не разрешает alias payoff. Fee/RF/DPS/carry/exposure/GLOBALK,
next-own-open/same-day/<18/div/v0/cap/rightmark сохраняют110.
Native train rows не добавляются к BG N. Допустим exact alias лишь
совпавших T/entry/exit/facts, без удвоения physical support.

4. z_native(T) known-prefix и равен FIRST source110 на текущем баре,
до model/current guards; не HAS_NATIVE всей даты/будущее событие.
У actual admitted native z=1. EARLY burned quota не становится z1.
A14/Vbar20/Wstd отдельно от common A20/Q0, undefined не label0,
defined corrupt=>ERROR, source/guards не выбираются по future fill.

5. Global/c/cz exact sums и global/c joint counts дают корректный
иерархический estimator при N>=1000,lambda>0. Для empty c prior=m0,
empty c1 mean=mc; A0 сохраняет mass и ratio(0,0)=0. Это один
pooled bundle с малочисленными подгруппами, не отдельный native-only
head с ослабленным minimum. Не требую нового n_c1>=1000 gate.
Нужны прежние moment conservation/typed integer/fraction guards.

6. Jan1/single-clean-cold-Jul1 clock, purge до validation/count,
ERROR не cold, snapshots immutable, actual2014flat согласованы111.
Cold всех science/matched=>NO_ENTRY. Ни turnover, ни W/A здесь не
forecast sigma. Main I/P/ST/17weights/цели/primary и secondary gates
не заменяются loss-диагностикой. Survivors-only lambda50/200,
constant/B0/null не reserve winners и не корреляционный waiver.

## B1 — transport loss не является точной спецификацией

Место: design§7,строки192–199. «Y-squared loss m_c/m_c1» не
фиксирует единицу: m хранит ticks, Y — financial RETURN. Нужно
выбрать ДО labels либо decoded forecast против исходного whole Y,
либо ticks против ticks и явно назвать шкалу; baseline m0 в той же
шкале. Простое численное сравнение m с Y разных единиц недопустимо.

«H2ratio loss» вообще не задаёт функцию. Требуется явная формула
loss(Rc,ratio(W_native,A_native)), тот же zeroA convention и
same-snapshot globalratio baseline. Для mean ratio естественный
пример — squared ratio error, но решение фиксирует автор, не review.

Не задана aggregation: равный вес каждому unique native paper или
macro mean17; обработка пустого ticker/block, undefined и rightmark;
что значит improvement/equality/unsupported при JanCOLD. Это меняет
диагностический вывод о переносе. Нужна одна заранее фиксированная
формула/маска/знак сравнения, без нового primary gate/оптимизации.

CHECK закрытия: из текста можно однозначно получить loss и verdict
для n_eval=0, equality, empty ticker, Ytick/raw-Y и ratio0 cases.

## B2 — shifted null: train permutation есть, inference нет

Место: design§7,строки203–209. Не определено, чем предсказывает
shifted model на actual native T: исходным current(c,z=1), своим
past shifted input или иным mapping. Первые варианты дают разные
null books. Нужно явно отделить permutation только train tuples
от будущего causal inference и сохранить original IDs/targets/weights.

При empty ticker selectedlength=0 операция17modlength не определена;
при length1/17/... mapping может быть identity. Нужны branch n_i=0,
фиксированная direction/index map и per-ticker no-power, а не
молчаливое удаление тикера/сменаlag/другойsupport. Полный null
не обязательно no-power из-за одной identity-группы: scope раскрыть.

CHECK закрытия: inference mapping и cases0/1/17/18 трактуются без
новых данных/догадок; N/target IDs не изменяются; future eval labels
не участвуют в train permutation; lag не подбирается.

## B3 — budget/trigger transport diagnostics не закрыт

Место: design§8,строки214–239. 8central+12survivor books дают
20financial callbacks/26books. Затем объявлены «до2 counted native
diagnostics ВСЕГО» и role-owned caches, но не сказано:
-2 на роль или BOTH; кто считает teacher независимо;
-включены ли эти2 в20 или это отдельные callback records;
-transport labels/loss запускаются только при survivor стратегии,
всегда в первой волне или по отдельному trigger;
-предсчётный START/разрешение reuse/read labels и отсутствие pre-run.

Если2дополнительных diagnostics на роль, верх callback records
становится22, financial books остаются26 (это аналитика бюджета,
НЕ measured attempts). Можно выбрать иной конечный ledger, но его
нельзя оставлять двусмысленным. Для всех28/84/112bundle bounds
надо явно указать role scope и что включено/исключено, в том числе
secondparts: frozen Jan2018/2019 reuse или иной заранее учтённый fit.

CHECK закрытия: один ledger central/survivor/control/transport/null/
secondparts/neighbour scope; every owner START before work; никакого
неучтённого native teacher, shared scientific labels между ролями
или непредъявленного extra fit. Primary gates не расширяются.

## B4 — ordinal оставляет выбор teacher population реализации

Место: design§2,строки39–44. ordinal(d) без origin/точной календарной
конвенции может означать Gregorian date.toordinal или epoch-day;
constant offset меняет kmodK и фактическую BG T/target/population.
Это нужно зафиксировать ДО count, не выбирать после просмотра.

Достаточно конкретного proleptic-Gregorian определения/known anchor
и Moscow signal-date из110; fixed ASC ticker i0..16 immutable.
K41/36 и существующие endpoints не надо менять.

CHECK закрытия: две реализации получают один слот/ID по одной дате/
тикеру, не читая bars/nativeevent/праздники/будущую доступность.

## C1 — H3 контрпример/идентификация: уточнить интерпретацию

Строки157–161 сравнивают current firstevent с already-burned quota.
Второй случай не actual native entry, поэтому это не контрпример
разных actual решений H1/H3. Формальное различие определяется
TRAIN cz moments при фиксированном actual z=1:

m_c1−m_c=(S_c1−n_c1*m_c)/(n_c1+100).

При n_c1=0 или нулевом числителе predictions совпадают. Предложение:
показать prospective moment counterexample с тем же mc и разным
native subgroup mean, не добавляя rows/heads. Это не дополнительный
minimum/gate. Отдельно раскрывать доступность interaction по нужным
native cells и совпадение H3/H1 predictions/curves.

H3 vs m0 loss проверяет generic transport, но не increment сверхH1.
Уже заявленный mechanism-off=H1 даёт естественное сравнение; нужно
не назвать interaction подтверждённым только из H3/m0 improvement,
особенно empty-c1. Это оговорка атрибуции, не новая финансовая льгота.

## C2 — малые contractual clarifications для FINAL

Явно наследовать selected order(signal_time,ticker,BGID) из111 и
canonical typed c/z/physical IDs; суммы exact коммутативны, но selected
ID publication/null mapping/provenance должны быть однозначны.
Два transport blocks2018–21/2019–21 перекрываются: это не две
независимые репликации/CI. Без заранее заданной inference процедуры
их improvement остаётся описательной диагностикой, не доказанной
премией/primary P improvement. Не предлагаю расширять framework.

## Минимальный путь и четыре прохода

После закрытия B1–B4 достаточно одного BG clock/source adapter,
одного whole B0 teacher, exact49RETURN/17joint bundle, трёх
admission predicates и существующих native/B0 execution/book/IO
границ. H3 здесь B0 holding, не volume-clock M3 из110. Shared
qualified codecs/ETL/facts только раскрыто; own fit/teacher/executor/
book независимы. Никакой universal platform/новой модели риска.

1. Прочитаны весь task/design и complete110/111; карта3hypotheses.
2. Expert pass: physical support/ownT/accounting/z/точные priors.
3. Counterexamples: loss units/empty eval/null0/currentz/budget/epoch;
   source-only, без labels/counts/моделей/стратегий.
4. Clean reread: B1–B4 действительно меняют executable contract;
   C1/C2 не превращены в новые posthoc gates. Ничего не исправлено
   в чужом дизайне и ни один blocker не снят ради скорости.

До авторской правки и отдельного повторного review: NO_GO.
После него возможен только GO к FINAL card drafting; реализация,
support count, fit/R/V потребуют отдельных прежних разрешений.
