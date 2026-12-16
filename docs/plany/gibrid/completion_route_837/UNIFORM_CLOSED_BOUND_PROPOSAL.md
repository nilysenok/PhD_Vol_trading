# Math-only: проверка гибрида при отсутствии ранних рядов опор

Предложение для отдельной критики §7/§18 Г-006. Не действующая карточка,
не разрешение final и не изменение HYBRID_COMPATIBILITY_PENDING.
Новых данных, прогнозов, метрик или source admission нет. Нынешний
838 не квалифицирован; приведённая конструкция не устраняет его провал.

## Одна процедура с закрытыми источниками

Пусть F>0 — собственный причинный auxiliary прогноз той же Y_h;
H,L,X>0 — текущие forecasts трёх закрытых исходных компонент,
доказанно доступные утром, без переобучения. Определить

    a = (log H + log L + log X)/3,
    b = clip(lambda*(a-log F), -delta, delta),
    G = F*exp(b).

0<lambda<1 фиксируется до данных. До cap это log-pool с весом
1−lambda собственного F и lambda/3 каждой закрытой компоненты;
при lambda=1/2 это 1/2 и 1/6. Конечная delta>0
должна фиксироваться однажды по prior, без grid или выбора по losses.
delta=0 запрещена для доказательства роли опор: она даёт own-only.
Если нет хоть одной обязательной опоры, допустимость fallback F должна
быть заранее согласована. Ранний отсутствующий ряд не заполняется
будущим или proxy forecast; отсутствие остаётся явно обозначенным.

## Uniform certificate вместо выдуманного раннего ряда

Для любого значения закрытых forecasts, независимо от их зависимости
между собой или с F, |b|<=delta. Функция

    ell(b) = (y/F)*exp(-b)+log F+b-log y-1

выпукла по b. Поэтому для каждого y>0

    L(y,G) <= max(L(y,F*exp(-delta)), L(y,F*exp(delta))).

Это upper bound одновременно для ВСЕХ возможных положительных
closed inputs. Он не утверждает наличие их ранних исторических rows
и не публикуется как фактический прогноз G. Максимумы суммируются
с исходными M17 весами без изменения target masks.

Для MAE и squared error максимум на forecast-интервале также достигается
на концах, поскольку эти функции выпуклы по forecast. RMSE bound нужно
для dev-протокола сначала получить по каждому имени как
sqrt(mean(max(endpoint errors²))), затем усреднить по 17 именам.

Точно, на исходной positive target mask инструмента i положить
f_-=F exp(-delta), f_+=F exp(delta), n_i — прежнее число targets:

    U_Q(i) = mean_i max(L(y,f_-), L(y,f_+));
    U_A(i) = mean_i max(|y-f_-|, |y-f_+|);
    U_R(i) = sqrt(mean_i max((y-f_-)², (y-f_+)²)).

В dev-протоколе U_Q/U_A/U_R агрегируются как mean по 17, не sqrt
pooled MSE. Фактические per-name и dev-M17 метрики G не выше
соответствующих U. Финальная пакетная таблица использует другую
агрегацию RMSE/MAE: pooled rows и масштаб 10^4. Для неё отдельные bounds:

    U_R_final = 10^4 sqrt(sum_i sum_t max((y-f_-)²,(y-f_+)²) / sum_i n_i);
    U_A_final = 10^4 sum_i sum_t max(|y-f_-|,|y-f_+|) / sum_i n_i.

Dev mean-name RMSE не является upper bound для pooled RMSE. Ни один
из этих bounds пока не вычислен на исторических данных. Можно требовать
U_Q(i) ниже каждого известного native comparator для одних и тех же
>=9 имён; это гарантирует их loss-breadth без closed rows.

Возможный ранний gate: требовать, чтобы этот WORST-CASE upper bound,
а не один F, прошёл ВСЕ прежние QLIKE/RMSE/MAE/name/quarter/outer
сравнения. Это строго сильнее условия для фактической неизвестной
композиции. Верхняя оценка может не пройти даже при хорошем F;
её failure нельзя лечить уменьшением delta после outcomes.

## Forecast breadth: один closed stream для всех controls

Зафиксировать одни и те же H/L/X на issuer/origin/h для candidate и
каждого control и одинаковые lambda/delta/availability rules. Для
u=log F, a=mean log closed обозначим

    T_a(u)=u+clip(lambda*(a-u), -delta, delta).

Это непрерывная монотонная piecewise-linear функция: производная
равна 1 вне cap-интервала и 1−lambda внутри. Поэтому для любых u,v,a

    (1−lambda)*|u-v| <= |T_a(u)-T_a(v)| <= |u-v|,
    sign(T_a(u)-T_a(v)) = sign(u-v).

При общей source-unavailable маске fallback T(u)=u имеет slope 1
и сохраняет границы. Не использовать aux-dependent availability или
разные closed streams: тогда proof не действует. Сам clip может быть
active у одного control и inactive у другого — интегральная оценка
производных это уже учитывает. При lambda=1 plateau уничтожает lower
bound; при delta=0 источник закрытых моделей вообще игнорируется.

Для protocol tolerance epsilon достаточно заранее усилить auxiliary
action test до |log(F_candidate/F_control)|>epsilon/(1−lambda).
Тот же запрос имеет hybrid difference>epsilon для любого closed input.
Counts 22, private-active breadth 9, кварталы 3/4 либо 9/12 и outer
сохраняются. Нельзя подбирать lambda или delta по близости к epsilon.

Это forecast-separation proof, НЕ loss-ordering theorem. Монотонный
log transform сам по себе не сохраняет QLIKE/RMSE/MAE ранжирование.

## Если controls тоже являются hybrid политиками

U(candidate)<actual loss(native control) доказывает сравнение с native
control, но не автоматически с T_a(control). Для последнего нужен
uniform contrast certificate при одном a. Простой консервативный
достаточный вариант: U(candidate)<L(control), где

    L_Q(control)=mean min_{|b|<=delta} L(y,F_control exp(b)),
    b_opt=clip(log(y/F_control), -delta, delta).

Это oracle LOWER BOUND для контроля, не доступный прогноз. Для MAE/MSE
нижняя ошибка — расстояние y до [F_control exp(-delta),
F_control exp(delta)]. Для dev RMSE сначала агрегируется по имени,
затем mean по 17; для final RMSE — pooled squares, sqrt и масштаб
10^4, для final MAE — pooled absolute errors и масштаб 10^4. Нельзя
смешивать эти разные меры. Не называть lower bounds реальными forecasts
или использовать b_opt в выдаче.

Точный QLIKE contrast тоже выводится без numeric closed rows. На оси a
только четыре breakpoints u_j±delta/lambda для двух auxiliary inputs.
На сегменте log G_j=A_j a+B_j, A_j∈{0,lambda}. Max loss difference
лежит на endpoints; когда candidate capped/control uncapped — также
в точке G_control=y внутри сегмента, где contrast concave. При обоих
uncapped contrast монотонен по exp(-lambda*a); при candidate uncapped/
control capped он convex. Constant tails включаются. Это finite exact
sup по общей a; его суммирование с M17 весами даёт uniform upper bound.
Такой алгоритм здесь не реализован; surrogate metrics не вычислялись.

Нельзя uniformly доказать строгое превосходство над произвольной
НЕИЗВЕСТНОЙ closed компонентой как benchmark: она могла бы равняться
y и иметь loss 0. Сертификат требует известных admitted comparators
либо отдельного coupled contrast для hybridized controls. Он не
заменяет фактическое final сравнение с оригинальными закрытыми рядами.

## Что это могло бы решить и чего не решает

Здесь нет переноса коэффициентов Y/L_J на Y/H152: F — абсолютный
прогноз, а закрытые forecasts входят непосредственно при выдаче.
Нет обучающихся параметров на отсутствующей closed истории.
Такой uniform bound мог бы дать честную альтернативу невозможной
подстановке ранних closed forecasts при квалификации одной политики.

Однако принятие сертификата вместо фактического раннего ряда требует
отдельного независимого scope review: §18 просит проверять честные
rows компонент; эту обязанность нельзя молча объявить выполненной.
Нужно проверить и экономический смысл «опор»: на clipped участках
их количественное влияние ограничено, что может не удовлетворить
исходному G001/G005, несмотря на реальное участие в функции.

Forward source/units/h/clock и существование original H/L/X всё равно
обязательны перед final. Если сами forward inputs причинно не доказаны,
bound не даёт разрешения их использовать. Native early qualification,
production replay, adapters, final source admission и один frozen final
выбор сохраняются. Никакой гарантии выполнения full/test2019 целей
из одного раннего certificate не следует. Номинальные p не исправляют
исследовательский отбор.

## Полный early pipeline или только head?

Неравенства покрывают последний head при ЗАДАННЫХ причинных F и
допустимых current closed streams. Они не проверяют генерацию F,
training/maturity/target/branch schedule, исходные источники, время
появления H/L/X, production state, selectors или final adapters.
Нельзя сделать будущую/недопущенную опору допустимой одним bound.

F и его teacher/update bank должны быть независимы от неизвестных
closed inputs. Если после выдачи G используется для обновления F,
получится closed-dependent feedback: bound на фиксированный F-path
не квалифицирует весь новый stateful алгоритм. Нужен отдельный proof
или прежний независимый auxiliary producer/teacher bank.

Полный end-to-end early pipeline можно обсуждать лишь условно:
доказанный producer F + frozen head T + uniform certificate для всех
возможных допустимых closed inputs + отдельный forward source proof.
Если §18 требует actual historical closed row replay и не допускает
universal certificate, это остаётся лишь head proof; отсутствие rows
не снято. Это решает G001/Г006 scope review, не само неравенство.

U_Q>=actual L(F), поскольку b=0 внутри interval. Не прошедший прежние
сравнения F не может быть спасён upper envelope относительно тех же
native controls. Текущий 838 именно не квалифицирован. Даже будущие
raw 6/6 не означают envelope 6/6: нужны margin и усиленный action test.
delta остаётся символической; ни grid, ни surrogate scores/fit не было.

До независимого G001/Г006§18 review это только математический проект,
а не новый исполнитель, сформированный hybrid или снятый gate.
