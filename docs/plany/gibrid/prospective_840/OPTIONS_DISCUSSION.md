# Options-source: уровень и форма двух сроков

Статус: math-only обсуждение идеи2 [ROUTE](../research_route_840/ROUTE.md).
Ни dense/pilot quotes, ни новые forecasts/fit/metrics, ни качество839
не читались. [Предкритика](../review_840/OPTIONS_PRECRITIQUE.md): это не карточка/admission.
Frozen839 не меняется. Численные HP, окна, prior/cap/rank thresholds
не назначаются: сначала source admission и независимая предкритика.

## Что удостоверено методом, а что ещё неизвестно

Официальные сведения разобраны в [METHOD](../source_alfred_vix_pilot/METHOD.md)
и [METHOD_SUPPLEMENT](../source_alfred_vix_method/METHOD_SUPPLEMENT.md):
VIXCLS — daily close spot VIX30d; VXVCLS — constant3m того же SPX.
Это не VX futures/VVIX. ALFRED label Percent→Index не доказывает rescale.
Историческая совместимость определений требует отдельного допуска;
нынешний официальный HTML не равен historical receipt.

Первичные документы: [Cboe IC14-075](https://cdn.cboe.com/resources/regulation/circulars/general/IC-CBOE-2014-075.pdf)
и [SR-CBOE-2007-82](https://www.sec.gov/files/rules/sro/cboe/2007/34-56632.pdf).
Они описывают VIX30d/переход к Weeklys и VXV3m, не physical MOEX RV.
Historical method flag требует доказательства известности до origin.

Clock остаётся прежним ALFRED civil-day D+2: exact requested vintage D
допустим утром s лишь при Moscow-date(s)>=D+2. Это условная day-label
semantics, не точное время первой поставки. April case не меняет лаг.
NO_COLLECTION означает остановку источникового этапа, не provider NA.
Unknown/NA не заполнять последним найденным finite через дырку коллекции.

Форма требует синхронной пары: одна admitted vintage D, общий observation
day d, совместимые index definitions. Если последние разрешённые записи
двух рядов относятся к разным d либо одна отсутствует, paired shape
unknown. Не создавать искусственную пару из независимо последних finite.
Точное правило выбора записи из snapshot должен подписать source reviewer;
здесь не вводится скрытый перенос через пропуск. Возраст observation d и
vintage D сохраняется отдельно. D+2 может лишить short-lead свежести;
это ограничение канала, не повод подобрать clock по известному событию.

## Один quote contrast и точная смена единиц

Пусть v1,v2>0 — admissible quoted levels двух индексов. Один финальный
выбор ДО values: ell=log(v1), r=log(v2)-log(v1). Предыдущий tau=tanh(r)
отвергнут как альтернативный nonlinear predictive class, не оставлен
вторым кандидатом. Log features не требуют выдуманного перевода в RV.
Пара ell,r взаимно однозначна v1,v2, но не определяет physical mean.

На одном fit cut, ОДНИХ собственных past rows/weights L и S задать

    m_ell=sum(w*ell)/sum(w), m_r=sum(w*r)/sum(w);
    x=ell-m_ell, u=r-m_r.

Те же frozen m_ell,m_r применять к historical design и current query;
никакого отдельного query centering. При постоянных unit scales
v1'=a1*v1,v2'=a2*v2, a1,a2>0: ell'=ell+log(a1),
r'=r+log(a2/a1). Средние сдвигаются ровно на те же constants, поэтому
x'=x,u'=u. Design, penalty, optimizer и выдача буквально неизменны,
даже при penalized intercept. Доказательство не использует «intercept
поглотит». Требуются те же unit-invariant masks/weights и paired rows.
Time-varying rescale/definition changes этим не устраняются: source gate.

Только при ДОКАЗАННЫХ annualized IV units и maturity convention допустима
интерпретация W_j=T_j*v_j² и секущей (W2-W1)/(T2-T1). Не подставлять
90 дней вместо3 календарных месяцев/252 вместо календарного года.
Отрицательную разность не clip; до такого паспорта W не вычисляется.
W не является вторым feature/candidate и не определяет RV одной сессии.

Свободная модель v(T)²=L+Z*g_kappa(T),
g_kappa(T)=(1-exp(-kappa*T))/(kappa*T), отвергнута: для каждого допустимого
kappa две quotes обычно дают свою пару L,Z. Третья степень свободы не
идентифицирована; positivity может сузить множество, но не обеспечивает
единственность. Ни fitted kappa, ни мгновенная MOEX variance не выводятся.

## Один минимальный проверяемый класс

Цель Y_i,h(s) — RV ОДНОЙ личной сессии через h переходов после s,
h∈{1,5,22}; не average/sum следующих h сессий. Actual будущий v_i,h
не feature. Native parent F_i,h=L_J_h известен утром; обучающий ответ
rho_i,h=Y_i,h/F_i,h берётся только из собственного зрелого causal origin.
Joint maturity и source/as-of masks исходного протокола не расширяются.
Никакой Y/B warmup и обратной подстановки future targets в term feature.

Фиксировать одну nested ordinary модель на каждый исходный h:

    A: b_i = beta_i' z_i + alpha + gamma_c' c;
    N_K = A + theta' B_K(x) + eta' [c tensor B_K(x)];
    L: b_i = N_K;
    S: b_i = N_K + gamma_r*u;
    issued f_i = F_i*exp(clip(b_i, -B, B)).

z_i — прежние известные local KGE координаты, одинаковые во всех головах;
c — фиксированный age/calendar basis, содержащий observation/vintage ages
и доказуемую календарную часть сроков из паспортов, тот же в A/L/S.
Смену опционных subseries не выдавать за чистую term информацию без
этого matched контроля. B_K — один natural-cubic spline level basis
с предзаданными linear tails; constant column отделена от alpha, nuisance
coding без exact duplicates. K/knots-rule пока символические, фиксируются
до quotes/Y; значения knots затем только own-past common L/S rows/weights.
При нехватке уникальных уровней не уменьшать K ради допуска. В S один
shared slope gamma_r на h, без личных option slopes/free structural kappa.

Все головы оцениваются на ОДНИХ зрелых строках/active именах, с одинаковыми
native denominators, fixed17 мерой D/(17*n_i), nuisance design, centering
и penalty одного заранее фиксируемого класса. Ordinary objective:

    sum_active w_i [rho_i exp(-b_i)+b_i] + positive quadratic penalty.

Каждый коэффициент penalized; strictly convex optimum не означает data
identification. B, penalties/feature scaling, минимальная поддержка и
numerical tolerances остаются символическими до отдельного протокола.
Не выбирать их по quotes, 839 или прежним losses. Common centering выше
обязателен; penalty на всех одинаковых nuisance координатах L/S одинакова.

Primary contrast S/L проверяет term shape сверх того же level и nuisance.
S/A — joint level+shape; L/A — level; все также сравниваются с неизменным
F и исходным полным набором сильных опор. S/L включает refit общих/private
коэффициентов и не является причинным эффектом одного u. Common source
slope меняет общий log-scale; положительный результат не докажет личную
нагрузку или правильную дату реализации стресса. Это не повтор839 privateNF.
Сверх RVI можно заявлять добавку лишь при отдельном qualified RVI контроле
на тех же origin; если такой ряд отсутствует, это ограничение, не fake proxy.

На unknown paired input все A/L/S используют общий parent fallback;
оценка сохраняет все исходные17 имён и запросы. Поэтому A/L source-free
лишь условно на общем known mask: сама paired availability содержит
информацию о втором ряде. Сильный F остаётся полным coverage comparator.

## Допуск до fit и границы последующего описания

1. Source: точные headers/versions, разрешённые units/maturity, paired
   timestamps, provider NA отдельно от отсутствия коллекции; физическое
   удаление future revisions не меняет прежние состояния. Модельный
   допуск отдельно от успеха коллектора. Clock D+2 неизменен.
2. Prefit: все source states/ages и design рассчитываются без rho/Y.
   Для B_L=sqrt(W)X_L и B_u=sqrt(W)u проверить остаток после nuisance
   projection, используя единый scale исходного augmented design.
   Истинная новая колонка должна иметь ненулевую различимую residual
   variation; relative threshold от собственного roundoff остатка запрещён.
   При exact duplicate отсутствует source-shape эксперимент, не новый ridge.
3. Innovations: отдельно перечислить unique observation days, совместные
   изменения двух quotes, term-shape changes сверх level/age и повторные
   одинаковые states. Считать update-clusters, не17×h copies. Не выдавать
   исправление одной старой записи за новый наблюдавшийся market shock.
   Достаточность числа/разнообразия innovations выбирается до model values;
   один эпизод/три горизонта не дают устойчивой source qualification.
4. Claim ограничен добавкой v2 сверх finite N_K; не causal/all-nonlinear
   info. H calibration moment — последующая ДИАГНОСТИКА fixed class,
   не новый обязательный admission barrier/номинальный p или candidate:
   H — fixed richer level/calendar basis, детерминированное refinement
   того же prior knot rule. H_perp residualized against N_K только по
   past X, без Y; на heldout зрелых строках score=sum(w*H_perp*(1-Y/f_L)).
   Это calibration moment выданного f_L, не gradient clipped training J.
   Не fit H-head, не перебирать K и не менять L/S по score. Его отклонение
   от0 может отражать cap/calibration drift; близость к0 не доказывает
   информацию сверх sigma(level,age,history). На зависимых данных нового
   nominal p/serial test здесь нет; original quality/support gates неизменны.
5. Только затем исходная последовательность: freeze/precontrol,
   независимый source/design/rank replay, fit+все forecasts, независимая
   numerical сверка, прежние private breadth/quarter/outer gates и все6,
   затем quality. Никакого subset только удачных states/эпизодов/h.

## Повторы и границы новизны

[S14-M](../g006/sources/S14_CARD.md) фиксирует VIXCLS в К29/К32 и отдельный
поиск VX futures. [SOURCE570](../g006/knowledge/SOURCE570_PRE.md) уже предложил
двухсрочную option variance/forward spread сверх level для VSTOXX: новая
формула term shape здесь НЕ заявляется. [К598](../kartochki/K601_krug598.md)
уже разделял implied массу/расположение и цену ложных повышений, но из
RVI уровня не получал наблюдаемой кривой. RVI524/597/608 и S24/VVIX836
также предшественники option/local-transfer family. Ordinary/ridge/common
slopes — известные инструменты, не самостоятельная новизна.

Потенциальное отличие — actual daily as-of пара двух сроков одного SPX,
не один RVI/VIX уровень или sparse VVIX. Source570 — проект другого
рынка, не predictive результат этого канала. До source admission и
exact dupcheck карты нет абсолютной новизны/регистрации нового trial.

## Информационный потенциал и цена ложной страховки

Канал — глобальная persistence/transient risk и стоимость защиты через
ликвидность/риск РФ; связь/знак/lead не известны. US IV включает premia,
не physical MOEX mean. Две quotes не определяют дату реализации риска.

Если расширение информации меняет true conditional mean Y, QLIKE Bayes
risk может снизиться; вариация u этого не гарантирует. Для фиксированного
S/L log action b и rho=Y/L выигрыш равен
(rho-1)b-rho(expm1(-b)+b). Второй член — общий convex cost, не произвольная
разбивка на curve/level parts. При повышении f→cf, c>1, expected gain
равен E[Y/f|I]*(1-1/c)-log c. Частые ложные повышения могут стоить больше,
чем редкий верный рост. Удаление лучших1/5 дней описывает концентрацию,
но само по себе не опровергает страхование редкого риска.

Фальсификация: нет доказанной пары/innovation — STOP до fit; u повторяет
level/calendar — нет идентифицированного shape теста; при достаточной
поддержке S не превосходит matched L/F/сильные controls на полном исходном
протоколе — отклонение ЭТОГО conditional класса. Не объявлять весь options
source бесполезным, но не продолжать grid того же механизма по виденным Y.
Возможный gain неизвестен; никакой lower bound на достижимость целевых
QLIKE по этим двум quotes сейчас не вычислен. HYBRID_COMPATIBILITY_PENDING
и отдельная финальная квалификация Г001–Г006 сохраняются.
