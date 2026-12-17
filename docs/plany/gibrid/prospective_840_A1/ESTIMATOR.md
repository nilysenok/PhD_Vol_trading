# A1: фиксированный finite process estimator до данных

Один вариант, без grid. Native raw S01, 17 имён, DATED before-cut replay;
COMPLETE_AS_STORED key-domain — отдельный обязательный source-purpose gate.
Никаких final/test2019/OOS или новых внешних источников.

## Clock, quality, scale и возраст

Ключи (ticker,date) определяют ordinal независимо от measurement quality.
Все civil mornings 09:00 Europe/Moscow получают выпуск. Raw RV_s утром s
неизвестна; доступны только даты <s. В replay convention бар даты d доступен в time.max даты d по Москве,
как S01_DATE_PREFIX_SIMULATED_V1 own civil replay; до cut00 входит
ровно d<cut. Это не исторический ingestion timestamp.
Источник полностью хранит канонические ключи в [01.01.2014,cut); отсутствующий
ключ означает отсутствие AS_STORED observation, не отсутствие рыночной сессии.
Если такую scope/version/hash полноту нельзя подписать — STOP до fit.

q_k — physical RV ключа k. Valid = finite q>0, без IRAO 20.01.2015.
E_k=1{q_k > mean(q_(k-22)..q_(k-1))}, только при всех23 valid.
Age — число подряд одинаковых известных E, exact a=1..11 с cap11.
Группы g(a): 1,2,3–5,6–10,>=11. Известная смена даёт a=1; иначе a
насыщается в11. После unknown age восстанавливается по доказанной смене
либо11 известным одинаковым E. UNKNOWN state/pair не сжимает ordinal gaps.
Zero/invalid measurement не удаляет key и не создаёт фиктивный выход.

ell_i,cut — mean последних22 canonical RV до cut, только если все22 valid.
Все rewards данного fit — q_next/ell_i,cut; forecast умножается на ту же
ell. Ни future rolling scale, ни ell другого cut сюда не подставляются.
Разрешённый raw pair — соседние ключи k,k+1, оба состояния/age известны,
q_next valid и receipt(next)<cut. Pair после gap запрещён, даже если можно
найти более позднюю положительную RV. Все пары из [2014,cut), включая
созревшие cross-quarter raw transitions; это raw-process fitting, не LJ
teacherbank. Working assumption для complete-case pair estimation явна:
условный reward/kernel допускается переносить с valid pairs на ready queries.

Process-active: ell valid и n_i>=22 разрешённых pair; m_P>=9. Если нет —
весь kernel на блоке cold, C/H/S/K=L_J, head fit отсутствует. Для i вне
process-active kernel неизвестен, на query все головы L_J; private state
не заимствуется из другого имени. Наблюдения остаются в текущей M17.

## Одна pseudo-measure и три kernel

D_P — число разных next-key dates активных pairs; каждому pair имени i
вес w_i=D_P/(17*n_i). Так общий вес D_P*m_P/17, не17 независимых шоков
на дату. Count N и reward sum T суммируются с этими весами по e,g,e_next.
Pool по возрасту: N_ee'=sum_g N_ege', T_ee'=sum_g T_ege'.

κ=22. P_C(e,e')=(N_ee'+κ/2)/(sum_j N_ej+κ).
μ_C(e,e')=(T_ee'+κ/2)/(N_ee'+κ/2): prior normalized mean1.
P_A(e,g,e')=(N_ege'+κ*P_C(e,e'))/(sum_j N_egej+κ).
μ_A(e,g,e')=(T_ege'+κ*P_C(e,e')*μ_C(e,e'))
                 /(N_ege'+κ*P_C(e,e')).
То есть R_A=(T+κ*P_C*μ_C)/(N_row+κ), одна совместная pseudo-measure
на destination и reward; κ — общая row mass, неκ на каждый destination.
Это заранее выбранное hierarchical сглаживание; отсутствие counts
не называется identified age effect. Экспортировать все N/T и prior fractions.

22 состояния (e,a), детерминированное обновление age: stay→min(a+1,11),
flip→1. C использует P_C, μ_C; H — P_A, μ_C; S — P_A, μ_A. Для каждого
варианта R_ab=P_ab*μ(e,g,e_next). Все пути, reentry и capped tail включены.
P1=1 и R>=0; невозможные destinations нулевые. Kernels не зависят от h.

## Один presence bridge

Полная прошлaя civil key axis задана начиная01.01.2014. Для weekday w
T_w — число этих дат <cut, I_it — наличие canonical key, независимо q.
Требуется T_w>=22 для каждого weekday, иначе kernel cold у всех имён.
p_w=(sum_t mean_17 I_it +1/2)/(T_w+1): Jeffreys один pseudo-day.
π_iw=(sum_t I_it+22*p_w)/(T_w+22). Нет17-кратной precision у общего p_w.
Это weekday/hierarchical approximation, не известная истинная вероятность.
π, P, R и ell frozen на cut; внутри issued block только причинный state update.

На query s с известным last state p0, π=π_i,weekday(s):
B=(1-π)I+πP, μ_h=ell_i*p0*B*P^(h-1)*R*1, h=1,5,22.
Сегодняшний future PRESENT не выбирает offset. Future absent civil days
не расходуют ordinal шаги. Bridge предполагает, что conditional presence
не меняет ordinal kernel сверх прошлого state/calendar; это approximation.
При unknown current state/ell/kernel — все C/H/S/K=L_J, без floor/imputation.
Reward имеет физические единицы point RV; нет sum_h/survival normalization.

## Cuts и historical versions

Ровно own-LJ dev schedule: quarterly2015 до года перед endpoint, затем
один outer block2016 либо2018. P/R/ell/π fit только на receipt<cut;
внутри outer год frozen parameters и обновление observed states.
Каждый civil/native kernel quote хранится append-only с cut/source/state/
parameter hash. Для последующего head training старый quote НЕ пересчитывать
новым kernel. Epoch/duration support и source provenance экспортируются.
Native query axis/labels/masks сохраняются отдельно от all-civil issues.
