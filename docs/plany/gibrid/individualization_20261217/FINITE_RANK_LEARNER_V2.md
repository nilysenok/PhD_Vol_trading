# Finite-rank learner V2: начало обучения и working prior

Prospective amendment BEFORE CODE/actual source/model fitting. V1
`FINITE_RANK_LEARNER_DESIGN.md` SHA a8d551db4dd157aa7c4e030ea7ce1b33ac7cef41c514c5c3aa78e364e5c80635
сохранён. Issued positive basis, clocks и lazy replay наследуются; V2 ЯВНО меняет
normalizer, параметризацию и penalty, НЕ доказывает
эквивалентность прежнему estimation objective. Изменение вызвано статической критикой,
не новым просмотром качества. HP grid/actual fit отсутствуют.

## Реальное ограничение V1 и одно решение

При all α=0 derivative по peer κ равна0. Но κown=1 в V1: α-gradient собственного bank
может быть ненулевым, поэтому всеобщая stationary anchor не следует для любых данных.
Если own bank не содержит направления, а информация только у peers, нулевой старт
может не открыть полезное bilinear взаимодействие. Это optimization/representation
blind spot, не повод менять support threshold или считать оптимум найденным по KKT.

В V2 четыре κ≥0 удовлетворяют Σgκg=1, включая own group. Они задают group coefficients,
НЕ observed mass fractions: в группе несколько task donors с разной доступностью.
Не нормировать их по текущему числу непустых групп/доноров и не подменять отсутствие
истории нулевой меткой. Каждый canonical task-donor получает единичную DECAYED
mass через новый normalizer C_jk ниже, а не unit row mass. Большая группа может
иметь больше total mass; это ограничение
выбранного recipe, не доказанное оптимальное распределение или independence claim.

Kernel strength теперь задаёт α, а не произвольное общее масштабирование α×κ.
При κown>0 старые positive weights (1,κpeer) можно нормировать на их сумму и умножить
α на эту сумму без изменения μ; penalties под этим преобразованием НЕ сохраняются.
При κown=0 возможен pure-peer boundary. Другие nonidentifiabilities при равных basis/
donor responses остаются; κ не получают structural interpretation.

## Cumulative count не годится вместе с forgetting

В V1 normalizer1/n_k с cumulative count механически гасит action: при constant arrivals,
δ>0, φ0=1 decayed S0 ограничена, n_k→∞, значит μ→1 даже при постоянном r=c≠1.
Чтобы компенсировать это, α пришлось бы расти с history length. P/n_j не исправляет
сам estimator. Выбран ОДИН новый normalizer, не несколько кандидатов:

    C_jk(d)=Σq∈k eligible exp[−δj(d−t_q)/T]=S0_jk,0(d),
    A0_jkm=S0_jkm/C_jk,   Ay_jkm=Sy_jkm/C_jk,
    μ=(b0+Σm αjm φm(z_b) Σk:C>0 κj,g(k) Ay_jkm)
      /(b0+Σm αjm φm(z_b) Σk:C>0 κj,g(k) A0_jkm).

C и C'=D0_jk,0 используют прежние exact/lazy δ-statistics; для любого A=S/C
A'=D_S/C−(S/C)(C'/C). Не забывать этот derivative. C>0 означает математически
непустую eligible history; numeric underflow не равен пустой истории/no-data.
Causal cumulative n_k сохраняется ТОЛЬКО для support/uncertainty, не в kernel weights.
Теперь δ задаёт относительную recency ВНУТРИ donor task: без новых receipts общий decay
S и C сокращается, то есть stale donor не теряет mass автоматически. Это честное
ограничение выбранного класса; новый stale-discount не добавляется скрытым множителем.
При constant r=c и φ0=1 каждый Ay0=c независимо от bank length.

Readiness требует immutable known φ и compatible valid receipt. Пустая own-past context
history даёт RMS UNKNOWN, а не0: такой issued φ ineligible навсегда, без future backfill.
Known RMS0 возможен лишь при непустой известной past history с нулевым RMS; тогда
no-information arms0 — явная basis convention. Старые eval rows не удаляются: unknown
own action возвращает H152. В fitting loss эти cold μ=1 contributions постоянны;
исходные mature-target weights сохраняются, n_j(cut) не означает будущую inner count.

## Один заранее объявленный численный prototype choice

В ТЕХ ЖЕ dimensionless issued basis coordinates, без подбора по score:

- Anchor mass b0=1; age=(origin−target) в civil days, T=1 day.
- Canonical start α=e0=(1,0,…,0), δ=0, κ=u=(1/4,1/4,1/4,1/4).
- Тот же canonical point — mode working prior. New feature arms допускают exact0.
- Один P=½||α−e0||²+½δ²+½||κ−u||²+Σm>0 αm.
- Jj=[Σb mature original ordinary loss(r_b,μ_jb)+P]/n_j(cut).

Это численный выбор только предложенного bounded pure prototype, не model card,
не разрешение actual fit и не оптимальные HP. Если его принимать для scientific run,
он должен быть зафиксирован до такого run. Никаких альтернативных prior scales/starts
внутри grid нет. P задаёт один proper density на α≥0, δ≥0 и compact κ-simplex;
это working regularization по conditional score, не доказанная sampling likelihood.

Prior strength относительно mean loss убывает как1/n_j(cut), то есть objective эквивалентен
sum loss+P. n_j — ТЕКУЩЕЕ число допустимых mature teachers в outer fit, не число
наблюдений, якобы известное на старом inner issue. Оно не входит в старые μ/banks.
C_jk(inner origin) остаются отдельными causal denominators; cumulative n_k — support. Penalized M17
равен(1/17)ΣJj включая P/n_j, не M17 loss плюс unscaled priors.

Положительные α0 и interior κ на старте убирают algebraic all-zero peer discovery
trap: kernel и производные по κ/feature arms могут зависеть от данных с первой оценки.
Не гарантируются ненулевой градиент на любом dataset, полезный признак, global optimum,
положительный action или улучшение against H152. Если данные требуют anchor, fitted
α может законно стать0. L1 применяется только к new arms, НЕ к intercept: иначе при
unit L1 на α0 prior derivative в нуле могла бы снова взаимно уничтожиться.

## Сертификат и bounded следующий шаг

Closed-domain projected KKT: α,δ nonnegative, κ на simplex; subtraction of a common
Lagrange multiplier в κ-gradient необходимо. Unconstrained free-gradient∞ не сертификат
на active boundaries; zero KKT не доказательство local/global minimum. Prior proper и
coercive по unbounded coordinates; finite-bank loss bounded below сохраняет existence.
Объём history и cluster dependence всё ещё ограничивают uncertainty/перенос.

До кода нужен один independent math ACK этой V2. После него достаточно invented cases:
V1 peer-only zero trap; ненулевой signal derivative в V2 canonical start; simplex KKT;
P/n_j algebra с исходными weights; literal pairwise sums против lazy sufficient stats
при late activation/меняющихся C и n_k; constant-flow/c≠1 не гасится длиной bank. Новый optimizer/full51 run не следует автоматически.
No source/closed reads, counters, DYN changes или model/final admission.
