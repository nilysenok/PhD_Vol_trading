# A: точечная проверка семантической новизны до реализации

**В указанном ближайшем пуле не найден прежний алгоритм, совмещающий все
четыре свойства A:** joint temporal likelihood17 RV; совместную оценку
persistent common/private dynamics и measurement covariance; causal joint
receipt update каждой RV один раз; прогноз всех h из этого же закона.
Но raw RV, фильтрация, межименное заимствование и один process на несколько
h уже встречались. Их по отдельности новыми называть нельзя. Это targeted
source-code audit, не доказательство отсутствия аналога во всех851 кругах.
Массивы, targets, закрытые метрики и результаты новых fit не читались.

## Ближайшие процедуры: что именно решается

Пути ниже относительно `models_v2/gl3v/gibrid/`; номера относятся к текущему
исходнику. Просмотрены функции и их producer chains, не только названия.

| Круг/код | Фактическая математическая задача | Отличие от A |
|---|---|---|
| 527 `transfer527.py:10–26,68–87` | Per(name,h) ordinary response slope: Σz(1−r exp(−γz))+22(γ−m)=0; m берётся у peers/other horizons | Jointness — перенос priors между supervised задачами, не observation likelihood |
| 543 `krug543_545.py:36–52,77–118` | Ridge slope по r=Y/base; episode weights; pooled target-date response r/mean(r) | Общий scale/профиль зрелых response, отдельные h; нет latent transition |
| 544 `shrink544.py:15–49,97–132` | Recipient-excluded donor priors, complete horizon donor paths, mean normalization; затем centered γ | Перенос slope/maturity information, не propagation одного posterior |
| 562 `transfer562.py:43–90,112–121`; `schur562.py:10–62` | Positive-response transform z=(r−1)/(r+1), w=(1+r)/2; (X′WX+22I)β=X′Wz+22m e; Schur устраняет nuisance | Schur — алгебра исключения коэффициентов и leave-recipient-out prior, не Kalman process likelihood |
| 581 `joint581.py:41–65,72–105,127–160` | Joint θ по(name,h), objective Σ[a exp(−dθ)+w dθ]+11θ′Pθ; geometry/penalty связывает horizon/name slopes | Совместный response optimum с кривизной по log h, не17-dimensional observation law |
| 764 `queue764.py:62–79,83–135` | Моменты A=Σx(1−Y/XP)/den, B=Σx²/den;22t=K(A−Bt), K=(I3+11′)⊗(I17+11′) | Joint transfer по51 cells, не stochastic time transition; same-RV identity не заменяет3 разных labels |
| 796 `queue796.py:27–49,52–107,110–129` | Exact joint log-QLIKE slopes: Σ[ρ exp(−Xβ)+Xβ]+penalty; shared slope penalty меняется controls | Полноценный совместный response fit, но нет joint innovation density/state filtering |

У796 producer подтверждает response identity: `screen796.py:69–86`
хранит отдельную history поh, append содержит y/xp и matured v. У581
`assemble:129–144` сначала агрегирует зрелые rows в task/cell sums, затем
решает joint θ. Термин «joint» здесь математически содержателен, но относится
к параметрам response, а не к последовательной плотности наблюдений RV.
`queue764b.py` повторяет тот же moments/pooled fit контракт; это не скрытый
второй latent-state estimator.

## Два существенных предшественника, которые нельзя замолчать

**527 уже наследует raw dependence и horizon propagation.**
`memory517.py:11–20` добавляет h0 daily RV, `dependence:37–69` оценивает
личные log-correlations с pooled center/jackknife reliability.
`parameters:72–92` содержит β5=d_h0^(h+1), а также отдельные horizon
β22 и shrunk β63. Поэтому «вместо всех response heads впервые распространим
однодневную динамику» неверно как абсолютная история. Это propagation
моментной личной зависимости и последующая horizon calibration, а не joint ML
временного закона17 имён с общим фильтруемым состоянием.

**COMMON729 уже имеет raw state filtering и cross-name Schur update.**
`screen729.py:60–69` загружает exactSHA archived `early_592/params.csv`;
`queue728.replay:33–35,64–79` использует его qP/vP, запускает прежний
личный `state592.update`, а не переоценивает общий17-name temporal law.
`state592.py:6–8,33–54` задаёт PHI=exp(−.2), подбирает nonnegative
variogram components через NNLS и pooling; `filter_block:113–149` строит
past prefixes и обрабатывает каждое личное RV последовательно.
`forecast:98–105` уже даёт exp(l+ll/2+p(z+lz)+p²(zz−v)/2), p=PHI^(h+1).
Здесь уже есть Jensen/posterior variance и одна state law дляh1/5/22.
Это не новая черта A.

У729 common λ не обучается joint temporal likelihood: `loading:24–36`
выводит λ из determinant прежнего prior covariance с ограничением E.
`shared:39–51` строит donor same-date precision и Schur covariance:
S=V+E,n=S−λ²,τ=n/S,H=Σdonors λ²/n,P=H/(1+τH).
`effects:70–77` выдаёт b_k x−b_k²P/2,
b_k=λ(c_k−C/S), c_k∈{1,PHI^(h+1),0}. Сегодняшний observed law
сохраняется, меняется связь общей инновации с будущим. `prices:81–89`
накладывает этот tilt на single/XP. Внешний общий Schur tilt не записывается
обратно в replay history следующего дня: `queue728.replay` вызывает только
прежний личный `old.update`. Поэтому это не persistent cross-name posterior
filter с совместно обученным common transition. При этом называть729
«просто ridge» тоже было бы неправдой: это настоящий probabilistic tilt.

## Что A действительно добавляет в этом сравнении

[A_DESIGN](A_DESIGN.md) задаёт civil-time x=(z,u1,…,u17), A diagonal,
H_i=(λ_i,unit_i), Q diagonal, unrestricted constant PD measurement R.
log r=α+Hx−diag(R)/2+ε. Одна сумма joint innovation log densities по
поступившим past daily batches обучает θ=(α,A,H,Q,R); это неΣ51 response
loss и не NNLS четырёх variogram lag. Обновлённые cross-name posterior
mean/covariance переносятся на следующий день, включая partial same-date
conditional Gaussian update. Затем всеh используют этот posterior и
одни θ, с Jensen uncertainty и отдельно объявленным random-key clock.

Проверяемое новое различие — persistent common state против nested λ=0
при ТОМ ЖЕ unrestricted R, личных dynamics, past rows/receipt и ML objective.
Control сохраняет instantaneous cross-name measurement denoising; это
не no-sharing модель. Новизна — новое ограничение observable temporal law,
не новое имя Kalman и не обещание полезности/экономической идентификации.
Границы white-state equivalence, stationary gauge, clock ignorability,
positive/zero domain и nonconvex ML остаются реальными вопросами дизайна.

## Почему raw daily measure — не обход прежнего purge

Raw-process past<cut уже разрешался отдельно в840:
`a1_process840.fit:22–43` берёт canonical daily keys<cut, weekday presence
и mark transitions; current/future keys запрещены. Его process geometry
не обучалась на current horizon Y. Одновременно `a1_head_io840.py:37–43`
строго требует train_v22<cut для selected supervised teacher responses;
`options_problem841.prepare:17–22` сохраняет то же joint maturity правило.
Это два разных estimands и clock contracts, а не разрешение переносить
незрелую Y_h в head. A может регистрировать иной process likelihood на
уже зрелых наблюдённых daily marks, но не заявлять новизну самим снятием
v22 purge и не получать автоматически новый source/model-read допуск.

**Итог:** A отличается от проверенных ближайших процедур содержательно
при реализации именно joint learned temporal law с persistent common posterior
и matched full-R diagonal control. Если реализация сведётся к fixed XP prior
плюс одному Schur tilt, pooled correlations или51 ridge slopes, это повтор
соответствующих729/517/581/764/796, а не заявленный A. До red-team/root решения
новый numerical core/fixtures/fit не создавались.
