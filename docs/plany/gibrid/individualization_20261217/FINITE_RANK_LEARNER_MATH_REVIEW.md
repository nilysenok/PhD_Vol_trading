# Finite-rank V2: независимый математический review

Только текст/алгебра; actual source/Y, fit, quality и численные результаты
не читались. V1 сохранён; V2 — другой заранее объявленный класс, не exact
ускорение Gaussian/Laplace draft. Ранее выданные ACK не подменяют этот review.

## Существенные замечания к V1 и решение V2

1. При α=0, peer κ=0 peer-gradient исчезает. Own κ=1 означает, что own
   α-gradient может быть ненулевым; общей теоремы stationary anchor нет.
   Но при own residual1 и полезном peer-only residual2 существует реальная
   слепая точка нулевого старта. Positive intercept α0=1 и interior simplex
   κ=uniform в V2 убирают именно этот algebraic gate, не все local minima.
2. Mean loss+O(1) prior сохраняет постоянную относительную регуляризацию
   при увеличении числа labels. Это законный, но потенциально чрезмерно
   сжимающий выбор, не ошибка арифметики. V2 ЯВНО выбирает (Σloss+P)/n:
   proper working P неизменен, mean-scale strength=P/n. После quality нельзя
   менять его масштаб ради нужного результата. M17 включает penalties/n.
3. Cumulative n_k вместе с δ>0 механически гасил S/n при длинной истории.
   Один выбранный C=decayed eligible count устраняет этот эффект. При
   constant responses c и intercept basis Ay0=c при любой длине bank.
   Это не тот же estimator: без новых receipts stale donor сохраняет mass.
   Ограничение признано, дополнительный stale discount здесь не вводится.

Новая нормировка per-task не означает равных group masses: одна κ-group
может содержать больше непустых canonical donors. Simplex κ фиксирует
коэффициенты групп, не causal shares/массовые доли. Масштабная α×κ gauge
устранена simplex convention, прочие nonidentifiabilities могут остаться.

## Exact streaming и derivative

Eligibility=max(receipt stamp,I09(target+1)) реализует target<origin и
known≤issue при receipt-before-query tie convention. Нельзя age считать
от receipt: поздняя вставка использует d−target. φ/readiness заморожены
на issue, независимы от trial θ; empty RMS UNKNOWN, known0 только из
непустой past context history. Ineligible issued φ не восстанавливается
будущим scaler. Query fallback H152 сохраняет исходные evaluation rows;
cold μ1 loss — константа, а не повод незаметно менять выборку.

Lazy update Snew=e^(−δΔ/T)Sold и
Dnew=e^(−δΔ/T)(Dold−ΔSold/T) точен. Вставка имеет тот же exp age и
его δ-derivative. Для A=S/C производная
A'=D_S/C−A·C'/C обязательна; cumulative counts нужны только support.
C>0 означает математически непустой bank; underflow не равен no-data.
Поэтому code должен сохранять эту distinction, а не молча сбрасывать slot.

Пример late receipt: старый target0/ratio2, новый target3/ratio4,
receipt нового известен лишь LATE5. До него Ay0=2. После включения
Ay0=(2e^(−5δ)+4e^(−2δ))/(e^(−5δ)+e^(−2δ)); при δ0 это3,
его derivative=1.5. Lazy и literal formula обязаны дать эти значения.
Новые count/readiness события определяются metadata/stamps, не величиной Y.
Per(j,k,m) состояния обязательны; четыре pooled group sums не заменяют
переменные denominator каждого canonical donor. При trial δ replay новый.

## Положительность, старт и сертификат

μ остаётся convex combination {1,r_q}; PSD/bounded positive basis даёт
неотрицательные веса. Kernel не сохраняет RBF locality и не экстраполирует
за mature residual extrema. OWN_ERROR может выйти за expert hull, но
не создаёт новую информацию или независимое свидетельство против H152.

Конкретная проверка старта V2: один own donor r1 и peer donor r2,
α=e0, κ=(1/4,…), b0=1 дают μ=7/6. При teacher r_b=2 направление
κpeer+=ε,κown−=ε имеет dμ/dε=2/3 и dloss/dε=−20/49;
P-gradient в canonical κ равен0. Значит этот peer-only case сразу имеет
полезное направление. Это пример, не гарантия всех datasets/семейств.

При непустом finite teacher set, positive ratios и fixed issued basis
loss bounded below, P coercive по α/δ, κ-simplex compact: минимум
существует. Proper density — working regularization, не независимая
sampling likelihood повторных labels. Exact zeros/boundaries требуют
projected KKT с simplex multiplier; gradient∞ всех свободных raw coords
не подходит. KKT не доказывает local/global minimum или оптимальность51.

## Следующий ограниченный шаг

Math ACK V2 для ОДНОГО invented-only prototype: literal pairwise sums vs
lazy stats, delayed activation/readiness/count changes, quotient gradients,
simplex KKT, canonical peer-only case и constant-flow invariance.
Никаких grid/новой family/actual fit или численного model admission.
O(51 Ntotal M) относится к одному replay всех задач, не полному optimizer
budget; cohorts/iterations/cuts ещё надо учитывать. Frozen DYN не меняется.

Reviewed `FINITE_RANK_LEARNER_DESIGN.md` SHA256 `a8d551db4dd157aa7c4e030ea7ce1b33ac7cef41c514c5c3aa78e364e5c80635`.

Reviewed `FINITE_RANK_LEARNER_V2.md` SHA256 `af0fdc27954633d16f7d9f55168f653116c6bad5122e7d3eba8b532cc90cf49f`.
