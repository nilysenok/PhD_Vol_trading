# Learned policy map: один минимальный past-only extension

Design-only до independent critique. Численные HP, solver, источниковый adapter и
actual fit не определяются здесь. Frozen DYN842 и accepted H152 не меняются.
Это reuse conditional kernel calibration/competence, а не новая теорема; новое
исследование — может ли task-wise выученная карта использовать DYN temporal input
сверх тех же доступных expert numbers. Given51 Policy из fake prototype этого не
доказывает и сама features/memory/family settings не учит.

## Один класс карты, разные параметры каждой задачи

Для j=(имя,h) на выдаче сохраняется dimensionless context χ: qualified текущие
log(F_a/H152), заранее объявленные state/risk summaries и их producer versions.
Без DYN log-ratio в χ нельзя говорить, что его новая информация условно изучена:
использовать число только как action endpoint недостаточно. Перечень координат,
единицы, causal transform и version compatibility фиксируются до quality. χ и его
scales — issued snapshots, независимые от trial θ; исторический DYN genuinely as-issued
к b, не реконструкция старой выдачи текущим fit cut или trial parameters.

Нужная координата неизвестна — соответствующее действие ineligible, не zero fill.
Сам H152 остаётся доступным anchor независимо от completeness own learner inputs.
Минимальный вариант учит на одном полном known-χ cohort; оценочные запросы сохраняются,
missing χ на query возвращает anchor. Расширять допустимые missing-pattern models
после наблюдения результатов нельзя. Для kernel distance использовать одну explicit
own-past scale по каждой координате: на inner origin b она строится только по прошлым
выдачам к b и сохраняется; query использует свою такую же causal scale. Constant
координата имеет заранее определённый no-information статус, а не малый floor.

Для каждой j fit θj=(a_j≥0, δj≥0, pj∈[1,2], κ_jg≥0):

    K_j(b,q) = exp[−δj age(b,q) − Σk a_jk |Δχ_k(b,q)|^pj].

Δχ использует scale origin b и одни producer units для обоих контекстов.
age=(origin_b−target_q)/T, где T — одна до данных объявленная calendar unit,
не learned window и не half-life из outer outcomes. Нулевой a исключает coordinate;
это действительный learned feature subset. pj задаёт continuum от Laplace до
squared-distance family, δ — learned memory, κ — learned pooling. Не перечисляются
декартовы grids kernels/features/windows и не выбирается одна настройка всем51.
При a_k=0 missing policy всё равно следует фиксированному cohort, не меняет её задним числом.

Donor groups заданы семантически и непересекаются: same task; same name/other h;
other name/same h; other name/other h. Нет будущего sector lookup. Own-task multiplier
равен1, остальные κ≥0. Все строки требуют H152-compatible anchor/mark/context versions,
branch и source eligibility. Перенос ratio между задачами — допущение, не экономическая
идентификация. Даже при collinear donor effects единственный forecast functional
может быть определён; κ не интерпретируются как уникальные structural contributions.

Пусть b0>0 — заранее объявленная anchor mass, r_q=Y_q/H152_q>0. Для обучающей
выдачи b используются только q с target_q<origin_b и receipt_q≤issue_b:

    μ_jb(θ) = [b0 + Σg κjg Σq∈g(b) K_j(b,q) r_q]
              / [b0 + Σg κjg Σq∈g(b) K_j(b,q)].

Это положительный ratio forecast. Каждый donor row имеет unit base mass до K,
не final-cut normalized n_j weight. μ лежит в convex hull {1,r_q}: OWN_ERROR
может выйти за current expert-quote hull, но не за mature residual-bank extrema.
Это ограничение interpolation, не evidence calibration при пустом bank.
Любые будущие изменения donor weights потребуют
явной inner-b causal formula; сейчас их нет. Крайний donor bank пуст — μ=1. Старые anchor и
expert numbers никогда не пересчитываются новым θ/версией; kernel вычисления над
снимками являются fitting operations, не заменой действительно issued архивов.
При одинаковом target у разных прошлых выдач исходные row weights сохраняются;
их нельзя объявить независимыми измерениями или произвольно схлопнуть в иной estimand.

## Точная цель и существование fitted map

На существующем fixed cut c брать только mature issued rows b той же задачи с
сохранённым source/quality/eval contract, target_b<c и receipt_b<cut00(c).
Внутренний reference bank g(b) обрезается по issue_b, а не только по cut c.
Минимизировать original per-task mean ordinary QLIKE, без arbitrary cluster reweight:

    J_j(θ) = (1/nj) Σb [r_b/μ_jb(θ) + log μ_jb(θ)]
             + λ1 Σk a_jk + λ2 ||(a_j,δj,κ_j)−θ0||²
             + λp (pj−p0)².

Символические λ1,λ2>0, λp≥0, θ0,p0 и b0 будут одними заранее выбранными
learning-map settings с одним общим canonical θ0, не ручными51 prior maps;
фактический θj различается между51 задачами. Это не численный
HP grid. Общая сумма51 per-task means эквивалентна independent fit θj; для
фиксированного h (1/17)Σj J_j, ВКЛЮЧАЯ penalties, даёт тот же task-wise оптимум.
M17 loss + Σj penalty — иная regularization в17 раз, здесь не используется.
Новые arbitrary target clusters не меняют goal weights. Dependence общих дат и
повторных horizons относится к uncertainty и оценке переноса whole procedure.

Для finite positive ratios каждый loss ограничен снизу 1+log r_b. μ непрерывна
на закрытом θ-domain; p compact, λ2>0 coercive по остальным координатам. Поэтому
минимум существует при конечном historical bank. Objective не выпукла и feature
sparsity не гарантирует уникальность/глобальное решение. Solver/local stationarity,
zero-distance derivative (x^p log x→0), deterministic starts/ties и numerical failure
будут фиксироваться до реализации/данных, а не выбраны по внешнему качеству.
Exact zero a/δ/κ требуют solver в closed domain: на lower bound right-gradient≥0,
во interior gradient=0; p endpoints имеют соответствующие KKT знаки. Softplus/log
parameterization не даёт exact zero; free-gradient certificate на active bound неверен.

Это retrospective FIT objective с inner causal reference banks: θ выбран после
наблюдения всех допустимых cut-past responses. Его minimum НЕ является unbiased
prequential performance estimate. Только фактически issued последующие forecasts
и исходные DEV проверки оценивают перенос. Ни target_b, ни поздние receipts не входят
в reference bank для собственной μ_jb; текущая/outer Y не читается при issue/refit.

## Issue, uncertainty и cold map

Fit карты выполняется только на уже установленных cut boundaries. Между cuts θ
заморожена; разрешены causal receipt updates reference bank и новый issue context.
Текущая μ_j служит E[Y/H152|χ] working estimate. Exact conditional mean при верном
классе делает сравнение forecast actions обычным expected QLIKE; отдельный learned
competence theorem не заявляется. Экспертная family выбирается существующим ray action
между доступными quotes плюс заранее объявленным OWN_ERROR=H152·μ_j. Разные tasks
могут получить разные features, p,δ,κ и разные action families, но optimum51 не доказан.

Положительный interval и uncertainty shrinking сохраняют conservative anchor policy
прототипа. Cluster proxy считается по physical target-date blocks, с dependence across
names/h; κ-fit не делает51 ряда независимыми. Это не nominal CI/p-value. Дополнительная
selection uncertainty от fitting θ не исчезает: whole procedure проверяется на DEV,
прошлое minimum J нельзя использовать как сертификат узкого interval.

Нет достаточной собственной issued H152-relative history либо fit/action numerical
failure — H152; H152 отсутствует — UNAVAILABLE. Cold нельзя заменить L_J или обучить
на full2018 как будто это T-val. OwnDEV может фиксировать только global learning-map
rule/units/regularizer до accepted period; перенос их на H152-relative law — отдельное
допущение. После старта accepted H152 feedback сначала пуст; map params адаптируются
только фиксированной процедурой по созревшим issued receipts. Нет ручного выбора
rules/settings по архиву2017+ или ещё не выпущенному DYN quality.

## Вычисления и минимальный fake proof до кода

Exact fitting evaluation O(Σj n_j N_j K) на existing cut, где N_j — все eligible
donors, включая peers; worst case O(Ntotal² K), НЕ Σj n_j² при полном pooling.
Cache geometry O(Σj n_j N_j); streaming уменьшает память, не эту временную стоимость.
Это bottleneck до production; fake prototype не доказывает приемлемый full-run budget.
Issue O(Npast K) без optimizer; старые contexts/version snapshots и receipt indices
кэшируются. Shared covariance/cluster bookkeeping не запускает новые51 raw models.

Нужны только invented-history проверки: две задачи учат разные coordinates/decay/pooling;
изменение future/late receipt не меняет прежний inner bank; μ_b не использует own target;
старые quotes неизменны; empty/new-H152 group остаётся cold; missing не превращается в0;
original mean weights сохраняются; p-distance при нуле конечна; λ2 даёт finite objective.
Никаких source reads или нового auth framework. После independent critique можно
выбрать один pure optimizer/API и выполнить эти проверки; actual допуск из этого не следует.
