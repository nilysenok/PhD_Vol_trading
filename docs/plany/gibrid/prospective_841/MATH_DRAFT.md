# 841 / К844: один paired-SPX level/shape класс для root review

Это один предложенный численный дизайн, ещё НЕ frozen numerical card и НЕ
разрешение на inputs/fit. Source validation уже разобрала2516 CLOSE cells;
общие результаты840(A1)0/6 уже объявлены root до этой записи. Новых source
quotes, российскихY, joint model inputs, fit или новых quality здесь не
читалось. Выбор ниже мотивирован размерностью/вложенностью, не потерями840.
Никакой agecap/prior/sign A1 не меняется. Freeze только после root review.

## Уникальный предмет и source

SOURCE570 уже предлагал two-tenor spread дляVSTOXX; RVI524/597/598/608,
VIX level и sparseVVIX836 — прямые предшественники. Новизна ограничена
новой separately admitted daily canonical SPX30d/3m paired информацией
сверх matched nonlinear VIXlevel/calendar, не новой curve/ridge/shape theory.
Это не physical MOEX forward variance и не forecast даты будущего события.

Только новый source_cboe_dated_close_api после отдельного model-source grant:
CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1, frozenVIX/VIX3M CLOSE snapshots,
origins2014–18. D=s−2; latest PRESENT row отдельно для каждого series,
standing[D−21,D] (21day difference/22civil dates). Latest bad row не
заменяется старойpositive; unequal observation dates→unknownpair. Partial
prefix сохраняется; нет фиктивной dailyvintage age или firstprint/SLA claim.
SPAN21 наследуется НОВЫМ API, а не unbounded validator states.py. Canonical
EOD may revise, ALFREDFAIL не исправлен. Никаких2019+/новыхHTTP/закрытыхпанелей.

## Одна мера и четыре недублирующих calendar columns

Paired-known исторические строки — ровно native835 train library: oldjoint
v1/v5/v22 maturity, originalquarterpurge/path masks, Y_h/L_J_h и source pair
на исходном origin. ВсеA/L/S используют ОДНИ строки/имена/weights/centers.
Private Z_i — именно3KGE train_z/query_z из engineering-qualified/frozen
835 lineage, не predictor admission, неA1intercept/private source slopes.
Это currentcut geometry по past-mature rawfeatures (queue821.design), не
ложный claim старых issuedZ. Rawfeatures причинные наorigin; normalizers
fit толькоpastcut иобщиеA/L/S. DenominatorL_J_h — истинный as-issued
warmquarter h-specific quote, никогда currentcut refit старогоforecast.

Active n_i>=22 mature paired/pathvalid rows, >=22 разных observation dates,
>=11 разных EXACT рациональных Fraction(Decimal(VIX3M))/Fraction(Decimal(VIX)); m>=9. Distinctdates
не считаются17раз или за каждыйh. 22/11 — fixed support convention, не
теорема необходимой/достаточной независимой информации. Context-rounded
Decimal division/float tolerance для distinctratio запрещены. Inactive
β_i=0, его trainingY не читаем.
D — union ACTIVE origins; w_i=D/(17*n_i); n_i=0 не делим. Для common
geometry a_s=sum_i w_si, не17 independent market events.

Один c_s=(age_cutoff/21, elapsed/(5*365.25), sin(2πelapsed/365.25),
cos(2πelapsed/365.25)); age_cutoff=D−d, elapsed=s−01.01.2014 civil days.
Age_origin не добавлять: это exact age_cutoff+2. Snapshot version — не
varying vintage age. МетодflagOct2014 не добавлять: native teachers2015+
делают его constant; историческую методологию новым документом не выдумывать.

ell=log(VIX), r=log(VIX3M)−log(VIX), изexactpositive API Decimal через
Decimal40 ln и явную float64 projection; bad arithmetic→technicalSTOP.
На ОДНОМ ownpast a_s center x=ell−m_ell,u=r−m_r,C=c−m_c. Те же frozen
centers на query. Никакого нормирования текущим/будущим source mean.

## Fixed finite level control и penalty

K=2 interior knots — weightedleft quantiles1/3,2/3; boundaries ownpast min/max
centeredx. Четыре knots обязаны различаться. B=(x,n1,n2) — natural cubic
ровно по prospective_840/FINITE_PROPOSAL.md, linear tails, centeredP=B−m_B.
Интеракции rowmajor C⊗P,15 sourcelevel columns q=(theta,eta_row1..4).

A: b=Z_i β_i+α+γ_c'C.
L: b=A+theta'P+vec(eta)'vec(C⊗P).
S: b=L+γ_r*u.
K: fittedS, queryТОЛЬКОu=0; не refit и не causal source effect.
Никаких privateCBOE slopes, structuralκ или альтернативныхquote transforms.
РазмерыA=3m+5,L=3m+20,S=3m+21 (max56/71/72).

lambda=11, один fixed scale для ridge иroughness:
Penalty=11[(sum||β_i||²)/17+α²+||γ_c||²+||q||²+[γ_r²]]
       +11*q'(G⊗J_B)q,
G=E_a[(1,C)(1,C)']; J_B=integral B''(x)B''(x)^T dx. J_B PSD; точная
piecewise-quadratic integration — twoGauss nodes/interval, не HP. Lambda11
прежний ordinary scale; K2 даёт ДВЕ нелинейные координаты (K1 уже nonlinear),
а не сеть/переборknots. Train ordinary sumw[rho exp(−b)+b]+Penalty,
rho=Y_h/L_J_h. Все coefficients penalized. Minima nested при q=0/γ_r=0,
но rawtraining loss/heldout gain не следуют из nestedpenalized minima.

Нормативный objective — ORIGINAL unwhitened design и dense penalty:
Hpen private22/17, shared22, qblock22*(I+G⊗J_B), γ_r22 (half convention).
Whitening R'R=I+G⊗J_B — только numerical preconditioner/direction; rounded
Cholesky/XqR^-1 не объявляются exact другим objective. Accumulate original
J и FULL original gradient напрямую Decimal40 на decoded originalcoeffs;
gradient_inf<=1e-11 всех freecoords обязателен. Если transformed solve его
не даёт — polish ORIGINAL J, не ослаблятьtolerance. Freeze originaldesign,
G/J_B/densepenalty/coefficients/preconditioner/residual/certificate. Positive
ridge — strictconvexity, не статистическаяидентификация. Все smallfloat
matrix-vector products fsum/explicit einsum optimizeFalse, без warningmute.
Послеfit толькоissue cap±0.5; clippedtrainingJ не объявляетсяconvex.

## Один support/fallback контракт до inputs

ОДИН active rule выше (counts+updates+ratio). Егоfailure снижаетm, не
создаёт отдельнойbranch. Cold m<9: всеA/L/S/K=L_J, fit нет. Noncold
structural failure (tied primaryknots, full levelblockrank илиshaperank): fitA only,
L=S=K=A bitwise, fittedL/Sfalse, potentialfalse. Не менятьK/column set.
Invalid scale/matrix/SVD/Cholesky/arithmetic→technicalSTOP, не A_ONLY.
Query unknown pair/path илиactive privateZunknown→общийL_Jfallback. Inactive
privateβ0: commonhead приsame commonready, без0*NaN. Всеcurrentrows вM17.

Rank на canonicalUNWHITENED weighted design: X_A,Xq,u. Для Lblock требовать
rank15 residualsqrtW*Xq againstX_A; затемrank1 u againstX_L. Один fixed
absolute tau=1e-12*sigma_max(full original augmented design) на nuisance
truncation иresidual каждого этапа. Projector включает ВСЕ privateZ3, даже
еслиXA deficient; XA rank диагностический. Не scale малогоroundoff residual.
Target-free querypotential: одни>=9ACTIVE имён, уКАЖДОГО>=22 запросов
с joint common/private-ready И|u|>1e-12; все declared structuralranks pass.
Сначала все54potential иglobal6/6 (3/4full,9/12T,outer). Еслиglobalfail —
STOP всейпробы доЛЮБОГОheadfit/quality. Послеglobalpass localcutstructural
failure даёт A_ONLY. Queryshortage толькоqualification, не runtimepolicy.
Actual postcap S/L иS/K distinctions по|logratio|>1e-12, те жеgates.

Private/query readiness ровноR1 838: commonready=pairknown&raw22pathvalid&
positiveLJ_h; active требуетlegacyqueryvalid иfiniteZ3. Неподдержанныеимена
сcurrentownpath могут получатьcommonhead, но не засчитываютсяACTIVEbreadth.
НикакихY/Bwarmup, source/knots/weights по будущим outcomes илиH152retrain.

## Фальсификация и фиксированная диагностика

Reject fixedconditionalclass еслиS не проходит прежние strictquality, все
strongcontrols включаяA/L/K иновые frozenC/H/S/K840. Не отвергать всеoptions
по этому результату. Source update/rank не доказывают conditionalinformation.
S/L — refit, S/K — samefit; uncapped difference γ_r*u, issued exactclipdiff.
Один common logshift доcap не объявлятьstock-specific information.

DiagnosticH — тот жеlevel-only класс с5interior quantilesj/6, содержащими
основные1/3,2/3. Projection coefficients H on FULLX_L обучаются только
на ownpastX/sameweights, безY; residualquery=Hquery−X_Lquery*coef. Moment
с(1−Y/f_L_issued) наheldout зрелых labels толькоdiagnostic, не новыйfit,
не nominalp инеadmissiongate. Cap/calibrationdrift тоже может дать moment,
это не unique proof nonlinearlevel misspecification. Tiedrichknots→
diagnosticUNAVAILABLE, не Kdrop.
Linear gain/convexcost, profile/scale, names/dates/targetepisodes показывать
полностью; rareinsurance допускает концентрацию, но не bypassquality gates.
