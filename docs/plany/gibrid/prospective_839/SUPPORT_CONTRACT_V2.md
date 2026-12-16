# 839 V2: единый rank/support/fallback контракт до данных

Math-only уточнение по независимой предкритике. Ни одной новой
исторической матрицы, ответа, model fit или quality839/838 не читалось.
Ни нижеописанный replay, ни карточка ещё не допущены. Это одна политика,
не выбор между STOP/fallback вариантами по результатам.

## Неизменные входы и C

Все training rows, A, n_i, D, w_i, source-known/missing, z/c/q, query masks
и origin/h порядок ровно838 R1. Обязательна прежняя **joint maturity**:
личные s<v1<v5<v22<cut; v22<cut у всех трёх native ответов. Раздельная
текущая h-опора L_J_h, никакой h1-broadcast и никакой более широкой
покомпонентной maturity вместо joint. Имена/строки не удаляются ради rank.

C — **точно прежний V838**, с его original support, solver, coefficients,
cap, fallback и immutable output hashes. Rank839 никогда не меняет C.
При будущем input CHECK потребуется numeric/bitwise C=V838 на всех
54 key, а не только совпадение формулы training loss. C не переобучается
на отфильтрованных по rank839 строках; archived C — comparator, не S-input.
Чистая синтетика проверяет literal common design/penalty, не historical parity.

Query common-ready/private-ready и inactive common-only — ровно838 R1.
Inactive a/kappa/delta0; active unknown KGE даёт всем C/I/S/K=L_J.
Private centers/design вычислять только на gathered ACTIVE строках.
Inactive private terms отсутствуют; 0*NaN вместо этого не допускается.
Provider NA/unknown не заменять предыдущим finite; использовать ровно
last admitted Friday/D+2 state и его c-age, без daily backfill/new max-age.
NO_COLLECTION и нарушение source contract — технический STOP всей пробы.

## Один rank оператор

Используются только features и прежние signed validity masks, не rho
и не текущие Y. Сначала weighted B_I=sqrt(W)X_I, B_D=sqrt(W)X_D.

    s_ref = sigma_max(concat[B_I,B_D]); tau=1e-12*s_ref.
    U_ret = left singular vectors B_I with sigma>tau.
    R = B_D-U_ret(U_ret'B_D).
    rank_R = count(sigma(R)>tau); required=2(m-1).

Тот же **абсолютный** tau применяется к nuisance/augmented/residual rank.
Никакой относительной к sigma_max(R) переоценки. При noncold s_ref должен
быть positive finite; NaN/Inf/SVD error — технический STOP. Полный спектр,
s_ref/tau и все три rank фиксируются. tau не меняется по полученным spectra.
При q=2c[:2]-1 private source columns дублируют private calendar; roundoff
остатка может иметь ложный полный rank относительно самого себя.
Fixed original scale обязан дать rank0; pure counterexample это проверяет.

## Один block контракт

| Состояние key | C | I | S/K | Source support |
|---|---|---|---|---|
| m<9 | V838=L_J | L_J | L_J | false |
| m>=9, valid rank failure | unchanged V838 | matched I fit | **оба I**, delta0, S-fit не выполняется | false |
| m>=9, rank pass | unchanged V838 | matched I fit | S fit; K private-query freeze того же S | candidate |

S/K=I означает точное равенство **после той же cap/query маски**, включая
common-only inactive; I coefficients встраиваются с Theta0. Это заданное
constrained fallback, **не** утверждение, что I минимизирует unrestricted
J_S при rank deficiency. В последнем случае дубли могут ослаблять ridge.
В manifest такого key fitted_S=false, parameter_source=I, certificate=I_ONLY;
сертификат I хранится отдельно, нулевой Theta не объявляется сертификатом S.
Запрещено удалять source coordinate/имя, выбирать иной A, basis или penalty.

## Два global gate, одна полная оценочная мера

1. До любых новых I/S fit по всем54 key сохранить potential=(m>=9 и rankpass).
   Для каждого branch/h необходимо >=3/4 внутренних кварталов full
   либо>=9/12 T2019 и potential внешнего года. Все6 branch/h обязательны.
   Если хотя бы один не проходит — **вся839 проба STOP до новых fit и
   quality**, остаётся только support metadata. Старый C не изменяется.
2. Только при global potential PASS выполнять таблицу block-контракта.
   На rank-pass key нужны >=9 одних и тех же ACTIVE+private-ready имён:
   у каждого >=22 eligible known query и **раздельно** >=22 фактических
   capped различий S/I и S/K по |logratio|>1e-12. Не пересечение дат;
   common-only имена не заменяют breadth. Rank-failure key support=false,
   даже если его I меняет forecast относительно C. Все C/I/S/K сохраняются.
3. После fit/issue эти support flags снова обязаны пройти3/4 или9/12,
   внешний год и6/6. Иначе STOP **до quality**, с сохранением fit/выдач.
   При PASS quality использует полную исходную M17 по всем17/всем query,
   включая cold/rank-fallback кварталы. Никакой оценки только rank-pass subset.

## Полный фиксированный quality набор

S сравнивается со всеми XP,T0,C_J,L_J,D,R,F835,V837,N838,A838,K838,
C=V838,I839,K839. Архивные имена означают точные прежние immutable ряды,
не refit на новом rank subset. Каждый QLIKE gain >1e-12; >=9 одинаковых
имён лучше всех этих сравнений по прежним M17-вкладам; RMSE/MAE не хуже
XP и L_J. Прежний joint quarterly/external criterion всех6 пар сохраняется.
На rank-failure S=I, поэтому такой квартал не может стать quality win.
C/I и S/I — refit comparisons, K — functional query contrast, ни один не causal.

Ни новый support, ни будущий ранний PASS не открывает final/OOS и не
снимает pending composition gate. Исторический input phase возможен
только после независимого принятия V2, root freeze и отдельной карточки.
