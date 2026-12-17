# A: конечная задача оценивания до numerical card

Дополнение заменяет НЕОГРАНИЧЕННУЮ joint ML в A_DESIGN одной proper penalized
MAP-задачей. Observation law, clock и matched dynamic-diagonal control те же.
Новых данных/HP-значений, fit или кода здесь нет. Positive valid-RV/domain и09.06.2014 coverage initialization уточнены
опубликованным source/code audit в A_DESIGN; новых raw-decode нет.

## Один objective и один открытый parameter domain

На каждом разрешённом fit cut один раз вычислить c_i — среднее доступных
квалифицированных log RV имени. Это past-only location reference, не новая
целевая переменная. Для source units r→a_i r получаем c_i→c_i+log a_i.
Лог-разности, covariance и все penalized координаты поэтому инвариантны.

Полный фиксированный вектор θ содержит:
- a_i=α_i−c_i и нагрузки λ_i;
- κ_g,κ_i с φ=tanh κ;
- χ_i с q_i=exp χ_i; q_g=1−φ_g² (stationary Var z=1);
- нижнетреугольные координаты L: L_ii=exp ℓ_i, off-diagonal L_ij∈R;
  R=LL′. Все эти координаты вещественные и без fitted hard floors.

Для ОДНОГО символического τ∈(0,∞), фиксируемого до numerical card,
J(θ)=−log p_θ(все допустимые past daily RV по receipt)+||θ||²/(2τ²).
Это Gaussian proper regularizer в dimensionless log-координатах. c_i —
empirical reference из того же прошлого: не утверждается независимый от
данных prior/новая Bayesian coverage guarantee. τ не выбирается по2016/2018;
никакой сетки τ или разных штрафов для удачных состояний сейчас нет.

Joint likelihood использует каждый raw RV один раз и полную masked
innovation covariance ВНУТРИ данной версии/likelihood pass. При новом fit
terminal posterior пересчитывается по прошлому под новым θ_hat; это не
повторный measurement update старого operational state. Прежние issued
forecasts остаются неизменными. Внутри версии новый receipt учитывается
один раз, а не три раза за h и не два раза за части correlated batch. Для null-control те же координаты nuisance, R,
rows, likelihood, τ и source clock; λ=0, κ_g=0, общий state не наблюдаем.
При вложении control в full J совпадают буквально. Константы нормировки
prior разных размерностей не сравниваются как evidence/Bayes factor.

## Почему конечный MAP существует без storm новых floors

При конечном θ имеем |φ|<1, положительные q_i и R≻0; stationary prior,
все конечные prediction/update и J определены. Для наблюдённого поднабора
J_d innovation covariance S_d≽R[J_d,J_d]. По Cauchy–Binet
 det R[J_d,J_d]≥Π_(i∈J_d)L_ii²=exp(2Σ_(i∈J_d)ℓ_i).
Квадратичная часть Gaussian negative loglikelihood неотрицательна, поэтому
loglikelihood≤C−Σ_i N_iℓ_i, где N_i — конечное число прошлых наблюдений.
Значит J≥||θ||²/(2τ²)+Σ_i N_iℓ_i−C→∞ при ||θ||→∞.
Непрерывный coercive J достигает конечного минимума на R^p. Это argument
о корректности задачи, НЕ заявление, что локальный solver находит global MAP.

Используется ОДИН θ_hat MAP, не интеграл по posterior параметров.
P_s — uncertainty STATE условно на θ_hat. Proper prior на log-variance сам
по себе не гарантирует конечность E_parameter exp(variance); такого обещания
и такого posterior-variance premium здесь нет. Это граница с архитектурой E.

Для любого конечного результата stable A даёт bounded V_n и conditional
lognormal means M_i(t); при proper clock Σ_t q_i,h(t)=1 ожидаемый point
forecast конечен и положителен. Остаточная target-tail вероятность может
умножаться на аналитический sup_t M_i(t) для numerical tail bound; нельзя
перенормировать усечённый clock. Вычислительная overflow на пробном θ —
отказ шага в вычислении J, не введение нового научного cap.

## Эквивалентные latent representations и честный сертификат

Общая sign-gauge λ→−λ симметрична и для likelihood, и для penalty;
для сохранения выбирается детерминированная sign-конвенция. Масштаб z уже
фиксирован. При λ=0 κ_g=0 выбирается prior mode; лишнее состояние удаляется.
Полный objective задан в ОДНОЙ фиксированной parameterization: он может
предпочесть представителя observational equivalence class, но это не
доказательство истинной allocation measurement/state variance.

После fit canonical quotient удаляет iid u при φ_i=0 с переносом q_i в R_ii
и α_i←α_i+q_i/2, либо iid общий factor в R/α. Этот report/filter reduction
сохраняет весь observable law и F_i,h; исходные θ/J остаются для проверки.
Нельзя применить тот же формальный перенос к ненулевому φ: future law уже
другой. Нулевая curvature ненужной latent gauge сама не scientific STOP.

Сертификат — конечные θ/J/observed innovation matrices, original-coordinate
MAP gradient и честная локальная stationary/minimum диагностика, плюс
independent prediction replay. Не требовать недоступного global ML/MAP
certificate и не выдавать малый gradient за global optimum. Numeric tolerances
и deterministic solver фиксируются до actual fit, без подбора по результату.

## Одно воспроизводимое past-only начало, не поиск по validation

Сначала получить diagonal-control local MAP из prior-mode start; это один
нужный baseline solve. Для full использовать ту же nuisance-часть и ОДНО
spectral начало common factor из past log-RV cross-lag, не набор regime seeds.
Точная deterministic construction для последующей pure реализации:
 v_i,d=M_i,d(log r_i,d−c_i), где M — доступная positive-observation mask;
ноль здесь только в INITIALIZATION MATRIX, не RV/likelihood imputation.
C_1 — средняя v_d v_(d−1)′ по квалифицированной прошлой civil оси;
M=sym(C_1)−diag(sym(C_1)). Взять eigenvalue ρ максимального |ρ| и её
unit eigenvector b: при равном |ρ| выбрать больший ρ, внутри eigenspace
проекцию первого непустого canonical basis vector с положительным знаком;
λ_start=√|ρ| b, κ_g,start=ρ/(1+tr C_0), C_0=mean(v_d v_d′).
Если C_1 не определена либо M=0, common start нулевой; никакой выдуманной variation нет.

Одна full local optimization сравнивается только с embedded diagonal point
по ТОМУ ЖЕ past J; сохраняется меньший J, при точной ничьей — diagonal point.
Embedded λ=0 point может быть stationary SADDLE в full model. Curvature
сообщается честно; best-found past J не называется local/global certificate.
Это не future score/выбор лучшего периода; global optimum не обещается.
Если full остаётся null, диагностируется отсутствие полученной динамической
добавки, а не производится новый restart после просмотра outer quality.
Так максимум два model solves на cut обслужат сразу все h, а не51 головы.

Matched diagonal/full эмиссии одинаковы, поэтому lognormal mean-misspec
остаётся общим falsifier из A_DESIGN. MEM не добавляется вторым кандидатом.
После независимой математической критики достаточно минимального pure
prototype objective/filter/pointmean/null-embedding/tail bound; actual fit
до source boundary и numerical card не запускается.

Математический synthetic-only ACK: [STRATEGY_REDTEAM](STRATEGY_REDTEAM.md), раздел A_ESTIMATION.
