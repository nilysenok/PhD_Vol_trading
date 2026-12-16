# 839: личный отклик на weekly NF сверх общего отклика

Версия2, 17.12.2026. **Math-only проект для предкритики**, не карточка/алгоритм
к исполнению. Исторические model values, native ответы, fit и качество838
не читались. Ни active/support rank, ни прогнозы на истории не считались.
Один предмет: добавляет ли личный source slope прогнозную способность
сверх общего NF, личной калибровки и matched личного c3 отклика?

## Мотивация и dupcheck

У838 на строках с одинаковым query mask до cap:

    b_V,i - b_K,i = gamma_q' (q - q0).

Это общий log-scale. Само положительное V/K сравнение не демонстрирует
личную source реакцию. Это тождество, не вывод из качества838.

| Предшественник | Уже присутствует | Что здесь действительно проверяется |
|---|---|---|
| JOINT796_PRE §§1–3 | Ordinary Y/XP, личные slopes и штраф близости к общему | Ordinary/hierarchical penalty не новое семейство; новая NF информация и restriction shared vs private |
| POOL655_PRE/CHECK | Общие/личные моменты, shrink, общий вес даты | Pooling/22 не новизна; не считать17имён независимыми датами |
| BORROW794, К797 | Общий центр и личное право отказа | Здесь нет foreign-gradient/refusal оператора |
| ALTERNATIVE810_CHECK, «Алгебра и предел новизны» | К625 уже личные FX slopes и перенос между именами | Source×name и transfer не новизна839; FX опыт не повторяется |
| FX621_PRE, «Близкие механизмы» | К578–584: общие и личные реакции на внешние рынки | Новый admitted NF не делает саму идею личной внешней нагрузки новой |
| PROFILES600_PRE, пункты6–8/15 | Пробелы персональных descriptive profiles не равны отсутствию прошлых опытов | Не выдавать незаполненную профильную нагрузку за доказательство новизны |
| К839/836 §§9–14 | VVIX, warm2014 Y/B nuisance и native ordinary, в том числе **личный direct Q source** | Личные source slopes уже исследовались; другой source/выборка, здесь нет nuisance Y/B переноса |
| 838 R1 | Новый weekly NFCI/ANFCI, shared gamma и личный KGE | Один заранее описанный следующий тест heterogeneity, не резервный выбор по838loss |

Ортонормальный basis, centering и новый номер не создают новую информацию.
Raw t_i=gamma_q+delta_i/2 переписывает source head как hierarchical личные
slopes. При unweighted mean active tbar=gamma_q, source-часть штрафа равна
11||tbar||²+(44/17)sum_i||t_i-tbar||². Это прямой родственник JOINT.
Новизна ограничена новым source и проверяемым ограничением отклика.

## Один proposed predictor

Native библиотека/maturity/source/h-contract и KGE z3 — те же causal
объекты, что838, на **том же** текущем cut. Никакой warm2014 nuisance.
A по заранее известной зрелой истории каждого отдельного h:
n_i>=22, четыре Friday vintage,
три pair q; m=|A|>=9. Inactive β_i=a_i=kappa_i=delta_i=0. Их known query получают
общий head, как838; все17 остаются в оценке. Current common-ready и
private-ready разделены как R1; unknown active KGE даёт всем fallbackL_J.

q=(tanh NFCI,tanh ANFCI), c3 и source-only q0 К840 без новых преобразований.
mu_i — среднее q, nu_i — среднее c по собственным mature training rows
после всех исходных масок. Оба fixed до query; одинаковый внутриименной
вес даёт обычные mean. Private calendar v_it=c_t−nu_i имеет c3 К840;
на разрешённой early истории каждая c лежит в[0,1], поэтому |v_it|<=1.
Future elapsed/extrapolation этим не разрешается.

    b_it = z_it'beta_i + alpha + c_t'gamma_c + q_t'gamma_q
           + a_i + kappa_i'(c_t-nu_i) + delta_i'(q_t-mu_i)/2.
    sum_ACTIVE a_i=0; sum_ACTIVE kappa_i=0; sum_ACTIVE delta_i=0.
    (Ограничения по каждой из3 calendar /2 source координат.)
    F_it = L_J_it * exp(clip(b_it,-0.5,0.5)).

Делитель2 сохраняет |(q-mu_i)/2|<=1, то есть ту же bounded unit scale,
что private KGE; не fitted variance нормировка. Centering зануляет mean
private interaction по каждой **учебной** личной мере. Это регуляризуемая
параметризация, не доказательство независимости откликов или source identity.
При различных календарях mu_i различаются; средний по активным private
вклад может содержать константу -mean_i delta_i'mu_i/2, несмотря на sumdelta0.

## Basis, мера и convex цена

H — m×(m−1) Helmert basis, H'H=I и 1'H=0. Для k=1…m−1 первые k строк
колонки равны1/sqrt(k(k+1)), строка k+1 равна−k/sqrt(k(k+1)), остальные0.
A отсортирован по прежним именам. a=H eta, Kappa=H Xi, Delta=H Theta,
Xi:(m−1)×3; Theta:(m−1)×2.
Любой другой orthonormal basis того же пространства — те же predictions
и цена при обратном повороте eta/Theta; отдельные координаты не сравнивать
между cuts с разным A. Сравнивать реальные a/delta/name и forecast действия.

D — число unique training origins у A; w_i=D/(17n_i) для i∈A и0 иначе.
При n_i=0 деление не выполняется. Fixed17 denominator не меняется на m.

    J = sum_it w_i [rho_it exp(-b_it)+b_it]
        + (11/17)(sum_i||beta_i||²+||eta||²+||Xi||_F²+||Theta||_F²)
        + 11(alpha²+||gamma_c||²+||gamma_q||²), rho=Y_h/L_J_h.

Все свободные коэффициенты penalized, intercept явно. Цена strictly
convex, Hessian>=22/17 I, unique regularized minimum. Это не data
identification: ridge выбирает параметр и при confounding. Post-cap
прогноз не объявляется constrained minimum. Train measure — D×частичная
M17 по A, evaluation — прежняя полная M17 со всеми fallback.

Параметров common C=3m+6, matched intercept/calendar I=7m+2,
candidate S=9m (максимум57/121/153 при m17). На m9 это33/65/81.
Для m17 дополнительные32 source-interaction коэффициента не обозначать
как32 независимых рыночных сигналов.

## Контроли и точный state contrast

- C: прежний common source head, без a/kappa/delta. Проверяет совместное
  добавление личной калибровки/calendar и heterogeneity; не атрибутирует их раздельно.
- I: matched control с a, private kappa×c и теми же KGE/common c/q, но delta=0.
  S/I — основной тест личных source slopes сверх static levels и того же
  личного линейного age/calendar класса.
- K: **тот же fitted S**, только private query q заменён q0; shared
  gamma_q получает фактический q, kappa получает фактический c;
  mu_i/nu_i/коэффициенты прежние.

Никакой refit K, отбрасывания source history, изменения masks или q0.
До cap и fallback на каждом ready active имени:

    b_S,i-b_K,i = delta_i'(q-q0)/2.

При полном ready A сумма различий0, geometric mean forecast ratio1.
Это не сохранение арифметической суммы forecasts и не сумма QLIKE gains0.
Группа относится к одному origin s, не к одной общей target дате:
личные v_h у имён могут различаться. Это не одновременная market variance.
При effective ready J⊂A сумма по J вообще не0. После cap сумма actual
log-ratios тоже может быть не0. Нельзя восстанавливать её renormalization:
это другой алгоритм. Экспортировать structural delta contrast, mask и
фактический capped action отдельно. При q=q0 S=K с той же маской/clip.

S/I сравнивает два refit решения, меняются и остальные коэффициенты.
Оно не causal effect source. S/K — точный функциональный state-input
контраст fixed predictor, тоже не интервенционный causal вывод.

## Минимальная поддержка и честная идентификация

Counts/vintages/pairs наследуются до fit; при m<9 — общий L_J fallback.
Эти counts сами не доказывают идентифицируемость. Пусть X_I — невзвешенный
nuisance design для beta,a,kappa,alpha,c,q; X_D — source interactions H⊗(q−mu)/2.
Обозначить B_I=sqrt(W)X_I, B_D=sqrt(W)X_D и
s_ref=sigma_max([B_I,B_D]) **до projection**. Порог tau=1e-12*s_ref
один для nuisance SVD и остатка R=B_D−U_ret U_ret' B_D, где
U_ret содержит nuisance singular vectors с sigma>tau. Rank_R=count(sigma(R)>tau)
должен равняться2(m−1). Порог относительно sigma_max(R) запрещён:
при exact confounding roundoff порядка1e-15 не является новой вариацией.
Экспортировать s_ref,tau и все nuisance/augmented/residual singular values.
Невалидная матрица/ошибка SVD — технический STOP, не разрешение fallback.
Точный valid-rank-failure и общий potential/support контракт выбран один:
[SUPPORT_CONTRACT_V2](SUPPORT_CONTRACT_V2.md). Имена/столбцы не удаляются.
Необходим rows>=rank(B_I)+2(m−1); при full nuisance rank это rows>=9m.
Условие совместимо с n_i>=22,m>=9; blanket structural STOP из одних
размерностей не следует. На истории PASS здесь не заявлен.
При constant q private centered design0 и unique optimum delta0.
Если source колонка совпадает с private calendar колонкой, ridge сам
не защищает атрибуцию: для одного и того же общего slope t минимум
kappa²+delta² при kappa+delta=t равен t²/2 вместо t² у I. Добавленный
duplicate меняет effective shrink без новой информации. Residual rank
gate поэтому обязателен, несмотря на strictly convex J. Near-collinearity
и слабая статистическая мощность сохраняются и при numerical full rank;
показывать все singular values, не объявлять rcond доказательством пользы.

Breadth должен измерять >=9 active+private-ready имён с достаточными
фактическими S/I и S/K query действиями, а не считать common-only имена.
Прежние3/4, внешний год и6/6 не ослабляются. Common support/fallback
и полный comparator list заданы в V2 до данных, ждут независимой критики.
Никакие838 значения для выбора этих правил не используются.

## Scope и требование независимой критики

Первый math draft отмечал private-calendar confounding при одном a.
До любых839 model values по прямому уточнению координатора выбран один
matched control: private c3 присутствует и вI, и вS с одинаковыми basis,
centering и penalty. Отдельная source-residual/extrapolation ветвь не
предлагается. При valid rank failure noncold S/K=I, delta0 без S-fit,
block support=false; C=V838 не меняется. Global potential gate до fit
останавливает всю пробу, если прежние3/4/outer/6of6 недостижимы.

Это проверка heterogeneity NF сверх данного линейного private c3,
а не всех функций времени/экономического состояния. Даже при full rank
q может приближать иной nonlinear stock-specific drift. Возможный
superior forecast не докажет причинный source эффект. Centering, prior
и Helmert сами не методологическая новизна.

До карточки независимый reviewer должен проверить penalty scaling,
matched nuisances, rank/breadth/query masks и точный смысл S/K. Никакой
newalgorithm/card/fit ещё не фиксируется. Actual historical source/model
values/fit/metrics0. Final composition compatibility остаётся отдельным
pending gate Г001–Г006. Даже возможный ранний успех S не даёт разрешения
own-only final и не открывает panels.
