# Где индивидуализация реальна, а где ограничена общей архитектурой

Аудит по [дополнению Г006](../g006/G006_INDIVIDUALIZATION_20261217.md).
Только code/formulas/passport metadata; закрытые панели/сертификаты,
новые численные исходы, fit и прогнозы не читались/не создавались.
H152 отдельно разобрана в [H152_AUDIT](H152_AUDIT.md) и [parameter_scope](parameter_scope.csv);
здесь существенные последующие классы.
Предыдущий arrival/core A сохраняется завершённым, не перезапускается.

**Главный вывод:** private коэффициент не равен полной индивидуализации
задачи. После H152 исследовались настоящие личные slope/state/clock,
но часто были принудительно общими feature family, penalty, окна/переоценка,
форма зависимости от h, source и правило включения. Нельзя считать, что
провал одной такой общей спецификации исчерпал допустимые 51 модели.
Напротив, отсутствие частных параметров не доказывает вред pooling:
его эффект отделяется только matched запретом конкретного переноса.

## Имена опор: обязательная semantic граница

| Имя в post591 DEV | Фактическая роль по producer | Чем НЕ является |
|---|---|---|
| B | pair591.query: mean22 past positive RV, иначе expanding positive mean | Не H44 LightGBM fieldB, не H152 blend/калибровка B_is |
| XP | Own raw state forecast revisions596→repeat601 | Не closed HAR-J/K14 и не LightGBM |
| T0 | queue816 WIDTH10 ordinary correction XP, private coefficients с J-coupling | Не H152 component pool |
| C_J | queue819 C=O+[13], penalty modeJ | J — не имя HAR-J/jump-model |
| L_J | queue819 L=O+[13,17] поверх T0, private contrast с J-coupling | Не closed HAR-J/K14; не LightGBM L H152 |
| F835 | Full-path target-native conditional kernel Y_h/L_J,h | Не новое имя H152 или закрытой компоненты |
| H152 K/L | Closed HAR-J K14 / closed LightGBM; отдельные source/version clocks | Не DEV C_J/L_J/XP/B |

24 controls quality841 **не содержат H152_P22**. Поэтому прежние DEV deltas
арифметически остаются верными, но не доказывают превосходство над H152,
закрытым HAR-J или LG. Before A actual-fit baseline-bridge остаётся PENDING;
заменять его fake refit/переназванием собственной опоры нельзя. Этот вывод
семантический, без нового чтения архивов или метрик закрытых компонент.

## Как читать scope

«Личное i,h» — свободно оценивается для ticker и горизонта отдельно;
«личное i» — одно значение имени, используемое всеми h. Разный численный
ответ на h при одном процессе не становится отдельным h-parameter.
Все параметры также version-specific по branch/cut; это само по себе не
индивидуальный выбор family. Усреднение/centering — не общий coefficient. Общая
публичная source value также не обязывает иметь одинаковый отклик имён.
H152 P22 — shrinkage, НЕ окно. Метки P5/P22/P63 конкретного паспорта
нельзя механически принять за target h1/h5/h22 или за фактическое training window. Состав active — не выбор архитектуры.

Таблица описывает математический класс, не переносит его admission на
новый эксперимент. Номера825/826/827/833/834 — в основном diagnostics;
их нельзя считать ещё пятью попытками личной forecast architecture.

| Круг/класс | Что действительно личное | Что связано/принудительно общее | Features, state, window, source/clock и ограничение |
|---|---|---|---|
| 527 | Residual normalization и γ_i,h; peer-prior зависит от адресата и reliability | Fixed family serial/run contrast; один shrink rule/penalty для всех задач | Same feature recipe; raw-memory propagation и donor horizons; нет task-specific выбора family/window |
| 543–544 | Профиль, scale и slope по i,h; recipient-excluded donor prior | Episode/target-date weighting, normalization и transfer operator общие | Личная оценка не отменяет common response geometry; выбор donor scheme заранее для всех |
| 562 | β_i,h в локальном nuisance/feature design, own centers/counts | Один response transform, ridge22 и Schur recipe; чужой prior на ту же координату | Различие данных i,h реально, но набор channels/regularization не выбирается по задаче |
| 581 | T/full/curvature-ветви имеют θ_i,h | Другие ветви ограничивают θ horizon-only, name+h additive или loading-by-h; единая penalty geometry | Это несколько разных степеней индивидуализации; лог-кривизна h — реальная связь задач, не независимые51 fit |
| 618 | Свой regret state/p_i,h, зрелая personal queue; reflected/pooled paths различаются | Один алгоритм O/R/H, общий cold/start и pooling formula; common expert pair | Individual weights online, но нет личной family/HP selection; own receipt, same-origin inputs сохраняются |
| 729 | Личные XP priors/вариограммы; λ_i derived из covariance, не свободный fit; private posterior | Fixed decay PHI, law измерения и общая contemporaneous U-связь; общий перечень channel cases | Shared Schur tilt не записывается как общий persistent state следующего дня; нет51 independently learned transition laws |
| 764 | θ на (i,h), личная source orientation и ordinary response | Явный tensor-transfer K между17 и3; одинаковые features и penalty scales | Контроли запрещают name/h перенос; сама иерархия не выбирает лучшую архитектуру отдельной задачи |
| 774–776 | Личные projections/normalizers; B/I включают общий и shrunk issuer response | Одна four-phase decomposition, одинаковые квадратные/композиционные contrasts | Личный slope внутри общей measurement geometry; не свободная модель opening/common/idio каждого h |
| 796 | β_i,h и own centering; fit отдельно для каждого h | Within-h coupled name penalty, единые L/N/Dg/J recipes; одинаковые rank/path features | Dg/J удерживают matched diagonal curvature и меняют cross-name terms; cross-h penalty здесь не навязывается |
| 800 | Own i,h residuals/ordinary coefficients и asymmetric state exposure | Shared state classes, feature map, regularization и bounded step family | Личный fit не разрешает разные источники/окна/закон отклика; та же заданная реакция разных опор |
| 824 | По три β_i,h, private active/counts | Общий profile objective связывает имена через target-date normalization; ridge22, L1 cap и group≥10 | Q/X — own/centered geometry; S сохраняет total forecast группы и тем самым ограничивает личный масштаб |
| 825–827 | Диагностика конкретных личных вкладов/градиентов | Attribution/embargo/ray question фиксированы | Не новые personal forecasts; optimum на одном луче не доказывает optimum51 архитектур |
| 828 | Полная матрица β_i,h по тем же личным трём координатам | Та же profile loss/group coupling, ridge22 и L1 bound | Снимает недооптимум824; не добавляет личный source/feature/window/class selection |
| 829; 830 | 829 — source feasibility;830 — prototype nuisance/ordinary | Не новая сертифицированная индивидуализация | 830 имел horizon-contract defect; его numerical results не используются. Корректная архитектура оценивается как832 |
| 831 | Separate same-name/h donor bank, query-dependent conditional mean | Common22-path shape, distance scales/bandwidth, prior mass22, ESS/readiness/cap | Library/ответ личные; estimator/hypergeometry одна для всех. C/F/S/M — matched representations, не task-selected winners |
| 832 | Native β_i,h; личный nuisance u_i вместе с общим M | Одинаковые primitive/commonZ/head products, ridge/L1 и causal-prefix procedure | Равные nuisance-инструменты не доказывают одинаковую полезность; channels фиксированы доloss |
| 833–834 | Fixed-ray derivatives;834 отделяет branch/start/h processes | Не личный прогнозный selector;834 group mean и заданный betting rule | Causal diagnostic receipt не даёт готового private risk premium и не является51-task policy |
| 835 | Own same-name/h Y/LJ conditional law с индивидуальными донорными ratios | Все geometry/thresholds/priors831 сохранены | Смена target anchor не есть новая степень индивидуализации признаков/архитектуры |
| 836 | H nuisance по имени иh; per-name/h final coefficients/normalizers | Expanding joint bank calendar/source constraints и единый finite-head recipe | VVIX input публично общий; отклик private, но те же source/cut/window/hypergeometry и conditional family |
| 837 | Kernel mean по имени/h и собственным донорным responses | Common3KGE+C3+source2 distance, prior mass22, fixed q0/source-age/matching rules | Без pooling slope, но один kernel family/clock/источник для всех; independent per-name bank ≠ family flexibility |
| 838 | Private3KGE β_i,h | Общие по именам intercept/calendar/source slopes γ_h; fixed17 objective и m≥9 | Inactive имя может получить common-only head; source effects не private, хотя baseline/KGE личные |
| 839 | Private3KGE, issuer intercept/calendar и source slope contrasts по i,h | Shared6-column response + Helmert representation; shared penalty/cut family | Sum-zero private contrasts + free shared mean допускают произвольные total slopes active имён, но штраф их связывает; inactive получает common-only |
| 840/A1 | P_i/R_i, scale ell_i, weekdayπ_i; final issuer intercept_i,h | Одна age partition/κ/clock family для17, один process даёт всеh; final physical-quote slopes общие по именам каждогоh | Private process реальный, но head почти не позволяет issuer-specific reaction к phase/reward; group cold/rank policy общая |
| 841 | Private β_i,h на3KGE; task-wise fit/active set | Intercept+C4+level15+shape1 общие по именам внутриh; один spline/penalty recipe | Общий input из VIX/VIX3M не потребовал бы общих γ. Здесь private term-shape η_i,h НЕ исследовалась;839/NFCI не эквивалент841-source |
| A/DYN842 (13 fit cuts +54 forecasts; QUALITY pending) | α_i,λ_i,φ_i,q_i; π_i,weekday; R_ii и pair-specific R_ij свободны | Одна lognormal family, latent common factor/φ_g, all-h process law, одноτ, общий update/coverage family | Это17 частных динамик с51 производными forecast functional, НЕ51 отдельно выбранных оптимальных архитектур; fullR control сохраняет sharing через noise |

## Где ограничения лежат вне таблицы коэффициентов

**Features/source.** Общая формула не тождественна одинаковому feature value,
но исключает альтернативные measurement assumptions. Private3KGE в841
не превращает общий level/shape slope в личный. Отсутствие результата у
shared-source head нельзя назвать отрицательным тестом любой η_i,h.
Source may be common, response/availability/uncertainty могут быть личными.
Адаптация источника требует его допустимости, а не выбора по увиденному году.

**Windows/regularization.** У многих fit свои mean/range/count, но один
expanding/quarter/outer schedule и одна сила shrink. У A φ_i — личная
persistence/effective memory, но training interval и τ не становятся личными
от этого. Одинτ для log-loading, noise/transition и intercept — содержательная
regularization choice, а не установленный optimum51. Разрешить task-specific
τ/окна — отдельный causal selector/design, не повод менять frozen результаты.

**State/clock.** 729 и A действительно фильтруют личные states; common latent
factor может уменьшать неопределённость одних имён и искажать другие.
Согласованность трёх h одним physical law — полезное structural restriction
лишь при адекватном law. Для finite approximation она может быть проигрышной
и не доказывает оптимальность общего h-shape. Clockπ_i личный, но его weekday/
independence family общая; canonical key не равен actual trading presence.

**Eligibility/selection.** Common m≥9 или group≥10, одинаковые22/ESS/rank
thresholds и joint-v22 mature bank могут лишить отдельную h1-задачу своей
доступной короткой истории. Это разные вещи: runtime fallback, training
sample restriction и конечные breadth gates. Изменять их молча нельзя.
Один общий candidate, проходящий6 целей, может быть заранее определённой
META-процедурой с разными family/HP у51 задач, а не обязательно одним family.
Past-only selection не получает права выбирать по уже открытым outer losses.

## Какие эффекты pooling реально различали

- 527/544 — личный estimate против donor/shrink centers;562 — recipient-excluded prior.
- 581/764 — shared/additive/full и запрет межсрочного/межименного переноса.
- 796 — diagonal-matched vs cross-name penalty; это точнее простого pooled vsfree.
- 838/839 — shared source против private source после issuer intercept/calendar.
  S/C меняет и nuisance, S/I локализует добавку source contrasts; same-fitK
  меняет query source, а не устраняет всё sharing.
- A — persistent factor vs λ=0 при одинаковом полномR: control остаётся
  cross-name posterior denoising, это НЕ no-sharing baseline.

Это перечень ПРОВЕРЯВШИХСЯ механизмов, не утверждение их эмпирической пользы.
Из code без разрешённых per-task matched результатов нельзя честно назвать
конкретный ticker/h, где pooling помог/навредил. Даже общий знак wrapper/LJ
смешивает shrink, nuisance, source и drift. Отдельно нужны уже допустимые
fixed contrast contributions и uncertainty по общей target date; новые sealed
панели ради этого аудита не открывались. Нельзя заменить такой вывод
подсчётом свободных коэффициентов или выбором лучшей старой строки.

## Следствие дополнения: что считать следующим содержательным design

Не запускать51 независимый перебор. Заранее заданная процедура должна
позволять задаче различаться по family, features/source, memory, shrink и
clock assumptions, сохраняя past-only qualification/version/teacher lineage.
Borrowing предлагается как разрешённая возможность с task-specific strength,
а не обязательный одинаковый coefficient/oneτ. Слабая личная история требует
сравнения с shrink/common fallback, а не притворной полной свободы.

A продолжает synthetic работу без перезапуска. До actual numerical card его
следует трактовать одной доступной family, а не обязательным победителем всех
имён/h. Конкретный task allocation/selection protocol ещё не выбран; новые
HP, fits, thresholds и retrospective winners этой запиской не создаются.
Дополнение не ослабляет существующие6 целей и независимую проверку.

## Кодовые опоры (только определения)

527 `transfer527.fit/centers`;543 `krug543_545`;544 `shrink544.fit/priors`;
562 `transfer562.fit/centered`;581 `joint581.geometry/objective`;618 К621;
729 `queue728.replay`/`state592`/`schur729`;764 `queue764.fit`;
774–776 К777–779;796 `queue796.penalty/residual`;800 `queue800`;
824/828 `queue824.fit/issue`/`queue828.problem`;831/835 `queue831.issue`;
832 `train832`/К835;836 `queue836.first_stage/normalize`;
837 `queue837.issue`;838 `core838.design`;839 `core839.design/unpack`;
840 `a1_process840`/`a1_head840.design`;841 `options_problem841.prepare`,
`options_head841.penalty_decimal`;A `dynamic_joint_a/parameters` и
[A_DESIGN](../research_strategy_20261217/A_DESIGN.md)/[A_ESTIMATION](../research_strategy_20261217/A_ESTIMATION.md).
