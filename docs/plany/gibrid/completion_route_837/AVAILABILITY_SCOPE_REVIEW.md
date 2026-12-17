# Availability fallback: условно допустимый полный протокол

17.12.2026. Только нормативные тексты и символическая математика.
Новые forecasts/targets, fit, losses и final/OOS данные не открывались;
численные lambda/delta не выбирались. HYBRID_COMPATIBILITY_PENDING остаётся.

## Решение по области поручения

Конструкцию ниже можно зарегистрировать внутри действующего Г-006 без
нового разрешения владельца. Г-001 определяет гибрид как прогноз из
закрытых моделей и известных сведений; §7 сохраняет closed inputs без
переобучения. §18 требует проверить честность компонент и явно ограничить
пул, запрещает заменять отсутствующие ранние прогнозы будущими. В тексте
нет требования ненулевого веса каждой closed модели на каждом раннем дне
или запрета заранее определённого причинного fallback.

Это не разрешение own-only final. Одна процедура использует closed inputs
в объявленном домене, вне него выпускает собственный F. Её ранний полный
replay, stronger uniform certificate и forward source proof обязательны.
Сертификат не объявляет отсутствующие rows существующими и не выдаёт
counterfactual endpoints за historical forecasts. Нормативный scope можно
принять сейчас; конкретный кандидат, карточка и numerical admission ещё
не приняты. Отдельная пользовательская approval flow из текста не следует.

## Два разных состояния отсутствия

DOMAIN_INELIGIBLE: до расчётов опубликовано, что этот source/version не
входит в допустимый пул на данной branch/origin/h. Домен определяется
явным календарным/producer/source-clock контрактом, независимо от Y,
качества, значения F и результатов контроля. Например, процедура может
не использовать source до первой доказанной области его causal replay;
это ограничение использования, не утверждение о первой публикации source.
Все такие строки остаются в целевом universe, прогноз равен F.

EXPECTED_DELIVERY_FAILURE: origin входит в объявленный домен, но нет
обязательного forecast, не совпали SHA/version/h/units/clock либо adapter
не подтвердил строку. Здесь STOP, а не тихий fallback. Нельзя превратить
ошибку загрузки, непроверенный model clock или target-conditioned row gap
в DOMAIN_INELIGIBLE задним числом. Отсутствие файла сегодня не доказывает
историческую недоступность. Нельзя создавать mask по будущей зрелости Y,
наличию target в export или выгодности исключения строк.

Пул P фиксирован и содержит реальные closed компоненты в области их
использования. Правило all-required-present общее для candidate/controls;
частичные подмножества и их отдельные head не вводятся этим протоколом.
Перед final должны быть доказаны все обещанные source deliveries.

## Одна функция и независимый auxiliary путь

Для F>0, fixed 0<lambda<1, delta>0 и a=mean_{k in P} log C_k:

    T_a(u)=u+clip(lambda*(a-u), -delta, delta), u=log F;
    G=exp(T_a(u)) в eligible domain; G=F вне domain.

P, lambda, delta, availability и controls фиксируются до нового счёта.
Delta=0 либо точное сокращение closed input не доказывают гибридность.
Положительная delta не доказывает полезность опор: фиксируется ограниченная
экономическая роль — внешний closed consensus меняет собственный уровень
внутри заранее принятого multiplicative risk budget. Cap activity и
G/F впоследствии отчётны; минимальный вес или выигрыш от каждой опоры
не выдумывается. Нельзя выбрать почти нулевую delta по увиденным margins.

F, его teacher denominators, fit/state/update bank, selectors, maturity,
resets и branch schedules не используют C, G или ошибки G. Это относится
и к availability: оно не выбирает обучающие строки F. Иначе F-path зависит
от неизвестных closed inputs и приведённый uniform proof не покрывает
полную процедуру. Обновлять F можно лишь по собственному заранее
определённому causal пути с созревшими прошлыми метками.

## Достаточный математический certificate

Для каждой разрешённой positive target row и любого closed stream:

    L_Q(y,G) <= max(L_Q(y,F exp(-delta)),L_Q(y,F exp(delta))).

MAE/MSE имеют ту же endpoint envelope. Она покрывает также fallback,
поскольку b=0 внутри интервала. Это pointwise bound, не независимость
источников и не статистическая оценка будущих losses. Сертификат на early
labels защищает от неизвестных closed values на этих early rows; он не
гарантирует качество будущих Y или достижение final целей.

Candidate должен пройти все прежние gates по upper envelope, а не только
по F. Сравнение с известным native control использует его actual loss.
Если control получает тот же head, достаточно U(candidate)<oracle L(control)
с прежним tolerance; oracle L — minimum loss по forecast interval, не
выдаваемый прогноз. Можно вместо этого заранее реализовать и независимо
сверить exact coupled contrast supremum из UNIFORM_CLOSED_BOUND_PROPOSAL.
Нельзя сменить controls или более слабый certificate после результата.

Dev QLIKE/MAE — прежние name weights; dev RMSE — mean по именам от
sqrt(mean endpoint-max squared error). Quarter/outer/per-name/breadth
проверки сохраняют свои masks, веса и tolerances. Для final pooled RMSE/MAE
нужны отдельные pooled formulas; dev mean-name RMSE их не ограничивает.
Каждый исходный gate получает отдельную строку evidence: exact fallback
replay либо подходящий uniform proof. Метрика/ограничение, не покрытые
этими неравенствами, не считаются пройденными автоматически.
Никакая envelope не доказывает DM/Holm/HLN, фактическое первое место или
выигрыш над произвольной неизвестной closed benchmark (она могла бы быть y).

При одном C-stream и domain mask для всех controls T имеет slope
между 1-lambda и 1; fallback slope=1. Поэтому action separation гарантируется
усиленным auxiliary threshold epsilon/(1-lambda). Сохраняются исходные
22-origin, private/name, quarter и outer требования; не меняется tolerance.
Дополнительный выходной cap/rounding/масштаб после T не покрыт этим proof:
его надо включить в оператор до проверки, иначе lower bound может исчезнуть.

## Минимальный исполнимый protocol до final

1. Отдельная карточка задаёт один P/version/domain, один head, candidate,
   весь прежний control набор, exact metrics/masks/tolerances и certificate.
   Это одна новая исследовательская процедура; параметры не выбираются
   по full/2019, будущему запасу envelope или перебору delta/lambda.
2. Metadata/source proof описывает eligibility по branch/origin/h и
   отличает его от delivery failure. Source values не открываются для
   настройки; все forward adapters/version/units/h/clock доказываются отдельно.
3. Независимый causal producer F реализует прежние annual/quarter/nested
   schedules, maturity/purge, permanent discard и branch isolation.
   Native early replay включает каждую обязательную строку, включая fallback.
4. Pure tests и независимая алгебра проверяют envelope, controls, action
   bound, агрегации и отсутствие closed feedback. Независимые реализации
   затем сверяют каждый early forecast и certificate contribution.
5. На разрешённой ранней истории проходят все прежние шесть period/h gates
   и их внутренние проверки, причём certificate сам проходит, а не F-only.
   U>=loss(F), поэтому не прошедший F этим способом не спасается.
6. Frozen production replay воспроизводит тот же F/head/domain, выдаёт
   actual G только из admitted current source rows; неизвестная обещанная
   строка вызывает STOP. Диагностика G/F и cap не используется для отбора.
7. Только после evidence пунктов выше конкретная composition review может
   снять PENDING. Один заранее frozen final выбор и фактические полные
   сравнения/значимость остаются обязательными; surrogate их не заменяет.

Таким образом, отсутствие раннего closed ряда само по себе не является
логическим запретом этой ограниченной процедуры. Препятствия конкретны:
нет qualified F/certificate, не зафиксированы lambda/delta/P/domain,
не реализован независимо проверенный evaluator, forward closed adapters
и итоговая композиция ещё не приняты. Ни одно из них данным текстом
не объявляется выполненным. Текущий неуспех 838 не переименовывается в PASS.

Источники: bloki/G-001_2026-12-08.md («Что такое гибрид», режим работы),
g006/G006.md §7/18/ограничения, HYBRID_COMPOSITION_AUDIT.md,
UNIFORM_CLOSED_BOUND_PROPOSAL.md и UNIFORM_CLOSED_BOUND_REVIEW.md.
