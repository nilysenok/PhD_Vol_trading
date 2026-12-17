# DYN842: одна общая временная мода и возможное расширение

Code/math-only audit. Новые arrays, source RV, forecasts, Y и quality не открывались.
Разрешённое сообщение о первых fitted prefixes — мотивация вопроса, не доказательство
долгой памяти рынка. Frozen DYN842 не меняется. Численные HP/окна/кандидат не назначены.

## Что именно ограничено

В [parameters.py](../../../../models_v2/gl3v/gibrid/dynamic_joint_a/parameters.py)
состояние x=(g,u₁,…,u₁₇), A=diag(φg,φ₁,…,φ₁₇), Q диагональна,
Hᵢ=(λᵢ,eᵢ), measurement R свободна PD и независима между датами.
Var(g)=1 фиксирует scale gauge. Loading λᵢ свободна по знаку: положительность всех
оценённых нагрузок НЕ является ограничением класса. Обучение использует одну joint
observation likelihood и одну общую φg для всех имён и всех derived horizons.

Для стационарного полного latent law и k>0 off-diagonal covariance наблюдаемой log-RV:

    Γᵢⱼ(k) = λᵢ λⱼ φg^k,  i ≠ j.

Поэтому все ненулевые cross-name lag sequences имеют один signed decay ratio;
instantaneous R влияет на lag0, но не добавляет второй persistent common innovation.
Личные uᵢ добавляют свои диагональные lag sequences. Это реальное ограничение temporal
law, не требование одинаковых индивидуальных параметров или одинаковых прогнозов.
При пропусках оценка этого утверждения условна на ignorable observation/arrival law;
обычная covariance от отобранных пар сама по себе не является чистым estimand Γ.

Нельзя утверждать, что прогноз каждого имени — одна экспонента. По
[maths.point_mean](../../../../models_v2/gl3v/gibrid/dynamic_joint_a/maths.py), при d civil steps

    log E[RVᵢ,d | past,θ] = αᵢ + Hᵢ A^d m + ½ Hᵢ P_d Hᵢ′.

Здесь есть personal φᵢ, posterior cross-covariance и variance terms с произведениями
powers; полная R даёт cross-name denoising уже сейчас. Коррелированные posterior uᵢ
могут временно представлять согласованное движение. Однако их новые innovations
независимы: это не второй общий источник, поддерживающий cross-lag связь после обновлений.
Один фактор не запрещает slow h22 forecast вообще; он запрещает две независимо
возбуждаемые общие временные моды в указанном observable law.

## Различающее расширение и его пределы

Минимальная возможная альтернатива — два stationary common states:

    log RVᵢ,d = αᵢ + λᵢf gf,d + λᵢs gs,d + uᵢ,d − Rᵢᵢ/2 + εᵢ,d,
    ga,d = φa ga,d−1 + ηa,d,  Var(ga)=1,  a∈{f,s}.

Сохраняются одна positive-valid observation law, private states, full R, causal batch
filter, civil arrival/point-target integration и та же past daily measure. Тогда
Γᵢⱼ(k)=λᵢfλⱼfφf^k+λᵢsλⱼsφs^k. Это может представить общий быстро исчезающий шок
одновременно с общим медленным состоянием. Даже при collinear loading vectors временная
сумма двух различных powers обычно не сводится к одному power; при непараллельных
нагрузках меняется также cross-name direction с лагом. Никаких отдельных h22 labels
для state update не требуется, как и в исходной DYN842.

Это НЕ новая информация/источник и НЕ новая идея multiscale risk. Новое проверяемое
ограничение в ближайшем пуле — число persistent common modes, совместно обучаемых
по одному raw observation law. Требуется отдельная карточка до нового fit; здесь нет
решения реализовать этот класс или выбирать его после ещё не выпущенного DYN quality.

Нормировки Var(ga)=1, fixed sign conventions и ordering |φf|<|φs| устраняют generic
scale/sign/permutation gauges в generic distinct-decay случае. Знаки φ заранее не
ограничиваются этим обсуждением; fast/slow обозначают скорость, не знак. При равных
модулях с разными знаками нужен фиксированный tie-order. Универсальной идентификации нет:
при одинаковых φ есть rotation/reduction; при нулевой loading лишний state удалим;
при близких decay rates/короткой истории второй mode плохо определяется. Нужна оценка
observable forecast functional, а не насильственная интерпретация latent components.
Медленная общая мода может оказаться неотличима от private states/R на доступной истории.
Больший class также может поглощать выброс, level drift или lognormal misspecification
и ухудшать physical E[RV], несмотря на лучшую log-likelihood.

## Предшественники: почему простого переименования недостаточно

| Процедура, код/паспорт | Уже проверенная конструкция | Отличие от двух persistent common states |
|---|---|---|
| 517, [К520](../kartochki/K520_krug517.md), memory517.parameters | Личная one-step correlation power и прямая h-lag correlation; отдельная horizon scale | Уже ставит вопрос о едином темпе распада; не joint raw temporal likelihood общих modes |
| 527, [К530](../kartochki/K530_krug527.md), transfer527.fit/centers | Prior переносит response slope между именами/h; наследует direct-vs-propagated memory517 | Не dynamics общего latent process; новая cross-task shrinkage сама по себе повтор |
| 592, [К595](../kartochki/K595_krug592.md), state592 | Личный mean-preserving wandering level + stationary transient, variogram NNLS, G/I/P pooling | Содержательный multiscale предшественник: «долгий уровень + быстрый шок» уже не новизна; общего persistent cross-name filter нет |
| 729, [К732](../kartochki/K732_krug729.md), queue729/queue728 | Общая same-date Schur innovation и разные links с будущим поверх XP/592 | Common tilt не переносится в history следующего дня; нет совместно обученных двух common transitions |
| 581/764/796, [A_NOVELTY](A_NOVELTY.md) | Совместные slopes/penalties между задачами, в796 точная ordinary joint response fit | Jointness существует, но не оценивает multiple persistent common observation states |
| 671, [К674](../kartochki/K674_krug671.md), и840/A1 | Regime probability+first-moment propagation; age/reward distinction вA1 | «Risk regime» уже семья. Новизна потребовала бы иной строго заданной state law, не нового имени режима |

Этот аудит использует определения и код, не старые result panels. Он не доказывает
отсутствие аналога во всём архиве. Одна дополнительная exponential filter без joint
identification/controls повторила бы multiscale family и не решила бы задачу переноса.

## Regime вместо второй шкалы?

Общий скрытый regime мог бы менять transition/level и порождать нелинейную persistence,
а не сумму независимых Gaussian modes. Но duration/state/reward, switching selection
и наблюдаемый mark law потребуют самостоятельных допущений; старые671/A1 прямо близки.
Он не следует из положительных λ или одной оценённой φ. Сейчас это более широкий и
менее различающий следующий тест, чем буквально одно дополнительное common state.
Не предлагается второй новый кандидат или соревнование post-hoc способов памяти.

## Минимальный различающий DEV, если его отдельно зарегистрируют

Сравнивать вложенный single-common класс с double-common при одинаковых source,
quality/key, prior coverage, past daily rows, full R, personal dynamics, cuts и
random-personal-target clock. Контроль λ=0 остаётся исходным DYN_D, не становится
«no sharing». One-common embedding и local-solver protocol должны быть определены до
данных: улучшение training J не есть общее superior ML/forecast certificate.
Два common modes всё ещё одна all-h family, не индивидуальный выбор лучших51
архитектур; это только возможный expert для отдельного causal task-controller.
Не нужна новая target-date маска или новый источник. Внешние eval/strong baseline gates
сохраняются; отсутствие H1522016/T2019 bridge этим расширением не устраняется.

Prefit/past-only различение — выдерживает ли single-common restriction форму нескольких
cross-lag sequences при неизменной маске, и существует ли second-mode information сверх
первого. Это не готовый significance test и не новый admission threshold. После fit
нужны сохранённые uncertainty/degeneracy diagnostics, issued forecast distinction и
ordinary QLIKE mean calibration. Нельзя выбирать slow state по будущему h22 успеху,
подбирать число factors/decays по outer archive или объявлять все51 задачи исправленными.

## Оптимистическая ёмкость и цена ошибки

Для true conditional mean μ и исходного f максимально возможная ordinary QLIKE экономия
при безошибочном новом прогнозе равна μ/f−1−log(μ/f). Для заданного log-step b фактическая
условная разность равна (μ/f)expm1(−b)+b. При f=μ цена ложного шага exp(−b)−1+b≥0.
Эти тождества показывают, что расширение памяти полезно только при соответствующей
ошибке conditional mean. Ранг covariance или дополнительная latent variance не
задают её величину/знак. Без μ и qualified DEV нельзя ограничить достижимую экономию
содержательным числом: potential gain UNKNOWN, capture percentage не назначается.

Итог: single common mode — реальное, проверяемое ограничение, но ещё не установленная
причина провала/успеха DYN842. Минимальный неповторный вопрос — добавляет ли второй
persistent common transition transferable point-mean information сверх того же
single-common observation law. До нового fit это гипотеза, не выбранная архитектура.
