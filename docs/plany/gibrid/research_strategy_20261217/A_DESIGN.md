# A: один совместный процесс log-RV, а не 51 корректирующий head

Математический design до кода/HP/новых данных. Proper MAP и finite-fit
objective уточнены в [A_ESTIMATION](A_ESTIMATION.md). Выбран ОДИН lognormal
state-space law: его фильтр точен при объявленных предположениях и дешевле
негауссовой Gamma-версии. Никакой гарантии достижения целей из формы нет.

## Состояние, наблюдение и единственная мера обучения

Гражданский день d; x_d=(z_d,u_1,d,…,u_17,d). Один общий фактор z и
17 личных состояний, нулевые стационарные средние. На квалифицированном
старте prior стационарный: Var(z)=1, Var(u_i)=q_i/(1−φ_i²), covariance0:
x_d=A x_(d−1)+η_d, A=diag(φ_g,φ_1,…,φ_17),
Q=Var η=diag(q_g,q_1,…,q_17), |φ|<1. Инновации независимы во времени.
Это календарное, а не personal-event время: weekends тоже продвигают prior.
Для имени i строка H_i имеет λ_i у z, единицу у u_i, остальные нули.

Для квалифицированной положительной RV r_i,d:
log r_i,d=α_i+H_i x_d−R_ii/2+ε_i,d,
ε_d~N(0,R), независимо от состояния и η; R — постоянная положительно
определённая матрица, допускающая одновременную корреляцию measurement shocks.
E[exp(ε_i,d−R_ii/2)]=1, поэтому
E[r_i,d | x_d]=exp(α_i+H_i x_d).
Условная RV — наблюдаемый mark, не объявленная истинная latent volatility.

Наблюдается только доступная на receipt подматрица строк H/R.
В dated benchmark строки одной закрытой даты обрабатываются одним joint
batch. Если части той же даты реально поступают раздельно, второй update
нельзя считать независимой marginal R-плотностью: нужен conditional Gaussian
с Schur covariance R_22−R_21 R_11^−1 R_12 и условным offset/H после первой
части, либо эквивалентное сохранение same-day noise state. Иначе одна RV
будет неявно учтена повторно. Поздний update не меняет старую issued запись. Каждая
существующая положительная RV входит в joint innovation likelihood и
обновление РОВНО ОДИН РАЗ, а не по одному разу за h1/h5/h22. Непришедшие
записи не заменяются нулём. Плохой mark сохраняет key и typed quality-status;
его отсутствие в likelihood требует явно принятого observation/missingness
предположения. [Source audit](DATA_QUALITY_CLOCK_AUDIT.md) по A558 summaries обоих DEV: zeros0; выбрана
положительная valid-RV версия, без придуманных hurdle-параметров. Известные
invalids, включая положительную IRAO identity-quality запись20.01.2015,
сохраняют KEY и прежнее правило исключения measurement, не меняя eval mask.
Quality selection считается ignorable условно на фиксированных source
metadata; это working assumption, не вывод из zeros0. Feature zeros и
NaN future labels не являются source zero-RV. Новая версия источника с
легитимными нулевыми marks потребует иной заранее определённой likelihood,
не silent zero→missing и не сжатия clock. Нового raw-read этой запиской нет.

Параметры оцениваются одной regularized past joint likelihood (A_ESTIMATION): сумма lognormal likelihood
доступных RV по датам, с их совместной innovation covariance. Jacobian
−Σlog r не зависит от параметров, но является частью RV density. Не надо
51 supervised метки Y_h/F и не надо выбирать квартальные teacher rows.
Параметры пересматриваются только по разрешённому fit schedule; внутри
внешнего блока меняется FILTER STATE по новым receipt, не θ. M17 и исходная
маска внешней оценки остаются прежними: process likelihood — иная явно
заявленная обучающая мера, а не скрытое изменение оценочной меры.

## Фильтрация и point-mean
Для каждой поступившей даты Kalman prediction/update использует только
известный поднабор наблюдений. Ни smoother, ни позднее измерение не меняют
архивное состояние прошлой выдачи. Параметры/π и все as-issued прогнозы
сохраняются по версии. При принятом dated dailybar contract прошлые данные
доступны до fit cut00, состояние выдачи — до09; это не first-print/ingestion claim.

Пусть r_s — последняя полностью обработанная календарная дата до s,
x_(r_s)|I_s,θ_hat~N(m_s,P_s); parameter uncertainty здесь не интегрируется. Для фиксированного t>s, n=t−r_s,
Q_n=Σ_(j=0)^(n−1) A^j Q(A^j)′, V_n=A^n P_s(A^n)′+Q_n.
Тогда точное при этой модели conditional mean наблюдаемой RV:
M_i(t|I_s)=exp(α_i+H_i A^n m_s+H_i V_n H_i′/2).
Здесь есть И будущая innovation variance, И posterior uncertainty; нельзя
выдать exp(прогноз log-RV) и забыть Jensen term. Корреляции posterior между
z/u также входят в V_n. Measurement R_ii уже сокращена mean adjustment,
поэтому второй раз R_ii/2 прибавлять нельзя.

Clock выбран явно. COMPLETE_AS_STORED — полнота canonical stored keys,
а не реальных рыночных торгов. Jan–May2014 перед common first-stored09.06.2014
нельзя использовать как stationary no-key evidence: это left truncation
источника; code-copy download_candles.DATE_FROM явно задаёт09.06.2014,
но это не свидетельство реального отсутствия торгов до этой даты.
Arrival likelihood начинает09.06.2014 — документированный общий coverage
boundary, установленный из strictly-past source metadata до первого fit.
Это не первая положительная RV из будущего/eval mask; evaluation domain
не меняется. Январский declared query-domain не доказывает покрытие ранее.
На этой complete-as-stored прошлой civil key оси оценить
личные weekday Bernoulli вероятности π_i,w обычной past ML. Они заморожены
на fit cut, будущие keys условно независимы по дням и от будущих risk
innovations при известных прошлых сведениях. Та же exogeneity/ignorability нужна для
прошлых observation/quality masks; иначе Kalman posterior уже не точен.
Это сильная working assumption,
не следствие знания расписания; эндогенный clock — отдельная F, не скрытая
добавка к A. Редкие/плохие marks не означают отсутствия key.

q_i,h(t|I_s)=π_i,w(t) coeff_(z^(h−1)) Π_(s<d<t)[1−π_i,w(d)+π_i,w(d)z].
T_i,h(s) — h-й key СТРОГО ПОСЛЕ s, и
F_i,h(s)=Σ_(t>s) q_i,h(t|I_s) M_i(t|I_s).
Неизвестные сегодняшние RV/key не обновляют posterior и не входят в counter.
Переходы от r_s через s интегрируются в A^n/V_n; это не универсальный h+1.
Сумма — RV ОДНОГО random target, не накопленная RV. Требуются достижение
h-го key почти наверное и конечное среднее; бесконечный хвост нельзя
отрезать и перенормировать без явного численного residual law.

## Gauge, структурная и прогнозная идентификация

Для ненулевого общего фактора Var_stationary(z)=1, то есть q_g=1−φ_g²;
общая sign-конвенция фиксирует знак первого ненулевого λ. E x=0 отделяет
уровень α. При λ=0 общий state удаляется, его φ не интерпретируется.
Это конвенции эквивалентного представления, не дополнительные данные.

Для разных имён lag-k covariance log-RV при k>0 равна
λ_i λ_j φ_g^k; R даёт только lag0. Личная диагональ добавляет
Var(u_i)φ_i^k. Различимые lagged cross-covariances и несколько ненулевых
нагрузок могут идентифицировать persistent factor, затем личную persistence.
Одной contemporaneous covariance недостаточно. R в обеих моделях свободна,
поэтому shared white measurement shock не принуждается называться
долгоживущим общим риском. Отсутствие serial measurement correlation,
стабильность A/H/R и условный clock — содержательные проверяемые ограничения.
При их нарушении имеющийся ML может неверно приписать шум persistence.

НЕ требуем идентифицировать latent pieces, если observable law/forecast
от их перераспределения не меняется. Например, φ_i=0 даёт iid u_i с
дисперсией q_i. Удаление u_i, R_ii←R_ii+q_i и α_i←α_i+q_i/2 сохраняет
весь law наблюдаемой RV и её будущие conditional means. Аналогично iid
общий state поглощается в R←R+λλ′Var(z) и соответствующий α-shift.
Каноническая reduction удаляет такие white states; это quotient одной
прогнозной модели, а не scientific STOP. Латентная экономическая трактовка
при этом не идентифицирована и не нужна для F_i,h.

Другое дело — два механизма с одинаковой доступной конечной историей,
но разной будущей persistence/clock: их будущие μ не становятся равными
из-за хорошей likelihood fit. Слабая идентификация требует честно показать
неопределённость прогнозного функционала, а не выбирать историю с нужным
h22. Ни измерительная точность, ни variance latent state не получают
физического названия без ограничений или независимых measurements.

Finite ML на границах требует честной численной процедуры до карточки:
near-unit persistence, q=0 и граница PD не превращаются в скрытый floor/
новый penalty после счёта. Likelihood по θ не выпукла; малый gradient не
сертификат глобального ML. Отказ численной процедуры сохраняется отдельно
от научного вывода. При этом ненужная latent gauge/singular curvature не
причина запрещать одинаковый устойчивый observable forecast functional.

## Один различающий DEV, граница новизны и перенос

Литературное имя «dynamic factor/Kalman» не ново. В COMMON729 [К732](../kartochki/K732_krug729.md)
фиксировались прежние личные XP prior/параметры; один общий U вводился в
разные координаты текущей инновации через Schur-формулу при одинаковом
сегодняшнем законе. Для горизонта менялась ковариация сегодняшнего факта
с будущим риском. Здесь A/H/Q/R совместно обучаются по temporal likelihood
всех17, posterior переносится через даты и один закон даёт все h.
JOINT581/764/796 переносили response slopes/штрафы между задачами; этот
process likelihood не является их переименованным ridge. [Точечный code audit](A_NOVELTY.md)
подтвердил различие ближайшего пула; daily propagation и Jensen уже были
в517/592, сами по себе не новы. Абсолютное отсутствие аналога не доказано.

**Литеральный nested dynamic-diagonal control**: λ=0, без persistent common state, при том
же допустимом R, личных AR законах, ML objective, past daily rows/receipt,
масках и π. Он сохраняет instantaneous cross-covariance и всю доступную
свежую RV. При полном R остаётся cross-name posterior noise-denoising:
это НЕ no-sharing control. Разница проверяет дополнительный persistent
common state, не все формы sharing и не ускоренный доступ
одной модели к labels. Нулевая общая нагрузка — boundary с неидентифицируемым
φ_g: не использовать обычный Wilks/p-value. Единственный main-кандидат
сравнивается с этим control и прежними сильными baseline по исходным gates.

LJ остаётся ориентиром качества; 841A/LJ не является matched dynamic
control: paired-known teacher measure и raw-process measure различаются.
Сравнение только с841A смешало бы новые данные обучения и cross-name связь.
Модель может обновить state сразу после одной daily RV, не дожидаясь
созревания старой h22 forecast-label. Это возможный механизм более раннего
отклика относительно834/teacher-head, а не обход delay: h22 transition-law,
mean reversion и непредвиденные innovations всё равно неопределённы.

## Главный falsifier: лог-моменты не равны физическому среднему без закона

ML в Gaussian log-space обучает law log RV. Формула exp(mean+variance/2)
есть ordinary mean ТОЛЬКО при объявленном полном lognormal law. При тяжёлом
хвосте/смеси с теми же log-моментами E[RV] может быть иным. Mean adjustment
исправляет внутреннюю математику, не доказывает эмпирическую калибровку.
Повышенная P/R не является автоматически полезной uncertainty-premium.
Matched diagonal использует ТОТ ЖЕ emission law. Прежняя LJ и положительные
mean-only baseline остаются обязательными контролями ordinary QLIKE;
улучшение past loglikelihood не заменяет их. На уже выпущенных зрелых
прогнозах отношение Y/F и его исходные target-date вклады описывают mean
miscalibration без нового p/порога/fit. Если mean неверно переносится,
не добавлять постфактум variance multiplier/intercept: отвергается этот law.

Положительный MEM мог бы прямо задать r=μ ξ, E[ξ|прошлое]=1 и
μ_(d+1)=ω+Bμ_d+C r_d с условиями положительности/устойчивости. Тогда
Eμ распространяется через B+C без lognormal Jensen identity; QLIKE может
быть mean-QML без утверждения всего Gamma/lognormal распределения.
Но это другой observation-driven процесс, не доказательство корректности
нынешнего latent filter: missing observations и clock также требуют модели.
Здесь MEM НЕ регистрируется вторым кандидатом и не выбирается по841.

Никакой oracle-capacity результат не доказывает переносимость. Потенциал —
меньше variance оценок общего persistence/быстрее causal state recognition;
провал — неверная Gaussian/white-noise/clock структура либо неустойчивые
loadings. Gamma/MEM лучше допускает асимметричный conditional mark law,
но даёт негауссов posterior и требует отдельного approximation design;
здесь она НЕ второй кандидат. Один raw packet и один точный Kalman core
обслужат сразу все h, без51 решателя или нового approval framework.
