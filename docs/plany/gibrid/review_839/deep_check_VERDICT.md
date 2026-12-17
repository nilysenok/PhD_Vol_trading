# Deep839: независимая фактическая сверка PASS, модельный допуск 0/6

Root разрешил только fixed dev2016/2018 после independent fit/quality PASS
и complete primary report. Проверены54 immutable exports и все15 таблиц:
85986 строк, включая43860 profile rows,14580 singular values и14280 exact
issuer/target identities. Forecasts/fit/амплитуды/пороги не менялись;
final2019/full2017–2025/OOS и новые source quotes не открывались.

## Что фактически установлено

S проигрывает K на всех6 внешних срезах. K использует тот же S fit и
фактический common q, заменяя только private query q на q0: это не новая
оценка и не random placebo. Ordinary delta S−K положительна:
2016 h1/h5/h22:0.000459/0.000796/0.001650;
2018:0.000157/0.000137/0.000678. Личный action реально существует,
но его устойчивый полезный прогноз данной конструкцией не подтверждён.

S−I улучшает все3h2016 и ухудшает все3h2018. На2018 число имён с
положительным M17-вкладом S против I равно7/6/5; против K —7/8/6.
S−C также ухудшает все3h2018. Это не просто неустойчивая сводная величина:
одинаково негативный transfer виден у matched refit и same-fit query control.

На каждомh2018 linear gain S/I отрицателен, convex cost положителен.
У S/K linear gain отрицателен на всех6 срезах. Для фиксированного выданного
log-direction d=log(S/control) gain(t)=sum w[rho*(1-exp(-t*d))-t*d]
вогнут по t, gain(0)=0 и gain'(0)=linear_gain<0. Следовательно, НИКАКОЙ
положительный t на ЭТОМ фиксированном log-path не обгонит control на том
же срезе. Это аналитическое следствие проверенных fixed-direction tables,
не выпуск scaled forecast, не grid шага и не утверждение о retrained δ.
Неудача здесь не сводится к одной чрезмерной амплитуде.

## Профиль, масштаб и концентрация

В2018 S/I наh1/h5 улучшает profile(-0.000117/-0.000176), но ухудшает
scale(+0.000466/+0.000959); обычная QLIKE становится хуже.
Наh22 ухудшаются оба вклада:profile+0.000550,scale+0.001309.
Знак profile нельзя выдавать за улучшение обычной QLIKE.

S/K h22 в2016 ухудшает profile на0.002027, хотя scale улучшается
на0.000377; суммарная ошибка всё равно выше на0.001650. Sum-zero δ
не означает zero QLIKE scale: verified raw/clipped identities разделены.
Origin и actual-target-date decompositions здесь совпали численно;
это не две независимые репликации.

Небольшой2016 S/C gain h1/h5 исчезает после удаления лучшего одного
origin. h22 gain S/C остаётся после удаления лучших5; S/I h22 тоже
сохраняет положительный gain после5, тогда какh1/h5 S/I — нет.
Это descriptive концентрация заранее фиксированных forecasts. Удаления
не меняют admission mask и не создают новую модель/эпизодный score.

## Это не отсутствие данных или механическое rank failure

Во всех6 внешних срезах17 private-active имён, rank32/32, fallback0,
по52 query weekly states. Донорских vintages37 для2016 и111 для2018.
Finite numerical rank не доказывает экономическую силу источника, но
отрицательный outer результат нельзя объяснить отсутствующим input или
нулевым action. Borrowed/common-only группы и исходные17 знаменателей
независимо проверены во всех54 блоках; они не подменяют private breadth.

Точные target vectors показывают зависимость горизонтов. Например,
лучший S/K origin2016 наh1=12 октября и наh5=6 октября соответствует
одной target session13 октября у17/17 имён. Лучшие S/I h5=8 апреля и
h22=16 марта2016 относятся к одной target session15 апреля. Это общие
эпизоды, не независимые подтверждения. Проверен весь exact vector,
а не только модальная дата; новые episode-deletion оценки не считались.

## Техническая приёмка и границы

Attempt0 остановился на RuntimeWarning внутри numpy.pinv matmul.
Исходный log и deep_check_STOP0.md сохранены. Исправлен только независимый
checker: тот же SVD inverse/anchored threshold через explicit contraction,
без подавления warnings. Pure regression и authorized replay затем PASS.
Модельные coefficients/forecasts/metrics или primary таблицы не правились.

Literal absolute profile/scale differences, ordinary gain/cost, component
linear gains с ОДНИМ whole convex cost, capδ identity, M17 masks, name gains,
borrowed contributions, concentration1/5, source states и reconstructed
rank spectra совпали. Primary report math не импортировалась. Табличные SHA
и54 export hashes сохранены в deep_check_validation.json.

CHECK: `python3 -W error -m docs.plany.gibrid.review_839.deep_check --historical --check`
Pure preparation: `python3 -W error -m docs.plany.gibrid.review_839.deep_check_preparation --check`.

Вердикт относится к этой линейной private NF реакции и зарегистрированным
fixed controls. Не доказаны бесполезность любой внешней информации,
причинность, отсутствие иных классов либо конечные цели Г006.
H152_P22 не менялась; source/model/final gates и
HYBRID_COMPATIBILITY_PENDING остаются в прежнем состоянии.
