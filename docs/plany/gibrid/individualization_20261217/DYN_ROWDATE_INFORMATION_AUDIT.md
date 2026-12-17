# Row-origin и доступная текущая RV: code-only audit

**Вывод:** frozen DYN842 сознательно игнорирует RV_origin даже при сравнении
в условной LATE фазе. Новый компонент с теми же θ/π может законно обновить
state по qualified raw≤origin в этой поздней постановке, сохранив исходные
origin/h/targets. Это ДРУГАЯ information policy, не исправление результатов842
и не разрешение на текущую RV при строгом09(origin).
Никакие actual source/fit/forecast/Y/closed metrics этим audit не читались.

## Что устанавливают оригинальные тексты и код

| Свидетельство | Установленный смысл |
|---|---|
| `bloki/G-001_2026-12-08.md`, «Что такое гибрид» | Сведения известны на дату прогноза; параметры/правила только по прошлому. В этом тексте нет универсального09:00 walltime |
| `g006/G006.md` §2, §18–19 | Точно определить информацию/момент, сохранить RV конкретной будущей сессии, fit только по разрешённому прошлому, проверять доступность/задержки/сдвиги. Час09 сам по себе здесь не задан |
| HAR-J sibling `common/data.py:68–76` | y_h=RV.shift(−h), tp_h=date.shift(−h) внутри бумаги; yc_h — отдельная средняя цель, не выбранная point RV |
| `harj_centr/ct_dvizhok.py:22–30`; `harj_k3/k3_dvizhok.py:43–50`; `t1/feat.py:18–38` | Закрытый K14 design содержит jump текущей строки и d0 RV/rolling5/22, заканчивающиеся на t. Это информация после завершения origin bar, а не до09 этой сессии |
| `krug132_134.calculate` → `krug108_110.calculate/daily` | Принятый H152 graph включает RVI текущей p.date: last завершённых intraday bars с end<18:30. Часовое условие бара не равно доказанному времени публикации/доставки |
| `K153_155_krugi150_152.md`, `krug150_152.sums` | Adaptive error history имеет tp<t; некоторые собственные state features строго observed<t. Это не делает current-date закрытые компоненты утренними |
| `state66.design` | Явная исследовательская before-open конвенция: merge_asof allow_exact_matches=False, observed<date |
| `prospective_842/NUMERICAL_CARD.md` §1/4 | STATE9 raw<origin, HELD9 в conditional LATE без нового update, T_h — h-й key строго после origin |
| `dynamic_joint_a/adapter842/state.issue` | while cursor<origin; posterior/state заканчивается origin−1, включая civil propagation через неизвестные дни |
| `forecast842.block`, `arrival.integrate` | Передаётся last_day=origin−1; last_day>=origin запрещён. Personal arrival counter начинается с origin+1 |

Это не доказательство, что у всех ранних исследований был один wallclock.
У старого graph есть смесь strictly-past features и current-date компонент.
В проверенных owner G001/G002/G006 не найдено требования считать К14/H152
в09 именно даты row-origin. Однако отдельное явно действующее поручение
строго09(rowdate), если оно применимо к конкретной ветви, сохраняет силу:
включить ещё не завершённый RV_rowdate туда нельзя. Поздний вариант не
выполняет такую утреннюю задачу под новым названием.

## Две разные оси времени

Пусть t — исходная row date/personal origin, t_i+h — сохранённая future
point-target date. Обычная F_(t+h|t) с RV_t в design естественно означает
информацию ПОСЛЕ origin bar t. Она может технически выдаваться следующей
утром, но одна колонка date=t не доказывает historical issue timestamp.

Если датировать настоящий issue как09(t+1 civil), предыдущая завершённая
RV_t может быть доступна по принятой dated-source convention. Row-origin
при этом остаётся t: ближайший target после t может быть сессией t+1.
Нельзя просто вызвать нынешний STATE9 с origin=t+1: его counter исключит
эту дату и сдвинет target. Issue civil day и native row-origin надо разделить.

В настоящий09(t) RV_t ещё не завершена. STATE9(t) корректно её не использует,
но сохраняет target строго после t. Когда этот прогноз HELD до LATE(t),
информация RV_t уже условно доступна, а собственный прогноз остаётся ранним.
Это осознанная асимметрия: available information и USED information различны.
Её можно описать как один пропущенный origin bar, не всегда ровно один
торговый/календарный день (выходные, пропуски и разные personal clocks).

## Условно допустимый следующий опыт

Один prospective matched state-refresh contrast без новой оценки параметров:

1. Те же frozen cut θ/π, закон, priors, качество source/key, native origins,
   horizons, target values, masks и период. На fit cut по-прежнему raw<cut.
2. На условном τ_t=AFTER_ALL_CURRENT_DATE_INPUTS, до раскрытия целевой RV,
   chronological filter получает один joint batch t из qualified raw≤t.
   Current invalid/missing keys не превращаются в нулевые RV и не сжимают
   ordinal clock. При отсутствии бара latent state всё равно продвигается.
3. Posterior теперь (m_t,P_t); для будущей даты u>t mean распространяется
   на u−t шагов. Counter по-прежнему считает keys ТОЛЬКО после t; RV_t
   не является первым из h будущих наблюдений. Ни shift origin, ни h−1/h+1.
4. Старый HELD9 и новый current-conditioned прогноз сохраняются отдельно;
   старые842 outputs/spec/quality и принятый H152 не переписываются.
   Нужен отдельный future entrypoint, допускающий state_day=t при row_origin=t;
   молча ослаблять нынешний arrival guard или менять source_clock нельзя.
5. Source future-poison/prefix tests требуют invariance к raw dates>t;
   actual future personal target dates не подставляются в integration.
   Conditional dated replay не утверждает first-print/машинную доставку.

Не требуется выдумывать точный historical machine timestamp, чтобы определить
этот conditional experiment. Нужно честно сохранить неизвестность реального
walltime и явно принять availability convention: RV_t/RVI inputs известны
к τ_t, а Y_target ещё нет. Если такая convention не принята для источника,
численное сравнение не становится автоматически ex-ante. Для отдельно
заявленной09(t) политики остаётся запрет на current RV_t.

## Научный предел вывода

Это содержательная missing-information гипотеза, особенно для h1, а не
доказанная причина всех неудач. При верном law дополнительное наблюдение
меняет conditional mean; фактический misspecified lognormal фильтр способен
ухудшить прогноз. На h5/h22 эффект может ослабевать из-за mean reversion,
но не обязан исчезать. H152 использует и другие inputs/RVI, поэтому одно
обновление RV_t не уравнивает все information sets.

B/XP/L_J в прежних DEV — собственные процедуры с другими clocks/историей,
не H152/K14; победа или неудача относительно них не устанавливает результат
относительно accepted hybrid. H152 archive2018 остаётся current-bytes full,
не T2019-validation и не подтверждённая09 опора. Настоящий clock audit
не меняет задачи, source разрешения или нынешний DYN842 verdict; он даёт
один конкретный допустимый prospective contrast до реализации/качества.
