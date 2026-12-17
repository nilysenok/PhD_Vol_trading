# Canonical query universe: конкретный STOP до projection

17.12.2026. **MORNING_QUERY_AXIS_UNKNOWN**. Ни raw panel, ни closed
export заново не проецировались. Это не отсутствие forward forecasts:
предыдущий независимый audit уже доказал 26 файлов и metadata joins.
Новая обязанность — независимый ex-ante query universe — пока не закрыта.

## Что именно подписано и чего в подписи нет

Own production driver `run_backbone` принимает `provider.origins(q)`
как **exogenous query calendar**. Он проверяет одномерность, строгий
порядок и нахождение в квартале, затем выдаёт всем names один origin.
Это корректный интерфейс, а не реализация source calendar. Паспорт
own_lj_production/PASPORT.md явно говорит: «Реальный source provider
отсутствует». Источниковые required axis/range в scaffold ещё pending.
Подписанная annual chronology не заполняет эту зависимость автоматически.

Own dev replay `own_lj_core.replay` выводит dates из unique(frame.date)
для observed S01 frame, затем выбирает квартальные origin и universe17.
Для уже разрешённых dev2016/2018 это проверенный ретроспективный issue
axis. Он не является ранее подписанным production ex-ante календарём
full2017–2025 или отдельного test2019. Его подпись нельзя расширять на
новый domain, а observed date нельзя молча заменить на before-origin
session schedule. `bv558.matrix` дополнительно проверяет численные raw
поля и принимает dev endpoints; вызывать его здесь запрещено и не нужно.

`screen591` принимает только endpoints2016/2018. `krug39_41_core.PRICE`
указывает конкретный S01 period2 parquet, но наличие пути не доказывает
календарь его origin. Этот файл в новой задаче не читался даже metadata.
Так избегаем создания нового query universe из realised sessions.

## Почему closed export не закрывает эту обязанность

HAR-J ct_dvizhok.forecast/run_test используют finite y_h при формировании
te. Это target-conditioned правило выпуска файла, но не доказательство
утечки информации в само численное f. Для delivery проверки нужны два
независимых объекта: заранее предписанный query grid и exported keys.
Если они совпадают, можно установить extensional delivery на всём grid,
несмотря на формулу te. Пока первый объект не определён, нельзя вывести
его из второго или использовать export absence как утренний NA signal.

В частности, min/max origin2017–2025, universe17 и одинаковые размеры
нескольких файлов не исключают общего пропущенного session. Равенство
закрытых sources между собой не является доказательством независимого
query coverage. Exact17 × union exported dates также не независим.
Exact17 × observed S01 dates не выбирает finite Y, но всё ещё требует
отдельного доказательства, что сам session axis был предписан утром.
Мы не объявляем это невозможным; в разрешённых доказательствах такого
concrete axis/source-contract пока нет.

## Точное условие продолжения, без новой модели и final outcomes

Нужен committed metadata-only origin manifest / provider contract для
двух domains: full2017–2025 и test2019. Он должен задать фиксированные
17 имён, origins с историческим clock предписания session, правило
праздников/внеплановых закрытий/добавленных торговых сессий и SHA источника.
Если предусматривается календарный fallback, его информация/clock и
поведение задаются до сравнения с exports. Будущие tp/Y/finite checks,
числа forecast и historical missingness не определяют этот universe.

После независимого допуска такого manifest разрешённый metadata compare
из PLAN может выписать expected/missing/extra/duplicate keys отдельно
по branch/h/component-version и доказать покрытие либо назвать failures.
Тогда full h22 LG четыре missing keys из прошлого audit сравниваются с
именно этим universe, а не удаляются. До этого их causal classification
остаётся **UNCLASSIFIED_EXPECTATION**, не DOMAIN_INELIGIBLE.

**DOMAIN_INELIGIBLE**: query вне заранее подписанного source/version
usage domain. **EXPECTED_DELIVERY_FAILURE**: query внутри него, а
обязательный export отсутствует; STOP, не posthoc subset или silent
fallback. Отсутствие proof самого calendar — третье состояние
**MORNING_QUERY_AXIS_UNKNOWN**, оно не разрешает ни одно из первых двух.

Даже будущий extensional PASS докажет только доставку на заданном grid:
не HP/feature clocks, не f>0, не численные targets, не quality/DM цели
и не actual final read/admission. Closed models/scaffolds не менялись.

CHECK: `python3 -W error docs/plany/gibrid/source_closed_forward_origin/check.py`.
Проверка только source-code evidence/metadata flags; panel values и
26 exports не открывает. RESULT.json содержит explicit STOP и read=0.
