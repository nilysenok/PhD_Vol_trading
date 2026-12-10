# C106: независимый semantic review до кода/счёта

Текущий статус: **SEMANTIC GO для draft411 с SHA ниже**.
Первичный вердикт был NO-GO до закрытия B1–B7. Это semantic review,
не synthetic PASS, не расчёт R/V и не проверка прибыльности.
Рецензент не автор карточки/моделей C106. Прочитаны draft,
c106_literature_shortlist и конечные определения C100–105.
Код/котировки/модели/fit/результаты C106 не читались/не запускались.
Публичные PDF заново не открывались: source claims проверены
на согласованность с сохранённым первичным shortlist, не выдано
второе независимое подтверждение полного текста литературы.

## Что определено достаточно точно

M1 причинно задерживает экстремум до правого m-го close;
строгие ties, непрерывные positive-v слоты и compressed list
исключают восстановление рисунка задним числом. Первый qualifying
arm фиксирует B/head/target, новые паттерны его не улучшают.
Historical W_L2 берётся в момент L2, не при подтверждении.
После arm cross только на следующем positive-v close;
предыдущий positive close сравнивается с тем же frozen B.
Это causal правило, когда state reset/initialization уточнены ниже.

M2 не использует full-series gamma источника. Размерность gamma
— цена на пару; Z±gamma и target Z+3gamma размерно согласованы.
Penetration имеет определённый запрет повторного поиска.
Два завершённых контакта — иной автомат, чем одно first-return.
Но точный набор пар и начальная стадия ещё неоднозначны.

M3 явно НЕ universal-portfolio wealth и НЕ сумма expert net.
G — авторский прошлый gross-log-price score минус unit fees;
dividend/rate отсутствуют только в score, а не в actual книге.
Деление G на17 и веса cash/E1/E2 размерно допустимы.
Softmax конечных scores и неотрицательные expert positions дают
верхнюю границу веса бумаги, когда eligibility masks заданы явно.
Shadow fees и actual abs(delta_x) различаются при netting закономерно.
Теорема Blum–Kalai на эту адаптацию не переносится — верно раскрыто.

## B1. Actual формула противоречит entry quota/маскам

Сейчас y=alpha1*u1+alpha2*u2, но u — unfiltered desired shadow states.
Контрпример: E1 potential-event10:20 погасил UNION, покупки нет;
E2 получил eligible shadow entry11:10. Actual должен остаться0,
а записанная формула даёт alpha2>0. Та же проблема у старой2014
shadow позиции и после actual полного закрытия/запрета новой серии.

Нужно до кода определить participation state a[e,ticker,campaign]
или равноценный полный автомат: когда вклад допускается впервые,
при каком событии сбрасывается, может ли отвергнутый shadow вклад
позже восстановиться без нового eligible entry. Предлагаемая форма
y=sum(alpha_e*a_e*desired_shadow_e), с наблюдаемыми a_e в журнале.
Переходы masks должны исполнять UNION quota, no2014inherit,
no-repeat после actual0 и допуск второго expert внутри активной серии.
Имена переменных/конкретная форма на усмотрение автора, но нельзя
оставить неограниченную сумму и применить исключения постфактум.

Решение должно отдельно разобрать одновременные два potential-event,
первый rejected/вне окна, второй позже, actual flat/active,
старый уже активный shadow expert и новый eligible expert.
При одинаковом времени результат не должен зависеть от порядка E1/E2.

## B2. Первый open даты и alpha availability

«Перед первым raw decision» может означать первый close, но до него
уже есть first open/pending/cap. Нужен однозначный day-start hook:
alpha(d) рассчитывается по exit_time<d00:00 ДО любого open/fill
даты d, без чтения его OHLCV. Это логический календарный hook,
не backfill и не первое наблюдение будущего close.

При дате без raw бара hook может быть ленивым на первом open,
но использует тот же cutoff d00:00. Закрытие ровно d00:00
не попадает в G(d); состояние whole campaign доступно лишь после
его фактического exit-fill, а не запланированного cap.
Открытые кампании не нужно превращать в score по marks.

## B3. Shadow warmup и reuse четырёх центров

Standalone центры1/2 имеют real position/pending2014=0;
shadow разрешает покупки2014 и может иметь inherited carry
через отсутствующий cap-open. Их исполненные positions не один
и тот же артефакт. Нельзя просто взять cut standalone positions
для G или маскировать shadow positions для standalone2015.

Разрешимое решение: одна сохранённая immutable causal eventstream
с двумя явно названными execution states: standalone real2015 и
shadow warmup2014. Для смеси нужен второй state и participation
mask, для метрик центров — первый. Новые финансовые callbacks
ради score не нужны; счёт8 callbacks сохраняется, но sharing
должен включать оба исполнения, hashes/ID и prefix-proof.
Или автор до счёта предлагает иную эквивалентную проводку.
Правило no2014inherit нельзя ослабить ради reuse.

## B4. Полный порядок actual/shadow fills и div increase

На close описан один actual target, а на open — пересчёт после
shadow fills. Нужно назвать, что именно pending содержит:
expert directives/eligibility/cap/alpha signal-date, либо число y.
Финальный actual target может учитывать лишь уже известные
директивы и timestamp/бан фактического fill, а не новый open-price
как селектор. Отмена одного expert entry не должна исполнить
его прежний вклад из pending y.

Запрет actual last_cum_date касается ЛЮБОГО actual increase,
включая вступление E2/alpha turnover, а не только 0→positive.
У shadow запрет проверяется отдельно на фактическую дату входа.
Нужно явно определить отказ/сохранение прежнего x при запрещённом
aggregate increase, где учитывается неисполненная разница и может ли
она появиться позже без нового решения. Нельзя молча fallback
к сумме shadow positions или перенести покупку на другую дату.
Actual decrease/exit не запрещать, комиссия только по исполненному Δx.

## B5. Gamma: точный bar universe и дни без пар

«20 standard-дней; в каждом positive-v close в raw порядке»
оставляет два исполнимых прочтения: только standard10:00–18:59
либо все raw бары этих календарных дат. Разница — другой gamma.
Нужно явно выбрать до кода; рекомендованный буквальный standard
контракт — positive-v M10 только standard окна этих20дат.
Для обеих стратегий одинаковый набор и единицы normalized input.

Отдельно закрепить: даты с v0 остаются в последних20standardдатах;
дают0пар, а не отбрасываются для поиска двадцатого positive дня.
Нужны20дат и N_pairs>0 В СУММЕ, либо минимум одна пара в КАЖДОЙ
дате — сейчас «нет20дней/пар» допускает обе трактовки.
Предпочтительное простое продолжение C105 — первое, но решение
принимает архитектор до фиксации, не по финансовым числам.
Пары adjacent positive closes могут перескочить временную дырку,
так как это прямо «соседние имеющиеся», без выдуманной цены.

## B6. M2 initialization и полный transition table

На initial close «нет события/контакта», однако arm не является
контактом по общему контракту. Можно либо оставить WAIT_ABOVE,
либо сразу ARMED при C>upper; оба соответствуют нынешней фразе.
Закрепить один вариант. Рекомендация: initial close только создаёт
frozen зону, state=WAIT_ABOVE; первый transition со следующего
positive-v close. После этого одна ветка на bar, никаких каскадов.

Полная таблица должна сохранять INSIDE при lower<C<upper,
ARMED при C>upper, WAIT_ABOVE без C>upper; penetration C<=lower
поглощает день. Из ARMED C==upper означает только вход INSIDE;
не bounce в тот же bar. Следующий C==upper уже bounce по
нынешнему замыслу. При n<k и C==upper вернуть WAIT_ABOVE;
для нового контакта необходим последующий strict C>upper.
Инициализация/list/arm/n/cancel/event reset на новую raw дату
не обнуляет открытые позиции/их frozen barriers/pending caps.

## B7. Daily reweight активной actual серии недостижим под cap18

Alpha не меняется внутри даты, а любой carry после пропущенного
18:00 cap закрывается первым open следующей даты раньше всех
прочих действий. Поэтому изменение alpha новой даты не может
перевесить ещё активную actual серию: cap уже должен закрыть её.
Фраза «daily alpha reweight активной actual серии» и обязательный
тест этой ветки противоречат caps. Это не повод добавлять ночь.
Нужно признать ветку unreachable и убрать обещание её activation,
либо точно показать существующий разрешённый сценарий без
изменения cap/приоритета. Реальный turnover от смены expert states
внутри даты остаётся и проверяется независимо от этой ветки.

## Неблокирующие уточнения и новизна

- Для M1 ablation явно сохранить arm-cancel при C<=L2 ДО event;
  price guards относятся к arm-close, не будущему neckline close.
- Задать deterministic numerical policy softmax при finite extreme G:
  underflow к0 не должен незаметно восстанавливать closed actual
  серию последующим изменением alpha. Не добавлять clipping/epsilon
  по R; известные arrays должны попасть в synthetic fixtures.
- Cash вес не перераспределять после rejecting expert entry.
  Actual rate/DPS остаются в основном book; cash score0 не ставка0.
- Первичные гейты/controls/corr/random/без5%/size1 не ослаблены.
  Cash/малые α не оправдывают сравнение с меньшим control.
- k1 neighbour и ablation reuse — один расчёт/один artifact ID,
  не искусственное удвоение attempts. Иные повторы/ошибки учитывать.

M1 отличается от C104 ascending triangle знаком порядка lows,
и от C104 divergence отсутствием требования rising historical W.
Смена extrema method сама по себе новым источником не объявлена.
M2 отличается от C103 Bernoulli first-return отсутствием fit и
двумя разрешёнными контактами той же frozen зоны; от C101 —
ordered reentries/count вместо накопленного corridor volume;
от C102 VWAP min/up/max/down — frozen price zone, не moving V.
M3 отличается от C102 inventory тем, что relative веса двух разных
event-books меняются от их whole past closed outcomes; это правило
allocation, не доказанный третий рыночный источник. При scalar
trace/эквивалентности старым весам новизну не заявлять.
Покрытие ранних1–9/недоступных28–29 не расширялось; их отсутствия
или полного отсутствия синонимов reviewer не доказывает.

## Что требуется для semantic GO

Архитектор закрывает B1–B7 точным вставным текстом без новых
параметров и сообщает reviewer. Затем reviewer читает final card
и отмечает каждый blocker closed/open. Только после semantic GO
родитель может фиксировать предзапись/разрешать реализацию.
Known-answer fixtures особенно обязаны различать rejected union
и shadow fill, warmup execution states, cap before alpha,
div partial increase и gamma/initialization boundary cases.
Даже финальный semantic GO не заменяет независимую синтетику
и отдельный parent historical permission.

Scope disclosure: найденный zadaniya/C106s_setka_razrabotka.md
оказался старым листом Ц106с для круга94. Его старые R-ориентиры
не использованы для параметров/порогов/выводов; V в нём не читалось.
Этот файл не governing task нынешнего C106, изменять его не нужно.

## Повторное чтение исправленного draft403

Текущий status: NO-GO только по остаточной фразе B3 ниже.
Полный исправленный draft403 прочитан, без code/R/V.

- B1 CLOSED: campaign participation a, атомарная UNION group,
  rejected/old/zero-alpha не восстанавливаются без нового entry.
- B2 CLOSED: alpha hook перед любым open, strict <d00:00,
  никакого score по ещё не исполненному cap.
- B3 PARTIAL: два state и immutable events закреплены, однако
  standalone2015 описан одновременно fresh2014=0 и «inherited серия
  cut до observed0». Последнее допускает зависимость нового
  standalone2015 entry от shadow2014 carry. Нужно явно заменить:
  standalone fresh2015, cancel old pending; shadowcarry/observed0
  не блокирует новый standalone2015 potential-event/entry.
  Legacy control cut и mixture participation старого shadow ID
  остаются отдельно, их нельзя применять к standalone state.
- B4 CLOSED: pending directives/intents, open five-step порядок,
  all actual increases под div ban, нет stale target/residual retry,
  decreases/exits выполняются, actual fullclose блокирует новую серию.
- B5 CLOSED:20 observed standard дат включая zero-pair dates,
  positive standard bars, N_pairs>0 в сумме, frozen normalized gamma.
- B6 CLOSED: initial только WAIT, один transition, equality/reset
  policy исчерпывающая; позиции/caps при date reset сохраняются.
- B7 CLOSED: daily active alpha reweight признан недостижимым,
  cap приоритет не изменён; новой ночи/holding не добавлено.

Также закрыты неблокирующие ablation cancel/guards, deterministic
softmax underflow/no-clipping и cash без renormalization.
Rate view больше не ждёт решения владельца: exact policy/action/
audit ссылки и SHA закреплены архитектором по решению parent;
review не пересчитывает/не меняет rate inputs и не утверждает R.
После точной замены B3 достаточно перечитать изменённый фрагмент
и зафиксировать final card SHA; остальные параметры не меняются.

## Финальное закрытие B3: SEMANTIC GO

Перечитан исправленный фрагмент draft411 и common open priority.
Standalone явно fresh real2015, old pending2014 отменены;
shadow carry/observed0 не блокирует его новый2015 event.
Cut-to-observed0 относится к legacy controls и mixture participation
старой shadow серии, не к исполнению standalone. B3 CLOSED.
Single-net-transition actual теперь явно имеет приоритет над
общей фразой exit-before-entry: shadow exit не создаёт виртуальный
промежуточный actual0 при simultaneous surviving/new contribution;
actual cap действительно закрывает и блокирует. Это согласуется
с ранее закрытым B4, не меняет price/entry/cap параметры.

Closing matrix: B1 CLOSED; B2 CLOSED; B3 CLOSED; B4 CLOSED;
B5 CLOSED; B6 CLOSED; B7 CLOSED. Semantic GO только для:
kartochki/C106_DRAFT.md, 411 строк, SHA256
0bd18ddf86feac32c966aa1030ceef37d4e6186b448ac3faf289bb40732edb0a.

Это разрешение передать exact definition на parent фиксацию и
реализацию, не synthetic PASS/финансовая независимость/R/V GO.
Изменение этой семантики после fixation требует повторного review;
гейты/параметры/центры финансовыми числами не обосновывались.
