# Cboe dated-close contract: a different conditional source, not ALFRED repair

17.12.2026. Только официальные publication/method/history documents,
не CSV/data endpoints или quotes. ALFRED FAIL и исходные артефакты
не меняются. Ни source/model/final admission, ни новая карточка не выданы.

## Документальный положительный результат

**Live indices существовали до нашего early scope.** Датированная Cboe
новость от 27.11.2013 прямо называет VIX и 3-month VXV частью live streaming
term structure SPX. Это сильнее одного нынешнего backfilled history file,
но не проверяет каждую дату2014–2018 или каждый опубликованный close.
[Cboe 2013 release](https://ir.cboe.com/news/news-details/2013/CBOE-Introduces-The-CBOE-Mid-Term-Volatility-Index-11-27-2013/default.aspx)

**Это публикуемые option-implied индексы, не российская physical RV.**
Нынешний term-index method указывает VIX3M=93 days, SPX/SPXW inputs и
sigma×100. Он описывает dissemination примерно каждые15секунд RTH
09:31–16:15 ET, с shortened-session exceptions. Текущий VIX method даёт
сходный RTH interval, дополнительно GTH. Эти версии2026 не выдаются за
полную историческую спецификацию2014–2018.
[Term indices method](https://cdn.cboe.com/resources/indices/governance/Volatility_Index_Methodology_Selected_SPX_Target_Expected_Volatility_Term_Indices.pdf)
· [VIX method](https://cdn.cboe.com/resources/indices/governance/Volatility_Index_Methodology_Cboe_Volatility_Index.pdf)

**Close имеет определённый market смысл.** Current Cboe policies называют
CGIF основным real-time/EOD каналом; последнее значение в dissemination
hours является EOD, если individual methodology не задаёт иначе. Это spot
index close, а не futures settlement/SOQ, не annual variance и не h-session
RV. Публичный VIX history page отдельно предлагает daily closing values,
обновляемые ежедневно; отдельные CSV здесь не открывались.
[Policies §3.1](https://cdn.cboe.com/resources/indices/governance/Cboe_Index_Policies_Practices.pdf)
· [History publication page](https://www.cboe.com/tradable-products/vix/vix-historical-data)

## Почему нельзя обещать unchanged live-history/units

Известен реальный method break: circular IC14-075 от22.09.2014 вводит
SPX Weeklys в spot VIX с06.10.2014; прежний monthly-only расчёт продолжает
публиковаться как VIXMO. Следовательно, нельзя объявить единую неизменную
VIX формулу на всём2014–2018. Пара dated market quotes может использовать
as-reported regime sequence, но не synthetic constant-method rewrite.
[Исторический circular](https://cdn.cboe.com/resources/regulation/circulars/general/IC-CBOE-2014-075.pdf)

Нынешний VIX3M method сообщает launch October2013, а старые сведения о
legacy VXV относят запуск к2007. Обе даты раньше early2014; различие не
нужно разрешать выдумкой для доказательства pre2014 live existence, но
точный VXV→VIX3M ticker/version bridge и весь historical method-change
chain ещё должны войти в source passport. Один нынешний units label или
rename не доказывает неизменность historical calculation и масштаба.

Текущая methodology различает first-value и launch dates и предупреждает:
значения до launch могут быть hindsight backtests. Поэтому earliest date
в файле не доказывает live dissemination. Для2014–2018 уже есть dated live
evidence2013; это не автоматический proof, что нынешний history file
сохранил все именно тогдашние values без последующей реконструкции.

## Ревизии — существенное, а не гипотетически запрещённое свойство

Current Policies §3.3 разрешает recalculation/restatement: real-time
intraday values исторически не restate, EOD values могут retroactively
adjust. Поэтому нельзя назвать нынешний EOD history «never revised» или
first print. Данных о том, какие2014–2018 closes реально менялись и когда,
в этом documentary investigation не установлено. Нет доказанного конечного
correction horizon, после которого любой нынешний close точно совпадает
с value, доступным через два дня. Это current policy, не proof той же
редакции policy во все прошлые годы.
[Policies §3.3](https://cdn.cboe.com/resources/indices/governance/Cboe_Index_Policies_Practices.pdf)

## Один осмысленный новый source scope

Предмет возможной отдельной карты: CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1.
Фиксированный официальный snapshot/version содержит daily closing quotes
по observation date t. На civil morning s используются только quotes
с t<=s−2calendar days, независимо от ALFRED vintage/release date. Lag2
здесь заранее запрошенный условный benchmark rule, не оптимизация по case
октября2018 и не доказанный upload/correction SLA.

Это условный dated-market replay, аналогично явно принятому canonical
dailybar scope S01. Исторический market close event предшествует такому
query; но получение нынешнего исправленного EOD file не доказывает, что
ИМЕННО его numeric version была опубликована тогда. Разрешение этого
условного scope означает допущение такой retrospective canonical data
convention, а не тайное объявление first-publication архивом.

При необходимости timestamp embedding cut00:00 и query09:00 должен быть
заранее явно подписан для этого dated scope. Нельзя выбрать imaginary
physical receipt timestamp. RTH hours дают порядок quote-event→later-day
query при штатной публикации, а не hard bound website/file delivery в
выходные, outages или срок исправления EOD. Два дня не исправляют revisions.

Если первичный протокол требует именно as-published numeric values без
этого допущения, нужна correction-aware first-print/receipt archive;
нынешний canonical close snapshot сам такое требование не удовлетворяет.
Сами §18–19 Г-006 не требуют машинных ingestion logs: совместимость
conditional dated replay оценивается по исходной data convention отдельно,
не добавлением несуществующего требования и не обходом ALFRED FAIL.

Pair должен иметь одну actual observation date обоих closes, каждый со
своим original source/version/hash; unequal dates не превращаются молча
в term shape. Возраст считается s−t. Missing current source row не равен
known market closure; новый API status/fallback задаётся до данных отдельно.
Ни synthetic rescale/variance conversion, ни regime flag, ни способ
переписывать missing source или выбирать оптимальный lag здесь не вводятся.

## Что осталось до bounded dataset/source review

1. Независимо принять или отвергнуть именно conditional dated-close scope.
2. Подписать ticker/version/units/method-history mapping2014–2018, close
   versus settlement, official endpoint/schema и snapshot provenance.
3. До data HTTP зафиксировать bounded metadata-first pilot, без extra
   dataset поиска, payment/auth или автоматической замены источника.
4. Затем отдельный source-only audit дат, completeness, finite/positivity,
   paired date/age и версии; сравнения с ALFRED не использовать для выбора
   красивого источника/лага и не переименовывать его failed test в PASS.
5. Только отдельная source admission позволит prereg finite840 HP/card;
   model qualification/composition/final-quality gates остаются прежними.

Итог: это практически осмысленный ДРУГОЙ marketquote contract. Есть dated
live evidence; нет proof immutable first-print history или универсального
двухдневного delivery/revision bound. Пока documentary feasibility only.
