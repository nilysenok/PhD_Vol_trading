# Гейты круга 43 — объявлено 11.12.2026 02:27:11 MSK

G1 Три гипотезы до счёта.
CHECK: коммит карточки root до расчётов, сверка с историей 1–42.
EXPECT: TR рынка, перекрытие диапазонов и возраст максимума различны;
неизвестные результаты 42/новых ворот не использованы.
Сетка 12 dv+12 raw,17 тикеров,выбор толькоdv.
EVIDENCE: CLOSED: карточка/Л76/GATES43 commit cbfd17598 до моделей43;
source43 зафиксирован e98021cb… до реальных43 данных. Три семейства
TR/overlap/age,12dv+12raw; исторический CAP121 сохранён. Источник
proverki/precount43/MANIFEST.json и prereg SHA564e2eea…; реальные
разрешённые data-only проверки не вычисляли модели/параметры/результаты43.

G2 Синтетика и мутации формул.
CHECK: pytest tests/test_trend_cel43.py -q и журнал мутаций.
EXPECT: известные ответы; нет двойного дивиденда,mean16,будущего
календаря или неполных окон. Каждый фильтр меняет дни, мутации найдены.
EVIDENCE: CLOSED (synthetic): финальный parent
/tmp/trend43_parent_synthetic.log,35 passed,1 deselected,39.18s,exit0;
source43 неизменён. Отдельный cold portability1passed проверяющего.
Предшествующие fixture-ошибки и их причины сохранены в /tmp/trend43_tests;
fullcopy не выполнен, не выдаётся за закрытие G6.

G3 Причинность и независимость.
CHECK: полный независимый симулятор допускаемого dv-кандидата,
порча будущих rawquotes/div/rate/index в разрешённой разработке.
EXPECT:17 историй,обе половины,next;прошлые P/G/C/E/M неизменны;
TR только прошлый,ночной результат не переписан,веса≤1.
EVIDENCE: CLOSED (финальный eligible dv B20): независимый own17 barsim
и parent repeat42290 exit0 BYTE-EXACT, JSON6a56d2ea…;
PROVERKA43.md и proverki/proverka43_result.json. P/G/Gnext/E/M/scale
diff0,C8.67e-19,full/halves/next1.286/1.100/1.687/1.294;
порчи raw/cash/rate/index после2018/2020 дают prefix/weights0,
maxweights1. Остальные23 не имели полной own barsim: все24 доли/K
пересчитаны, отрицательные A/C отдельно отвергнуты по orig17 floor.

G4 Неизменность истории и источников.
CHECK: byte prefix реестра,SHA старыхparquet,24 новыхимени,
повторappend,git status запретных путей,Arrow-фильтры до чтения.
EXPECT: старое идентично; нет новых источников,heldout или 2022+.
EVIDENCE: CLOSED: parent stagedrun24 exit0/frozenexact; guarded transfer
manifestf2b9ccd7… drybefore0/source12+tests7+audit6 exact/dryafter0/writer0.
ROOT2529→2553 byteprefix exact, resultSHA7b2d335a46792e3b5036f823840b871f495ef9df17ce32b811f405f8a1429b58;
gate122/layout/старые6trainseries сохранены. Train Arrow bounds и3frameSHA
совпали с pre-count; новых2022/heldout bars не читали. CARD44/doc-only
6004 delta отделена от historical4bc pins; source43/CAP121 не менялись.

G5 Строгий dv-only исходный критерий.
CHECK: независимые orig17/calendarret,контрольS4x,лаги/мера/K;
raw остаётся диагностикой,У6/дубли/резерв.
EXPECT:0 расхождений,пороги не ослаблены;не более 1 dv наидею и 3 на круг;
нет cash-interest в profitdays,meanactive не выдан за mean17.
EVIDENCE: CLOSED (разработка): PROVERKA43.md/parent BYTE-EXACT result.
Все24 orig17/active/без<30/K/граф/лаги сверены, maxerror4.71e-9;
floor51.882352941176464 прежний. Кандидат только Bove20q50+dv:
wr52.62941176,retcalendar26.33261589. У6 по101distinct historicalS4
из122metadata включая122:0 near-duplicates; ближайшая common.97544/
corr.95740. Остальные семьи пусты, raw справочный, резервB10 не нужен.

G6 Полная интеграция.
CHECK: root --check и полный pytest tests/test_trend_*.py -q после правок.
EXPECT:OK,0failed,0errors;дождались конца,тесты не ослаблялись.
EVIDENCE: CLOSED (финальный полный набор): parent26829 exit0, три actual
кода[0,0,0],83файла/1816uniqueJUnit/1812passed/4прежнихskip/0fail/0error.
Результат /tmp/trend43_full_retry_three_phase/TERMINAL.json,
SHA1186ee15e475ef51bceb4b97d058f53f0c4531fa42754a9a0c81fa075e7fa3c0;
manifest6e4f950a…,4386protected/source/data/tests afterexact,2808.05s.
Root независимо прочитал все3JUnit и подтвердил количества/уникальность.
Набор выполнен serial pereschet(Pool2), затем41+41files parallel;
это не single-process full. CHECK58452 exit0:122,OK.
История до финального успеха: CHECK88122 иfullcopy27960 исходно упали только
из-за8provenanceстрок порядка dict в isolated artifact. Штатный source
cmd/check корректен, report-only repair1ca выполнен безизмененийкода,
метрик/численных данных/проверок; PROVERKA43_REPORT_REPAIR.md.
Parent retryCHECK12169exit0,122OK; fullcopy97067exit0,1passed161.27s;
35canonical synthetic passed доисправления, ихкоднеизменён.
Parent FULL ROOT43 session53691 завершён exit1:1811passed,4skipped,
1FAIL свежести CEL_ITOG3,5282.07s; /tmp/trend43_full_pytest.log.
Причина report-only: после72registry строк41–43 не обновлён§5 счётчиков/DSR,
все прочие секции byteexact. Parent public --itog3 session68118exit0
обновил только DOC204b0b00…, точно expected из фактического full failure.
Failed freshness node91788exit0:1passed; CHECK58452exit0:122,OK.
Source/tests/CSV/series неизменны; тесты не ослаблялись и не исключались.
Source/metadata peer6/6 и parent21tinyguard checks предшествовали запуску.
Три фазы завершились:22passed1skip;886passed1skip;904passed2skip.

G7 Передача, отчёт и открытия.
CHECK: допускающий отчёт/пропуск коммитом до открытия,повтор после,
ZHURNAL/CIKLY/PEREDACHA,счётчики/DSR/знак,две меры,таблицы≤60.
EXPECT: ограничения/пропуски данных явны;все 8 исходныхцелей для победы;
не объявляется OOS или официальный TR-индекс.
EVIDENCE: PARTIAL до открытия123: независимый допуск разработки и
parentrepeat сохранены; full G6 закрыт. Metadata prepass5820 exit0 до
любых lifecycle edits: receipt /tmp/trend43_open_prepare/preflight123.json
SHA4e65ccb55d3931293460ab32926a8ee69bcf255844c597f9ad5b2bdccd5de8b9.
Одна строка пропуска P43 дописана; commit/finalfreeze обязательны ДО
public --vorota. Новых ворот после122 ещё нет; postopen/report pending.

Обновление после открытия: public12310290exit0; --svod/--itog3/
--check81067(123OK)/original17write+check0. Postproof54015305… PASS,
alloldCSV/series/sourceexact,6newsavednamesexact,no reviewrequired.
Independent oracle123+parent36989 BYTE-EXACTc6a80214…,веса<=1,
future2023/2024prefix0. PRIVATE RFendpointguard corrected после
RED1fail7pass→8GREEN,source15+own2unchanged; financialROOTне менялся.
OTCHET43.md+proverki/report43/result.json parentrepeat22367 exact;
N2782/2657attempts/123+2views,sign107/138,DSRcurrent. Best122не сменился,
цель7из8;43мера2.073% хуже0.755%. Архив PROVERKA123.md/opening123.
Операционные проверки закрыты; сводный отчёт43–45 будет после45
или немедленно при новой планке. Не объявлять весьпоиск завершённым.

G8 Pre-count A: старый календарь и безопасные корпоративные единицы.
CHECK: до симуляции сверить принятый cash-unit договор,provenance/SHA
цен и выплат,согласованность недивидендных сплитов/консолидаций;
синтетика ВТБ/unit/DPS/tax без повторного преобразования.
EXPECT: отсутствие события в принятом календаре означает0 по прежнему
допущению,не новая сертификация полноты. Missing/unreadable/quarantined
источник или небезопасный raw-reference => A block/error до root решения,
не обход условием warmup. Global17-reference разрешается отдельно;
первая торговая симуляция1бумага,без smoke-append,без single-name индекса.
EVIDENCE: CLOSED (pre-count, не торговый допуск): parent1data-only
precount exit0,mechanicaltrue,cash/rate exact,frozenexact; отдельный
parent1IRAO/SBER bounded unit-probe exit0.14 exact archived files
в proverki/precount43/ повторены parent. PROVERKA43_DATA.md содержит
отдельное принятие root до0моделей43: IRAOH1×100 НЕисправлен, но
конкретный jump через18missingglobaldays исключается GLOBAL17
invalid endpoints и полным последовательным W-window. VTBR oldcash
и single tax согласованы; новая внешняя полнота не сертифицирована.
Исходный BLOCKED JSON сохранён без правки. Разрешение только на
будущий onepaper smoke после frozenrunner-review и коммита архива;
controls/full17/count43 пока не разрешены, автоматического перехода нет.


Снимок объявления: cap43=121 до открытия 122; canonical ROOT40 —
2481 строка; staged42 — 2529 строк в /tmp, ещё не канонический.
Не смешивать эти входы. HEAD/SHA исходного снимка фиксирует root
до запуска после нужной интеграции. ROOT source/data freeze не менять.
Файлы: `zadaniya/L76_cel_krug43.md`, `GATES43.md`.

Уточнение pre-count A по статическому аудиту RAW_REFERENCE_REVIEW:
проверяются cash amount, даты и корпоративные единицы относительно
СУЩЕСТВУЮЩЕГО денежного расчёта. Дневной TR и H1-реинвестирование
движка не обязаны давать одинаковые доходности: conventions различны.
Не требовать новой внешней сертификации полноты старого календаря.
Новая неподтверждённая нормализация запрещена. Если внутренний
cash-unit договор не сходится, A заблокировать ДО ЛЮБЫХ моделей 43;
замена — только отдельная amendment до всех результатов 43.
Статический аудит в /tmp/trend43_design/RAW_REFERENCE_REVIEW.md;
его числовой pre-count gate пока не выполнен.
