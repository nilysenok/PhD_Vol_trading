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
EVIDENCE: pending

G4 Неизменность истории и источников.
CHECK: byte prefix реестра,SHA старыхparquet,24 новыхимени,
повторappend,git status запретных путей,Arrow-фильтры до чтения.
EXPECT: старое идентично; нет новых источников,heldout или 2022+.
EVIDENCE: pending

G5 Строгий dv-only исходный критерий.
CHECK: независимые orig17/calendarret,контрольS4x,лаги/мера/K;
raw остаётся диагностикой,У6/дубли/резерв.
EXPECT:0 расхождений,пороги не ослаблены;не более 1 dv наидею и 3 на круг;
нет cash-interest в profitdays,meanactive не выдан за mean17.
EVIDENCE: pending

G6 Полная интеграция.
CHECK: root --check и полный pytest tests/test_trend_*.py -q после правок.
EXPECT:OK,0failed,0errors;дождались конца,тесты не ослаблялись.
EVIDENCE: pending

G7 Передача, отчёт и открытия.
CHECK: допускающий отчёт/пропуск коммитом до открытия,повтор после,
ZHURNAL/CIKLY/PEREDACHA,счётчики/DSR/знак,две меры,таблицы≤60.
EXPECT: ограничения/пропуски данных явны;все 8 исходныхцелей для победы;
не объявляется OOS или официальный TR-индекс.
EVIDENCE: pending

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
