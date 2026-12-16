# Продолжение Г-006 — 17.12.2026

Цель владельца: все исходные цели гибрида, без ослабления критериев.
Работать только в gl3-v-gibrid. .claude, закрытые компоненты и текст
диссертации не менять; full / тест 2019 / OOS не открывать. Ранние
ветви full/T2019 здесь означают development 2016/2018, не новые тесты.
Модель H152_P22 не менялась. До quality 836 счётчик root был 223142;
после выпуска 756 оценок ожидается 223898. Реестр ведёт root.

831 и 835 закрыты отрицательно, независимо проверены; допуск 0/6.
833 — только фиксированная диагностика profile/scale и смены опоры,
без нового transfer-прогноза. Отчёты и исходники соответствующих кругов
сохранены. Не повторять ratio-transfer или скрытно заменять Y/LJ на Y/B.

Текущий 836: К839 и финальная критика зафиксированы 2f6c4dd96;
source narrow + July extension, helper bank API проверены root.
Выбрана expanding causal схема, не frozen83 до 2018. Начальный банк
83 joint origin / 3 capture; далее каждый block-cut пополняется только
зрелыми Y/B. H(s) прошлого берётся из собственного предыдущего fit,
не пересчитывается сегодняшним банком. q0 фиксирован median(initial83).
Исторические H калибруются только ordinary native Y/LJ_h.

Источник: только доказанный last captured VVIX percent + настоящий
row age; capture local date < origin. Никакого daily backfill или
маскировки старого возраста. NFCI/другие новые источники сюда не включать.

Текущий signed export early_836: 108 NPZ (18 bank, 18 query,
18 nuisance, 54 native), 75 МБ. Support 6/6: full 3/4 и внешний,
T2019 11/12 на h1/h5, 10/12 на h22, плюс внешний год.
4860 fitted ordinary heads, max gradient 9.99e-12. Матрицы14 padded,
головы N/A/V/M/Q/K, source candidate V. Fitted=false — beta0,
certificates=NaN и общий LJ fallback; это не сертификат оптимума.

Первый schema-run сохранён полностью STOP_SCHEMA0. Он логарифмировал
unknown H=B placeholders до маскирования, но не использовал их в fit
или выдаче. Исправление: raw_features и current normalize только на
H-known; unknown raw NaN, query_X помечен как placeholder. Проверены
точно неизменные known raw, нормировщики, beta, certificates и все
прогнозы; 144 unknown query-name rows. check_schema.py повторяет proof.

Root зафиксировал core/inputs/STOP 215b1cbd4, повторил с -W error
support6/6, audit54/54, schema equivalence и обе синтетики PASS.
Guarded scorer evaluate836.py отдельно зафиксирован 21a56ce21.
Он рассчитает 756 ledger только после review_836/validation.json PASS54,
anchor_provenance54 и support6/6. До independent end-to-end / rootCHECK
его НЕ запускали. report836.py подготовлен, не запускался.

Ожидается независимый полный replay от собственных bank/query/H через
normalizer/solver к 462060 финальным новым прогнозам. Reviewer прямо
проверяет tiny-range amplification, не только frozen primary H.
При расхождении улучшать численное суммирование/solver, не допуски и
не модельные параметры. После PASS и rootCHECK качество разрешено
зафиксированным scorer без нового вопроса, затем независимые metrics,
глубокий отчёт и коммит root.

Core: warm836.py (helper research), queue836.py, ordinary836.py,
screen836.py, audit836.py, evaluate836.py, report836.py.
Проверки:
python3 -m models_v2.gl3v.gibrid.screen836 --support --check
python3 -m models_v2.gl3v.gibrid.audit836
python3 docs/plany/gibrid/deep_836/check_schema.py
python3 -m models_v2.gl3v.gibrid.queue836 --self-test
python3 -m models_v2.gl3v.gibrid.ordinary836 --self-test

Схема всех полей: SCHEMA.md. Точный prequality список:
FILES_BEFORE_QUALITY.txt; новый report836.py пока отдельным файлом.

После полного end-to-end PASS reviewer (54 / 4860 / 462060,
maxrel 6.65e-13) и root-повтора с -W error независимая цепочка
зафиксирована 88f4a69e0. Root разрешил quality. Первый release прочитал
current-y первого блока, но остановился без durable таблиц:
legacy evaluator зарезервировал suffix V как wrapper с парной F.
Это ошибка adapter naming, не модель. STOP_QUALITY0 хранит trace и факт
current_y_read=true. После него нельзя писать, что y вовсе не читались.

Исправлен только локальный alias V836 внутри legacy evaluator;
ledger/groups возвращают V, массивы и hashes исходные. Синтетика всех
шести имён против ручных masked M17 QLIKE/RMSE/MAE, групп и SHA PASS.
Ждём root-коммит этого технического исправления, затем повтор release
без пересчёта модели или выбора по y. Регистрация остаётся756, root
ведёт счётчик. До этого quality tables отсутствуют.

## Итог после повторного выпуска

Alias patch и STOP_QUALITY0 зафиксированы f3bebe48d; root повторил
синтетику всех шести имён с -W error. Повторный release завершён:
756 ledger, 18216 daily rows, 6 решений. Качество независимо проверено:
756 ledger / 1078140 forecast SHA entries / 18216 days / 6 decisions,
допуск 0/6. Все исходные имена и SHA, включая V, подтверждены.

V хуже L_J, F835 и no-value N во всех шести годовых сочетаниях.
Добавление age/calendar и отдельной личной калибровки A ухудшает N
во всех шести. Точное fixed-pair разложение A−N показывает: в 2016
локальное направление полезно, но выпуклая цена полного шага выше
линейного выигрыша; в 2018 сам линейный выигрыш отрицателен на всех h.
Это диагностика уже выданных прогнозов, без выбора нового шага.
A−N также включает refit общих коэффициентов; причинно приписать
весь вред только calendar или только private коэффициентам нельзя.

Источник VVIX не объявляется бесполезным: это отрицательный результат
конкретной expanding Y/B → native Y/L_J процедуры с редкими capture.
Новый NFCI/ANFCI канал в 836 не включается. Перед ним нужен отдельный
нативный metadata/support пилот и новая карточка; wrapper 836
не переносить автоматически. H152_P22 остаётся основной.

report836.py и --check PASS: 72 daily-sum и 36 profile identities,
24 direction/cost identities. Независимая сверка глубоких таблиц PASS:
24 direction_cost, 36 profile, 36 action, 108 source-state,
2 coverage и 72 concentration. Release --check с -W error PASS.
Последующие действия — root фиксация quality
и отчёта, затем отдельный архитектурный пересмотр нового источника.
