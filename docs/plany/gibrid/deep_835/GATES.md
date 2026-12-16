# Гейты 835 — отрицательный исследовательский результат

G1. Проверка повторов и независимая критика; карточка зафиксирована.
CHECK: git show HEAD:docs/plany/gibrid/kartochki/K838_krug835.md
EXPECT: совпадение карточки с рабочим деревом; независимый PASS.
EVIDENCE: карточка, критика и core зафиксированы 0acb34d2a до расчётов.
Поддержка CF / FS определена раздельно, как в 831.

G2. Независимая синтетика и горизонтные источниковые проверки.
CHECK: python3 -m models_v2.gl3v.gibrid.screen835 --self-test
CHECK: python3 -m models_v2.gl3v.gibrid.audit835
EXPECT: нейтральное r, независимость B, отсутствие подмены h.
EVIDENCE: PASS; 54/54 прямых проверок Y_h/L_J_h на физическом
прошлом и квартальных anchors. Новый r совпал с Q-экспортом 828.

G3. Поддержка до потерь.
CHECK: python3 -m models_v2.gl3v.gibrid.screen835 --support --check
EXPECT: воспроизводимые inputs / forecasts; геометрия равна 831.
EVIDENCE: PASS 6/6; родитель повторил. Геометрия stats[..., :8]
точно совпала с 831. Состояния с непригодным X не заменялись нулями.

G4. Независимая проверка inputs / support / forecasts до качества.
CHECK: python3 docs/plany/gibrid/review_835/check.py
EXPECT: 54 файла, все значения и 6 gates совпадают.
EVIDENCE: PASS, 54 файла / 308040 новых прогнозов, maxrel 4.47e-15;
918 personal / 6 gates, двойные source-проверки r и SHA 831.

G5. Исходный допуск и научный разбор, без настройки.
CHECK: python3 -m models_v2.gl3v.gibrid.evaluate835 --release --check
CHECK: python3 -m models_v2.gl3v.gibrid.report835 --check
EXPECT: воспроизводимые таблицы, исходный критерий без ослабления.
EVIDENCE: обе команды PASS. Независимый QUALITY.py: 594 ledger,
847110 значений SHA, 13662 daily, 6 decision PASS. Допуск 0/6.
Групповые состояния t отдельно не объявлены независимо проверенными.
Описательная ошибка action.csv (общий ESS F был подписан как
собственный ESS каждого правила) исправлена в генераторе до сдачи;
теперь ESS по каждому правилу, общая масса названа reference_F_median_mass.
Выдачи, ledger и допуск от исправления не изменились.

Исходная цель владельца не закрыта. H152_P22 не меняется.
Продолжение: отдельный предварительный контракт 836 для sparse VVIX,
с реальным capture-only as-of и источниковой/модельной поддержкой до потерь.
