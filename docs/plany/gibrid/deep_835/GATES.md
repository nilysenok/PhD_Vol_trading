# Гейты 835 до расчёта

G1. Проверка повторов и независимая критика; карточка зафиксирована.
CHECK: git show HEAD:docs/plany/gibrid/kartochki/K838_krug835.md
EXPECT: совпадение карточки с рабочим деревом; независимый PASS.
EVIDENCE: pending

G2. Независимая синтетика и горизонтные источниковые проверки.
CHECK: python3 -m models_v2.gl3v.gibrid.screen835 --self-test
EXPECT: нейтральное r, независимость B, отсутствие подмены h.
EVIDENCE: pending

G3. Поддержка до потерь.
CHECK: python3 -m models_v2.gl3v.gibrid.screen835 --support --check
EXPECT: воспроизводимые inputs / forecasts; геометрия равна 831.
EVIDENCE: pending

G4. Независимая проверка inputs / support / forecasts до качества.
CHECK: независимый скрипт review_835
EXPECT: 54 файла, все значения и 6 gates совпадают.
EVIDENCE: pending

G5. Исходный допуск и научный разбор, без настройки.
CHECK: воспроизводимый scorer и независимая сверка качества
EXPECT: критерии Г-006 без ослабления; все неудачи опубликованы.
EVIDENCE: pending
