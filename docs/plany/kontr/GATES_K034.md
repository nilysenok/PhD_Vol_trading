# Гейты блока К-034 — работа до цели (план до первой правки, 07.12.2026 15:40 по `date`)

Слова владельца и толкование — `bloki/K-034_blok.md`.

G1. Блок принят: дословная запись, квитанция в журнале, толкование.
CHECK: `ls docs/plany/kontr/bloki/K-034_blok.md && grep -c "К-034" docs/plany/kontr/ZHURNAL.md`
EXPECT: файл есть; ≥ 1.
EVIDENCE: pending

G2. S1-кандидаты кругов 20–21 (X11, Y07, Y10) независимо проверены и открыты; запись до открытия — раньше открытия.
CHECK: `ls docs/plany/kontr/pravila/VERIFY_{X11,Y07,Y10}.md docs/plany/kontr/pravila/VOROTA_{X11,Y07,Y10}.csv; grep -c -E "X11|Y07|Y10" docs/plany/kontr/pravila/VOROTA_REESTR.csv`
EXPECT: шесть файлов; 3.
EVIDENCE: pending

G3. Точная устойчивость I06 на 2022–03.02.2026: без каждой бумаги, сдвиг параметров, бутстрап; чтения — в `PROSMOTRY.csv`; N поправки увеличено.
CHECK: `ls docs/plany/kontr/pravila/PAKET_I06_ustoj_2226.md docs/plany/kontr/pravila/PROSMOTRY.csv`
EXPECT: файлы есть; независимая проверка «подтверждено».
EVIDENCE: pending

G4. Ставка: основной ряд — ключевая ставка по датам вступления (факт со ссылкой на Банк России), прежний рядом; пакет I06 и свод пересчитаны, прежние числа отдельным столбцом.
CHECK: `grep -c "прежн" docs/plany/kontr/pravila/PAKET_I06.md docs/plany/kontr/pravila/SVOD_SEMEJSTV.md`
EXPECT: ≥ 1 в каждом; независимая проверка «подтверждено».
EVIDENCE: pending

G5. Пара из разных вариантов: мера, планка, корреляция дневных рядов S1 и S2 — на разработке, 2022–03.02.2026, 2022–2025.
CHECK: файл лучшей пары `docs/plany/kontr/pravila/PARA_LUCHSHAYA.md`
EXPECT: файл есть; таблицы ≤ 60 знаков.
EVIDENCE: pending

G6. Каждый круг с 22-го: карточка и JSON до счёта (коммиты), ≥ 3 новых семейства, независимая проверка, файл передачи обновлён.
CHECK: `git log --format=%h --diff-filter=A -- docs/plany/kontr/pravila/KARTOCHKA_N.md docs/plany/kontr/pravila/KRUG_N.csv`; `ls docs/plany/kontr/pravila/VERIFY_KRUG_N.md docs/plany/kontr/PEREDACHA.md`
EXPECT: карточка раньше счёта; файлы есть (по каждому кругу — строка в EVIDENCE).
EVIDENCE: pending

G7. Запреты: тесты зелёные и не ослаблены; ветка `gl3-v-kontr`; `gl3-v` на `40b89c3c8`; отложенная выборка не читалась.
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`; `git rev-parse --short gl3-v`
EXPECT: зелёные; `40b89c3c8`.
EVIDENCE: pending

G8. Цель К-017: планка 6 на 2022–03.02.2026.
EVIDENCE: pending (работа идёт до закрытия этого гейта)
