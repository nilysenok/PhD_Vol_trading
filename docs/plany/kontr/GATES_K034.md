# Гейты блока К-034 — работа до цели (план до первой правки, 07.12.2026 15:40 по `date`)

**Состояние на 07.12.2026 19:50 (по `date`), перезапуск CHECK — дирижёр. Закрыто 6 из 8; не закрыты G5 (файл лучшей пары — пара прежняя, I06 / I06; файл не выпущен) и G8 (цель). Это «передача», работа продолжается.**
- G1: файл есть; записи К-034, К-035, К-036 в журнале (коммит `7aa18134e`).
- G2: `VERIFY_X11.md`, `VERIFY_Y07.md`, `VERIFY_Y10.md` — «подтверждено»; запись до открытия `0bffeb0f9` раньше открытий 17:03; три строки в `VOROTA_REESTR.csv`. Дополнительно AA01 (№ 48).
- G3: `PAKET_I06_ustoj_2226.md`, `PROSMOTRY.csv` (28 строк устойчивости); N поправки 75 — в `PAKET_I06.md`. Независимая проверка чисел открытого периода невозможна без чтения периода: проверяющий V29 подтвердил ряд ставки и код на разработке; **оговорка** — сами числа устойчивости на 2022–2026 вторым кодом не пересчитаны.
- G4: `fakty/klyuchevaya_stavka.csv`; `VOROTA_STAVKA.csv`; в `PAKET_I06.md` и `SVOD_SEMEJSTV.md` прежние числа отдельным столбцом / частью; V29 — основной ряд равен факту побитно.
- G6: круги 22, 23, 24 — карточки `244888801`, `27024758b`, `b807aa510` раньше счёта `37455a4cc`, `a59d670d8`, `6c8e88588`; `VERIFY_KRUG_22.md`, `_23.md`, `_24.md` — «подтверждено»; `PEREDACHA.md` обновлён.
- G7: «2876 passed»; регресс кругов 1–23 — 176 файлов побайтно; `gl3-v` — `40b89c3c8` (см. вывод команды в коммите этого файла); отложенная выборка не читалась.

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
EVIDENCE: 08.12.2026 00:06 — файл есть (S1 AD06 + S2 I06; три выборки; мера 81,2 %, планка 0; корреляция −0,051 / −0,058 / −0,058); наибольшая ширина строки в блоках таблиц — 48 знаков; проверка `VERIFY_K40.md`, `VERIFY_K40c.md` — «подтверждено». Закрыт. Не закрыт только G8 (цель).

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
