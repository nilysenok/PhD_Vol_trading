# GATES K15-45 — варианты круга 45 в JSON (AW01–AW09), толкования Р448…, тест карточки, починка kand.py и sverka_heshej.py (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_45.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки KARTOCHKA_45 (состав, веса; AR01 `otkrytie_t1`; I06/I09/J22 `zakrytie_t`; AH04 `otkrytie_t1` только у S1; S2 у AW07–AW09 = S2 у AV07)
CHECK: python3 -m pytest tests/test_kontr_pr_krug45_karta.py -q -p no:cacheprovider
EXPECT: все зелёные
EVIDENCE: прошёл (с k52b — 32 passed in 0.80s) — ЗАКРЫТ

G2. Список `KARTOCHKA_45.json` (45, AW01–AW09, 1275, s_dividendami, kalendarnaya, 3); хэши различны; члены существуют; загрузчик сборки читает все девять; мутанты падают
CHECK: тот же прогон
EXPECT: зелёный
EVIDENCE: прошёл (девять различных хэшей; 26 мутантов + 6 пар ловятся) — ЗАКРЫТ

G3. Толкования `KRUG_45_opredeleniya.md` (Р448…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р448–Р454) — ЗАКРЫТ

G4. Загрузка и пробный счёт одного варианта с AH04 (разработка, временная карточка, выход в scratchpad); сборки с 3 и 4 членами принимаются
CHECK: загрузчик на AW01…AW09; `krug --karta 9045 --varianty <temp>` на временной карточке из AW07
EXPECT: загрузка без ошибки; пробный счёт завершается
EVIDENCE: загружены все девять (2, 3, 4 члена); пробный счёт AW07 — 4,7 с, сделок S1 / S2 285,85 / 109,25 в обоих столбцах — ЗАКРЫТ

G5. kand.py: дробное число сделок; вывод кругов 1–44 прежний (побайтно для 40)
CHECK: cmp вывода `kand.py 40` до и после; pytest tests/test_kontr_pr_k52b_instrumenty.py
EXPECT: cmp пуст; зелёный
EVIDENCE: SAME40 (cmp без различий); k52b зелёный — ЗАКРЫТ

G6. sverka_heshej.py: для сборки — `hesh_json`
CHECK: PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py AV07 ; … AR01
EXPECT: VSE_OK; VSE_OK либо объяснение
EVIDENCE: AV07 — VSE_OK; AR01 — NE_OK: `sha_koda` в VERIFY_AR01.md ≠ текущему (код `pravila/*.py` менялся после проверки AR01; хэш JSON и данных совпали; я код не менял) — объяснено — ЗАКРЫТ

G7. Прежние тесты k52 и карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug*_karta.py tests/test_kontr_pr_k52_instrumenty.py tests/test_kontr_pr_k52b_instrumenty.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 1623 passed in 48.69s — ЗАКРЫТ

G8. Владение; счёт круга 45 не запускался
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: изменены kand.py, sverka_heshej.py, README.md (instrumenty); новые — AW01–AW09, KARTOCHKA_45.json, KRUG_45_opredeleniya.md, два теста, этот файл; `krug --karta 45` не запускался — ЗАКРЫТ

Реестр: закрыто 8 из 8.
