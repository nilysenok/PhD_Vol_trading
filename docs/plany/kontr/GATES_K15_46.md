# GATES K15-46 — варианты круга 46 в JSON (AX01–AX09), толкования Р455…, тест карточки (без счёта круга), 09.12.2026

Задание: `docs/plany/kontr/zadaniya/K15_46.md`. Гейты записаны до работы; EVIDENCE — после прогона.

G1. 9 JSON = таблицы карточки KARTOCHKA_46 (состав, веса k / J22 / I06; AR01 `otkrytie_t1`; I06 `zakrytie_t`; J22 `zakrytie_t`, в AX04–AX06 `otkrytie_t1`; S1 = S2)
CHECK: python3 -m pytest tests/test_kontr_pr_krug46_karta.py -q -p no:cacheprovider
EXPECT: все зелёные
EVIDENCE: 24 passed — ЗАКРЫТ

G2. Список `KARTOCHKA_46.json` (46, AX01–AX09, 1293, s_dividendami, kalendarnaya, 3); хэши различны; члены существуют; загрузчик читает все девять; мутанты падают
CHECK: тот же прогон
EXPECT: зелёный
EVIDENCE: прошёл (девять различных хэшей; 19 мутантов + 6 пар ловятся) — ЗАКРЫТ

G3. Толкования `KRUG_46_opredeleniya.md` (Р455…)
CHECK: тест test_tolkovaniya_zapisany
EXPECT: зелёный
EVIDENCE: прошёл (Р455–Р459) — ЗАКРЫТ

G4. Загрузка: J22 `otkrytie_t1` рядом с AR01 `otkrytie_t1` читается; пробный счёт AX04 (разработка, временная карточка, выход в scratchpad)
CHECK: загрузчик на AX01…AX09; `krug --karta 9046 --varianty <temp> --out <temp>`
EXPECT: загрузка без ошибки; счёт завершается; число сделок в отчёт
EVIDENCE: загружены все девять (тест); пробный счёт AX04 — 2,4 с, сделок S1 / S2 94,75 / 89,75 в обоих столбцах, malo_sdelok 0 — ЗАКРЫТ

G5. Прежние тесты карточек не падают
CHECK: python3 -m pytest tests/test_kontr_pr_krug4*_karta.py -q -p no:cacheprovider
EXPECT: зелёные
EVIDENCE: 263 passed (с новым) — ЗАКРЫТ

G6. Владение; счёт круга 46 не запускался
CHECK: git status --short
EXPECT: только файлы из владения
EVIDENCE: новые — AX01–AX09, KARTOCHKA_46.json, KRUG_46_opredeleniya.md, тест, этот файл; `krug --karta 46` не запускался (только карточка 9046 во временном каталоге) — ЗАКРЫТ

Реестр: закрыто 6 из 6.
