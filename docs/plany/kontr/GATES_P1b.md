# Гейты P1b — правки PAKET_I06_pravila.md по замечаниям 4, 6, 7 (07.12.2026)

G1 Ставка (п. 8 расхождений и раздел 6): источник, заморозка 21 % с 28.10.2024, влияние, I06 в янв.–фев. 2026
CHECK: grep -c "stavka_razrabotka.py:54-57" docs/plany/kontr/pravila/PAKET_I06_pravila.md
EXPECT: 1
EVIDENCE: 1. Ссылки: stavka_razrabotka.py:7-11,25-31,34-38,54-57; DANNYE.md:195-197; key_rate_cbr_vladelec.csv:37-41 (прочитаны); VOROTA_I06.csv:2 (экспозиция 1,716 %), VOROTA_I06_momenty.csv:2 (σ 0,000736); расчёт 661 п.п.·дней → Шарп ≈ 0,006 (верх 0,06) — пересчитан скриптом в сессии.

G2 П. 12: позиция из прогрева — факт и поведение движка
CHECK: grep -c "VERIFY_PAKET_I06.md:10" docs/plany/kontr/pravila/PAKET_I06_pravila.md
EXPECT: 1
EVIDENCE: 1. Код: pokazateli_schet.py:136-138, pokazateli.py:17-24 (прочитаны).

G3 П. 2.5: последний известный день индекса
CHECK: grep -c "indikatory.py:97-100" docs/plany/kontr/pravila/PAKET_I06_pravila.md
EXPECT: 1
EVIDENCE: 1. Код: signaly.py:118-123, :225-233; indikatory.py:97-100 (прочитаны). Оговорка: ряд x (п. 2.1) при отсутствии бара индекса — NaN, signaly.py:126-139.

G4 Ширина таблиц <= 60
CHECK: git diff -U0 -- docs/plany/kontr/pravila/PAKET_I06_pravila.md | grep -c '^[+-]|'
EXPECT: 0
EVIDENCE: 0 (таблицы не менялись и не добавлялись; блоков кода не добавлено).

G5 Правлен один файл (плюс гейты)
CHECK: git status --short (файлы P1b)
EXPECT: M PAKET_I06_pravila.md; ?? GATES_P1b.md
EVIDENCE: pravila/PAKET_I06_pravila.md изменён; остальные M/?? в статусе — чужие листы.
