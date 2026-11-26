# GATES_A4 — лист А4 аудита Ж-309 (только чтение)

Отступление: файл написан после первого чтения источников, а не до работы (требование `polnota.md` п. 1 нарушено).

- G1 — десять механизмов в таблице A4.md разд. 1.
  CHECK: grep -c -E '^\| (1|2|3|4|5|6|7|8|9|10) \|' /Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/audit/A4.md
  EXPECT: 10 (строки основной таблицы; плюс таблица переносимости использует имена, не номера)
  EVIDENCE: 10 (выполнено)

- G2 — K1/K2/K3 и сопоставимость уровней описаны (разд. 2), число 0,2420 пересчитано.
  CHECK: python3 -c не использовать; сумма девяти годовых K1 из V1_V6 §2 / 9 = 0,2420 (ручной расчёт 2,1781 / 9)
  EXPECT: 0,2420
  EVIDENCE: 2,1781 / 9 = 0,24201 (расчёт в тексте, строка «На тех же 2017–2025»)

- G3 — M10 17 бумаг, диапазоны.
  CHECK: чтение /Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/audit/A4_m10_ranges.csv (скрипт scratchpad/gl3v/A4/ranges.py)
  EXPECT: 17 строк, last_bar 2026-02-27 23:40:00
  EVIDENCE: скрипт напечатал 17 строк, у всех last_bar 2026-02-27 23:40:00

- G4 — решения Ж с номерами (разд. 4): Ж-197, 247, 248, 250, 254, 301, 302, 304, 309.
  CHECK: grep -c -E 'Ж-(197|247|248|250|254|301|302|304|309)' A4.md
  EXPECT: ≥ 9
  EVIDENCE: найдены все 9 номеров (grep -o | sort -u)

- G5 — N: ключ S.AB.registered n = 1105, n_wide 3967.
  CHECK: python3 scratchpad/gl3v/A4/ckpt.py
  EXPECT: S.AB.registered {'n': 1105, 'n_wide': 3967, 'rows': 4}
  EVIDENCE: выведено при запуске (совпало)

- G6 — три варианта протокола с требованиями к владельцу (разд. 6).
  CHECK: grep -c -E '^\*\*Вариант [123]' A4.md
  EXPECT: 3
  EVIDENCE: 3 (выполнено)

- G7 — запретные каталоги не читались, репозиторий не менялся.
  CHECK: git status --short docs/otchety/gl3v/audit; git diff --stat -- models_v2 data
  EXPECT: только файлы audit/A4*, GATES_A4.md; models_v2 и data без изменений
  EVIDENCE: git status — только каталог audit новый (untracked); git diff --stat по models_v2 и data пуст; data/fwd*, data/dre_fwd читались только ls имён каталогов/файлов (содержимое не открывалось)
