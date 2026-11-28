# GATES — лист Р5-ARH7 (arhitektor, 28.11.2026): архитектура C7 и карточки h1, h5, h22

Владение: только `docs/otchety/gl3v/T4/C7/*`. Кода нет, коммита нет. Ручные гейты помечены: смысловую полноту командой не проверить, проверяется наличием обязательных разделов.

G1. ARH7.md содержит все обязательные разделы задания.
CHECK: `grep -c -E "^## (0|1|2|3|4|5|6|7|8|9|10|11|12)\." docs/otchety/gl3v/T4/C7/ARH7.md`
EXPECT: 13
EVIDENCE: 13 (28.11 23:50)

G2. В ARH7.md есть таблица переноса «механизм → элемент C7 → что не перенесено» по всем девяти сериям Ж-317 (V7, X1, W5-G, S-RCK, S-RCD, W1-A, W9, DRe, RG).
CHECK: `grep -c -E "^\| (V7|X1|W5-G|S-RCK|S-RCD|W1-A|W9|DRe|RG)" docs/otchety/gl3v/T4/C7/ARH7.md`
EXPECT: ≥ 9
EVIDENCE: 9

G3. Три карточки существуют, в каждой разделы 0–11 по образцу C6.
CHECK: `grep -c -E "^## (0|1|2|3|4|5|6|7|8|9|10|11)\." docs/otchety/gl3v/T4/C7/C7_CARD_h1.md docs/otchety/gl3v/T4/C7/C7_CARD_h5.md docs/otchety/gl3v/T4/C7/C7_CARD_h22.md`
EXPECT: 12 в каждом файле
EVIDENCE: h1 12, h5 12, h22 12

G4. В каждой карточке есть таблица мутантов (не меньше 15 строк с номером).
CHECK: `grep -c -E "^\| [0-9]+ \|" docs/otchety/gl3v/T4/C7/C7_CARD_h1.md docs/otchety/gl3v/T4/C7/C7_CARD_h5.md docs/otchety/gl3v/T4/C7/C7_CARD_h22.md`
EXPECT: ≥ 15 в каждом файле
EVIDENCE: h1 26, h5 27, h22 20

G5. Раздел «готово для kodir» в ARH7.md перечисляет листы с файлами `models_v2/gl3v/t4c7/`.
CHECK: `grep -c "t4c7/" docs/otchety/gl3v/T4/C7/ARH7.md`
EXPECT: ≥ 12
EVIDENCE: 17

G6. Запрещённые формы шелла и запрещённые входы не упомянуты как исполненные команды в документах (ручной гейт: содержательно — команды в карточках только `python3 -m …`).
CHECK: `grep -c -E "python3 -c|2>&1|/dev/null|sed -i" docs/otchety/gl3v/T4/C7/ARH7.md docs/otchety/gl3v/T4/C7/C7_CARD_h1.md docs/otchety/gl3v/T4/C7/C7_CARD_h5.md docs/otchety/gl3v/T4/C7/C7_CARD_h22.md`
EXPECT: 0 в каждом файле
EVIDENCE: первый прогон — ARH7 1 (упоминание в строке своей ошибки), карточки 0; строка переписана без литерала, повтор — ARH7 0, карточки 0

G7. Арифметика MDE и SE воспроизводится скриптом из прохода (ручной гейт: скрипт лежит в scratchpad сессии, вне владения; числа перенесены в ARH7 разд. 7).
CHECK: ручной — сверка таблицы ARH7 разд. 7.1 с выводом `scratchpad/mde.py`
EXPECT: совпадение до 0,01 п.п.
EVIDENCE: совпадает — MDE 0,76 / 0,98 / 0,37 / 1,08 / 1,14 / 1,85 / 2,85 / 3,83 / 5,77; SE full h5 2,771, h22 3,405; z(0,05/9) = 2,539
