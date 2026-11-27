# GATES — Р3-T4P (гибрид, цикл 2, h5: инженерная подготовка), 27.11.2026

Отступление: гейты написаны после первых чтений (карточка C1, A4, C0_CARD), до первой правки кода.

| G | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | свод механизмов SBER в порядке п. 9 | `grep -c "^| [0-9]" docs/otchety/gl3v/T4/C2/SBER_MEHANIZMY.md` | не меньше 8 слотов; есть «Не сверено» | файл создан, 8 слотов, раздел «Не сверено и ограничения» |
| G2 | каналы: калибровка, манифест, зёрна | `python3 -W ignore -m pytest tests/test_gl3v_t4c2_chan.py -q` | все прошли | 10 passed (см. отчёт) |
| G3 | смешивание в ln F, PIT, мутанты M1–M3 | `python3 -W ignore -m pytest tests/test_gl3v_t4c2_blend.py -q` | все прошли | 7 passed |
| G4 | карточка h5: ступени, правило, контроли, регистрация | `python3 -W ignore -m pytest tests/test_gl3v_t4c2_reg.py -q` | 25 пар, все id в карточке | 7 passed |
| G5 | счёт на dev с выбором не запускался | `grep -c T4C2 docs/otchety/gl3v/REESTR.csv` | 0 | 0 |
| G6 | результаты гибрида SBER не перезаписаны | `git status --short data/regen/gl3v/KAL docs/otchety/gl3v/REESTR.csv` | каталог KAL не менялся; REESTR.csv дописан чужими листами, строк T4C2 нет (G5) | `find … -newer`: KAL — пусто; REESTR — чужие дописи |
