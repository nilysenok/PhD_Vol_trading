# GATES — лист Р4-T4C4 (гибрид, цикл 4, h = 1 / 5 / 22; kodir, автор T4; 28.11.2026)

Правила: `.claude/rules/polnota.md`, `templates/GATES.md`. Пакет `models_v2/gl3v/t4c4/` (новый), `t4c2`, `t4c3` — только импорт. Тесты — `tests/test_gl3v_t4c4_*.py`, помощник `tests/gl3v_t4c4_helpers.py`.

| № | Наблюдаемый результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Разбор C1–C3 до карточки (по ступеням: эффект, p, годы, бумаги; A1e/A2e; роль 2022; механизмы SBER) | `ls docs/otchety/gl3v/T4/C4/C4_ANALIZ.md` | файл есть, написан до регистрации | pending |
| G2 | Карточка до счёта: база и каналы — наиболее точные версии по М17 dev (57), лестница ≤ 6 ступеней на h, шкала О (48), порог p = 0,10 и R1 прежние | `ls docs/otchety/gl3v/T4/C4/C4_CARD.md` | файл есть, sha карточки входит в `params_sha` регистрации | pending |
| G3 | Версии каналов — минимум М17 dev внутри модели (по FIX); мутант «рекомендованная вместо наиболее точной» ловится | `python3 -W ignore -m pytest tests/test_gl3v_t4c4_chan.py -q` | все тесты passed | pending |
| G4 | PIT: «закрыто + 1» ловится на E3, E4, E5, E6; якорь `lr` по парам t⁺ ≤ d; будущее не меняет прошлое | `python3 -W ignore -m pytest tests/test_gl3v_t4c4_steps.py tests/test_gl3v_t4c4_anchor.py -q` | passed | pending |
| G5 | Шкала О: цель кадра = факт ряда H (не RV основной сессии); мутант «шкала С в цели» ловится | `python3 -W ignore -m pytest tests/test_gl3v_t4c4_scale.py -q` | passed | pending |
| G6 | Лестница и правило R1 прежние (порог 0,10; (а)–(е)); база слота; контроли E3s/E4p/E5p/E6p не принимаются | `python3 -W ignore -m pytest tests/test_gl3v_t4c4_ladder.py -q` | passed | pending |
| G7 | Регистрация всех пар до счёта (`reg.py --write`), ворота `run gate <h>` | `python3 -W ignore -m models_v2.gl3v.t4c4.run gate 1` (и 5, 22) | «ворота старта: ок» | pending |
| G8 | Счёт dev h1, h5, h22 через `zapusk`, ≤ 3 процессов | `python3 -W ignore -m models_v2.gl3v.common.zapusk status` | три задачи `ok` | pending |
| G9 | Full только F и принятых ступеней (после регистрации пар full) | `python3 -W ignore -m models_v2.gl3v.t4c4.rep --check` | ok | pending |
| G10 | Отчёты `C4_DEV.md`, `C4_FULL.md` генератором (`--write`/`--check`): цели, три модели, годы, бумаги, без 2022, абляция | `python3 -W ignore -m models_v2.gl3v.t4c4.rep --check` | ok | pending |
| G11 | `t4c2.rep`, `t4c2.hrep`, `t4c2.fullrep`, `t4c3.rep` `--check` зелёные (не тронуты) | четыре команды `--check` | ok ×4 | pending |
| G12 | Тесты t4c4 целиком; файлы ≤ 200 строк, функции ≤ 40 | `python3 -W ignore -m pytest tests/test_gl3v_t4c4_*.py -q` | passed | pending |
