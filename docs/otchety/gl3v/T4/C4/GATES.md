# GATES — лист Р4-T4C4a (гибрид, цикл 4: разбор, карточка, регистрация, h1 на ключах FIX; kodir, автор T4; 28.11.2026)

Правила: `.claude/rules/polnota.md`, `templates/GATES.md`. Пакет `models_v2/gl3v/t4c4/`, `t4c2`, `t4c3` — только импорт. Тесты — `tests/test_gl3v_t4c4_*.py`, помощник `tests/gl3v_t4c4_helpers.py`. Гейты счёта G8–G10 — лист Р4-T4C4b.

| № | Наблюдаемый результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Разбор C1–C3 до карточки | `ls docs/otchety/gl3v/T4/C4/C4_ANALIZ.md` | файл есть | файл есть (создан до регистрации) |
| G2 | Карточка до счёта; sha карточки входит в `params_sha` | `ls docs/otchety/gl3v/T4/C4/C4_CARD.md`; `tests/test_gl3v_t4c4_reg.py::test_params_sha_covers_card_fix_and_channel_files` | файл есть, passed | файл есть; тест passed (73 passed по пакету, 28.11) |
| G3 | Версии каналов — минимум М17 dev по FIX; мутант ловится | `pytest tests/test_gl3v_t4c4_chan.py -q` | passed | passed (в составе 73 passed) |
| G4 | PIT: «закрыто + 1» на E3–E6; якорь | `pytest tests/test_gl3v_t4c4_steps.py tests/test_gl3v_t4c4_anchor.py -q` | passed | passed (в составе 73 passed) |
| G5 | Шкала О: цель = факт ряда H; мутант «шкала С в цели» ловится | `pytest tests/test_gl3v_t4c4_scale.py -q` | passed | 7 passed |
| G6 | Лестница и R1 прежние; контроли не принимаются | `pytest tests/test_gl3v_t4c4_ladder.py -q` | passed | passed (в составе 73 passed) |
| G7 | Регистрация до счёта и ворота | `reg --write` (52), `reg k --write` (4), `run gate 1/5/22` | «ворота старта: ок» | «пар: 52», «пар: 4»; «ворота старта h1/h5/h22: ок» |
| G8 | Счёт dev h1, h5, h22 через `zapusk` | `zapusk status` | три задачи `ok` | pending — лист Р4-T4C4b |
| G9 | Full только F и принятых ступеней | `t4c4.rep --check` | ok | pending — лист Р4-T4C4b |
| G10 | Отчёты `C4_DEV.md`, `C4_FULL.md` генератором | `t4c4.rep --check` | ok | pending — лист Р4-T4C4b |
| G11 | `t4c2.rep`, `t4c2.hrep`, `t4c2.fullrep`, `t4c3.rep` `--check` | четыре команды | ok ×4 | ok ×4 (28.11) |
| G12 | Тесты t4c4 целиком; файлы ≤ 200 строк | `pytest tests/test_gl3v_t4c4_*.py -q`; `wc -l` | passed; max 157 | 73 passed; max 157 (frame.py) |
| G13 | Гибрид h1 на ключах FIX: 39 488 строк, PIT 0,0, сверка с прежним расчётом 0,0 | `python3 -W ignore -m models_v2.gl3v.t4c4.h1k run` | rows 39488, pit 0.0, prev 0.0 | rows 39488 no_state 1355; pit max_abs 0.0; prev F/B0/L/D1r/C1k 0.0 |
| G14 | Отчёт `H1_FIX_KEYS.md` генератором | `python3 -W ignore -m models_v2.gl3v.t4c4.h1krep --check` | ok | ok (только проверка) |
