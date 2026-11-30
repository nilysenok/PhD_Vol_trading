# GATES — лист Р7-CHK11 (kodir), 30.11.2026

Цель: закрытые full-отчёты гибрида C9–C11 не зависят от живого FIX и хвоста реестра (классы № 178/215/222). Файлы: `models_v2/gl3v/t4c9/repfix9.py` (новый, общий помощник), `repf9.py`, `t4c10/repf10.py`, `t4c11a/repf11a.py`, `t4c11v/rep11.py`, `repf11.py`, `repg11.py`; тесты `tests/test_gl3v_chk11_{fix,closed,ntail,src}.py`; список `CHK11_SPISOK.txt`. Записанные отчёты не перезаписывались (`git status` по `docs/otchety/gl3v/T4/C9..C11` — без изменений).

| G | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | C9, C10 full пересчитываются под архивом своего выпуска (R8), а не сверяются со своей таблицей | `python3 -W ignore -m models_v2.gl3v.t4c9.rep9 --check full`; `…t4c10.rep10 --check full` | rc 0 | rc 0 (5 с и 3 с) |
| G2 | C11 В1 full: выпуск R8 из шапки, красный на прежнем HEAD | `python3 -W ignore -m models_v2.gl3v.t4c11v.rep11 --check full` | rc 0 | rc 0 (до правки rc 1, `['C11V1_FULL.md']`) |
| G3 | N программы C11 не зависит от будущих строк Б/В2 | `python3 -m pytest -q tests/test_gl3v_chk11_ntail.py` | 7 passed | 7 passed |
| G4 | подмена p в `C*_FULL_STATS.csv` и согласованная подмена таблицы и отчёта — красные; номер выпуска из живого FIX — ловится | `python3 -m pytest -q tests/test_gl3v_chk11_closed.py tests/test_gl3v_chk11_fix.py tests/test_gl3v_chk11_src.py` | passed, 0 failed | 8 + 11 + 9 passed |
| G5 | существующие тесты C9–C11 зелёные | `python3 -m pytest -q tests/test_gl3v_t4c9_*.py tests/test_gl3v_t4c10_*.py tests/test_gl3v_t4c11a_*.py tests/test_gl3v_t4c11v_*.py tests/test_gl3v_chk11_*.py` | 0 failed | 338 passed, 0 failed (227 с) |
| G6 | все команды `CHK11_SPISOK.txt` (18) на HEAD с правками | цикл по строкам файла: `python3 -W ignore -m <строка>` | rc 0 у каждой | 18 из 18 rc 0 (`t4c11a.run11a --check` — 186 с, остальные ≤ 4 с) |

↺ `otd.otchet --check` в список не включён: rc 1 «нет файла OTCHET_R10.md (нужен --write)» (чужой лист R10, файлы `otd/*`); включить после записи отчёта R10.
↺ У `t4c8/rep_full.py`, `t4c7/rep_cmp.py`, `t4c6/rep_cmp.py` есть собственный `fix_sha()` живых манифестов (похожий образец, поведение при смене FIX не проверялось): вне моего списка файлов, не правились.

Закрыто 6 из 6.
