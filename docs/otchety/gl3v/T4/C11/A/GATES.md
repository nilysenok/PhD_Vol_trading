# GATES — лист Р7-ARH-A (arhitektor, гибрид h1, цикл 11, направление А), 30.11.2026

Рабочая копия `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`, ветка `gl3-v`. Пути — от корня копии. Все CHECK запускаются из корня копии с `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`.

| id | результат | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | диагноз INT на dev по сохранённым рядам C8/C10 (разд. 2 ARH11_A) | `python3 docs/otchety/gl3v/T4/C11/A/diag/a0_int.py` (вывод сверить с `diag/a0.log`) | rc 0, последняя строка `OK a0`; вывод = `diag/a0.log` | 30.11 ≈ 18:1x: rc=0, `OK a0`, `diff` с `a0.log` — пусто (SAME) |
| G2 | потолки гипотез на dev (разд. 3–4 ARH11_A, разд. 4 карточки) | `python3 docs/otchety/gl3v/T4/C11/A/diag/a1_hyp.py c` (и части `a`, `b`, `smt` — логи `a1_a.log`, `a1_b.log`, `a1_smt.log`) | rc 0, `OK a1`; вывод без строк времени `[…]` = `diag/a1_c.log` | часть `c`: rc=0, `OK a1`, `diff` без строк времени — SAME; часть `a` повторена отдельно — SAME (детерминизм LightGBM `deterministic=True`) |
| G3 | сторож dev: скрипты не читают t⁺/d > 2021-12-31 и full | `grep -c "guard\|_guard\|сторож" diag/a0_int.py diag/a1_hyp.py`; `grep -n full …` по путям чтения | ≥ 1 в каждом файле; нет чтения full-файлов | a0_int.py:6, a1_hyp.py:4; строк чтения full нет (чтение — `c9_common.unit` dev-единиц и `c10_common` dev-панели со сторожами) |
| G4 | `ARH11_A.md`: таблица механизмов SBER 10–20 строк | `grep -c "^| M" docs/otchety/gl3v/T4/C11/A/ARH11_A.md` | 10…20 | 17 |
| G5 | `ARH11_A.md`: разделы (механизмы, диагноз INT, гипотезы, потолки, цель, лист кодеру, риски) | `grep -c "^## [1-6]\." docs/otchety/gl3v/T4/C11/A/ARH11_A.md` | ≥ 5 | 6 |
| G6 | `C11_CARD_h1.md`: формулы, PIT, эмбарго, вложение, потолок, контроли, правило, MDE; лист кодеру (владение, порядок, пары, мутанты, время) | `grep -c "PIT\|эмбарго\|вложение\|Вложение\|MDE\|мутант\|Мутант" docs/otchety/gl3v/T4/C11/A/C11_CARD_h1.md` | ≥ 15 | 16 |
| G7 | числа документов = вывод скриптов (ручной гейт: числа в прозе, командой не выражается) | ручной: сверка по `a0.log`, `a1_a.log`, `a1_b.log`, `a1_smt.log`, `a1_c.log` | все числа разд. 2–4 найдены в логах | сверено вручную: М17 по годам, Δ/SE/MDE/p HGN, A3N, A3, HGt/HGtm/HGtS/HGS, TRs, плацебо, точки R, коэффициенты ℓ, корреляции; мощности пересчитаны по Φ(Δ/SE − 1,2816), две исправлены (0,23–0,34; 0,17–0,22) |
| G8 | запреты и отсутствие коммита | `git status --porcelain docs/otchety/gl3v/T4/C11/A`; `git log -1 --format=%h` | только `??` в `T4/C11/A/`; HEAD = база волны `9ce98916` | `?? docs/otchety/gl3v/T4/C11/A/`; HEAD `9ce98916d`. Нарушение формы шелла `cat > /dev/null` — раскрыто первой строкой ARH11_A |

Закрыто 8 из 8 (G7 — ручной).
