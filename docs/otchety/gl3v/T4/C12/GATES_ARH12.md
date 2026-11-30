# GATES — лист Р7-ARH12 (arhitektor, 30.11.2026)

Шаблон — `templates/GATES.md`. Рабочая копия `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`. Пути — от `docs/otchety/gl3v/T4/C12/`, если не указано иное.

Диагностики — только dev (t⁺ ≤ 2021-12-31), «потолок». Скрипты запускаются из `diag/` командой `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 <скрипт>`. Флаг `-I` не ставится: с ним пакеты пользователя недоступны (прецедент G1 ARH10). При фактических запусках добавлялось `PYTHONWARNINGS=ignore`, чтобы заглушить ложные RuntimeWarning Accelerate в matmul.

## G1 — кадр dev C12: базы (HG, F5c, HS22), компоненты каналов C8 и версии R9 выровнены по ключу, сторож dev
CHECK: `cd docs/otchety/gl3v/T4/C12/diag && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 a0_frame.py | tail -3`
EXPECT: М17 dev баз совпадают с отчётами C10/C9 (HG 0,2634, F5c 0,3609, HS22 0,4958, до 4 знаков); rv версий R9 = y ключа; последняя строка `OK a0`
EVIDENCE: 30.11 20:5x, rc 0, `OK a0`.
- h1: F 0.26337; h5: F 0.36094; h22: F 0.49577.
- |HS22 − (⅔M22 + ⅓P5½(d))| max 1.78e-15.
- R9 Kc 0.53489 = FIX m17_dev 0.53489; J1b 0.53232 = 0.53232.
- Сторож отказов не дал (h22: даты ≤ 2021-11-30, t⁺ ≤ 2021-12-30).

## G2 — замены компонент каналов на версии R9 (h1, h5, h22): М17, Δ % к действующему каналу и к действующему F, DM, корреляции ошибок
CHECK: `cd docs/otchety/gl3v/T4/C12/diag && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 a1_swap.py | tail -2`
EXPECT: таблицы по h ∈ {1, 5, 22}; строки «замена → Δ %, SE, MDE, p»; матрица корреляций ошибок; `OK a1`
EVIDENCE: 30.11 20:4x (повторный запуск для G8), rc 0, `OK a1`.
- `HH⅓X … | HH½ | 0.27038 | … | -0.309 | … p 0.8272`;
- `F5c[P5½(L=S4.S1)] … | 0.36114 | … -0.056`;
- `HS22[M22(X=Kc)] … | 0.49541 | … 0.072 | … 0.1148`;
- оракул `{M22, J1b, P5½(d)}: w* = [0.473, 0.0, 0.527]`;
- корреляция J1b — HAR-C22 0.9991.

## G3 — бустинг HG-типа (13 признаков G2+G4+G5, LightGBM gamma над пулом, мини-R) над F5c (h5) и HS22 (h22), с плацебо 252
CHECK: `cd docs/otchety/gl3v/T4/C12/diag && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 a2_hg.py | tail -2`
EXPECT: строки HG5, HG5p, HG22, HG22p (и сверка HG h1 с C10 0,2634); `OK a2`
EVIDENCE: 30.11 20:4x, rc 0, `OK a2`.
- Сверка: `HG C10 весь dev 0.26337; HG-тип весь dev 0.26337; max |Δ ln F| 0.0000`.
- `HG-тип 13 над F5c | … | -1.52 | … 0.8187`; плацебо `-2.13`.
- `HG-тип 13 над HS22 | … | -4.37 | … 0.8442`; плацебо `-5.24`.
- Весь dev 2020: −4.35 % (h5) и −10.45 % (h22).

## G4 — пересборка каналов и перенос между горизонтами (кандидаты гипотез): М17, Δ % к действующему F, (б-П), годы, бумаги, DM
CHECK: `cd docs/otchety/gl3v/T4/C12/diag && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 a3_hyp.py | tail -2`
EXPECT: строки кандидатов по трём h и контролей (сдвиг 252); `OK a3`
EVIDENCE: 30.11 20:4x, rc 0, `OK a3`.
- `HGm к HG 0.158 … 0.305`; `HGB 0.007`; `HGMb к HG -0.286`.
- h5: `HGMb над F5c -0.96`. h22: `HGMa над HS22 -4.11`.
- `(42) F5c[L=S4.S1]: +0.056 % / +0.315 %`; `(42) HS22[X=Kc]: -0.072 % / -0.003 %`.

## G5 — ARH12.md: своя ошибка/просмотр первой строкой, диагностика (разд. замены, корреляции, HG-тип), ответ про HAR-C, разбор «ALL GBM −1,88 %», гипотезы, лист кодеру
CHECK: `grep -c "^## " ARH12.md; grep -n "HAR-C\|ALL GBM\|потолок\|просмотр" ARH12.md | wc -l`
EXPECT: ≥ 8 разделов; ≥ 8 упоминаний
EVIDENCE: 30.11 20:5x: `13`; `27`.

## G6 — C12_CARD.md: по каждой гипотезе формула, PIT, эмбарго h, вложение (выключение → база побитно), потолок против действующего F, контроли, правило R1, мощность/MDE; мутанты; правило объявления базы до счёта (114)
CHECK: `grep -c "вложени\|побитно" C12_CARD.md; grep -c "MDE" C12_CARD.md; grep -c "мутант\|М[0-9]" C12_CARD.md`
EXPECT: три числа ≥ 3
EVIDENCE: 30.11 20:5x: `7`; `3`; `28`.

## G7 — лист кодеру: владение `models_v2/gl3v/t4c12/`, ряды `T4C12*`, отчёты `T4/C12/`; порядок K12-0…; пары; мутанты; время
CHECK: `grep -n "K12-[0-9]" C12_CARD.md ARH12.md | wc -l`
EXPECT: ≥ 6
EVIDENCE: 30.11 20:5x: `18`.

## G8 — числа ARH12 и карточки совпадают с выводом скриптов (перемерено в момент написания)
CHECK: ручной гейт. Повторный запуск G1–G4 в момент сдачи и сверка опорных строк таблиц ARH12 разд. 2–4 с выводом. Вывод — в stdout сессии, в репозиторий не пишется.
EXPECT: совпадение опорных строк
EVIDENCE: 30.11 20:4x–20:5x. Повторно запущены `a0_frame.py`, `a1_swap.py`, `a2_hg.py`, `a3_hyp.py`.
- Все числа таблиц ARH12 разд. 2 (19 строк), 3 (18 корреляций), 4 (7 строк) и 5 (HGB, HGm, HGMa, HGMb) совпали с выводом.
- Числа разд. 5 (HGX, HGT-a…f, T-only, контроли HGT) и разд. 6 взяты из запусков `a4_simp.py`, `a5_h1x.py`, `a6_hgt.py`, `a7_hgt_ctl.py` 30.11 20:2x–20:4x (G11).
- Число «≈ 55 признаков ALL» пересчитано по словарю `groups` в `T4/C10/diag/e1_resid.py:83–97`.
- «GBM над HS22 −5,25 %» взято из `ARH10.md:90`.

## G9 — запреты: не читались `.env`, `test_locked/`, `data/fwd*`, `data/dre_fwd/`, даты ≥ 2026-03-02, full-ряды; `models_v2/`, реестр, ряды не менялись; коммита нет
CHECK: `grep -n "fwd\|test_locked\|\.env\|full" diag/*.py | grep -v "^.*#" | wc -l; git -C /Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v status --porcelain models_v2 docs/otchety/gl3v/REESTR.csv data | wc -l`
EXPECT: 0 обращений к запрещённому в коде диагностики; 0 изменённых путей вне `T4/C12/`
EVIDENCE: 30.11 20:5x.
- Первая часть: 3 совпадения, все ложные — `np.full` (a7:22), слово «full-файлы» в докстроке (c12_common:3), `os.environ` (c12_common:17). Обращений к запрещённому 0.
- Вторая часть: `1287`. Это изменения соседних сессий в общей копии: `REESTR.csv`, `models_v2/gl3v/otd/*`, `common/fix_h_*` и др. EXPECT 0 буквально не выполнен.
- HEAD 1ad70926 (19:17), коммита листа нет.

## G10 — замена второй части G9: скрипты листа ничего не пишут; строк, рядов и кода C12 нет
CHECK: `grep -nE "to_parquet|to_csv|\.write|open\([^)]*['\"]w|savetxt|pickle\.dump|json\.dump" docs/otchety/gl3v/T4/C12/diag/*.py | wc -l; grep -c "T4C12" docs/otchety/gl3v/REESTR.csv; ls data/regen/gl3v/T4 | grep -c "T4C12"; ls models_v2/gl3v | grep -c "t4c12"` (из корня рабочей копии)
EXPECT: `0`, `0`, `0`, `0`
EVIDENCE: 30.11 20:5x: `0`, `0`, `0`, `0`. Код возврата последней команды 1 — так `grep -c` сообщает о нуле совпадений.

## G11 — диагностики после G4: упрощения (42), входы деревьев h1, варианты и контроли HGT
CHECK: `cd docs/otchety/gl3v/T4/C12/diag && for s in a4_simp a5_h1x a6_hgt a7_hgt_ctl; do OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 $s.py | tail -1; done`
EXPECT: `OK a4`, `OK a5`, `OK a6`, `OK a7`
EVIDENCE: 30.11 20:2x–20:4x, отдельные запуски, rc 0: `OK a4`, `OK a5`, `OK a6`, `OK a7`. Опорные строки:
- `HGTMb к HGT: потеря +0.403 %; верхняя граница 90 % +0.790 %`;
- `HGT | HG | 0.26025 | 0.26337 | 1.185 | 4 | 0.0 | 14 | … 0.0004`;
- `HGT | HGTp | … 1.59`; `HGT | HGTL | … 1.445`;
- к2-эскиз `не хуже HGT: 0 из 5`;
- `F5s к F5c: +0.056 % / +0.315 %`; `HS22s к HS22: -0.072 % / -0.003 %`.

## ABANDON
- ABANDON: G9 (вторая часть, `git status … | wc -l` = 0). Рабочую копию `gl3v` одновременно меняют соседние сессии (1287 путей вне `T4/C12/`), поэтому выразить «лист ничего не менял» через `git status` нельзя. Заменено проверкой G10: в скриптах нет записи, артефактов C12 нет. Первая часть G9 — 0 обращений к запрещённому.

## Реестр
закрыто 10 из 11 (G1–G8, G10, G11); G9 — ABANDON (вторая часть), первая часть выполнена
