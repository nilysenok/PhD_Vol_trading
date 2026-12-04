# GATES_R — расчётчик лестницы HJ1 (HAR-J h = 1), критерий В2, 03.12.2026

Корень CHECK: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lest`, `export PYTHONPATH=$PWD OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Команды запущены 03.12.2026 после расчёта (`--run`, один процесс, 5,8 с); числа ниже — вывод этих команд.

## G1 — регистрация 12 пар до счёта: каждый ряд записан позже регистрации, карточка не менялась после неё, у каждой пары один результат
CHECK: `python3 -m models_v2.gl3v.lest_hj1.run --reg-check; echo rc=$?`
EXPECT: `зарегистрировано до счёта, результаты записаны: ok`, rc=0
EVIDENCE: `зарегистрировано до счёта, результаты записаны: ok` / `rc=0` — закрыт

## G2 — в реестре этой копии 12 строк `reg` и 12 строк `res` по `UPR12.HJ1.*`, запись только через `common/reestr.py`
CHECK: `grep -c '^reg,UPR12.HJ1.' docs/otchety/gl3v/REESTR.csv; grep -c '^res,UPR12.HJ1.' docs/otchety/gl3v/REESTR.csv; grep -n "REESTR\|open(" models_v2/gl3v/lest_hj1/reg.py | grep -c "open("`
EXPECT: 12; 12; 0 (код листа не открывает файл реестра сам)
EVIDENCE: 12; 12; 0 — закрыт. До регистрации записей в реестре 6258, N программы 40169; после расчёта 6282 и 40181 (`MANIFEST.json`, `REZULTAT.md`)

## G3 — метрика воспроизводит записанное значение опоры K1E1 до 1e-6 (dev и full)
CHECK: `python3 -c "from models_v2.gl3v.lest_hj1 import ctl; r=ctl.metric_repro(); print({w:(round(d['mine'],10),round(d['recorded'],10),d['abs_diff'],d['ok']) for w,d in r.items()})"`
EXPECT: оба `ok = True`, |Δ| ≤ 1e-6
EVIDENCE: `{'dev': (0.2847415368, 0.2847415368, 0.0, True), 'full': (0.3762702581, 0.3762702581, 0.0, True)}` — закрыт

## G4 — контроль воспроизведения рядов: K1E1 (dev, full), E2, G80, G94 (dev) и М17 dev ступеней DJ, DW движком листа совпали с сохранёнными (допуск 1e-9 по f)
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj1_real.py; grep -c "макс. отн. расхождение f 0.0e+00" docs/plany/lestnicy/HJ1/rezultat/REZULTAT.md`
EXPECT: все тесты пройдены; 5 строк рядов с расхождением 0
EVIDENCE: `18 passed`; 5 — закрыт. Расхождение 0 (побитно); K1E1 full: наш ряд на 17 строк короче сохранённого (у них цель t⁺ = 2026-01-05) — отступление 1 в `REZULTAT.md`

## G5 — тесты листа проходят
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj1_*.py`
EXPECT: 0 failed
EVIDENCE: `102 passed` — закрыт

## G6 — мутанты ловятся: «закрыто + 1» (защита и перестановка будущих целей), «ворота по dev вместо full», «порог В2 сдвинут» (ворота шире, граница строгая, 13 бумаг, 3 года, пустое кризисное окно, кризис выброшен), «допуск HAR-J не учтён» (3 способа ослабить допуск + выбор по В1), «J подменён нулём», В3 по среднему, запас перевёрнут, окно 2026 без проверки
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj1_*.py -k mutant`
EXPECT: 0 failed (каждый мутант — тест, который падает на подмене исходника и проходит на честном коде)
EVIDENCE: `20 passed, 82 deselected` — закрыт (мутанты b2: 11, calc: 3, spec: 4 допуска, reg: 1, порядок: 1; ещё known-answer проверки без пометки mutant)

## G7 — выборка 2026 не открывалась: окно full кончается 31.12.2025 (отказ при дате или цели позже, чтение панели с фильтром по дате); пути `fwd`, `OTL`, `test_locked`, `.env` в коде листа отсутствуют
CHECK: `python3 -m models_v2.gl3v.lest_hj1.run --series-check; echo rc=$?; grep -rnE "fwd|OTL|test_locked|\.env|data/fwd" models_v2/gl3v/lest_hj1/ | wc -l`
EXPECT: `ряды в окне: ok`, rc=0; 0
EVIDENCE: `ряды в окне: ok` / `rc=0`; `0` — закрыт (тесты `check_window`, `load_panel` с панелью 2026 — отказ; мутант без проверки пропускает 2026)

## G8 — решение В2 пересчитывается из STUPENI.csv, RESHENIE.csv и первая строка REZULTAT.md согласованы, В1 и В3 помечены справочными
CHECK: `python3 -m models_v2.gl3v.lest_hj1.run --out-check; echo rc=$?`
EXPECT: `решение пересчитывается из STUPENI.csv: ok`, rc=0
EVIDENCE: `решение пересчитывается из STUPENI.csv: ok` / `rc=0` — закрыт

## G9 — независимый пересчёт М17 dev и full 13 рядов из файлов (pandas, QLIKE = r − ln r − 1) совпал с STUPENI.csv до 1e-7
CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj1_real.py -k recomputed`
EXPECT: 13 passed
EVIDENCE: часть `18 passed` в G4 (параметризованный тест по 13 ступеням пройден) — закрыт

## G10 — выходы в `rezultat/`: STUPENI.csv (13 строк), RESHENIE.csv (В2, В1, В3), GODA_BUMAGI.csv, REZULTAT.md (первая строка — выбранная ступень), MANIFEST.json
CHECK: `ls docs/plany/lestnicy/HJ1/rezultat; head -1 docs/plany/lestnicy/HJ1/rezultat/REZULTAT.md`
EXPECT: пять файлов и GATES_R.md; первая строка начинается «Выбрана по В2»
EVIDENCE: `GATES_R.md GODA_BUMAGI.csv MANIFEST.json REZULTAT.md RESHENIE.csv STUPENI.csv`; `Выбрана по В2: K1E1 (T1S5.h1.Z.K1E1), М17 full 0.3764 (ворота ≤ 0.4656), М17 dev 0.2847, запас к цели 21.6 %` — закрыт

## G11 — файлы выпуска не тронуты, запись только в своих путях
CHECK: `git status --short docs/otchety/gl3v/FIX docs/otchety/gl3v/UPR11 docs/otchety/gl3v/COVERAGE docs/otchety/gl3v/T1 models_v2/gl3v/upr11 models_v2/gl3v/upr8 | wc -l`
EXPECT: 0
EVIDENCE: 0 — закрыт. Изменён только общий `docs/otchety/gl3v/REESTR.csv` (добавлены 24 строки через `reestr.py`)

## G12 — файл кода ≤ 500 строк
CHECK: `wc -l models_v2/gl3v/lest_hj1/*.py | sort -n | tail -2`
EXPECT: максимум < 500
EVIDENCE: `157 models_v2/gl3v/lest_hj1/spec.py`, `736 total` на 7 файлов — закрыт

## G13 — число процессов ≤ 3 на лист, зёрна: нет (МНК детерминирован)
CHECK: РУЧНОЙ — число процессов командой не выразить: расчёт запущен одной командой `--run`, один процесс, `OMP_NUM_THREADS=2`; тесты — один процесс pytest
EXPECT: 1 процесс
EVIDENCE: `--run`: 5,87 с пользовательского времени, 1 процесс; зёрен нет — закрыт (ручной)

## Реестр
закрыто 13 из 13; ABANDON: 0; pending: 0 (G13 — ручной, названо явно). Независимая проверка (раздел П) — не относится к расчётчику, не выполнялась.
