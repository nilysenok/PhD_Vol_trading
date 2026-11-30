# GATES_ARH13 — лист Р8-ARHX (arhitektor, 01.12.2026)

CHECK запускать из `docs/otchety/gl3v/T4/C13/` (копия `PhD_Vol_trading_gl3v`). Скрипты — `cd diag; PYTHONWARNINGS=ignore python3 …`. EVIDENCE — вывод прогона 01.12.2026 ≈ 02:0x MSK.

## G1 — кадры h5/h22 сверены, М17 баз = FIX
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a0_frame.py | grep -E "max\|F0|^  F5c |^  HS22 "`
EXPECT: max|F0 − HARC| 0.0; F5c dev 0.36094 full 0.62275; HS22 dev 0.49577 full 0.80691
EVIDENCE:
```
  max|F0 − HARC| (C8 lf0 против KAL HARC КЛ1): 0.0
  F5c      dev 0.36094  W22 0.93208  full 0.62275
  HS22     dev 0.49577  W22 1.16381  full 0.80691
```

## G2 — причина h5: HAR-C против F5c (dev хуже, W22 лучше, не значимо)
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a1_why.py 5 | grep -E "^\[(dev|W22)\] М17"`
EXPECT: dev Δ −2.73, W22 Δ 4.1, p 0.1283
EVIDENCE:
```
[dev] М17 F5c 0.36094  HARC 0.37079  Δ -2.73 %  DM p 0.9854  SE 1.246 %
[W22] М17 F5c 0.93208  HARC 0.89389  Δ 4.1 %  DM p 0.1283  SE 3.593 %
```

## G3 — причина h22: GRU против HS22
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a1_why.py 22 | grep -E "^\[(dev|W22)\] М17"`
EXPECT: dev Δ −21.91, W22 Δ 16.82, p 0.2337
EVIDENCE:
```
[dev] М17 HS22 0.49577  GRU 0.60436  Δ -21.91 %  DM p 0.9461  SE 13.377 %
[W22] М17 HS22 1.16381  GRU 0.96803  Δ 16.82 %  DM p 0.2337  SE 22.663 %
```

## G4 — выход за диапазон обучения отсутствует (2 горизонта × 2 окна)
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a2_pool.py | grep -c "строк вне диапазона 0"`
EXPECT: 4
EVIDENCE: `4`

## G5 — вложение ядра: реплика K0 = HAR-C побитно
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a3_kernel.py 5 K0 | grep "^K0 сверка"`
EXPECT: max |Δ| 0.00e+00 дважды
EVIDENCE: `K0 сверка с T1-C3B-HARC-F (ln F сырой): max |Δ| 0.00e+00; с KAL КЛ1 (F⁰): max |Δ| 0.00e+00`

## G6 — (Р) KM: F5c′ +0,62 %, p 0,0846, ниже MDE
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a3_kernel.py 5 K0,KM | grep "^KM "`
EXPECT: F5c' Δ +0.62 p 0.0846; годы [0.56, -0.31, 2.01, 0.85, 0.04]; бумаг 12
EVIDENCE: `KM   ядро 0.36405 Δ +1.82 | P5½' 0.36099 (+1.13) | F5c' 0.35869 Δ +0.62 p 0.0846 SE 0.451 MDE 0.956 | годы [0.56, -0.31, 2.01, 0.85, 0.04] | бумаг 12`

## G7 — контроль (б) рынка: сдвиг 252 сессии хуже базы
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a3_kernel.py 5 K0,KMp | grep "^KMp"`
EXPECT: F5c' Δ −0.38
EVIDENCE: `KMp  ядро 0.39141 Δ -5.56 | P5½' 0.37040 (-1.44) | F5c' 0.36229 Δ -0.38 p 0.6301 SE 1.125 MDE 2.388 | годы [-1.84, 2.41, 0.72, -2.4, -1.0] | бумаг 6`

## G8 — (М) ML в ядре хуже базы
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a3_kernel.py 5 K0,KT | grep "^KT "`
EXPECT: F5c' Δ −0.77
EVIDENCE: `KT   ядро 0.38534 Δ -3.92 | P5½' 0.37077 (-1.55) | F5c' 0.36370 Δ -0.77 p 0.9163 SE 0.552 MDE 1.173 | годы [-1.17, -0.42, 0.64, -1.61, -1.12] | бумаг 3`

## G9 — (Г) межгоризонтные комбинации: ни одной положительной PIT-строки
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a4_stack.py | awk '/PIT/ && /Δ \+/ {n++} END {print n+0}'`
EXPECT: 0
EVIDENCE: `0`

## G10 — (Г-ядро) HC22K сверен с harc_dev.csv; JK b +1,41 %, контроли хуже базы
CHECK: `cd diag; PYTHONWARNINGS=ignore python3 a5_h22.py | grep -E "^сверка|^b: |^контроль"`
EXPECT: HC22K 0.49677; b Δ +1.41 (годы 2 из 5); контроли −0.74 и −2.10
EVIDENCE:
```
сверка: HC22 КЛ0 dev 0.53079 (C7 lk 0.53079); HC22K КЛ1 dev 0.49677 (harc_dev.csv 0,49677)
b: ⅓ M22 + ⅓ HC22K + ⅓ P5½(d)                  | 0.48875 Δ +1.41 p 0.1941 SE 1.61 MDE 3.418 годы [-2.92, -1.38, -3.41, 3.56, 7.01] бумаг 10 | 1.03043 Δ +11.46 p 0.1079 | full 0.7410
контроль: b с HC22 КЛ0                         | 0.49943 Δ -0.74 p 0.6418 …
контроль: b с GRU вместо HC22K                 | 0.50617 Δ -2.10 p 0.7206 …
```

## G11 — запреты: скрипты не обращаются к test_locked, .env, data/fwd*, dre_fwd; сторож 2026-03-02 на месте
CHECK: `awk '/test_locked|\.env([^i]|$)|data\/fwd|dre_fwd/ {n++} END {print n+0}' diag/*.py; grep -c 'LOCK = pd.Timestamp("2026-03-02")' diag/c13_common.py`
EXPECT: 0 и 1
EVIDENCE: `0` / `1`. Ручная часть: файлы данных читались только с фильтром date ≤ 2025-12-31 (`c13_common.rd`, `panel`); `a3_kernel` берёт `engine.panel("dev")`, а `a5_h22` — `T1c9.HARC22` через `rd`.

## G12 — PIN sha256 скриптов диагностики
CHECK: `shasum -a 256 diag/*.py`
EXPECT: совпадает со списком
EVIDENCE:
```
875a6cb32e2b2bf32a1ef7129b996cf8a279a20c376cb795238ccfde70a5178e  diag/a0_frame.py
88e98f14d4848720c3e3741c6ae47f7826137996e5106f0e7b429aa38b6f4307  diag/a1_why.py
71e67b0403e5aec8fc767a22e8c6380208240db8411630d0efab7b157cc98407  diag/a2_pool.py
9e0234193f6b649d5387952dddabf7bb70d7ec84c641bee743a1fbd4f5b57723  diag/a3_kernel.py
558cffee1e694966a9c19ef68e156769699b7688a10da972c3407d2cf30bc809  diag/a4_stack.py
e8d2d76e24438e8d491824a7d76f6bf6995602f8c05414b461671a5ce86ada8a  diag/a5_h22.py
1d3781cff0b9185fe2dcf22a92abee6ab040c74eedeb2d1394f38f0152faf6eb  diag/c13_common.py
04e2f434ef574acbd2d91719c83a04b083b1c71c53bb10b71e864d723b2677e7  diag/s0_probe.py
```

## G13 — ARH13: своя ошибка первой строкой, 12 разделов
CHECK: `head -3 ARH13.md | grep -c "Своя ошибка"; grep -c "^## " ARH13.md`
EXPECT: 1 и 12
EVIDENCE: `1` / `12`

## G14 — C13_CARD: 9 разделов (0–8), Г-пары 61
CHECK: `grep -c "^## " C13_CARD.md; grep -c "61 пара" C13_CARD.md`
EXPECT: 9 и 1
EVIDENCE: `9` / `1`

## G15 — не закоммичено; рядов, строк реестра и кода T4C13 нет
CHECK: `git -C ../../../../.. log -1 --format=%h; ls ../../../../../data/regen/gl3v/T4 | awk '/T4C13/ {n++} END {print n+0}'; awk '/T4C13/ {n++} END {print n+0}' ../../REESTR.csv; ls ../../../../../models_v2/gl3v | awk '/t4c13/ {n++} END {print n+0}'`
EXPECT: 9ebf97bc5; 0; 0; 0
EVIDENCE: `9ebf97bc5` / `0` / `0` / `0`. Изменения `REESTR.csv` и неотслеживаемые файлы в `data/regen/gl3v/T4` есть в `git status`, но они не мои: это соседние листы, строк T4C13 среди них нет.
