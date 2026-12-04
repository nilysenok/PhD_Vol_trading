# K6 — куб «комбинация × бумага × год» и разбор провала честного варианта

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Правила до счёта — `PRAVILA.md` (не правятся). Выводы — `razbor/RAZBOR.md`.
Код — пакет `moex_volatility/kontr/chestnyj/`, тесты — `tests/test_kontr_ch_*.py`. Файлы `v4_c22a/`, прежние модули и тесты не тронуты.

## Команды (из корня копии)
```
python3 -m moex_volatility.kontr.run_a_itog --out moex_volatility/kontr/out/k6_yakor          # якоря, ≈35 с
python3 -m moex_volatility.kontr.chestnyj.yakor_k6 --anchors moex_volatility/kontr/out/k6_yakor   # G1: 272 из 272, ≈3 с
python3 -m moex_volatility.kontr.chestnyj.kub --out moex_volatility/kontr/out/kub/k6_2026-12-04 # G2: куб + сверка 20+20, 363 с на 6 процессах, 11 ГБ
python3 -m moex_volatility.kontr.chestnyj.razbor_k6 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out docs/plany/kontr/chestnyj/razbor   # R1–R5, ≈3,5 мин
python3 -m pytest tests/test_kontr_ch_*.py -q                  # быстрые (54)
KONTR_SLOW=1 python3 -m pytest tests/test_kontr_ch_slow.py -q  # медленные (8, ≈1 мин; нужен куб)
```

## Как запускается автомат: на всём ряду или с начала года
**На всём ряду от бара `WARMUP = 200` и режется по году** — не стартует с начала года. В коде: `dispatch_bt_atr_v3(..., WARMUP, test_end, 1)`
(`strategies_walkforward_v4.py:618-619`) считает с бара 200 до конца года Y, позиция года — срез `pos[ys:ye]` (`pozicii_a.py:70-74`); состояние автомата
(позиция, стопы, счётчики) переходит через границу года. Движок (`dvizhok.polnaya_setka`, `pozicija_odnoj`) делает так же: один запуск от бара 200
до конца ряда, срезы по годам. Для S1/S2 (Contrarian, `bt_contrarian_v3`) автомат причинный: позиция до бара `end_idx` не зависит от `end_idx`
(тест `test_avtomat_prichinnyj…`), поэтому срез полного ряда = позиция кода; исполнительный слой тоже причинный. Окна отбора кода (end = `train_end`) совпадают
со срезами тех же позиций.

## Сетки куба (перемерено, `MANIFEST.json`)
| | сигналы | риск | слой | комбинаций |
|---|---|---|---|---|
| S1 | 27 (`ma_window`×`z_entry`×`z_exit`, 3×3×3) | 108 (`RM_GRIDS_V4`, Contrarian/daily) | 24 (`EXEC_GRID_DAILY`) | 69 984 |
| S2 | 9 (`bb_window`×`bb_std`, 3×3) | 108 | 24 | 23 328 |

Куб построен на ПОЛНОЙ сетке. Единственное прореживание кода: фаза 1 отбора берёт каждую 2-ю риск-комбинацию (`rm_grid[::2]`, 108 → 54; `strategies_walkforward_v4.py:523-528`; для сеток
> 200 — каждую 3-ю, для S1/S2 не срабатывает); дальше топ-50, соседи ±1, ±2, топ-20 (фазы 2–3). Это правило воспроизводит `otbor_kuba.py` (не куб). Прогрев — 200 баров (2015-03-27 для большинства
бумаг, IRAO 2015-04-22, MTSS 2015-04-09); первый год куба 2015 — только строки от бара 200.

## Куб: файлы и интерфейс (его читает следующий лист)
Каталог `moex_volatility/kontr/out/kub/<метка>/` (не коммитится): `MANIFEST.json` (коммит, sha256 цен и кода `v4_c22a`, размеры сеток, оси, sha256 каждого файла),
`poz_<S>_<T>.npy` (int8, K×n: позиции всех комбинаций на всём ряду), `yach_<S>_<T>.npy` (float64, K×11×3×2×9), `ceny_<T>.npz`, `r3_<S>_e<e>.npy`, `klejka_<вариант>_e<e>.pkl` (кэш отбора).

`moex_volatility/kontr/chestnyj/kub_chtenie.py`, класс `Kub(папка)`:
- `poz(sid, t)` → memmap int8 `(K, n)`; `yach(sid, t)` → memmap `(K, G, 3, 2, 9)` по осям [комбинация, год (`goda`: 2015…2025), исполнение, комиссия, поле];
- исполнение: 0 «закрытие d», 1 «открытие d+1», 2 «закрытие d+1»; комиссия: 0 = 0,40 % (отбор), 1 = 0,05 % (оценка);
- поля (`tri_ispolneniya.POLYA`): `n` (сессий), `S`, `S2` (сумма и сумма квадратов net), `dni_poz`, `vhody` (внутри года, как `metriki`), `vhod_pervaya`, `dni_pribyl` (дней в позиции с net > 0),
  `prosadka` (внутри года, доля), `net_posl` (net последней строки года);
- `ceny(t)` → dict(dates, open, close, lr, lo, lc); `granicy_goda(t, год)` → (a, b) строки года;
- `sharpe_goda(sid, t, год, e, ic)` → Шарп (K,); `sharpe_okna(sid, t, Y, 'pech'|'chest', e, ic)` → Шарп окна отбора года Y; `sums_okna`, `okno_strok`;
- индекс комбинации `k = (i_sig·108 + i_rm)·24 + i_ep` — `dvizhok.indeks(sid, sp, rm, ep)` / `dvizhok.razlozhit(sid, k)`; сетки — `dvizhok.seti(sid)`.
Отбор: `otbor_kuba.otbor(kub, sid, t, год, 'pech'|'chest', e, ic)` → `{'top10': [(k, шарп)], 'rezerv': bool}`; `otbor_kuba.klejka(kub, вариант, e)` — все клетки; позиции периода и показатели —
`portfel_e` (`Period`, `pokazateli_klejki`, `pokazateli_kombinacii`, `net_i_q`). Окна: 'pech' = [200, начало Y+1), 'chest' = [200, начало Y − 1) строк (последняя сессия Y−1 исключена, K5).

## Определения, принятые там, где PRAVILA молчит (записаны до счёта)
- Строка d таблицы позиций = «день d+1» из PRAVILA (доход C[d] → C[d+1]); формулы трёх исполнений — в `tri_ispolneniya.py` (шапка).
- Комиссия — на |p[d] − p[d−1]| в той же строке d для всех трёх исполнений (для «закрытие d» это ровно `metriki.chistaya`). Для e=1, 2 PRAVILA строку не уточняет: принята строка исполнения.
- «В позиции» при «открытие d+1»: p[d] ≠ 0 или p[d−1] ≠ 0 (позиция была часть дня); при «закрытие d+1»: p[d−1] ≠ 0.
- Периодные метрики (R3–R5): позиция до первой строки периода 2022-01-03 — 0, как у `metriki.chistaya`; ячейки куба берут настоящую предыдущую позицию ряда.
- У 9 бумаг из 17 в 2022–2025 не 1062 строки, а меньше (LSRG 1052, OGKB 1056, NVTK и VTBR 1058, IRAO, MTLR, PHOR, TATN 1060, MTSS 1061): портфель на объединении дат (1062),
  отсутствующая дата = 0 (как `fillna(0)` в `sverka.portfel_strategii`); показатели бумаги — по её собственным строкам.

## K7 — счётчик вариантов круга
Переименовано в K7: `ispolnenie→tri_ispolneniya`, `otbor→otbor_kuba`, `razbor→razbor_k6`, `yakor→yakor_k6` (совпадали с чужими тестовыми файлами).
```
python3 -m moex_volatility.kontr.chestnyj.krug --karta 1 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out <новый каталог>   # ≈5 мин на 6 процессах
python3 -m pytest tests/test_kontr_ch_krug_*.py -q                                                                                # ≈45 с
```
Варианты — таблица `KARTA_1` в `krug_varianty.py` (`KARTY[N]`: следующий круг добавляет строки). Модули: `krug_okno` (правило окна, суммы ячеек), `krug_vybor` (этапный поиск, полная сетка, общие, сигналы), `krug_sborka` (голосование / один / усреднение), `krug_mera` (показатели, отклонения, мера, планка), `krug_schet` (параллельный счёт и кэш выбора), `krug_tablicy`, `krug_dsr`, `krug_chestnost` (тест честности на синтетике — им же пользуется счётчик). Определения круга — `KRUG_1_opredeleniya.md`, итоги — `KRUGI.md`.

## Что проверено (G1, G2, G4, G5 — `GATES_K6.md`)
Якорь 272 из 272; сверка куба 20 из 20 с прямым расчётом (зерно 20261204) и 20 из 20 с `metriki.py` для «закрытие d», 0,05 %; отбор по кубу = `A2_PARAMETRY.csv` в 136 из 136 клеток для каждого варианта
(порядок топ-10, множество, флаг резерва); `portfel_e` для e=0 = `a_tablicy.znacheniya`; R3 для случайных комбинаций пересчитан из позиций движка (не куба).
