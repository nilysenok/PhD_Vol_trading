# GATES K6 — куб «комбинация × бумага × год» и разбор провала честного варианта

Задание: `docs/plany/kontr/zadaniya/K6_kub.md`. Правила до счёта: `docs/plany/kontr/chestnyj/PRAVILA.md`.
Владение: `moex_volatility/kontr/chestnyj/`, `tests/test_kontr_ch_*.py`, `docs/plany/kontr/chestnyj/{razbor,README.md}`, этот файл.
Куб (тяжёлый, не коммитится): `moex_volatility/kontr/out/kub/k6_2026-12-04` (11 ГБ). Коммит кода при сборке: `ca61603aa` (+ неотслеженные файлы K6).

## Решения до счёта (записаны до первой правки кода)
- Автомат (`bt_contrarian_v3`) стартует с бара WARMUP=200 на всём ряду и не обнуляется на границе года; позиция года Y — срез `pos[ys:ye]`
  (`strategies_walkforward_v4.py:618-619`, `pozicii_a.py:70-74`). Движок делает так же: один запуск от WARMUP до конца ряда, срезы по годам.
  Проверяется тестом причинности (`end_idx` не меняет позицию до `end_idx`).
- Строка d таблицы позиций = «день d+1» из PRAVILA (доход ln(C[d+1]/C[d])). Комиссия трёх исполнений — на |p[d]−p[d−1]| в строке d.
  Для «закрытие d» это ровно `metriki.chistaya`. Для двух других PRAVILA строку комиссии не уточняет — принято: строка исполнения.
- «День в позиции» при «открытие d+1»: p[d−1]≠0 или p[d]≠0.
- Куб строится на полной сетке, прореживание кода (`rm_grid[::2]` в фазе 1 отбора) описывается и воспроизводится только в `otbor` (с K7 — `otbor_kuba`).

Переименовано в K7: `ispolnenie→tri_ispolneniya`, `otbor→otbor_kuba`, `razbor→razbor_k6`, `yakor→yakor_k6`, `tests/test_kontr_ch_ispolnenie.py→tests/test_kontr_ch_tri_ispolneniya.py` (причина: совпадение имён с чужими тестовыми файлами проекта). Команды в гейтах ниже даны по новым именам; EVIDENCE — как был записан в K6.

## Гейты
G1. Якорь: голосование топ-10 из `A2_PARAMETRY.csv` через движок = обе позиции-якоря в 272 клетках из 272 (2 варианта × 2 стратегии × 17 бумаг × 4 года).
- CHECK: `python3 -m moex_volatility.kontr.run_a_itog --out moex_volatility/kontr/out/k6_yakor` (код 0), затем `python3 -m moex_volatility.kontr.chestnyj.yakor_k6 --anchors moex_volatility/kontr/out/k6_yakor`
- EXPECT: «272 из 272», код возврата 0
- EVIDENCE: run_a_itog: «позиции из комбинаций = позиции прогона: 272 из 272 клеток», rc=0, 33 с. yakor: «  VTBR: накоплено 272 из 272 / якорь: 272 из 272» (повторён после всех правок кода). Мутант «голосование без порога» ловится (`test_yakor_lovit_isporchennyj_golos`).

G2. Куб построен одной командой, сверка 20 из 20 (зерно объявлено), для «закрытие d» + 0,05 % равен `metriki.py`, манифест (sha256 входов, коммит, размеры сеток).
- CHECK: `python3 -m moex_volatility.kontr.chestnyj.kub --out moex_volatility/kontr/out/kub/k6_2026-12-04`
- EXPECT: «сверка 20 из 20», `MANIFEST.json` есть, размеры сеток S1/S2 записаны
- EVIDENCE: «куб построен за 363 с»; «сверка куба с прямым расчётом: 20 из 20 (зерно 20261204)»; «сверка «закрытие d», 0,05 % с metriki.py: 20 из 20»; MANIFEST.json: сетки S1 27×108×24 = 69 984, S2 9×108×24 = 23 328, 85 файлов с sha256, sha256 цен 5453fb8f…, граница `date < 2026-03-02`. Вторая сверка с зерном 7 — 40 из 40 (`test_sverka_kuba_20_iz_20_dvumya_zernami`).

G3. R1–R5 есть в `docs/plany/kontr/chestnyj/razbor/`, `RAZBOR.md` со ссылками; числа перемерены; отбор в кубе при «закрытие d», 0,40 % воспроизводит топ-10 `A2_PARAMETRY.csv`.
- CHECK: `python3 -m moex_volatility.kontr.chestnyj.razbor_k6 --kub moex_volatility/kontr/out/kub/k6_2026-12-04 --out docs/plany/kontr/chestnyj/razbor --anchors moex_volatility/kontr/out/k6_yakor`
- EXPECT: R1…R5 записаны; «отбор по кубу = A2_PARAMETRY» во всех клетках
- EVIDENCE: файлы R1_kak_schitalsya.md, R2_proshloe_protiv_goda.csv, R3_setka.csv, R3_razlozhenie.csv, R4_rezerv.csv, R5_ispolnenie.csv, R0_sverka.txt, RAZBOR.md есть; «отбор по кубу = A2_PARAMETRY, kak_napechatano: клеток 136; порядок топ-10 равен 136; множество топ-10 равно 136; флаг резерва равен 136» и то же для do_goda_Y; «готово за 261 с». Числа RAZBOR.md сверены с таблицами после последнего прогона. R3 для случайных комбинаций пересчитан из позиций движка (`test_r3_nezavisimyj_pereschet_iz_dvizhka`), `portfel_e` = `a_tablicy.znacheniya` (e=0).

G4. Тесты зелёные; три мутанта пойманы (закрытие d+1 как d; 0,40→0,05 в кубе отбора; год Y+1 в ячейку Y); граница отложенной выборки.
- CHECK: `python3 -m pytest tests/test_kontr_ch_*.py -q` и `KONTR_SLOW=1 python3 -m pytest tests/test_kontr_ch_*.py -q`
- EXPECT: всё passed
- EVIDENCE: быстрые — 54 passed; с KONTR_SLOW=1 — 62 passed (70 с). Мутанты: `test_mutant_zakrytie_d1_kak_zakrytie_d_lovitsya`, `test_mutant_komissiya_otbora_040_zamenena_na_005_lovitsya`, `test_mutant_god_Y_plus_1_v_yacheyku_Y_lovitsya`; дополнительно: комиссия не той строки, окно с последней сессией Y−1 (куб и отбор), голосование без порога. Граница: порча цен с первой сессии Y не меняет окно «до Y» (куб и сам отбор, 3 исполнения), `obrezat_granitsu`, все даты куба < 2026-03-02.

G5. Прежние тесты зелёные и не изменены.
- CHECK: `python3 -m pytest tests/test_kontr_*.py -q` и `git status --short tests/ moex_volatility/kontr/*.py moex_volatility/kontr/v4_c22a`
- EXPECT: passed; нет изменений в существующих файлах
- EVIDENCE: «202 passed, 13 skipped in 139.33s» (skipped — медленные тесты без KONTR_SLOW); git status по этим путям — только три новых `?? tests/test_kontr_ch_*.py`, изменений существующих файлов нет (`docs/plany/kontr/ZHURNAL.md` был изменён до K6, не мной).
