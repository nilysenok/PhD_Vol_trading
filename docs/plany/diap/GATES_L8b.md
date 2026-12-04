# GATES — L8b, правки круга 1 по вариантам отбора L7 (подход A, S5/S6), kodir, 04.12.2026

SHA-256 до правок: позиции `47797723c79b3fb345f1d63ae7743d767b34beabd2617759e5573e7afb92ec3a`, параметры `9518967d04f53cde37cf5d0e9dfb6c4e259ad6cb63ec7999d7b00a91013505da`. После полного прогона (2 процесса, 1171 с) — те же, `cmp` с копией до правок без различий. Полный прогон нужен: изменился хэш кода позиций (`l7_varianty.py`, прогон перенесён в `l7_raschet.py`).

## G1 — сверка с манифестом и эталоном без расчёта
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --sverka
EXPECT: OK, код 0
EVIDENCE: «сверка V0 с L4 (A, 2022–2026): строк V0 36960, эталон 36960, только с одной стороны 0, max |Δ позиции| 0.0, max |Δ доходности| 0.0 / OK», код 0

## G2 — `--check` пересчитывает таблицы в памяти и сравнивает; порча ячейки — не OK
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --check → OK, код 0; с `--tablicy <копия вне репозитория с ячейкой 1.2169→1.2170>` → не OK, код 1
EXPECT: OK/0; РАСХОЖДЕНИЕ/1
EVIDENCE: на чистых таблицах «OK», код 0; на копии (scratchpad/g2): «РАСХОЖДЕНИЕ: …/g2/l7_svod.csv не совпал с пересчётом / РАСХОЖДЕНИЕ», код 1. Тесты `test_l7_check_*` (3) — passed

## G3 — подмена файла позиций в копии каталога вне репозитория → отказ
CHECK: копия vyhod/l7 в scratchpad, позиции V1 обнулены (scratchpad/isportit.py), python3 scripts/diap/l7_otbory.py --vyhod <копия> --bez-rascheta --sverka
EXPECT: ОТКАЗ по хэшу, код 2
EVIDENCE: «ОТКАЗ: манифест не совпал с текущими файлами, входами и кодом позиций: ['pozicii_sha256']», код 2; каталог таблиц не создан. Тесты `test_l7_podmena_*` (2) — passed

## G4 — тесты
CHECK: python3 -m pytest tests/diap -q -k l7
EXPECT: passed, 0 failed, тестов не меньше 8
EVIDENCE: 37 passed, 107 deselected (прежних 8 не менялись). Мутация в коде (`god_otbora` возвращает `god`): 8 failed — окно V1 ловится на уровне границы окна и на уровне позиций; мутация возвращена, 37 passed

## G5 — `--stavka` с файлом, не покрывающим 2022–2024
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --stavka docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv --tablicy <вне репозитория>
EXPECT: ОТКАЗ, код 2
EVIDENCE: «ОТКАЗ: ставка: файл 2026-10-30_kluchevaya_stavka_2025_2026.csv начинается 2024-10-28, период расчёта — с 2022-01-03; ряд не покрывает период, заполнение не делается», код 2; таблицы не записаны

## G6 — свод: 16 строк, значения V0–V3 прежние; позиции прежние
CHECK: python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7 --bez-rascheta --check --proverka-svoda; shasum -a 256 …/pozicii_A_varianty.parquet
EXPECT: 16 строк; Шарп при равных весах П1 1,2169/2,059; −0,3551/−0,3544; 1,4565/2,0891; −0,3115/−0,3686; SHA 47797723…
EVIDENCE: «строк в l7_svod.csv: 16 (нужно 16)», совпало 4 из 4, OK, код 0; значения V0–V3 в l7_svod.csv: 1,2169/2,059; −0,3551/−0,3544; 1,4565/2,0891; −0,3115/−0,3686; SHA 47797723c79b3fb3…

## G7 — изменены только файлы владения
CHECK: git status --short -uall
EXPECT: из моих — только scripts/diap/l7_*, tests/diap/test_l7_*, vyhod/l7, tables/l7_*, L7_OTCHET.md, GATES_L8b.md
EVIDENCE: список `?? … l7|L7|L8b`: l7_ocenka, l7_otbory, l7_raschet, l7_stavka, l7_varianty, test_l7_manifest/ocenka/otbory/poziciya, vyhod/l7, tables/l7_*, L7_OTCHET.md, GATES_L8b.md (GATES_L7.md и zadaniya/ — не мои правки, лежали до начала)

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0
