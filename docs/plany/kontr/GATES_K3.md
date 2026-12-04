# GATES K3 (отказ на дырах в прогнозах, полнота манифеста)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. 04.12.2026. Порог дыр — 5 сессий (журнал К-010), константа `prognozy.MAKS_SESSIJ_BEZ_SIGMY`.

## G1 — порог: 5 принято, 6 отказ (h1, h5, h22; нет строки и NaN)
CHECK: `python3 -m pytest tests/test_kontr_k3_dyry.py -q`
EXPECT: тесты границы 5/6 по трём горизонтам и двум видам дыры зелёные; бумага без прогноза за год — отказ
EVIDENCE: 15 тестов зелёные (граница 5/6 × h1/h5/h22 × {NaN, нет строки}; год без прогноза — отказ с датами 2023-01-02…2023-12-29).

## G2 — исходный файл проходит, сверка 136/136 × 5 подходов
CHECK: `python3 -m moex_volatility.kontr.pereschet --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --out moex_volatility/kontr/out/k3_1` и `sverka_itog.csv`
EXPECT: rc 0; у A, B_pechat, B_v4, C, D kletok = polnostyu_sovpalo = 136
EVIDENCE: `k3_1/sverka_itog.csv`: A, B_pechat, B_v4, C, D — 136 из 136, строк 36042; максимум дыр σ в исходном файле — 1 сессия. Шарпы C S1 2,5716, S2 2,7907 — как прежде.

## G3 — манифест
CHECK: `python3 -m pytest tests/test_kontr_k3_vhod.py -q -k "manifest or chistota"` и поля в `k3_1/manifest.json`
EXPECT: есть sha256 эталонов, commit, чистота дерева по `moex_volatility/kontr/`, порог дыр
EVIDENCE: тесты зелёные; в `k3_1/manifest.json`: 16 sha эталонов, kommit_kopii 7b83b2636bea055c22d4520e9fe2b7eaa00beec9, derevo_chistoe_po_kontr «нет» (правки K3 не закоммичены), porog_dyr_sessij 5.

## G4 — отказ без следов
CHECK: `python3 -m pytest tests/test_kontr_k3_vhod.py -q -k sledy`
EXPECT: при отказе нет `--out` и каталога numba-кэша по умолчанию, счёт не вызван
EVIDENCE: зелёные; кэш создаётся подставленным `spisok_bumag` (как боевой код при чтении списка бумаг) и убирается; ранее существующий кэш не тронут.

## G5 — все тесты и мутанты
CHECK: `python3 -m pytest tests/test_kontr_*.py -q`; мутанты: порог 500, NaN не дыра, только h1, проверка после создания `--out`, кэш не убран
EXPECT: всё зелёное; каждый мутант роняет проверку границы или следов; счёт не запускается
EVIDENCE: 123 passed, 4 skipped (пропуски — в существующем наборе); мутанты пойманы тестами `test_mutaciya_*` обоих файлов.
