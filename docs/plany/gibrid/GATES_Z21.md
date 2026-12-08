# GATES Z21 — у проверенных дивидендных событий нет флага гэпа в панели (расследование)

Рабочая копия `PhD_Vol_trading_gl3v_gibrid`, ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z21_div_polnota.md`. Коммита нет.
Итог: причина — осознанное правило набора Д8 (не дефект), этап 2 не нужен. Закрыто 4 из 5; G4 — ABANDON.

## G1 — причина названа, у каждой гипотезы вердикт
CHECK: `grep -c "^| Г-" docs/plany/gibrid/div_polnota/RASSLEDOVANIE.md`
EXPECT: 8 (а–ж + з), у каждой вердикт
EVIDENCE: 8 (08.12.2026); причина — `RASSLEDOVANIE.md`, раздел «Причина»

## G2 — таблица 247 событий и итоги по годам
CHECK: `python3 -c "import pandas as pd; s=pd.read_csv('docs/plany/gibrid/div_polnota/SOBYTIYA.csv'); print(len(s)); print(pd.read_csv('docs/plany/gibrid/div_polnota/PO_GODAM.csv').shape)"`
EXPECT: 247 строк; PO_GODAM непустой
EVIDENCE: `247` и `(12, 11)`

## G3 — тесты (воспроизведение, мутация, известные ответы, утечка)
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_div_polnota*.py -q`
EXPECT: все прошли; мутация-дефект ловится (`test_nabor_sem_sobytij_mutaciya`, `test_pereschet_lovit_sdvig_gap`)
EVIDENCE: `17 passed in 3.11s`

## G4 — построитель исправленных флагов (этап 2)
ABANDON: G4 — этап 2 не нужен: причина — осознанное правило «строгий набор Д8», а не дефект (условие задания). Независимый пересчёт панели по правилу (`div_polnyj_tabl.ozhidaemye`) совпадает с `div_s_*`, `div_m_*` до 1e-12 на всех строках (`test_panel_ravna_pravilu`). `div_polnyj.py` не создан.
EVIDENCE: ABANDON

## G5 — метрики прогнозов с новыми флагами не считались (ручной гейт)
Выполнено: `python3 -m models_v2.gl3v.gibrid.div_polnyj_tabl`, `python3 -m pytest tests/gl3v_gibrid/test_div_polnota*.py -q`, чтение панелей и матрицы только для флагов и закрытий дат событий (разведочные скрипты в папке сессии). М17, QLIKE, потери и любые метрики прогнозов не считались; Y2026 читалась с фильтром date ≤ 03.02.2026.
EVIDENCE: перечень выше (08.12.2026)
