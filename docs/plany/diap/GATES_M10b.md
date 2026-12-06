# GATES — M10b: отчёт владельцу, замечания аналитика полноты круга 4, kodir, 05.12.2026 16:35

## G1 — сборка и размеры
CHECK: `python3 scripts/diap/m_otchet.py; python3 scripts/diap/m_otchet.py --check; wc -l docs/plany/diap/ITOG_CHESTNYJ.md docs/plany/diap/OTCHET_CHESTNYJ.md docs/plany/diap/OTCHET_CHESTNYJ_prilozhenie.md`
EXPECT: коды 0; `OK`; итог ≤ 60, основной ≤ 350
EVIDENCE: сборка — «записан …» ×3, код 0; `--check` → `OK`, код 0; `wc -l`: ITOG 60, OTCHET_CHESTNYJ 322, OTCHET_CHESTNYJ_prilozhenie 5749 (05.12.2026). Закрыт.

## G2 — пункты 0–14: замечание → правка → тест; таблица «требование блока → где → статус» (44) перепроверена по новым файлам
CHECK: таблица в `M10b_OTCHET.md`
EXPECT: закрыто N из 44, остальное — в «не сделано» с причиной
EVIDENCE: `M10b_OTCHET.md`: пункты 0–14 — таблица «замечание → правка → тест»; требования блока: закрыто 44 из 44 (10 «частично/нет» перепроверены по новым файлам); не посчитано одно подчисло п. 1.5 («без единого входа» — нет столбца в `m_sdelki_konfiguracij.csv`) — в «Что не сделано» отчёта и в отступлении 6. Закрыт.

## G3 — тесты сборщика, не зависящие от номера лучшего и выбранного варианта; мутации ловятся
CHECK: `python3 -m pytest tests/diap -q -k "test_m_otchet or test_m_itog"`
EXPECT: passed, 0 failed; на синтетике с другой парой те же проверки зелёные; мутации: ответ п. 1.5 не из числа сделок; рычагу приписан результат сочетания; остановка при 2 из 3; остановка не объявлена при 3 из 3 — ловятся
EVIDENCE: `215 passed, 873 deselected` (0 failed). Мутации — тесты с `pytest.raises(AssertionError)` в `test_m_otchet_m10b.py`: `test_p15_mutaciya_otvet_ne_iz_chisla_sdelok_lovitsya`, `test_p2_mutaciya_rychagu_pripisan_rezultat_sochetaniya_lovitsya`, `test_p12_mutaciya_ostanovka_pri_2_iz_3_lovitsya`, `test_p12_mutaciya_ostanovka_ne_ob_yavlena_pri_3_iz_3_lovitsya` (+ среднее вместо медианы, сдвиг границы дат, расхождение со ставкой → код 1). «Другая пара»: `test_p12_dva_sostoyaniya_pervoj_stroki_na_dvuh_param` — две синтетические пары (меры 1,04 и 1,025) × два состояния, номера вариантов не совпадают с настоящими. Закрыт.

## G4 — сверка проверки цепочки
CHECK: `python3 scripts/diap/a_proverka.py`
EXPECT: `OK` либо красные только шаги, зависящие от параллельного счёта круга 6 (названы)
EVIDENCE: все 10 шагов `OK`, итог `OK` (в т. ч. `l9 --check`, `m_otchet --check`, `pytest tests/diap -k 'not integr'` → код 0, 113 с). Закрыт.

## G5 — сверка 12 случайных чисел итога и основного отчёта с таблицами
CHECK: `python3 <папка сессии>/sverka12.py` (скрипт читает числа из текста отчётов регулярными выражениями и из CSV напрямую, не через сборщик)
EXPECT: 12 из 12
EVIDENCE: зерно 750000, выбрано 12 из набора 21: 12 `OK`, «расхождений в выборке: 0»; весь набор: «совпало 21 из 21» (Спирмен S5 0,341; 11 из 11 без одной бумаги; минимум — без TATN; Шарп 1,216; 76,8 % дохода; честных попыток S5 — 62; 20,0 % с 28.02.2022; мера круга 1 — 107,4 %; Шарп 1,225; сделок 0,74; мера № 209 — 89,1 %; 53 входа). Закрыт.

## G6 — в рабочем дереве только файлы владения
CHECK: `git status --short -uall`
EXPECT: только файлы из владения листа
EVIDENCE: мои изменённые: `scripts/diap/m_otchet*.py`, `m_itog*.py` (в т. ч. новые `m_itog_podhod.py`, `m_otchet_popravka.py`, `m_otchet_pravila.py`, `m_otchet_rychagi_tablica.py`, `m_otchet_sdelki.py`, `m_otchet_sovpadenie.py`), `l9_glavnoe.py`, `l9_stavka.py` (только п. 8), `tests/diap/test_m_otchet*.py`, `test_m_itog.py`, новый `test_m_otchet_m10b.py`, `OTCHET_CHESTNYJ*.md`, `ITOG_CHESTNYJ.md`, `OTCHET_A.md`, `rychagi_vladelca.csv`, `GATES_M10b.md`, `M10b_OTCHET.md`. Остальные изменённые и новые файлы в дереве — листа M10a (`reestr_*`, `tables/m_pary.csv`, `m_validaciya.csv`, `m_krug6_varianty.csv`, `m_sovpadenie_parametrov*.csv`, `kartochki/K6_varianty.json`, `krugi/ch5_chisla.md`, `m_parametry_god.py`, `test_m_krug6_sostav.py`, `test_m_parametry_god.py`, `vyhod/m/krug6/`, `GATES_M10a.md`) — не тронуты. Закрыт.

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0
