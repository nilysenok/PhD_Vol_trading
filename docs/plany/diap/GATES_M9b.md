# GATES — M9b: отчёт владельцу, замечания аналитиков круга 4, kodir, 05.12.2026 13:12

## G1 — сборка и размеры
CHECK: `python3 scripts/diap/m_otchet.py; python3 scripts/diap/m_otchet.py --check; wc -l docs/plany/diap/ITOG_CHESTNYJ.md docs/plany/diap/OTCHET_CHESTNYJ.md`
EXPECT: коды 0; `OK`; итог ≤ 60, основной ≤ 350
EVIDENCE: сборка код 0; `--check` — `OK`, код 0; итог 47 строк, основной 345 (приложение 727); имитация круга 5 в копии: итог 47, основной 349, код 0

## G2 — девять пунктов: замечание → правка → тест (таблица в `M9b_OTCHET.md`)
CHECK: `grep -c "^| [1-9] |" docs/plany/diap/M9b_OTCHET.md`
EXPECT: 9
EVIDENCE: 9

## G3 — тесты сборщика и мутации
CHECK: `python3 -m pytest tests/diap -q -k "test_m_otchet or test_m_itog"`
EXPECT: passed, 0 failed; мутации ловятся: оговорка о весах не выводится при наличии столбца; рычаг сравнивается с базой, а не с той же сборкой без рычага; подпись бутстрапа перепутана; знак теряется; подмена числа разведки не ловится; счёт остановки считает улучшением снижение меньше 0,01
EVIDENCE: `176 passed, 770 deselected`; мутации в копии (`mutacii.py`): база 176 passed; ошибки 1–6 — упало 3, 2, 4, 8, 3, 7 тестов (все поймано)

## G4 — сверка 12 случайных чисел итога и основного отчёта с таблицами
CHECK: скрипт сверки (вывод в `M9b_OTCHET.md`)
EXPECT: 12 из 12 совпали
EVIDENCE: итог — совпало 12 из 12; основной отчёт, раздел 1 — совпало 12 из 12; `G4: OK`

## G5 — владение файлами
CHECK: `git status --short -uall`
EXPECT: только файлы владения M9b (чужие правки M9a не трогал)
EVIDENCE: мои файлы: `scripts/diap/m_otchet*.py`, `m_itog*.py` (в т. ч. новые `m_itog_vesa.py`, `m_otchet_istochnik.py`, `m_otchet_rychagi.py`), тесты `test_m_otchet*.py`, `test_m_itog.py`, `test_m_otchet_m9b.py`, три отчёта, `rychagi_vladelca.csv`, `razvedka_do_testa.csv`, `GATES_M9b.md`, `M9b_OTCHET.md`; остальные изменённые файлы (`m_krug*.py`, `m_otbor.py` и др.) — M9a, не трогал

## Реестр
закрыто 5 из 5; ABANDON: 0; pending: 0
