# GATES_AM_DATA_T — гейты тестировщика листа AM-DATA (13.11.2026)

Мутанты — копии `am_data.py` в `<scratchpad>/am_mut_data/`, запуск: `AM_DATA_PATH=<копия> AM_WATCH_EXTRA=<scratchpad>/am_mut_data/out_m8 python3 -W ignore -m pytest tests/test_s18_am_data*.py -q`.

## T1 — все тесты на коде автора
CHECK: python3 -W ignore -m pytest tests/test_s18_am_data*.py -q
EXPECT: все прошли
EVIDENCE: 33 passed in 26.44s

## T2…T9 — мутации падают (число упавших / 33)
- T2 AM-M1 (a_d из v_{d+1}) `m1_next_day`: 18 failed.
- T3 AM-M2 (норма по всей выборке) `m2a_whole_norm`: 19 failed.
- T4 AM-M2 (норма с днём r) `m2b_norm_with_r`: 8 failed.
- T5 AM-M4 (перенос `np.roll`, без единиц до r0) `m4a_roll`: 13 failed.
- T6 AM-M4 (сдвиг −252, вперёд) `m4b_forward`: 15 failed.
- T7 AM-M11 (q из окна d+1) `m11a_q_future`: 11 failed.
- T8 AM-M11 (q центрован по всей выборке) `m11b_q_whole`: 13 failed.
- T9 AM-M8 (`--check*` пишет файл) `m8_check_writes`: 3 failed.
- Дополнительно: `m_r0_wrong` 3 failed; `m_no_clip` 4 failed; `m_units_volume` (volume вместо value) 5 failed.

Замечание: первая версия мутанта `m4a_roll` (roll + затирание головы единицами) эквивалентна боевому коду и не ловится — это не мутация; заменена на roll без затирания.
