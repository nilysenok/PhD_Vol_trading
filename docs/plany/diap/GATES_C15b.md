# GATES Ц15б — пакет лучшего варианта по оценке круга 11 (07.12.2026)

Владение: `scripts/diap/luchshij_c.py`, `luchshij_c_tekst.py`, `tests/diap/test_c_c11_ustoj.py`, `tests/diap/test_c_c11_paket.py`.
Одна правка вне списка: `tests/diap/test_c_luchshij_ustoj.py:195` (число строк таблицы соседей, см. «было → стало»).

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 таблицы пакета ≤ 60, проза ≤ 100 | `python3 -m pytest tests/diap/test_c_c11_paket.py -q -k paket_tablicy` | passed | 12 passed в файле (07.12) |
| G2 соседи словами, «было → стало» целиком, неизвестное имя — отказ | `pytest tests/diap/test_c_c11_paket.py -q -k "sosed or neizvestnyj or kazhdyj"` | passed | passed |
| G3 DSR — `c_otchet.dsr_okna` | `pytest tests/diap/test_c_c11_paket.py -q -k dsr` | passed | passed; функция в `c_otchet.py:124` есть, xfail не нужен |
| G4 `test_c_c11_ustoj.py` берёт код из `C_DIAP_SKRIPTY` | мутация шага `predel_ubytka_dnya_pct` 0,25→0,3 в копии каталога | тест падает | пойман: `test_shagi_novyh_polej`, `test_shagi_porog_ne_vyshe_rosta_i_predel_v_granicah` |
| G5 мутации в копии `c15_*` | 4 копии: dsr, obrezka, shirina, shag | каждая роняет тест | 4 из 4 пойманы |
| G6 общий гейт | `python3 -m pytest tests/diap -q -k test_c_` | 0 failed | 1198 passed, 0 failed |

Отступления: (1) названия параметров — «Время выхода», а не «выход ночного правила» (параметр бывает и у правил без ночи);
(2) таблицы — две строки на соседа (название и числа), одной строки на 60 знаков не хватает; (3) строка «Шаги:» с латинскими
именами полей в прозе не менялась (вне п. 2); (4) `cel/luchshij.md` не читался и не пересобирался (сохранённые файлы).
