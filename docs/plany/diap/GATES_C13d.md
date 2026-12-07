# GATES Ц13д — допуск «без 5 % лучших сделок», исключение из правила корреляции, строки отчёта (круг 11, ДОП4 разделы 6, 7, 9)

Копия `PhD_Vol_trading_gl3v_diap`, ветка `gl3-v-diap`, 07.12.2026. Владение: `scripts/diap/c_stress.py`, `c_dvojniki.py`, `c_otchet_dop.py`, `c_otchet.py`, `tests/diap/test_c_c11_dopusk.py`, этот файл. `c_otchet.py`: одна строка (передача `peresch` и `bd` в `DOP.stroki_c10`).

## Гейты

### G1. Свои тесты зелёные
CHECK: `python3 -m pytest tests/diap/test_c_c11_dopusk.py -q`
EXPECT: 0 failed
EVIDENCE: 33 passed (07.12.2026, после последней правки кода)

### G2. Прежние тесты `test_c_` — падают только названные
CHECK: `python3 -m pytest tests/diap -q -k test_c_`
EXPECT: 0 failed из-за листа д
EVIDENCE: 1127 passed, 0 failed, 1088 deselected (в прогон входят тесты листов б, в, г — их файлы в рабочей копии на момент прогона уже лежали). Узкий прогон по моим файлам: `test_c_c11_dopusk, test_c_stress, test_c_c10_stress, test_c_dvojniki, test_c_c10_otchet, test_c_otchet, test_c_otchet_dop` — 172 passed.

### G3. Мутации пойманы (подложить → тест падает → вернуть)
CHECK: подложить по одной и запустить `python3 -m pytest tests/diap/test_c_c11_dopusk.py -q`
EXPECT: на каждой ≥ 1 failed; после возврата — 0 failed
EVIDENCE: см. таблицу ниже; после возврата всех — 33 passed

### G4. Размеры файлов
CHECK: `wc -l …` и `python3 -m py_compile …`
EXPECT: каждый ≤ 500 строк, функция ≤ 60 строк
EVIDENCE: `c_stress.py` 363, `c_dvojniki.py` 293, `c_otchet_dop.py` 257, `c_otchet.py` 317, `test_c_c11_dopusk.py` 442; py_compile — ok; самая длинная новая функция (`_sdvig`) — 27 строк

### G5. `--check` прежних файлов допуска не исчезает молча
CHECK: `test_sverka_prezhnego_fajla_po_obshchim_stolbcam_i_novye_nazvany`, `test_komanda_check_prezhnego_fajla_kod_0_i_govorit_chto_ne_sverila`
EXPECT: passed
EVIDENCE: passed (в составе G1). Выбрана сверка по общим столбцам (не пересборка файла): прежний `dopusk_C9.csv` / `dopusk_C10.csv` сверяется по столбцам, которые в нём есть; `main --check` печатает «не сверялось (столбцов нет в файле): …»; столбец файла, которого нет в коде, — расхождение; подмена числа в общем столбце — код 1

### G6. `para_bez_polya` в карточке C11 работает без правок
CHECK: `test_para_bez_polya_v_kartochke_c11_dejstvuet_pri_stress_5pct`
EXPECT: passed
EVIDENCE: passed (3 набора Шарпов пары × граница условия `dolya_bez_5pct`); код `_stroka` / `_para_prichiny` не менялся

### G7. Новые поля выключены по умолчанию
CHECK: прежние тесты `test_c_stress`, `test_c_c10_stress`, `test_c_dvojniki`, `test_c_c10_otchet`, `test_c_otchet*` без изменений
EXPECT: 0 failed
EVIDENCE: 172 passed вместе с новыми; карточка без `bez_korr` — правило прежнее (`test_bez_klyucha_pravilo_prezhnee…`); карточка без `stress` — новые столбцы пусты (`test_karta_s_usloviem_5pct…`); `stroki_c10` без `peresch`/`bd` — прежний вид сдвига

## Таблица «мутация → какой тест упал»

| Мутация (подложена в исходник, затем возвращена) | Упали |
|---|---|
| `c_stress.bez_luchshih_sdelok`: `ceil` вместо `round` | `test_k_pyati_procentov…`, `test_mutaciya_ceil_u_5…`, `test_stress_obshchee_5pct…`, `test_otchet_stroki_bez_5pct…`, `test_mutaciya_5pct_cherez_odin_procent…` (+ прежний `test_c_stress::test_chislo_snyatyh_round…[149-1]`) — 5 из 5 новых |
| `c_dvojniki.okonnyj`: исключение для всех S6 (без `vyhod_okno`) | `test_s6_bez_okna_s_korrelyaciej…`, `test_okonnyj_tolko_s6_i_vyhod_okno…`, `test_mutacii_isklyucheniya_lovyatsya[×3]` |
| `_hashi_okonnyh`: исключение без ключа карточки | `test_bez_klyucha_pravilo_prezhnee…`, `test_chuzhoe_znachenie_klyucha_kod_2`, `test_mutacii_isklyucheniya_lovyatsya[×3]` |
| `c_otchet_dop`: метка строки 5 % длиннее столбца (строка 62 знака) | 10 тестов (`ValueError` строки >60) |
| monkeypatch в тестах (без правки исходника): `ceil`; исключение для всех S6; для любой стратегии с окном; без ключа; 5 % через 1 %; метка шире столбца; база сдвига кр.8 — открытие; отчёт не передаёт `peresch`; сверка по всем столбцам; `--check` молчит о несверенном | `test_mutaciya_ceil_u_5_procentov_lovitsya`, `test_mutacii_isklyucheniya_lovyatsya[vse_s6, bez_klyucha, vse_strategii]`, `test_mutaciya_5pct_cherez_odin_procent_lovitsya`, `test_stroki_5pct_ne_dlinnee_60…`, `test_mutaciya_baza_sdviga_iz_otkrytiya_lovitsya`, `test_mutaciya_otchet_ne_peredaet_peresch_lovitsya`, `test_mutaciya_sverka_po_vsem_kolonkam_lovitsya`, `test_komanda_check…` — все ловят |

Мутация «чужое значение ключа не даёт отказа» — в строке «исключение без ключа» (она убирает и проверку значения): упал `test_chuzhoe_znachenie_klyucha_kod_2`. Подложенные в исходник мутации — 3 из 3 пойманы; подложенные monkeypatch — 9 из 9.
