# GATES Ц13е — соседи по выходу пары круга 8, пакет лучшего варианта, текст правил (07.12.2026)

Владение: `scripts/diap/luchshij_c_ustoj.py`, `luchshij_c.py`, `luchshij_c_tablicy.py`, `luchshij_c_tekst.py`, `tests/diap/test_c_c11_ustoj.py`, этот файл.
Файлы `c_*.py` не менялись (sha_koda не затронут). Команды — из `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap`.

| Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 нет строки `peresch.csv` — отказ, загрузчик не вызван, замка нет | `python3 -m pytest tests/diap/test_c_c11_ustoj.py -q -k net_peresch` | passed | 2 passed (07.12) |
| G2 столбцы R разного кода расходятся — отказ «сначала пересчёт-просмотр»; граница 1e-6 | `… -k "raznyj_kod or granica_sverki or drugogo_koda"` | passed | 3 passed |
| G3 в новом режиме только соседи выхода (S5: 2, S6: 4) | `… -k tolko_sosedi` | passed | 2 passed |
| G4 замки соседей закоммичены и записаны до чтения; повтор — отказ; чужой замок — отказ | `… -k "zamki_do_chteniya or povtor or zamok_soseda or kommit_zamka"` | passed | 4 passed |
| G5 шаги новых полей (предел ±0,25; порог ±0,5; рост ±0,25; g ±1 в 2…4; границы) | `… -k shagi` | passed | 5 passed |
| G6 блок кр.8 пакета по `hash_bazy`; база — строка `peresch.csv`; сквозной `sobrat` | `… -k "blok_kr8 or sobrat_blok"` | passed | 3 passed |
| G7 `k5` по одному определению (N = 50 → 2, N = 140 → 7), `sharpe_bez_5`, строка текста | `… -k "k5 or sharpe_bez_5"` | passed | 3 passed |
| G8 фразы трёх полей; поле без фразы — `OtkazTeksta` | `… -k frazy` | passed | 4 passed |
| G9 мутации своего листа пойманы | таблица ниже | каждая роняет названный тест | 4 из 4 пойманы |
| G10 весь слой круга | `python3 -m pytest tests/diap -q -k test_c_` | 0 failed | 1172 passed, 0 failed |
| G11 стиль | `python3 -m py_compile` для своих `.py`; файлы ≤ 500 строк (ustoj 312, c 308, tablicy 163, tekst 383, тест ≈ 400), функции ≤ 60 | код 0 | compiled |
| G12 соседи для № 274 и № 310 по реальному реестру (в памяти, `RE.chitat`, без данных проверки) | `US.sosedi` на описаниях строк 542 и 546, фильтр `VYHOD_SOSEDI`; `US._sverka_R(390, 542)`, `(394, 546)` | 2 соседа (13:00→12:00, 14:00) и 4 (10:10→10:00, 10:20; второе правило 18:00→17:50, 18:10); R равны | 2 и 4 (те же подписи); сверка R: True и True (sha_koda строк 542, 546 — e0a09504) |

## Мутации (подложить → тест падает → вернуть)

| М | Мутация | Тест, который упал | Результат |
|---|---|---|---|
| М1 | все соседи в новом режиме (`VYHOD_SOSEDI = ("",)`) | `test_mutaciya_novyj_rezhim_vse_sosedi_lovitsya` (внутри — `proverit_tolko_vyhod` падает на мутанте) | пойманa |
| М2 | сверка R убрана (`_sverka_R → True`) | `test_mutaciya_novyj_rezhim_sverka_R_ubrana_lovitsya` | пойманa |
| М3 | коммит замка после чтения данных (код `ustoj` правился вручную, возвращён) | `test_novyj_rezhim_zamki_do_chteniya`, `test_novyj_rezhim_kommit_zamka_ne_udalsya_dannye_ne_chitany` | пойманa (2 теста упали) |
| М4 | `ceil` вместо `round` у k5 | `test_k5_mutaciya_ceil_lovitsya` | пойманa |
| М5 (доп.) | проверка наличия строки `peresch.csv` убрана | `test_mutaciya_novyj_rezhim_net_peresch_proverka_ubrana_lovitsya` | пойманa |

## Отступления и оговорки
- Отступление: `sharpe_bez_5` считается через `c_stress.bez_luchshih_sdelok(…, dolya=0.05)` (тот же ряд, что в отчёте), а `sharpe_bez_1` оставлен прежним (`_bez_sdelok`) — на данных без равных `rezultat` числа совпадают, при равных могут различаться выбором сделки внутри равенства.
- `POLYA_VSE` и `POLYA_VTOROGO_VSE` в `luchshij_c_tekst.py` оставлены прежними (их перечисляет прежний `test_c_c10_otchet.py:276`); поля круга 11 — отдельные `POLYA_C11`, `POLYA_VTOROGO_C11`.
