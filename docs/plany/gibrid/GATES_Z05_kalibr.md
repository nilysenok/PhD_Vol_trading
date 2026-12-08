# Гейты Z05, лист К (К03 — калибровка и режимы), kodir
Ветка `gl3-v-gibrid`. Задание: `docs/plany/gibrid/zadaniya/Z05_krug2.md`, карточка `kartochki/K02_K04_krug2.md` (раздел К03). Гейты записаны 08.12.2026 до работы; EVIDENCE — после прогона.

## G1 — тесты листа и мутации
CHECK: `python3 -m pytest tests/gl3v_gibrid/test_krug2_kalibr.py -q`
EXPECT: все прошли; тест «прогноз на дату d не меняется при подмене всех rv с tp > d» (синтетика и настоящие ряды, две даты) проходит; мутации «в окно попала строка с tp > d» и «перепутанный знак множителя» роняют тесты; известный ответ на каждое правило C1, C2, C3, C4.
EVIDENCE: `18 passed in 6.00s`. Мутации через monkeypatch (внутри тестов, проходят как «обязана ронять»): tp > d в окне (`smes.chislo_izvestnyh`), tp > d только в C2/C3 (`poryadok_tp`), границы третей по всем строкам, границы C4 на 20 дат вперёд, перепутанный знак стягивания. Мутации исходника (правка, прогон, откат): границы C4 на +4 строки вперёд → упали `test_c4_granicy_protiv_perebora_i_primenenie`, `test_mutaciya_granicy_c4_s_budushchim_lovitsya`; границы третей по всем строкам → упал `test_c1_c2_protiv_nezavisimogo_perescheta` (затем добавлена подмена признаков со строк date > d и тест `test_mutaciya_granicy_tretej_po_vsem_strokam_lovitsya`). Отмечено: на настоящих рядах (h22, две даты) утечка C4 не видна — границы не связывают прогнозы; C4 проверен на синтетике. CLOSED.

## G2 — прогон и `--check`
CHECK: `python3 -m models_v2.gl3v.gibrid.krug2_kalibr --check; echo rc=$?`
EXPECT: rc=0; М17 основы A2 и трёх базовых компонент на full, full без 2022 и тесте 2019 равны числам круга 1 (`krug_1/REZ_A.csv`, `KOMPONENTY.csv`, допуск 1e-9); таблицы и ряды совпали при пересчёте; утечка на настоящих рядах (две даты) — 0.
EVIDENCE: rc=0; все 8 таблиц «совпал», «ряды parquet: 6 — совпали»; «М17 основы A2 и компонент против круга 1: макс. |Δ| = 1.11e-16»; «история 2017–2018 теста 2019 против full: 0.00e+00»; «утечка … множители 0.0e+00, прогнозы 0.0e+00, выбор меты 0»; «ИТОГ: ВСЁ СОВПАЛО». CLOSED.

## G3 — полнота таблицы вариантов
CHECK: `python3 -c` по `docs/plany/gibrid/krug_2/kalibr/REZ.csv`: число строк и состав вариантов
EXPECT: 27 вариантов карточки (9 основ × {без C4, (1;1), (0,5;2)}) + C-мета, × 3 горизонта × 3 периода (full, full_bez2022, T2019) = 252 строки; столбцы М17, к основе, к лучшей базовой, к цели.
EVIDENCE: `252 28 ['T2019','full','full_bez2022'] [1,5,22]` (строк, вариантов, периоды, горизонты); столбцы m17, osnova_m17, k_osnove_pct, luchshaya, m17_luchshej, k_luchshej_pct, cel, k_celi_pct. CLOSED.

## G4 — значимость и реестры
CHECK: `ZNACH.csv` (C-мета и A2 × 3 горизонта × 3 периода: p двусторонний, односторонний, HLN, Холм 3 и 9), `POPYTKI_kalibr.csv`, `OTKRYTIYA_kalibr.csv`
EXPECT: 18 строк ZNACH; в реестрах те же столбцы, что в общих; общие реестры не тронуты (`git status`).
EVIDENCE: ZNACH 18 строк (столбцы p2, p1, p2_hln, p1_hln, *_holm3, *_holm9); POPYTKI_kalibr 243 строки, OTKRYTIYA_kalibr 162 строки, столбцы как в общих; `git status`: `POPYTKI.csv`, `OTKRYTIYA.csv` не изменены. CLOSED.

## G5 — справочные таблицы и ряды
CHECK: `ls docs/plany/gibrid/krug_2/kalibr data/regen/gl3v_gibrid/krug_2/kalibr`
EXPECT: `MNOZHITELI.csv`, `VYHODNYE.csv`, `VKLAD_GOD_MES.csv`, `VYBOR_C_meta.csv`; ряды C-меты `C_meta_{full,T2019}_h{1,5,22}.parquet` в схеме `ticker, date, tp, f, rv, loss`.
EVIDENCE: все четыре таблицы и 6 рядов на месте (`ls` в прогоне); схема рядов проверена тестом `test_real_osnova_i_komponenty_ravny_krugu_1_i_ryad_meta_sovpadaet`. CLOSED.

## G6 — отчёт и границы
CHECK: `OTCHET.md` (шесть чисел, к основе и к лучшей компоненте, значимость, годы и месяцы, что не сработало); `git status --short`; max(date), max(tp) входов
EXPECT: все числа отчёта — из таблиц прогона; таблицы ≤ 60 знаков; правки только во владении листа; данных позже 27.02.2026 в расчёте нет (в окне оценки — до 30.12.2025).
EVIDENCE: числа сняты из `REZ.csv`, `ZNACH.csv`, `VKLAD_GOD_MES.csv`, `VYHODNYE.csv`, `VYBOR_C_meta.csv` после финального прогона; блоки таблиц ≤ 60 знаков (проверено скриптом); `git status`: новые файлы листа К (`pravila_c.py`, `krug2_kalibr.py`, `test_krug2_kalibr.py`, `krug_2/kalibr/`, `data/regen/gl3v_gibrid/krug_2/kalibr/`, этот файл), общий код и реестры не менялись; max(date) = 2025-12-30, max(tp) = 2026-01-29 (охрана `vhod`: assert ≤ 2026-02-27). CLOSED.

Закрыто 6 из 6.
