# GATES K67 — пакет пары BG11 / BI03: текст с таблицами и счётчики (К-071 п. 3, 6)

Команда: `python3 -m moex_volatility.kontr.pravila.para_paket_tekst --s1 BG11 --s2 BI03 --out docs/plany/kontr/pravila`.
Только готовые файлы `docs/plany/kontr/pravila/`; цены и `out/` не читаются, `PROSMOTRY.csv` не пишется.

## G1 Новые тесты зелёные
CHECK: `python3 -m pytest tests/test_kontr_pr_k67_*.py -q -p no:cacheprovider`
EXPECT: все passed, 0 failed
EVIDENCE: 19 passed in 1.45s (09.12.2026)

## G2 Мутанты падают
CHECK: в тестах k67 — мутант «перепутан знак у просадки» (`test_mutant_znak_prosadki_lovitsya`), мутант «не тот срез» (`test_mutant_ne_tot_srez_lovitsya`), мутант «пересечение без даты входа» (`test_mutant_peresechenie_bez_daty_lovitsya`); каждый обязан падать на проверке
EXPECT: три теста мутантов проходят (мутант пойман)
EVIDENCE: все три в 19 passed (G1); без мутанта те же проверки (`proverit_status`, `proverit_chisla`, `proverit_peresechenie`) проходят в `test_status_ot_mera_celi`, `test_chisla_tablicy_ravny_csv`, `test_peresechenie_izvestnyj_otvet`

## G3 Все тесты К-пакета зелёные (один прогон)
CHECK: `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider`
EXPECT: 0 failed
EVIDENCE: 8458 passed, 77 warnings in 426.16s (0:07:06)

## G4 Файлы ≤ 500 строк
CHECK: `wc -l moex_volatility/kontr/pravila/para_paket_tekst*.py tests/test_kontr_pr_k67_*.py`
EXPECT: каждый файл ≤ 500
EVIDENCE: наибольший 153 (`para_paket_tekst_r6.py`), 9 файлов, всего 1066 строк

## G5 Ширина блоков кода в готовом md
CHECK: `perl -CSD -ne 'if(/^```/){$v=!$v;next} if($v&&length($_)-1>60){$n++} END{print $n+0}' docs/plany/kontr/pravila/PARA_BG11_BI03_paket.md` (отступление от задания: `awk` на этом Маке считает байты, кириллица в 2 байта — `awk` показал бы 53 ложных строки; `perl -CSD` и python считают знаки)
EXPECT: 0
EVIDENCE: 0; наибольшая строка внутри блока — 59 знаков (python)

## G6 Повторный запуск — тот же md побайтно
CHECK: запуск команды дважды, `shasum` md и csv счётчиков
EXPECT: суммы совпали
EVIDENCE: `bff90fb5372a2b0105c06870b6c32cb5b5f9fb08` (md), `276dd2069c60fd16be0ef268906f3999b7caa1b6` (csv) — оба запуска; также `test_povtor_pobajtno`

## G7 PROSMOTRY.csv не изменён запуском
CHECK: `shasum docs/plany/kontr/pravila/PROSMOTRY.csv` до и после запуска; `test_tolko_fajly_kataloga_i_prosmotry_ne_menyayutsya`
EXPECT: совпало
EVIDENCE: `a6e2ac09ba586f01e0995b61e6eba430a9a9c786` до первого и после последнего запуска; тест прошёл
