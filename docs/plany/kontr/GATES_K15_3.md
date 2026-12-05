# GATES — K15, круг 3: толкования до счёта, карточки C01–C26 (JSON), счёт круга 3 на разработке, итог; исполнитель листа K15, 05.12.2026 (время по `date`)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K15_krug_N.md`, N = 3, префикс `C`, `popytka_nachalo` 153 (попытки 153–204). Правила — `PRAVILA_2.md`, движок — `DVIZHOK.md` (с дополнениями K14, K16), карточка — `KARTOCHKA_3.md` (не менять). Гейты написаны до первой правки (05.12.2026, ~17:05 MSK); EVIDENCE — `pending` до выполнения.

Отличие от задания (указание дирижёра): до первого запуска счёта — один коммит только с карточками и толкованиями (`varianty/C*.json`, `varianty/KARTOCHKA_3.json`, `KRUG_3_opredeleniya.md`, `tests/test_kontr_pr_krug3_karta.py`); тест-сверка к этому моменту зелёная; больше ничего не коммитится.

## G0 — коммит карточек до счёта
CHECK: python3 -m pytest tests/test_kontr_pr_krug3_karta.py -q (зелёный) → git add (только 4 группы файлов) → git commit --no-verify; затем `git show --stat HEAD` и `git log -1 --format=%cI`; счёт (G2) запускается после коммита
EXPECT: в коммите только varianty/C01…C26.json, varianty/KARTOCHKA_3.json, KRUG_3_opredeleniya.md, tests/test_kontr_pr_krug3_karta.py; время коммита раньше первого файла KRUG_3.csv
EVIDENCE: НЕ ЗАКРЫТ. Тест-сверка зелёная (`30 passed in 0.21s`), но `git add … && git commit --no-verify …` отклонён хуком окружения `PreToolUse:Bash` (`.claude/kanon/cennoe.sh`): «субагент не коммитит и не прячет правки (stash) — коммит делает хук ведущего в конце его ответа». Обход хука не предпринимался. Счёт (G2) НЕ запускался: порядок «коммит карточек до первого запуска счёта» выполнить нельзя. Файлы на диске, не в git; sha256 (первые 16) — в отчёте исполнителя дирижёру: KARTOCHKA_3.json 4d27aada88fecbee, KRUG_3_opredeleniya.md b957d1ea2d2bfabe, test_kontr_pr_krug3_karta.py 1c330419bab5ef91, KARTOCHKA_3.md e927d3d795b83cef.

## G1 — 26 JSON читаются загрузчиком и равны строкам таблицы карточки и разделу «Общие» поле за полем; KARTOCHKA_3.json — C01…C26, popytka_nachalo 153
CHECK: python3 -m pytest tests/test_kontr_pr_krug3_karta.py -q
EXPECT: passed (сверка id/семейство/ТФ/стороны/окно/порог/тренд/выход/время/серия/режим волатильности/рынок/N сильнейших/стоп/база/дивиденды по тексту таблицы; мутанты карточек пойманы; список — C01…C26, 153)
EVIDENCE: `30 passed in 0.21s` (код возврата 0): 26 карточек сверены с таблицей и разделом «Общие» (ссылки B29/C11/C12/C13/C02/A02 раскрыты по тексту), `variant.zagruzit` принимает все, пары «с дивидендами — без» (C23=B29, C24=C13, C25=C02, C26=A02) равны по правилам и различаются только `dividendy`, 26 различных хэшей, список `{"karta": 3, "varianty": C01…C26, "popytka_nachalo": 153}`, 22 мутанта карточек пойманы.

## G2 — KRUG_3.csv: 52 строки (26 вариантов × 2 исполнения), попытки 153…204 по порядку; второй прогон в другой каталог побайтно равен (три csv)
CHECK: python3 -m moex_volatility.kontr.pravila.krug --karta 3 --out docs/plany/kontr/pravila; python3 -m moex_volatility.kontr.pravila.krug --karta 3 --out <scratchpad>/k15_3/prog2; cmp по KRUG_3.csv, KRUG_3_gody.csv, KRUG_3_tikery.csv; проверка числа строк и попыток
EXPECT: 52 строки данных, попытки 153..204 без пропусков, по 2 строки на вариант; cmp без вывода (код 0)
EVIDENCE: pending

## G3 — KRUG_3_itog.md: таблица 26 вариантов при двух исполнениях, мера, планка, мало сделок, сделки, лучший (без C23–C26), условие ворот (без C23–C26), ожидание по пунктам, пары «с дивидендами — без», Шарп по годам и 17 бумаг для трёх лучших, Шарп по годам для выполнивших условие ворот, Шарп 2017–2021
CHECK: python3 <scratchpad>/k15_3/sobrat_itog.py (генерирует файл из KRUG_3*.csv, KRUG_2.csv, KRUG_1.csv; числа не набираются руками); затем перечитать файл
EXPECT: файл есть, 26 вариантов × 2 исполнения в таблицах 1 и 2; C23–C26 помечены «справочные» и не входят в «лучший» и «условие ворот»; 4 пары разностей Шарпов; таблица по годам для трёх лучших и для выполнивших условие
EVIDENCE: pending

## G4 — полный прогон тестов kontr_pr
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: 0 failed (337 до правок + новые)
EVIDENCE: pending

## G5 — существующие файлы не изменены
CHECK: git status --short (в копии)
EXPECT: нет строк с ` M`/`M ` (изменённых существующих файлов); только новые `??` из владения (и `moex_volatility/kontr/out/` вне git, как было); коммит G0 содержит только свои файлы
EVIDENCE: pending

## ABANDON
(нет)

## Реестр
закрыто 1 из 6 (G1); G0 заблокирован хуком (коммит), G2–G5 не начаты до решения по G0; ABANDON: 0; pending: 5
