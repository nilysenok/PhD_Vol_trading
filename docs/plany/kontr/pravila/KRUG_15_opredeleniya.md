# Круг 15: толкования строк карточки — записаны до счёта (06.12.2026)

Файл написан до первого запуска `krug --karta 15`. Карточка `KARTOCHKA_15.md` не меняется; движок — `DVIZHOK.md` с дополнениями K14–K25 и K27 (блок `razryv_div` — «Дополнение K27»). Прежние толкования Р1–Р170 (`KRUG_1_opredeleniya.md` … `KRUG_14_opredeleniya.md`) действуют; ниже — только новые (нумерация продолжается). JSON вариантов — `varianty/Q01.json` … `Q14.json`, список — `varianty/KARTOCHKA_15.json` (`popytka_nachalo` 625, попытки 625–652). Сверка JSON с карточкой — `tests/test_kontr_pr_krug15_karta.py` (ожидание строится из текста карточки отдельно от файлов).

## Толкования
Р171. **Общий образец.** Каждый Q-вариант — по разделу «Общие» карточки: `tf_signala = tf_vhoda = 1d`, `den = osnovnaya`, `dividendy = true`, длинные, `parametry = postoyannye`, `vyhod.srednyaya.tip = net` у S1 и S2 (выход задаёт блок `razryv_div` и время), `trend = {rezhim: net}` (как у `varianty/J09.json`); блок `vhod` не задаётся (при `razryv_div` не действует).
Р172. **S1.** `razryv_div.vyhod = uroven` с полем `cel` (по умолчанию 1,0 — возврат к цене до разрыва); поле `okno` — умолчание 20.
Р173. **S2.** `razryv_div.vyhod = srednyaya` с полем `okno` (по умолчанию 20); поле `cel` — умолчание 1,0.
Р174. **Общие поля.** `min_dolya`, `sdvig`, `min_razryv` — одинаковые у S1 и S2 (умолчания 0,02 / 0 / 0,5; Q05, Q06 — `min_dolya` 0,04 и 0,06; Q07 — 0; Q08, Q09 — `sdvig` 1 и 3; Q10, Q11 — `min_razryv` 1,0 и 0).
Р175. **«Время».** `vyhod.max_bar` в днях у S1 и S2: по умолчанию 20; Q02 — 10; Q03, Q05, Q06, Q13, Q14 — 40; Q04 — 60.
Р176. **Q12.** У S1 `cel` 0,5 (поле `okno` — умолчание 20); у S2 `okno` 10 (поле `cel` — умолчание 1,0).
Р177. **Q13.** Блок `rynok` как у `varianty/I06.json` (`{rezhim: vyshe, tf: 1d, okno: 200}`) у S1 и S2; у остальных `rynok` нет.
Р178. **Q14.** `trend = {rezhim: po_trendu, tf: 1d, okno: 200, naklon: false}` у S1 и S2, как у `varianty/I06.json`; блока `rynok` нет.
Р179. **Семейства.** `semejstvo` — текст карточки: Q01–Q12 `div_razryv`; Q13 `div_razryv_rynok`; Q14 `div_razryv_trend`. Укрупнённое семейство отчёта — `div_razryv`. `ogovorka` — «вариант закрытия дивидендного разрыва: см. оговорку KARTOCHKA_15».
Р180. **Список, ключи, результат.** Порядок Q01 … Q14; № попытки = 625 + 2·индекс + 0/1; `opredelenie = s_dividendami`, `shkala = kalendarnaya`. Счёт — только на разработке 27.03.2015–30.12.2021, отдельным заданием; параметры после просмотра результатов не меняются. Умолчание класса B, отменяется в течение суток.
