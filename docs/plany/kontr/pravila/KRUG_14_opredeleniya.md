# Круг 14: толкования строк карточки — записаны до счёта (06.12.2026)

Файл написан до первого запуска `krug --karta 14`. Карточка `KARTOCHKA_14.md` не меняется; движок — `DVIZHOK.md` с дополнениями K14–K25 (блок `rang` — «Дополнение K25»). Прежние толкования Р1–Р158 (`KRUG_1_opredeleniya.md` … `KRUG_13_opredeleniya.md`) действуют; ниже — только новые (нумерация продолжается). JSON вариантов — `varianty/P01.json` … `P14.json`, список — `varianty/KARTOCHKA_14.json` (`popytka_nachalo` 597, попытки 597–624). Сверка JSON с карточкой — `tests/test_kontr_pr_krug14_karta.py` (ожидание строится из текста карточки отдельно от файлов).

## Толкования
Р159. **Общий образец.** Каждый P-вариант — по разделу «Общие» карточки: `tf_signala = tf_vhoda = 1d`, `den = osnovnaya`, `dividendy = true`, длинные, `parametry = postoyannye`, `trend = {rezhim: net}` (как у `varianty/J09.json`), `vyhod.srednyaya.tip = net` у S1 и S2 (выход — следующий отбор); отличается N, числом недель, фильтром, `max_bar`, порогом.
Р160. **S1.** `rang.sila = z`, `sila_okno` 60; `rang.period = nedelya`.
Р161. **S2.** `rang.sila = polosa`, `sila_okno` 20; `rang.period = nedelya`.
Р162. **«N».** Столбец «N» — `rang.n` у S1 и S2 (одинаково).
Р163. **«Недель».** Столбец «недель» — `rang.okno` у S1 и S2. У S2 в оценке `okno` не участвует, но в JSON записано то же значение, что у S1; поэтому P05 и P06 у S2 по оценке совпадают с P02 (оговорка карточки).
Р164. **Порог.** `porog` таблицы — `rang.porog` у S1 и S2 (число > 0; у остальных `null`). `vhod.okno` и `vhod.porog` при `rang` не действуют и в JSON не записаны.
Р165. **«Рынок N».** Блок `rynok` как у `varianty/I06.json` (`{rezhim: vyshe, tf: 1d, okno: N}`): по умолчанию 200; P07 — 50; P08 — 100. Блок есть у S1 и S2 всех вариантов, кроме P14.
Р166. **P14.** Контроль без блока `rynok`: блока `rynok` нет ни у S1, ни у S2.
Р167. **P09.** `vyhod.max_bar = 3` (дней) у S1 и S2; у остальных `max_bar` не задан.
Р168. **P10.** `trend = {rezhim: po_trendu, tf: 1d, okno: 200, naklon: false}` у S1 и S2, как у `varianty/I06.json`; блок `rynok` (200) сохраняется.
Р169. **Семейства.** `semejstvo` — текст карточки: P01–P08 `rang_rynok_div`; P09 `rang_rynok_vremya_div`; P10 `rang_rynok_trend_div`; P11–P13 `rang_rynok_porog_div`; P14 `rang_div`. Укрупнённое семейство отчёта — `rang`. `ogovorka` — «ранговый вариант: см. оговорку KARTOCHKA_14».
Р170. **Список, ключи, результат.** Порядок P01 … P14; № попытки = 597 + 2·индекс + 0/1; `opredelenie = s_dividendami`, `shkala = kalendarnaya`. Счёт — только на разработке 27.03.2015–30.12.2021, отдельным заданием; параметры после просмотра результатов не меняются. Умолчание класса B, отменяется в течение суток.
