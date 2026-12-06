# Круг 17: толкования строк карточки — записаны до счёта (07.12.2026)

Файл написан до первого запуска `krug --karta 17`. Карточка `KARTOCHKA_17.md` не меняется; движок — `DVIZHOK.md` с дополнениями K14–K28 (блок `razryv_otkr` — «Дополнение K28»). Прежние толкования Р1–Р195 (`KRUG_1_opredeleniya.md` … `KRUG_16_opredeleniya.md`) действуют; ниже — только новые (нумерация продолжается с Р196). JSON вариантов — `varianty/T01.json` … `T12.json`, список — `varianty/KARTOCHKA_17.json` (`popytka_nachalo` 677, попытки 677–700). Сверка JSON с карточкой — `tests/test_kontr_pr_krug17_karta.py` (ожидание строится из текста карточки отдельно от файлов).

## Толкования
Р196. **Общий образец.** Каждый T-вариант — по разделу «Общие» карточки: `tf_signala = tf_vhoda = 10m`, `sessii = osnovnaya`, `den = osnovnaya`, `dividendy = true`, `parametry = postoyannye`, `vyhod.srednyaya.tip = net` у S1 и S2 (выход задаёт блок `razryv_otkr`), `vyhod.max_bar` не задаётся (при блоке допустим только `null`), `trend = {rezhim: net}`; блок `vhod` не задаётся (при `razryv_otkr` не действует).
Р197. **S1.** `razryv_otkr.sila = z`, `porog` — из столбца «порог S1 (z)».
Р198. **S2.** `razryv_otkr.sila = polosa`, `porog` — из столбца «порог S2 (k)».
Р199. **Стороны.** «обе» — `napravleniya = obe`; «длинные» — `napravleniya = dlinnye` (T05, T06, T10, T11); у S1 и S2 одинаково.
Р200. **Окно.** `okno` одинаково у S1 и S2: 20 по умолчанию, T12 — 60.
Р201. **Выход «закрытие дня».** `vyhod_vremya` = `null`, `cel` = `null`.
Р202. **«12:00» (T07).** `vyhod_vremya = "11:50"` — начало 10-минутного бара, закрывающегося в 12:00; `cel = null`; у S1 и S2 одинаково.
Р203. **«Уровень `cel`» (T08, T09, T10).** `cel` — 1,0 (T08), 0,5 (T09, T10); у S1 и S2 одинаковый; `vyhod_vremya = null` (иначе — закрытие дня).
Р204. **T11.** Блок `rynok` как у `varianty/I06.json` (`{rezhim: vyshe, tf: 1d, okno: 200}`) у S1 и S2; у остальных `rynok` нет.
Р205. **Семейства.** `semejstvo` — текст карточки: T01–T04, T07, T12 `razr_otkr_obe`; T05, T06 `razr_otkr_dl`; T08, T09 `razr_otkr_obe_cel`; T10 `razr_otkr_dl_cel`; T11 `razr_otkr_dl_rynok`. Укрупнённое семейство отчёта — `razryv_otkr`. `ogovorka` — «вариант разрыва на открытии: см. оговорку KARTOCHKA_17».
Р206. **Список, ключи, результат.** Порядок T01 … T12; № попытки = 677 + 2·индекс + 0/1; `opredelenie = s_dividendami`, `shkala = kalendarnaya`. Счёт — только на разработке 27.03.2015–30.12.2021, отдельным заданием; параметры после просмотра результатов не меняются. Умолчание класса B, отменяется в течение суток.
