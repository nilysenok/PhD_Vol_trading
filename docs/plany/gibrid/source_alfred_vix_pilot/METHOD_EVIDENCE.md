# Записанные выдержки первичных документов

Читались через web tool в этом пилоте 17.12.2026. Сохранены только
эти excerpts/указатели; полные HTML/PDF тела и их SHA не сохранены.
Это не новая независимая offline аутентификация документа.

1. https://alfred.stlouisfed.org/help/downloaddata, раздел Vintage Dates:
   “A vintage date is a date in history used to download data as it actually existed on that past date.”
   Независимое прежнее чтение этой же semantics: source_nfci_pit_review/
   VERDICT.md, раздел «Первичные документы». Никакой серии-specific
   гарантии exact receipt timestamp из этой фразы не следует.

2. https://alfred.stlouisfed.org/series?seid=VIXCLS, Notes/Units:
   “Percent | 2010-11-22 | 2014-04-16”;
   “Index | 2014-04-17 | 2026-12-15”.
   Notes/Title Release Dates начинается 22.11.2010. Это metadata field
   change, а не утверждение о пересчёте всех чисел.

3. https://alfred.stlouisfed.org/series?seid=VXVCLS, Notes:
   Title/Source/Release/Units/Frequency строки начинаются 17.04.2014;
   Index, Daily Close, NSA. Это пересказ таблицы; полный HTML hash нет.
   CSV before-first fallback проверен отдельно фактическим телом.

4. https://cdn.cboe.com/resources/regulation/circulars/general/IC-CBOE-2014-075.pdf,
   страница 1, Cboe Information Circular от 22.09.2014:
   “The VIX Index calculation measures 30-day expected volatility of the S&P 500 Index.”
   Отдельный объявленный переход к SPX Weeklys с 06.10.2014.

5. https://www.sec.gov/files/rules/sro/cboe/2007/34-56632.pdf, страница 3,
   изложение Cboe filing SR-CBOE-2007-82:
   “VXV is designed to reflect the implied volatility of an option with a constant 3 months to expiration.”
   Это подтверждение объекта/горизонта, не неизменности всех формул 2014–2019.

Методологический reviewer может подтвердить только наличие этих записей,
если первичные тела не перепроверяет независимо. Data pilot PASS не
превращается в full methodology/source-model admission.
