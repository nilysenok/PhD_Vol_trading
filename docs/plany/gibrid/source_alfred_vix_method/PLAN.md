# Три официальных metadata/document тела

Разрешены только уже известные URL:
- https://alfred.stlouisfed.org/series?seid=VIXCLS
- https://alfred.stlouisfed.org/series?seid=VXVCLS
- https://cdn.cboe.com/resources/regulation/circulars/general/IC-CBOE-2014-075.pdf

Максимум 3 HTTP запроса, timeout30s, <=655360 байт/тело, суммарно<=2 МБ.
Без auth, обходов и retry; redirects запрещены для точной provenance цепочки.
Сохранить полное тело, SHA256, status/final URL/type, timestamp/headers.
Set-Cookie хранится лишь локально; publication manifest его не содержит.

Снять ровно offline-auth gap двух metadata histories и dated circular.
Текущая metadata body не объявляется доступной в 2014; разделить исторический
объект описания и момент получения версии. Подписанный pilot не меняется.
VXV constant3-month объясняется title/metadata, полная формула во все годы
не удостоверяется этими тремя телами. Нет model/RussianY/fit/scoring.
После fetch подготовить offline извлечение и dense coverage план без запуска.

Дополнение после первого 502: root разрешил оставшиеся два URL, затем
ровно один same-URL VIX retry после cooldown. Новый предел — 4 document
attempts и прежние 2 МБ. Первый отказ сохраняется, обходы запрещены.
