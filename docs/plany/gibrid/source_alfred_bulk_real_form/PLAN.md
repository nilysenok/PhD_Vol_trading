# Один GET опубликованного download form route

Отдельное root разрешение после literal path в first-party React UI.
Ровно один ordinary urllib GET:
https://alfred.stlouisfed.org/series/downloaddata?seid=VIXCLS
Budget500000bytes/timeout30s, без auth/UA override/JS/POST/redirect follow.
Не запрашивать найденные ссылки и не отправлять форму.

Ожидается HTML. При ZIP/CSV/ином data-export ответе сохранить opaque body
в ignored local_raw, значения не разбирать, STOP. То же при auth/challenge/
oversize или неподходящем статусе, без retry/обхода.
Из HTML допустимы только form action/method, field names/types,
разрешённые format/output modes и vintage date metadata. Hidden values,
tokens/query keys и quotes не публиковать. Полные headers только локально;
public metadata без cookies и credential-like values.

Новая append-only стадия. Старый404/предыдущие evidence и recoveryV2
код/ledger/коллектор/модели не менять. Никаких form submits/data exports.
