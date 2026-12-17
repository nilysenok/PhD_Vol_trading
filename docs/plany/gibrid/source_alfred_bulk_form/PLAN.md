# Один GET public ALFRED form, только структура интерфейса

Разрешён root после DOC_NOTE. Ровно один ordinary urllib GET:
https://alfred.stlouisfed.org/downloaddata/?seid=VIXCLS
Timeout30s, body budget250000bytes, без auth/APIkey/UA override/JS/POST.
Redirect не исполняется, чтобы не превратить один GET в цепочку запросов.

До запроса зафиксирован этот micro-plan. Сохранить status/finalURL/bodySHA,
размер и public headers без cookies; opaque body/полные headers только
в local_raw, не stage. При403/challenge/auth либо другом неподходящем
ответе STOP без retry/обхода. При200HTML разобрать только form action,
field names/types, select options и links. Input values, scripts,
quote values и данные не извлекать. Никаких form submits/data exports.

Frozencollector2302 и ML/source admission не меняются. Точный bulkpilot
потребует отдельного bounded plan/review/rootgo.
