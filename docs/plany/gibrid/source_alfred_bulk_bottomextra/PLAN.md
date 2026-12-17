# Один GET опубликованного first-party UI script, без исполнения

URL берётся буквально из script_src уже сохранённого series HTML:
https://alfred.stlouisfed.org/assets/stlrch-fred/fred-graph-react/1797432704.bottomextra.min.js
Ровно один ordinary urllib GET,1000000bytes/30s, без auth/UA override,
JS execution, redirects, third-party requests, form submit/data export.
Status/auth/challenge/oversize STOP без retry/обхода.

Opaque JS/полные headers только ignored local_raw. Public metadata:
status/finalURL/size/bodySHA; из содержимого только endpoint PATH и имена
полей download/vintage/real-time. Не публиковать snippets, query values,
ключи/токены. Никаких HTTP по найденным paths. Коллектор2302/старые
доказательства и модели839/840 не меняются.
