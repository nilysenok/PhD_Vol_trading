# Один GET опубликованного first-party React UI script

Отдельное root разрешение после отрицательного bottomextra результата.
Exact script_src из сохранённого series HTML:
https://alfred.stlouisfed.org/assets/stlrch-fred/fred-graph-react/1797432704.fred-graph-react.umd.js
Ровно один ordinary urllib GET,5000000bytes/30s. Без auth/UA override,
JS execution, redirects, third-party requests, form submit/data export.
При auth/challenge/oversize STOP без повтора/обхода.

Raw JS/headers только ignored local_raw. Public output — status/finalURL,
bodySHA/size и только endpoint PATH/названия полей или режимов, связанные
с download/vintage/realtime. Никаких query values, ключей/токенов,
minified snippets. Ничего из найденного не запрашивать. Collector/recovery
и модели839/840 остаются неизменными. Это DOC, не источник model values.
