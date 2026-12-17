# Один GET опубликованного series interface

Отдельное root разрешение; старый presumed-form404 не повторять/не менять.
Ровно один ordinary urllib GET:
https://alfred.stlouisfed.org/series?seid=VIXCLS
Budget250000bytes/timeout30s, без auth/UA override/JS/POST/dataexport.
Не следовать redirect или найденным links, чтобы не расширить один запрос.

При200HTML извлечь только href/button/form metadata, относящиеся к
Download Data/downloaddata; не читать/печатать quote values, hidden values
или tokens. При403/challenge/auth либо непригодном ответе STOP, без retry.
Opaque body/полные headers только в ignored local_raw; public response
содержит status/finalURL/size/bodySHA и ограниченную структуру интерфейса.

Ни один извлечённый URL в этом шаге не запрашивать. Densecollector2302,
839 и options840 не менять. Это DOC-interface discovery, не data pilot.
