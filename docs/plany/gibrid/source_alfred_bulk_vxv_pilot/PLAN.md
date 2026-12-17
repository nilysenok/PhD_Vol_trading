# VXVCLS: двухвинтажный отдельный metadata bulk pilot, до HTTP

Статус: отдельный VXV код/синтетика/предкритика; VIX code/STOP неизменны. Submits и новые HTTP запрещены до
отдельного root freeze/grant. Recovery V2 и его ledger не меняются.

1. Только VXVCLS, два exact vintage2014-06-07 и2018-01-03, уже имеющие
   одиночные CSV. Observation window2014-05-17..2018-01-03. Public route
   https://alfred.stlouisfed.org/series/downloaddata?seid=VXVCLS установлен
   GET формы и first-party UI; старый presumed404 не перепроверяется.
2. Одна fresh anonymous cookie session: GET этой формы, затем один POST
   на её тот же подтверждённый URL. Form method/action/field schema
   проверяются до POST. Нет auth/APIkeys/UA override/JS/third-party calls.
3. POST поля: form[units]=lin; form[obs_start_date]=2014-05-17;
   form[obs_end_date]=2018-01-03; form[entered_vintage_dates]=две заданные
   даты через пробел; form[file_type]=2 FULL snapshots; form[file_format]=csv
   ZIP; form[download_data] пустая submit value. Не API parameter namespace.
   form[selected_vintage_dates][] явно очищается: при отсутствии selection
   browser не отправляет multiselect field. GET default/current selection
   не переносится. Unknown main hidden fields — STOP до POST; opaque values
   не публикуются/не ищутся. Контракт отсутствующего selection проверяется
   exact2 columns/README перед каким-либо numeric parse.
4. Не более одного same-origin HTTP302 после POST, который следует одним
   GET opaque ZIP artifact. Все остальные redirects/status/auth/challenge
   STOP, без retry. Итого максимум3 HTTP. Не graph/save/publish endpoint:
   это чтение через штатную public download form, без создания ресурсов.
5. Budget: form body<=500000bytes; ZIP compressed<=512000bytes;
   POST302 body<=16384bytes. Aggregate observed BODY bytes<=1028387,
   включая до3 rejection-sentinel bytes сверх accepted caps;
   headers отдельно не выдаются за измеренные transport bytes.30s/request.
   Превышение/partial read сохраняется как STOP, не перезаписывается.
6. ZIP:<=8 members, declared и реально прочитанная сумма<=5000000bytes,
   CRC проверяется, encrypted/symlink/absolute/backslash/.. paths запрещены.
   На диск members не извлекаются. Ровно одна data CSV и один README.
7. Первая фаза только opaque bytes/SHA/ZIP names/README metadata/header.
   Header ровно observation-date + VXVCLS columns двух requested vintages;
   current/extra vintage/wrong series/HTML/error — STOP ДО numeric parse.
   README должен явно перечислить ту же пару vintages. Никаких CSV rows
   или quote values в этой фазе. Partial/firstSTOP/raw evidence сохраняются.
8. Отдельная последующая offline parity, не вызываемая downloader: сверить
   exact header/series и полные byteSHA одиночных frozen CSV; сравнить
   Decimal/NA на пересечениях их собственных observation windows:
   2014-05-17..2014-06-07 и2017-12-13..2018-01-03. Тело bulk шире первого
   vintage не превращается в «известное в2014»: в offline parity cells
   после собственного vintage обязаны быть missing raw tokens, иначе
   STOP до Decimal. В первой фазе rows не читаются. До parity ZIP opaque.
   Root выдаёт отдельный offline numeric grant после metadata review.
9. Public allowlist исключает local_raw: cookies/headers/bodies/redirect
   query values только ignored local storage; public artifact path только SHA,
   counts, fixed schema/date metadata, STOP reason. Source/model/predictor
   admission=false независимо от transport/schema/parity успеха.

Чистая проверка: `python3 -W error -m docs.plany.gibrid.source_alfred_bulk_vxv_pilot.synthetic`.
Сетевой entrypoint требует отдельный --download-vxv-root-authorized flag и committed review seal;
ни одна pure/static команда HTTP не исполняет.
