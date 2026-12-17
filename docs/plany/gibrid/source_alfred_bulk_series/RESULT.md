# Series HTML200, статический download URL не найден

Единственный GET https://alfred.stlouisfed.org/series?seid=VIXCLS:
HTTP200 HTML,65222bytes, без truncation; finalURL тот же.
SHA256464dfdf0a9a795fd77ed42437cb35e2a333add36b273c76dbec0387a822fae7d.
Ни redirects/followup HTTP, ни auth/UA override/JS/POST/dataexport не было.

Первый ограниченный HTMLParser нашёл только четыре social-share anchors
из-за class fg-download-share-gtm. Их href=/graph/share.php — НЕ download
endpoint. response.json сохранён неизменным с этой структурной находкой.

Второй проход по ТОМУ ЖЕ opaque body был полностью offline и учитывал
также input type=button/submit с точным label Download Data. Результат
button_metadata.json:0HTTP, download_ui пуст. Ни form action, ни href,
ни button metadata с реальным опубликованным download URL в полученном
статическом HTML не найдено. Скрипты не разбирались/не исполнялись.

Это не доказывает отсутствия интерактивной кнопки после JS и не отменяет
описанный в Help web workflow. Реальный anonymous download action пока
не установлен. Никаких URL не угадывали и найденные links не запрашивали.
Старый presumed-form404 и frozen collector2302 остались неизменными.
Body/полные headers только ignored local_raw; public headers без cookies.
