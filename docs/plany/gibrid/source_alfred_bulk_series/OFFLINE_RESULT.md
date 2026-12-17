# Offline structure: штатная оболочка страницы серии

Без новых HTTP/JS/POST. SHA исходного200HTML совпал с response.json.
Title: CBOE Volatility Index: VIX | ALFRED | St. Louis Fed.
H1: CBOE Volatility Index: VIX (VIXCLS). Error headings не найдены.
HTTP200, ожидаемые title/H1 и обычные UI assets поддерживают вывод:
это оболочка страницы VIXCLS, а не явная soft-error страница. Это не
проверка работоспособности клиентского UI и не доказательство отсутствия
любых downstream ограничений; скрипты не исполнялись.

Формы: GET /search (head-search-form) и POST с пустым action.
Download form action по-прежнему не опубликован в разобранном HTML.
Есть div id=download-button-container. Остальные matching элементы
относятся к social-share/embed; их value не сохранялись.
Единственный iframe — Google Tag Manager, не data/export interface.

Явно опубликованные first-party ресурсы, представляющие UI интерес:

- /js/fed.js
- /js/common.js
- /assets/stlrch-fred/fred-graph-react/1797432704.bottomextra.min.js
- /assets/stlrch-fred/fred-graph-react/1797432704.fred-graph-react.umd.js

Полный список script src и безопасных структурных атрибутов —
offline_structure.json. Ничего из этого не запрашивалось.
Наличие React assets совместимо с client-rendered download UI, но не
устанавливает endpoint/payload. Endpoint не угадывался, форма не отправлялась.

Исправление output-redaction: первый offline inspector не учитывал
generic query key= в публичном third-party script src. Значение попало
в первый локальный metadata вывод; оно не использовалось. Исходный JSON
перемещён в ignored local_raw, public JSON пересобран offline с redaction
всех key/auth/token query values и hash-only для opaque script path.
Старые HTTP response.json/bodySHA/404 неизменны; новых запросов не было.
