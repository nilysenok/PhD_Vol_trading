# Первый независимый pure failure

Код digest cd9c63549a5ef658975c042afcecf7d0418ff909c11aebbe2dc32d25399f918c.
Независимая fixture: HTTP200 stream.read(8001) выбрасывает
http.client.IncompleteRead(partial=b'PARTIAL', expected=10).
transport.py возвращает пустое body вместо полученных partial bytes.
Аналогичная HTTPError.read ветка теряет status/headers/partial в worker.

`python3 -W error -m docs.plany.gibrid.source_alfred_vix_dense_review.check`
остановился на assert сохранности partial body, до записи validation.json.
Это production transport gap, не отказ реального сервера: сеть блокировалась,
всё исполнение искусственное. Остальные production pure fixtures прошли.
Запрошено узкое исправление retention/status/error с тем же лимитом 8001
и отдельные transport-level synthetic fixtures. Admission не создан.
