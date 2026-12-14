# Геометрия меры. Автор

G1 CHECK только вход через check, журнал START и терминал, SHA.
G2 CHECK границы, знак DD и меры, решения и суммы масок.
G3 CHECK generated примеры включая ошибки перед отдельным GO.
G4 CHECK реальный проход и сравнение после двух SUCCESS.

G1–3 PASS по b69acbb67. Только synthetic, без чтения публикаций.
Проверены точные bool, равенство и несколько максимумов, отрицательный
знак DD и неотрицательная мера, отказ при изменении решения на 1e−16,
условный срез both, нулевая экспозиция и технический отказ, сверка
меры полного контроля, START перед подменённым в тесте источником,
все три терминала и запрет повтора.

    python3 -m pytest -q tests/diap/test_revision_measure_author.py

16 PASS за 0,23 с, адресная kanon-check чистая. SHA256

    79750573cbc5dff45cd63d34366d5e39b60a1e38ccc960e56abc1d20b782a0c0  docs/plany/diap/krugi/revision_measure_author.py
    8fc4fb7356e4fe420c33e4aa482a8f8b764d7a7b72b7d04712017cc5751f8fe5  tests/diap/test_revision_measure_author.py

G4 PENDING. Не выполнялся реальный проход. Сохранность источников
до исполнения обеспечивает дирижёр относительно c072859c1.
