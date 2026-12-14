# Д-214. Поддержка портфельного сравнения. Автор

G1 CHECK только собственный запечатанный T, явная узкая проекция.
G2 CHECK порядок, время, уникальность и границы разных покупок.
G3 CHECK generated и отрицательные тесты, freeze до разрешения.
G4 CHECK отдельный GO и сравнение после двух SUCCESS.

G1–3 PASS, только синтетика после 8e4d9fa79. Проекция T трёх
полей с ограничением i в [0,1] из тех же проверенных байтов.
Испытаны совпадающие даты двух книг, отказ повторного тикера
внутри даты книги, точный порог AND 20/5, исключение одиночных
покупок, порядок, ISO и границы, неправильные хэши и журнал.
Покрыты START до чтения, SUCCESS, ERROR, INTERRUPTED и запрет
перезаписи. Условие необходимо и не достаточно для различий.

    python3 -m pytest -q tests/diap/test_revision_support_author.py

30 PASS за 0,53 с. Адресная kanon-check чистая. SHA256

    dbba5ebe49b9f82590bb092ab88f50ddaf2485498967d9cb3ca49b885fca8512  docs/plany/diap/krugi/revision_support_author.py
    f85438df62e07f73a9d1d4c5c6878bd1e493c49ac0649aceb050e34252247a4d  tests/diap/test_revision_support_author.py

G4 PENDING. Реальные публикации не открывались.

G4 закрыт root после freeze. См. revision_support_GATES.md.
