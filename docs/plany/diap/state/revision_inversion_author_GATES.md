# Д-215. Необходимые инверсии. Автор

G1 CHECK привязка журналов и закрытый перечень входов Д-214, A.
G2 CHECK строгая сетка и списки, точное округление и FIFO,
единый снимок до дня, порядок trace, граница R1/R2.
G3 CHECK строгие парные сравнения, пороги охвата, synthetic и SHA.
G4 CHECK реальный проход и сравнение после двух SUCCESS отдельно.

G1–3 PASS synthetic по 9f55313b1. Проверены привязки и проекция
на временных искусственных входах без вызова CLI. Тест 1765 дат
сравнивает все строки trace по синтетическому пути с отдельным
аналитическим ожиданием на 17 бумагах и двух книгах. Проверены
начисления 2018 перед решениями 2019, точное погашение FIFO,
roundEven на границах и больших числах, маски до дня, запрет
неверного порядка, SHA, неполной сетки и подмены списков.

    python3 -m pytest -q tests/diap/test_revision_inversion_author.py

32 PASS за 1,24 с, адресная kanon-check чистая. SHA256

    3d7a8f9af8f7aeab958f6f82cad96cb4e2fa7560b3c96036ff8232516a95eeec  docs/plany/diap/krugi/revision_inversion_author.py
    6fb7b91c107e63d92f10123fa77a044b422ad7aab4dba405768cd95c016f9763  tests/diap/test_revision_inversion_author.py

G4 PENDING. Реальные публикации и журналы не открывались.

G4 root закрыл после freeze. См. revision_inversion_GATES.md.
