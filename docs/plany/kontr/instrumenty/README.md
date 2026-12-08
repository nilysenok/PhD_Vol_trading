# Инструменты круга (K52)
Из корня репозитория: `python3 docs/plany/kontr/instrumenty/kand.py N [id,id,…]` — таблица кандидатов круга N (в списке — дневные варианты).
`sh docs/plany/kontr/instrumenty/regress.sh A B <каталог>` — пересчёт кругов A…B в каталог и побайтное сравнение с `pravila/`; последняя строка `plohih priznak: 0`.
`PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py id …` — сверка хэшей `VERIFY_<id>.md`; печатает `VSE_OK`.
