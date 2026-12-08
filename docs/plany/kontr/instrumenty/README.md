# Инструменты круга (K52)
Из корня репозитория: `python3 docs/plany/kontr/instrumenty/kand.py N [id,id,…]` — таблица кандидатов круга N (в списке — дневные варианты).
`sh docs/plany/kontr/instrumenty/regress.sh A B <каталог>` — пересчёт кругов A…B в каталог и побайтное сравнение с `pravila/`; последняя строка `plohih priznak: 0`.
`PYTHONPATH=. python3 docs/plany/kontr/instrumenty/sverka_heshej.py id …` — сверка хэшей `VERIFY_<id>.md`; печатает `VSE_OK`.
K15-45: `kand.py` читает число сделок как число с дробью (сборка: `114.25`; целое печатается без дроби, условие (а) — ≥ 50); у сборки оба столбца исполнения равны, берётся строка «следующий бар». `sverka_heshej.py` для сборки сравнивает `sha_varianta_json` с `sborka_zagruzka.hesh_json` (файл + файлы членов), для обычного варианта — с хэшем файла, как прежде. Тест — `tests/test_kontr_pr_k52b_instrumenty.py`.
