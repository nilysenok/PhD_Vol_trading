# C119 до кода
G1 CHECK API/FINAL.
G2 CHECK три события, exact, missing/v0, causality.
G3 CHECK generated и исполнение.
G4 CHECK сохранность и обе роли для 14 книг.
G5 CHECK два полных proof до решения R.

G1 PASS. FINAL 16c904bb0, API b9d0dedfb до кода.
G2 PASS. Три механизма, сохранение рангов при близких отношениях,
разрывы, решение до синхронного открытия в обеих ролях.
G3 PASS. Generated 119/7/119 и 119/7/116 входов, cash отдельно.
G4 PASS. После исправления сериализации номера бара из int64
в Python int сверены книги, 226 таблиц на роль, 14/238.
G5 PASS. python3 -m pytest tests/diap/test_c119_pipeline.py -q -s --durations=12
117 PASS own01 83,43 с, личный parent01 78,20 с, 154/19.
SHA parent01 6c2dc03014e1c6af7a7a95a265f1e5ba85e0426050d199b1030414bbd0e23b21.
Рынки только после отдельного решения.
