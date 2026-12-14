# C120 до кода
G1 CHECK API/FINAL.
G2 CHECK три события, exact, tie, missing/v0, causality.
G3 CHECK generated и исполнение.
G4 CHECK сохранность и обе роли для 14 книг.
G5 CHECK два полных proof до решения R.

G1 PASS. FINAL 2cf293ce4 и API c59762d67 до реализации.
G2 PASS. Три примера §3 повторены отдельно. При H=103
касание не проходит. 3/9 при q=1/3 не проходит у Б, а у В
объёмы 3,5,4 проходят центральное равенство.
G3 PASS. Все шесть на синтетике по 119 входов, отдельно cash.
G4 PASS. Сверены сигналы, 226 таблиц на роль и 14/238.
G5 PASS. python3 -m pytest tests/diap/test_c120_pipeline.py -q -s --durations=12
112 PASS own01 82,86 с, личный parent01 79,99 с, 156/21.
SHA parent01 df009dde84d9d44708fddb5eeab826bd84f89d9160864411f1d3313135378e9f.
История только после отдельного решения.
