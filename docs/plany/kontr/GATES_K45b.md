# GATES_K45b — таблица «рядом» файла лучшей пары при смене пары

Причина (подтверждена запуском теста до правок): `test_nastoyashchaya_luchshaya_pomecheny_pary_i_podpis` сравнивает строки таблицы с зашитым списком `RYADOM` (начинается с `AG11/AG11`); лучшая пара теперь AI02 / AI02, пары AG11 в таблице нет. Смена лучшей пары, не дефект выпуска.

G1 CHECK: python3 -m pytest tests/test_kontr_pr_k43_para.py -q -p no:cacheprovider — EXPECT: зелёные. EVIDENCE: 5 passed (вместе с k45b: 8 passed)
G2 CHECK: python3 -m pytest tests/test_kontr_pr_k4*.py -q -p no:cacheprovider — EXPECT: зелёные. EVIDENCE: 795 passed
G3 CHECK: мутант «лучшая пара повторена в списке» падает (`test_kontr_pr_k45b_ryadom.py`, pytest.raises); также мутант «пара убрана из таблицы». EVIDENCE: 3 passed
G4 CHECK: para_smesh --s1 AI02 --s2 AI02 --luchshaya дважды, PARA_AI02_AI02.*, PARA_AI01_AI01.* пересобраны; cmp с прежними; ширина ≤ 60 (assert в тесте). EVIDENCE: побайтно одинаково (L_same, AI02_same, AI01_same, L_same2)
G5 CHECK: git status — EVIDENCE: мои файлы: para_smesh.py, test_kontr_pr_k43_para.py, test_kontr_pr_k45b_ryadom.py, PARA_LUCHSHAYA.md, GATES_K45b.md; остальные изменения — прежние (дирижёр)
