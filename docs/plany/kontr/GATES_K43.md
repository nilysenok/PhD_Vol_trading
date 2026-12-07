# GATES_K43 — пакет AF05, точная устойчивость AF05 (код), подписи лучшей пары

Задание: `docs/plany/kontr/zadaniya/K44_K43.md`, раздел K43. Владение — как в задании. Не коммитить. Движок (правит K44) не трогать.
Эталон до правок: `PAKET_I06*` (15 файлов) побайтно равны закоммиченным.

G1 — `PAKET_AF05.md` собран (предмет — S2), ширина блоков ≤ 60, повтор побайтно.
CHECK: `python3 -m moex_volatility.kontr.pravila.paket --variant AF05 --out docs/plany/kontr/pravila --vhod docs/plany/kontr/pravila`, затем второй раз в scratchpad, `cmp` всех файлов
EXPECT: код 0, `cmp` пуст
EVIDENCE: код 0, 15 файлов (md + 14 csv), `cmp` пуст при повторе; ширину проверяет `paket.proverit_shirinu`; тест `test_paket_af05_predmet_s2_shirina_i_povtor` passed

G2 — `PAKET_I06*` побайтно прежние.
CHECK: `git diff --stat -- 'docs/plany/kontr/pravila/PAKET_I06*'`; тесты `test_paket_i06_ne_izmenilsya`, `test_paket_i06_i_ac01_ravny_fajlam`
EXPECT: пусто; passed
EVIDENCE: `git diff --stat` пуст (0 строк); оба теста passed

G3 — тесты K43 и мутанты: пакет для варианта с предметом S2; подпись пары по содержимому (мутант «зашито I06» падает); список сдвигов AF05 ровно восемь; код `vorota_ustoj` для AF05 на синтетике.
CHECK: `python3 -m pytest tests/test_kontr_pr_k43_*.py -q -p no:cacheprovider`
EXPECT: passed; мутанты падают на подложенной ошибке
EVIDENCE: 24 passed (paket 10, para 5, ustoj 9); мутанты: предмет по имени, порядок открытия, предмет S1 в пакете, сдвиг в обеих S, условия S2 по S1, «зашито I06» — все падают (pytest.raises(AssertionError))

G4 — серия тестов зелёная.
CHECK: `python3 -m pytest tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k40_*.py tests/test_kontr_pr_k43_*.py -q -p no:cacheprovider`
EXPECT: passed, 0 failed
EVIDENCE: 763 passed, 2 failed — `test_kontr_pr_k37_mutanty.py::test_mutant_maks_signalov_pojman[dlinnye_torguyut_pri_perepolnenii]` и `[korotkie_torguyut_pri_perepolnenii]`: подстрока мутанта `dl, kr = dl & ok, kr & ok` встречается 3 раза в `razryv_otkr.py`, который сейчас правит K44 (чужое, не K43)

G5 — `PARA_LUCHSHAYA.md` и `PARA_AD06_AF05.*`, `PARA_AC01_AF05.*` пересобраны, ширина ≤ 60, повтор побайтно.
CHECK: `para_smesh --s1 AD06 --s2 AF05 --luchshaya` в repo и в scratchpad, `cmp`; тест `test_nastoyashchaya_luchshaya_pomecheny_pary_i_podpis`
EXPECT: код 0, `cmp` пуст
EVIDENCE: `cmp` пуст («luch-same»); `PARA_AD06_AF05.*`, `PARA_AC01_AF05.*` пересобраны — байты прежние; подпись по паре, восемь пар рядом; тест passed

G6 — правки только во владении.
CHECK: `git status --short`
EXPECT: только файлы владения K43 (остальное — K44)
EVIDENCE: K43: `paket.py`, `paket_tablicy.py`, `paket_ustoj.py`, `paket_ustoj2226.py`, `paket_ustoj_razr.py`, `para_smesh.py`, `vorota_ustoj_schet.py`, тесты `k43_*`, `PAKET_AF05*`, `USTOJCHIVOST_AF05*`, `PAKET_AC01` (только N), `PARA_LUCHSHAYA.md`, `DVIZHOK.md` («Дополнение K43»), `GATES_K43.md`. Не мои: `razryv_otkr.py`, `variant_proverki.py`, `obem_otkr.py`, `vchera.py`, `*k44*`, `GATES_K44.md`

G7 — файлы кода ≤ 500 строк.
CHECK: `wc -l` правленых `.py`
EXPECT: ≤ 500
EVIDENCE: максимум `paket_ustoj.py` 408; `paket_tablicy.py` 303; `para_smesh.py` 259; `py_compile` — без ошибок
