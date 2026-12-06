# GATES T1 — шесть тестов ворот под замок хэшей, парное определение, три среза

Копия: /Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr, ветка gl3-v-kontr. Задание: docs/plany/kontr/zadaniya/T1_testy_vorot.md. Владение: четыре файла тестов и этот файл.

## G1 шесть тестов зелёные
CHECK: python3 -m pytest tests/test_kontr_pr_vorota.py tests/test_kontr_pr_k14.py tests/test_kontr_pr_k17_den.py tests/test_kontr_pr_k18_ansambl.py -q
EXPECT: все passed, ни одного failed/skipped/xfail
EVIDENCE: `72 passed in 10.60s` (rc 0). До правок красными были ровно шесть названных.

## G2 мутант на каждый из шести пойман (в копии кода в scratchpad)
CHECK: python3 <scratchpad>/t1/mutanty.py (копия moex_volatility + tests через shutil.copytree во временный каталог; рабочее дерево не менялось)
EXPECT: каждый мутант роняет свой тест
EVIDENCE: все 8 мутантов ПОЙМАНЫ (rc=1): M1 токен остаётся -> test_uspeshnoe_otkrytie (token не None); M2 проверка повтора убрана -> test_povtornoe (DID NOT RAISE); M3 данные читаются до реестра -> test_stroka_reestra (чтение упало PermissionError «нужен токен», реестр пуст); M4 IRAO не отрезана -> test_irao_vorota (подготовка IRAO не вызвана); M5 ворота игнорируют den -> k17 (FileNotFoundError: нет 1d-файла); M6 ансамбль снят -> k18 (хэш определения ≠); M7 шкала 252 -> k17 (ValueError срезов); M8 справочное определение с дивидендами -> k18. Доп.: в копии без docs красен посторонний test_hesh_vsej_variantov_krugov_1_4 (читает docs) — к T1 не относится, в рабочем дереве зелёный.

## G3 полный прогон
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: failed 0
EVIDENCE: `579 passed in 45.74s`.

## G4 владение
CHECK: git status --short; git diff --stat -- tests/
EXPECT: изменены только четыре файла тестов и GATES_T1.md
EVIDENCE: M tests/test_kontr_pr_{k14,k17_den,k18_ansambl,vorota}.py; ?? GATES_T1.md (плюс чужие KRUG_7*.csv и moex_volatility/kontr/out/); stat: 89 insertions, 41 deletions. Удалённые утверждения заменены: period_pokazatelej по всем строкам -> по срезу osnovnoj; len(tikery)=68 -> 136 + набор срезов; хэш варианта карточки -> хэш определения vd (так пишет код).
