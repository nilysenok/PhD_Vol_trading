"""HARJ-ITOG2: раздел README рядов про файлы дневных потерь QLIKE (схема, пример чтения, М17 в двух чтениях, ряд d_t для теста Дибольда — Мариано, sha256). Числа — из файлов потерь, собранных из рядов движка."""
from __future__ import annotations

from . import i2_poteri as P, i2_ryady as X, i2_spec as S


def section(Zf: dict, Zt: dict, shas: dict) -> str:
    """Текст раздела (кончается пустой строкой); `shas` — sha256 файлов каталога (берутся файлы потерь)."""
    fr = {k: {h: P.frame(P.rows_of(k, Z[h]), k) for h in S.HORIZONS} for k, Z in (("full", Zf), ("T2019", Zt))}
    cnt = "; ".join(f"{k} h{h}: строк {len(fr[k][h])}, `loss` пуст {int(fr[k][h]['loss'].isna().sum())}, `v_m17` {int(fr[k][h]['v_m17'].sum())}, `tp_le_2025` и `v_m17` {int((fr[k][h]['v_m17'] & fr[k][h]['tp_le_2025']).sum())}" for k in P.KINDS for h in S.HORIZONS)
    a, b = P.m17_a(fr["full"][22]), P.m17_b(fr["full"][22])
    t = P.m17_a(fr["T2019"][22])
    sh = "\n".join(f"| `{f}` | `{v}` |" for f, v in sorted(shas.items()) if X.is_p(f))
    return f"""## Дневные потери QLIKE (файлы `HARJ_{S.SEL_ID}_POTERI_*`)

Двенадцать файлов (parquet и csv — одни данные): `HARJ_{S.SEL_ID}_POTERI_full_h{{1,5,22}}` — к рядам full, `HARJ_{S.SEL_ID}_POTERI_T2019_h{{1,5,22}}` — к рядам отдельного прогона теста 2019; full и тест 2019 лежат разными файлами (строки 2018–2019 у них совпадают по ключу при разных оценках). Строка — (бумага, дата прогноза); строки, их порядок и столбцы `ticker, date, tp, f, rv, step, repl` — как в файле ряда прогнозов (значения те же; сверяет `i2_komanda --check`). Дублей ключа (`ticker`, `date`) нет. Добавлены столбцы:

| столбец | смысл |
|---|---|
| `loss` | QLIKE: r − ln r − 1, r = rv / f; NaN при rv ≤ 0 |
| `god` | год ДАТЫ прогноза |
| `v_m17` | строка входит в М17 (чтение А) |
| `tp_le_2025` | дата цели не позже 31.12.2025 (чтение Б) |
| `rol` | только T2019: `val2018` или `test2019` |

`loss` считает функция проекта `common.evalq.qlike` (та же, что в метрике). `v_m17`: full — год даты прогноза 2017–2025 и rv > 0; T2019 — `rol` = `test2019` и rv > 0. Чтения (подробно — `ITOG.md`, «Чтение чисел»): **А (каноническое)** — строки `v_m17`; **Б (чат XGBoost, справочное)** — строки `v_m17` и `tp_le_2025`. У теста 2019 оба чтения совпадают. Строки rv ≤ 0 остаются в файле (`loss` пуст), в `v_m17` не входят. {cnt}.

Как получить М17 (среднее по 17 бумагам среднего `loss` бумаги) в двух чтениях:

```python
import pandas as pd
d = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_{S.SEL_ID}_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()                         # чтение А: {a:.6f}
B = d[d["v_m17"] & d["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()      # чтение Б: {b:.6f}
t = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_{S.SEL_ID}_POTERI_T2019_h22.parquet")
T = t[t["v_m17"]].groupby("ticker")["loss"].mean().mean()                         # тест 2019: {t:.6f}
```

Как собрать ряд d_t для теста Дибольда — Мариано: две модели в одной схеме (`b` — база), общие строки окна М17, вес строки 1 / (17 · n бумаги); сумма ряда равна М17(b) − М17(a) на общих строках (так строит ряд `stat/core.py`, `d_series`); лаг и поправку задаёт выбранный вариант теста:

```python
m = a.merge(b, on=["ticker", "date"], suffixes=("_a", "_b"))
m = m[m["v_m17_a"] & m["v_m17_b"]]
n = m.groupby("ticker")["loss_a"].transform("size")
d_t = ((m["loss_b"] - m["loss_a"]) / (17 * n)).groupby(m["date"]).sum().sort_index()
```

| файл | sha256 |
|---|---|
{sh}

"""
