"""K29: таблица сборки `KRUG_N_sborka.csv` / `VOROTA_<id>_sborka.csv` (новый файл; прежние файлы и их столбцы не меняются; у круга без сборок файла нет).

Строка = вариант × (срез, только ворота) × исполнение × определение × стратегия × показатель; длинный формат, `znachenie` — число:
- `max_poziciya`, `srednyaya_poziciya` — наибольшая и средняя за период суммарная по бумагам |позиция| портфеля в долях капитала (Σ по бумагам |позиция| / число бумаг;
  больше 1 — заёмные средства); по дням объединения дат бумаг (нет дня у бумаги — ноль);
- `sharpe_chlena` (`chlen_a` = «вариант:стратегия») — избыточный Шарп портфеля члена отдельно (вес не применяется), шкала и период те же, что у сборки;
- `korrelyaciya` (`chlen_a`, `chlen_b`, порядок членов как в карточке, пары i < j) — корреляция дневных портфельных рядов `trading_ret` членов (нет дня — ноль, как у `korr`).
Ворота: срезы `osnovnoj` и `2022_2025` (как `_tikery`), срез — выбор дней готовых рядов (`srezy.py`).
"""
import itertools
from pathlib import Path

import pandas as pd

from .. import metriki
from . import para, pokazateli, pokazateli_schet as ps

IMENA = ("max_poziciya", "srednyaya_poziciya", "sharpe_chlena", "korrelyaciya")
KOLONKI_KRUGA = ["variant", "ispolnenie", "opredelenie", "strategiya", "tip", "chlen_a", "chlen_b", "znachenie"]
KOLONKI_VOROT = KOLONKI_KRUGA[:2] + ["srez"] + KOLONKI_KRUGA[2:]


def poziciya_dnej(rs, a=None, b=None):
    """Ряд по дням: Σ по бумагам |позиция| сборки / число бумаг; [a, b] — календарные границы среза (None — весь период)."""
    w = pd.DataFrame({t: pd.Series(rs.ryady[t]["poz"], index=pd.DatetimeIndex(rs.ryady[t]["dni"])) for t in rs.bumagi}).fillna(0.0)
    s = w.sum(axis=1) / len(rs.bumagi)
    return s if a is None else s[(s.index >= a) & (s.index <= b)]


def _port(port, a, b):
    return port if a is None else port[(port.index >= a) & (port.index <= b)]


def stroki(vid, rez, opredelenie, srez=None, granicy=None):
    """Строки таблицы сборки по {e: Rezultat}; srez и granicy = (a, b) — срез ворот (G среза = `let_perioda(a, b)`)."""
    out = []
    for e in sorted(rez):
        r = rez[e]
        a, b = granicy if granicy else (None, None)
        let = r.let if granicy is None else pokazateli.let_perioda(a, b)
        for sid in ("S1", "S2"):
            rs = getattr(r, sid)
            baza = {"variant": vid, "ispolnenie": ps.ISPOLNENIYA[e], "opredelenie": opredelenie, "strategiya": sid, "chlen_a": None, "chlen_b": None}
            if srez is not None:
                baza["srez"] = srez
            pz = poziciya_dnej(rs, a, b)
            out += [{**baza, "tip": "max_poziciya", "znachenie": float(pz.max())}, {**baza, "tip": "srednyaya_poziciya", "znachenie": float(pz.mean())}]
            ports = {m: _port(p, a, b) for m, p in rs.chleny.items()}
            out += [{**baza, "tip": "sharpe_chlena", "chlen_a": m, "znachenie": para._sharpe(p, let)} for m, p in ports.items()]
            for (m1, p1), (m2, p2) in itertools.combinations(ports.items(), 2):
                u = p1.index.union(p2.index)
                k = metriki.korrelyaciya(p1["trading_ret"].reindex(u, fill_value=0.0).values, p2["trading_ret"].reindex(u, fill_value=0.0).values)
                out.append({**baza, "tip": "korrelyaciya", "chlen_a": m1, "chlen_b": m2, "znachenie": k})
    return out


def zapisat(katalog, imya, strok, vorota=False):
    """`<imya>.csv` (`KRUG_N_sborka`, `VOROTA_<id>_sborka`) детерминированно: `%.10g`, `\\n`, без времени."""
    para.zapisat_tablicu(Path(katalog), imya, strok, KOLONKI_VOROT if vorota else KOLONKI_KRUGA)
