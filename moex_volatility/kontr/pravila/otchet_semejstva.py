"""K26: доля совпавших знаков по семействам (К-029, «ФОРМАТ ОТЧЁТА», п. 4).
Семейство варианта — из `SEMEJSTVA_OTCHETA.csv` (`variant,semejstvo_otcheta`) в каталоге `--vhod`; порядок семейств — по первому появлению в файле.
Совпадение знака берётся из `zn` (`otchet.znaki`) — второй формулы нет."""
import pandas as pd

FAJL = "SEMEJSTVA_OTCHETA"
SHIRINA = 60


def semejstva(d):
    """{variant: семейство} в порядке файла. Нет файла — ошибка с понятным текстом."""
    p = d.v.kat / f"{FAJL}.csv"
    if not p.exists():
        raise FileNotFoundError(f"нет {FAJL}.csv в {d.v.kat}: без него доля совпавших знаков по семействам не строится")
    df = pd.read_csv(p)
    return dict(zip(df["variant"], df["semejstvo_otcheta"]))


def tablica(d, zn):
    """Моноширинные строки: семейство, открыто, совпало S1, S2, у обеих (числитель/знаменатель) и итог «все» (= общая доля). Строка > 60 — ошибка."""
    kart = semejstva(d)
    for r, *_ in zn:
        if r["variant"] not in kart:
            raise ValueError(f"открытый вариант {r['variant']} не найден в {FAJL}.csv")
    poryadok = list(dict.fromkeys(kart.values()))
    stroki = [("семейство", "откр.", "S1", "S2", "оба")]
    vse = [0, 0, 0, 0, 0]
    for sem in poryadok:
        chleny = [x for x in zn if kart[x[0]["variant"]] == sem]
        if not chleny:
            continue
        ok = [x[4] for x in chleny if x[4] is not None]
        n = len(ok)
        k = [sum(s[0] for s in ok), sum(s[1] for s in ok), sum(all(s) for s in ok)]
        stroki.append((sem, str(len(chleny)), *(f"{x}/{n}" for x in k)))
        vse = [a + b for a, b in zip(vse, [len(chleny), n] + k)]
    nv, n = vse[0], vse[1]
    stroki.append(("все", str(nv), *(f"{x}/{n}" for x in vse[2:])))
    tekst = [f"{a:<14}{b:>6}{c:>8}{e:>8}{f:>8}" for a, b, c, e, f in stroki]
    for t in tekst:
        if len(t) > SHIRINA:
            raise ValueError(f"строка таблицы по семействам длиннее {SHIRINA}: {t!r}")
    return ["", "По семействам (число открытых; совпало / с обеими строками):", "```", *tekst, "```"]
