"""Таблица кандидатов круга N по pravila/KRUG_N.csv и KRUG_N_bez_luchshih.csv.

Запуск: python3 docs/plany/kontr/instrumenty/kand.py N [id,id,...]
z, n — Шарп на закрытии t и на следующем баре (otkrytie_t1); z_bez, n_bez — то же без трёх лучших дней
(определение s_dividendami); sd — сделок всего; doh, pros, prib, eks — доходность, просадка, доля прибыльных
дней, экспозиция (строка otkrytie_t1); kor — корреляция.
Условия: a — сделок >= 50; b — n > 0,5 (для id из списка дневных вариантов — и z > 0,5);
e — n_bez > 0,5 (строго). KAND = a и b и e.
"""
import csv
import sys
from pathlib import Path

PRAVILA = Path(__file__).resolve().parents[1] / "pravila"
PORog = 0.5
MIN_SDELOK = 50
STRATEGII = ("S1", "S2")


def _csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _sdelok(txt):
    """Число сделок: у сборки — с дробью (сумма вес × сделки члена, `114.25`); целое остаётся целым и печатается как раньше."""
    x = float(txt)
    return int(x) if x == int(x) else x


def stroki(krug, dnevnye=(), papka=PRAVILA):
    """Список словарей по (вариант, стратегия) в порядке файла круга."""
    osn = _csv(Path(papka) / f"KRUG_{krug}.csv")
    bez = {(r["variant"], r["ispolnenie"], r["strategiya"]): float(r["sharpe_bez"])
           for r in _csv(Path(papka) / f"KRUG_{krug}_bez_luchshih.csv")
           if r["opredelenie"] == "s_dividendami"}
    po = {(r["variant"], r["ispolnenie"]): r for r in osn}
    itog = []
    for v in dict.fromkeys(r["variant"] for r in osn):
        for s in STRATEGII:
            zr, nr = po[(v, "zakrytie_t")], po[(v, "otkrytie_t1")]
            z, n = float(zr[f"{s}_sharpe_izbytochnyj"]), float(nr[f"{s}_sharpe_izbytochnyj"])
            z_bez, n_bez = bez[(v, "zakrytie_t", s)], bez[(v, "otkrytie_t1", s)]
            sd = _sdelok(nr[f"sdelok_vsego_{s}"])
            a = sd >= MIN_SDELOK
            b = n > PORog and (z > PORog if v in dnevnye else True)
            e = n_bez > PORog
            itog.append(dict(v=v, s=s, z=z, z_bez=z_bez, n=n, n_bez=n_bez, sd=sd,
                             doh=float(nr[f"{s}_dohodnost_pct"]), pros=float(nr[f"{s}_prosadka_pct"]),
                             prib=float(nr[f"{s}_pribylnyh_pct"]), eks=float(nr[f"{s}_ekspoziciya_pct"]),
                             kor=float(nr["korrelyaciya"]), a=a, b=b, e=e, KAND=a and b and e))
    return itog


def vyvod(krug, dnevnye=(), papka=PRAVILA):
    kol = "v s z z_bez n n_bez sd doh pros prib eks kor a b e KAND".split()
    out = [" ".join(kol)]
    rows = stroki(krug, dnevnye, papka)
    for r in rows:
        out.append(" ".join(("1" if r[k] else "0") if isinstance(r[k], bool)
                            else str(r[k]) if k == "sd" else f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in kol))
    out.append("kandidaty: " + ", ".join(f"{r['v']}/{r['s']}" for r in rows if r["KAND"]))
    return "\n".join(out)


def _samoproverka():
    assert vyvod(35).splitlines()[-1].startswith("kandidaty: AM01/S1")
    print("ok")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        _samoproverka()
    else:
        dn = tuple(x for x in sys.argv[2].split(",") if x) if len(sys.argv) > 2 else ()
        print(vyvod(int(sys.argv[1]), dn))
