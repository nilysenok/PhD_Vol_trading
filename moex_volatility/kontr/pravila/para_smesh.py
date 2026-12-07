"""K40 (К-034): пара из РАЗНЫХ вариантов — S1 одного варианта и S2 другого: шесть показателей, отставания, мера и планка пары (К-017, `mera.py`), корреляция дневных рядов.
«S1 и S2 могут быть из разных семейств. Мера пары считается по худшему показателю двух стратегий» (К-034): мера = наибольшее из восьми отставаний S1 варианта-1 и S2 варианта-2.
Периоды: разработка (пересчётом на данных разработки), 2022–03.02.2026 и 2022–2025 (показатели — только из готовых `VOROTA_<id>*.csv`, период не читается).
Корреляция на открытом периоде требует чтения периода: её считает отдельный режим сценария ворот (`para_smesh_vorota.py`, запись в `PROSMOTRY.csv` до чтения) в файл
`PARA_<s1>_<s2>_korr_2226.csv`; пока его нет, в таблице «не посчитано». Исполнение каждой стратегии — по карточке её варианта (внутридневной — следующий бар, дневной — закрытие t,
`paket_tablicy.vnutridnevnoj`); рядом — обе на следующем баре.
Запуск: `python3 -m moex_volatility.kontr.pravila.para_smesh --s1 AC01 --s2 I06 --out docs/plany/kontr/pravila [--isp-s1 otkrytie_t1 --isp-s2 zakrytie_t]`."""
import argparse
import re
from pathlib import Path

import pandas as pd

from . import mera, paket_tablicy as pt, pokazateli, pokazateli_schet as ps
from .otchet_tablica import blokom, chislo as ch

ZAKR, SLED = pt.ZAKR, pt.SLED
RAZR = "razrabotka"
PERIODY = ((RAZR, "разработка 27.03.2015–30.12.2021"), ("osnovnoj", "2022–03.02.2026"), ("2022_2025", "2022–2025"))
REZHIMY = ("po_karte", "oba_sled")
KEY = mera.KLYUCHI_MERY
KW = dict(index=False, lineterminator="\n", float_format="%.10g")
NE_POSCHITANO = "не посчитано"


def ispolneniya(kat, s1, s2, isp1=None, isp2=None):
    """{режим: (исполнение S1, исполнение S2)}: «по карточке» (или заданное явно) и «обе на следующем баре»."""
    po = (isp1 or (SLED if pt.vnutridnevnoj(kat, s1) else ZAKR), isp2 or (SLED if pt.vnutridnevnoj(kat, s2) else ZAKR))
    for e in po:
        if e not in (ZAKR, SLED):
            raise ValueError(f"исполнение {e!r}: допустимо {ZAKR} или {SLED}")
    return {"po_karte": po, "oba_sled": (SLED, SLED)}


def ocenka_pary(shest1, n1, shest2, n2):
    """Строка пары: шесть показателей S1 (первого варианта) и S2 (второго), восемь отставаний, мера — наибольшее из них, планка, «мало сделок». Показатели — словари с ключами `mera.KLYUCHI_MERY`."""
    o, m, pl, malo = mera.ocenka(shest1, shest2, n1, n2)
    row = {f"{s}_{k}": z[k] for s, z in (("S1", shest1), ("S2", shest2)) for k in KEY}
    row.update({f"otst_{s}_{k}": o[(s, k)] for s in ("S1", "S2") for k in KEY})
    row.update({"sdelok_S1": n1, "sdelok_S2": n2, "mera": m, "planka": pl, "malo_sdelok": int(malo)})
    return row


def korrelyaciya(x, y):
    """Коэффициент Пирсона двух дневных рядов по общим датам (индекс — даты); меньше двух общих дней или нулевой разброс — NaN."""
    z = pd.concat([x, y], axis=1, join="inner").dropna()
    if len(z) < 2 or z.iloc[:, 0].std(ddof=1) == 0 or z.iloc[:, 1].std(ddof=1) == 0:
        return float("nan")
    return float(z.iloc[:, 0].corr(z.iloc[:, 1]))


def _pokaz(rs):
    return {k: float(rs.shest[k]) for k in KEY}, pokazateli.chislo_sdelok(rs.sdelki, rs.n_chlenov)


def razrabotka(rez1, rez2, isp):
    """Строка пары на данных разработки: `rez1`, `rez2` — `{e: Rezultat}` вариантов (с дивидендами, календарная шкала); `isp` = (исполнение S1, исполнение S2).
    Одна и та же `Rezultat` обоих вариантов — пара из одного варианта (`--s1 X --s2 X`)."""
    nomer = {v: k for k, v in ps.ISPOLNENIYA.items()}
    r1, r2 = rez1[nomer[isp[0]]].S1, rez2[nomer[isp[1]]].S2
    a, n1 = _pokaz(r1)
    b, n2 = _pokaz(r2)
    row = ocenka_pary(a, n1, b, n2)
    row["korrelyaciya"] = korrelyaciya(r1.port["total_ret"], r2.port["total_ret"])
    return row


def otkrytyj(kat, s1, s2, srez, isp):
    """Строка пары на открытом периоде из выпущенных файлов ворот (основной ряд ставки; `Dannye.stroka`): S1 — из `VOROTA_<s1>`, S2 — из `VOROTA_<s2>`."""
    d1, d2 = pt.Dannye(kat, s1), pt.Dannye(kat, s2)
    r1, r2 = d1.stroka(srez, isp[0]), d2.stroka(srez, isp[1])
    return ocenka_pary({k: float(r1[f"S1_{k}"]) for k in KEY}, int(r1["sdelok_vsego_S1"]), {k: float(r2[f"S2_{k}"]) for k in KEY}, int(r2["sdelok_vsego_S2"]))


def korr_otkrytogo(kat, s1, s2, rezhim, srez):
    """Корреляция дневных рядов на открытом периоде из `PARA_<s1>_<s2>_korr_2226.csv` (его пишет `para_smesh_vorota`); файла или строки нет — NaN."""
    p = Path(kat) / f"PARA_{s1}_{s2}_korr_2226.csv"
    if not p.exists():
        return float("nan")
    t = pd.read_csv(p)
    x = t[(t["rezhim"] == rezhim) & (t["srez"] == srez)]
    return float(x["korrelyaciya"].iloc[0]) if len(x) == 1 else float("nan")


def sobrat(kat, s1, s2, isp, razr):
    """{(период, режим): строка пары}; `razr(isp_пары) -> строка` — часть на данных разработки (в сценарии — пересчёт, в проверках — подмена)."""
    out = {}
    for rezhim in REZHIMY:
        out[(RAZR, rezhim)] = razr(isp[rezhim])
        for srez in ("osnovnoj", "2022_2025"):
            row = otkrytyj(kat, s1, s2, srez, isp[rezhim])
            row["korrelyaciya"] = korr_otkrytogo(kat, s1, s2, rezhim, srez)
            out[(srez, rezhim)] = row
    return out


def _tablica(row, s1, s2, isp):
    nz = {ZAKR: "зак.", SLED: "след."}
    st = [f"{'':<20}{'S1 ' + s1:>10}{'S2 ' + s2:>10}", f"{'исполнение':<20}{nz[isp[0]]:>10}{nz[isp[1]]:>10}"]
    for k, nazv, dec in pt.POKAZATELI[:4]:
        st.append(f"{nazv:<20}{ch(row[f'S1_{k}'], dec, 10)}{ch(row[f'S2_{k}'], dec, 10)}")
    st.append(f"{'сделок всего':<20}{row['sdelok_S1']:>10.0f}{row['sdelok_S2']:>10.0f}")
    st.append("отставание от цели, %:")
    for k, nazv, dec in pt.POKAZATELI[:4]:
        st.append(f"{'  ' + nazv:<20}{ch(row[f'otst_S1_{k}'], 1, 10)}{ch(row[f'otst_S2_{k}'], 1, 10)}")
    korr = NE_POSCHITANO if row["korrelyaciya"] != row["korrelyaciya"] else f"{row['korrelyaciya']:.3f}"
    st += [f"{'мера пары, %':<20}{row['mera']:>10.1f}", f"{'планка':<20}{int(row['planka']):>10}", f"{'корреляция S1–S2':<20}{korr:>20}"]
    return st


def tekst(res, s1, s2, isp):
    md = [f"# Пара: S1 варианта {s1} и S2 варианта {s2} (К-034)", "",
          f"Мера пары — наибольшее из восьми отставаний (Шарп, доходность, просадка, доля прибыльных дней; S1 из {s1}, S2 из {s2}) от целей К-017 (`mera.py`); "
          "планка — по ступеням К-017 (0 — нет … 6 — все не хуже цели). Шарп избыточный годовой, календарная шкала, основной ряд ставки; определение — с дивидендами. "
          "Исполнение: по карточке варианта каждой стратегии (внутридневной — следующий бар, дневной — закрытие t) и рядом — обе на следующем баре.", "",
          "Часть «разработка» — пересчёт на данных разработки; 2022–03.02.2026 и 2022–2025 — из выпущенных `VOROTA_<id>*.csv` (период заново не читался). "
          f"Корреляция дневных рядов портфелей S1 и S2 на открытом периоде — чтение периода: «{NE_POSCHITANO}», пока не выполнен режим `para_smesh_vorota` "
          "(он пишет строки `vid = para` в `PROSMOTRY.csv` до чтения). 2022–03.02.2026 — выборка отбора, цифры — потолок.", ""]
    for rezhim, nazv in (("po_karte", "исполнение по карточкам"), ("oba_sled", "обе стратегии на следующем баре")):
        md += [f"## Исполнение: {nazv}", ""]
        for p, polno in PERIODY:
            md += [f"Период {polno}:", *blokom(_tablica(res[(p, rezhim)], s1, s2, isp[rezhim])), ""]
    return "\n".join(md) + "\n"


def tablica_csv(res, s1, s2, isp):
    rows = []
    for (p, rezhim), r in res.items():
        rows.append({"s1": s1, "s2": s2, "period": p, "rezhim": rezhim, "isp_S1": isp[rezhim][0], "isp_S2": isp[rezhim][1], **r})
    return pd.DataFrame(rows)


def postroit(kat, out, s1, s2, razr, isp1=None, isp2=None):
    for x in (s1, s2):
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", x or ""):
            raise ValueError(f"имя варианта {x!r} недопустимо")
    isp = ispolneniya(kat, s1, s2, isp1, isp2)
    res = sobrat(kat, s1, s2, isp, razr)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"PARA_{s1}_{s2}.md").write_text(tekst(res, s1, s2, isp), encoding="utf-8")
    tablica_csv(res, s1, s2, isp).to_csv(out / f"PARA_{s1}_{s2}.csv", **KW)
    return res


def razrabotka_real(kat, s1, s2):
    """Пересчёт на данных разработки: `razr(isp)` для `postroit`. Каждый вариант считается один раз (оба исполнения), с дивидендами, календарная шкала."""
    import dataclasses
    from . import krug, sborka_zagruzka
    from .stavka_razrabotka import stavka
    ist, kesh = krug.istochnik_razrabotki(), {}

    def rez(vid):
        if vid not in kesh:
            v = sborka_zagruzka.zagruzit(Path(kat) / "varianty" / f"{vid}.json")
            kesh[vid] = ps.schitat_variant(ist, dataclasses.replace(v, dividendy=True), ps.RAZRABOTKA, stavka, shkala="kalendarnaya")
        return kesh[vid]
    return lambda isp: razrabotka(rez(s1), rez(s2), isp)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vhod", default=None, help="каталог входов (по умолчанию — --out)")
    ap.add_argument("--isp-s1", default=None, choices=(ZAKR, SLED))
    ap.add_argument("--isp-s2", default=None, choices=(ZAKR, SLED))
    a = ap.parse_args(argv)
    kat = a.vhod or a.out
    postroit(kat, a.out, a.s1, a.s2, razrabotka_real(kat, a.s1, a.s2), a.isp_s1, a.isp_s2)


if __name__ == "__main__":
    main()
