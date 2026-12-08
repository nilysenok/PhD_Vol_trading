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

from .. import metriki
from . import mera, paket_tablicy as pt, pokazateli, pokazateli_schet as ps
from .otchet_tablica import blokom, chislo as ch

ZAKR, SLED = pt.ZAKR, pt.SLED
RYAD, RYAD_POLNYJ = "trading_ret", "total_ret"     # K40c (Д1): корреляция — по торговому ряду, как `KRUG_*.csv` и `VOROTA_*.csv`; полный ряд (со ставкой) — справочно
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
    row.update({f"{s}_{k}": float(z[k]) for s, z in (("S1", shest1), ("S2", shest2)) for k in pokazateli.KLYUCHI if k not in KEY and k in z})
    row.update({"sdelok_S1": n1, "sdelok_S2": n2, "mera": m, "planka": pl, "malo_sdelok": int(malo)})
    return row


def korr_ryadov(port1, port2, kolonka):
    """K40c (Д1): корреляция двух портфельных рядов по столбцу `kolonka` — как в движке (`pokazateli_schet.schitat_variant`, `KRUG_*.csv`): объединение дат, нет дня — ноль.
    Меньше двух дней или нулевой разброс — NaN. Возвращает (корреляция, число дней)."""
    u = port1.index.union(port2.index)
    x, y = (p[kolonka].reindex(u, fill_value=0.0).values for p in (port1, port2))
    if len(u) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan"), len(u)
    return metriki.korrelyaciya(x, y), len(u)


def korrelyaciya(x, y):
    """Коэффициент Пирсона двух дневных рядов по общим датам (индекс — даты); меньше двух общих дней или нулевой разброс — NaN."""
    z = pd.concat([x, y], axis=1, join="inner").dropna()
    if len(z) < 2 or z.iloc[:, 0].std(ddof=1) == 0 or z.iloc[:, 1].std(ddof=1) == 0:
        return float("nan")
    return float(z.iloc[:, 0].corr(z.iloc[:, 1]))


def _pokaz(rs):
    return {k: float(rs.shest[k]) for k in pokazateli.KLYUCHI if k in rs.shest}, pokazateli.chislo_sdelok(rs.sdelki, rs.n_chlenov)


def razrabotka(rez1, rez2, isp):
    """Строка пары на данных разработки: `rez1`, `rez2` — `{e: Rezultat}` вариантов (с дивидендами, календарная шкала); `isp` = (исполнение S1, исполнение S2).
    Одна и та же `Rezultat` обоих вариантов — пара из одного варианта (`--s1 X --s2 X`)."""
    nomer = {v: k for k, v in ps.ISPOLNENIYA.items()}
    r1, r2 = rez1[nomer[isp[0]]].S1, rez2[nomer[isp[1]]].S2
    a, n1 = _pokaz(r1)
    b, n2 = _pokaz(r2)
    row = ocenka_pary(a, n1, b, n2)
    row["korrelyaciya"] = korr_ryadov(r1.port, r2.port, RYAD)[0]
    row["korrelyaciya_polnyj"] = korr_ryadov(r1.port, r2.port, RYAD_POLNYJ)[0]
    return row


def otkrytyj(kat, s1, s2, srez, isp):
    """Строка пары на открытом периоде из выпущенных файлов ворот (основной ряд ставки; `Dannye.stroka`): S1 — из `VOROTA_<s1>`, S2 — из `VOROTA_<s2>`."""
    d1, d2 = pt.Dannye(kat, s1), pt.Dannye(kat, s2)
    r1, r2 = d1.stroka(srez, isp[0]), d2.stroka(srez, isp[1])
    zn = lambda r, s: {k: float(r[f"{s}_{k}"]) for k in pokazateli.KLYUCHI if f"{s}_{k}" in r.index}
    return ocenka_pary(zn(r1, "S1"), int(r1["sdelok_vsego_S1"]), zn(r2, "S2"), int(r2["sdelok_vsego_S2"]))


def korr_odnogo(kat, vid, srez, isp):
    """K45: пара из одного варианта (`--s1 X --s2 X`) — корреляция из столбца `korrelyaciya` выпущенного `VOROTA_<vid>.csv` (торговый ряд, по исполнению пары); исполнения S1 и S2
    разные, файла, столбца или одной строки нет — NaN. Полного ряда (со ставкой) в файле ворот нет."""
    p = Path(kat) / f"VOROTA_{vid}.csv"
    if isp[0] != isp[1] or not p.exists():
        return float("nan")
    t = pd.read_csv(p)
    x = t[(t["variant"] == vid) & (t["ispolnenie"] == isp[0]) & (t["srez"] == srez)] if "korrelyaciya" in t else t.iloc[0:0]
    return float(x["korrelyaciya"].iloc[0]) if len(x) == 1 else float("nan")


def korr_otkrytogo(kat, s1, s2, rezhim, srez, kolonka="korrelyaciya", isp=None):
    """Корреляция дневных рядов на открытом периоде из `PARA_<s1>_<s2>_korr_2226.csv` (его пишет `para_smesh_vorota`); `kolonka` — `korrelyaciya` (торговый ряд)
    или `korrelyaciya_polnyj` (полный ряд со ставкой). Файла, столбца или строки нет — NaN. K45: пара из одного варианта и известное исполнение `isp` — из `VOROTA_<s1>.csv` (`korr_odnogo`)."""
    if s1 == s2 and isp is not None:
        return korr_odnogo(kat, s1, srez, isp) if kolonka == "korrelyaciya" else float("nan")
    p = Path(kat) / f"PARA_{s1}_{s2}_korr_2226.csv"
    if not p.exists():
        return float("nan")
    t = pd.read_csv(p)
    x = t[(t["rezhim"] == rezhim) & (t["srez"] == srez)]
    return float(x[kolonka].iloc[0]) if len(x) == 1 and kolonka in x else float("nan")


def sobrat(kat, s1, s2, isp, razr):
    """{(период, режим): строка пары}; `razr(isp_пары) -> строка` — часть на данных разработки (в сценарии — пересчёт, в проверках — подмена)."""
    out = {}
    for rezhim in REZHIMY:
        out[(RAZR, rezhim)] = razr(isp[rezhim])
        for srez in ("osnovnoj", "2022_2025"):
            row = otkrytyj(kat, s1, s2, srez, isp[rezhim])
            row["korrelyaciya"] = korr_otkrytogo(kat, s1, s2, rezhim, srez, isp=isp[rezhim])
            row["korrelyaciya_polnyj"] = korr_otkrytogo(kat, s1, s2, rezhim, srez, "korrelyaciya_polnyj", isp[rezhim])
            out[(srez, rezhim)] = row
    return out


NET_V_VOROTAH = "нет в файле ворот"


def _kor(row, k, s1, s2):
    """Строка корреляции: число, «не посчитано» или (K45, полный ряд пары из одного варианта) «нет в файле ворот»."""
    z = row.get(k, float("nan"))
    if z == z:
        return f"{z:.3f}"
    return NET_V_VOROTAH if s1 == s2 and k == "korrelyaciya_polnyj" else NE_POSCHITANO


def _tablica(row, s1, s2, isp):
    nz = {ZAKR: "зак.", SLED: "след."}
    st = [f"{'':<20}{'S1 ' + s1:>10}{'S2 ' + s2:>10}", f"{'исполнение':<20}{nz[isp[0]]:>10}{nz[isp[1]]:>10}"]
    for k, nazv, dec in pt.POKAZATELI[:4]:
        st.append(f"{nazv:<20}{ch(row[f'S1_{k}'], dec, 10)}{ch(row[f'S2_{k}'], dec, 10)}")
    st.append(f"{'сделок всего':<20}{row['sdelok_S1']:>10.0f}{row['sdelok_S2']:>10.0f}")
    st.append("отставание от цели, %:")
    for k, nazv, dec in pt.POKAZATELI[:4]:
        st.append(f"{'  ' + nazv:<20}{ch(row[f'otst_S1_{k}'], 1, 10)}{ch(row[f'otst_S2_{k}'], 1, 10)}")
    kor = lambda k: _kor(row, k, s1, s2)
    st += [f"{'мера пары, %':<20}{row['mera']:>10.1f}", f"{'планка':<20}{int(row['planka']):>10}", f"{'корреляция S1–S2':<20}{kor('korrelyaciya'):>20}",
           f"{'по полному ряду (со ставкой)':<30}{kor('korrelyaciya_polnyj'):>20}"]
    return st


def tekst(res, s1, s2, isp):
    md = [f"# Пара: S1 варианта {s1} и S2 варианта {s2} (К-034)", "",
          f"Мера пары — наибольшее из восьми отставаний (Шарп, доходность, просадка, доля прибыльных дней; S1 из {s1}, S2 из {s2}) от целей К-017 (`mera.py`); "
          "планка — по ступеням К-017 (0 — нет … 6 — все не хуже цели). Шарп избыточный годовой, календарная шкала, основной ряд ставки; определение — с дивидендами. "
          "Исполнение: по карточке варианта каждой стратегии (внутридневной — следующий бар, дневной — закрытие t) и рядом — обе на следующем баре.", "",
          "Часть «разработка» — пересчёт на данных разработки; 2022–03.02.2026 и 2022–2025 — из выпущенных `VOROTA_<id>*.csv` (период заново не читался). "
          "Корреляция S1–S2 — по торговому ряду дневных портфелей (`trading_ret`, как в `KRUG_*.csv` и `VOROTA_*.csv`); строка «по полному ряду (со ставкой)» — справочно: "
          "ставочная часть двух портфелей почти общая, и эта строка меряет общий календарь ставки, а не связь стратегий. "
          f"На открытом периоде корреляция — чтение периода: «{NE_POSCHITANO}», пока не выполнен режим `para_smesh_vorota` "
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


def _shest_tablica(row, s1, s2, isp):
    """Шесть показателей обеих стратегий, мера, планка, корреляция (строки не шире 60)."""
    nz = {ZAKR: "зак.", SLED: "след."}
    kor = lambda k: _kor(row, k, s1, s2)
    st = [f"{'':<22}{'S1 ' + s1:>10}{'S2 ' + s2:>10}", f"{'исполнение':<22}{nz[isp[0]]:>10}{nz[isp[1]]:>10}"]
    st += [f"{nazv:<22}{ch(row[f'S1_{k}'], dec, 10)}{ch(row[f'S2_{k}'], dec, 10)}" for k, nazv, dec in pt.POKAZATELI]
    st += [f"{'сделок всего':<22}{row['sdelok_S1']:>10.0f}{row['sdelok_S2']:>10.0f}", f"{'мера пары, %':<22}{row['mera']:>10.1f}", f"{'планка':<22}{int(row['planka']):>10}",
           f"{'корреляция S1–S2':<22}{kor('korrelyaciya'):>20}", f"{'по полному ряду (ставка)':<24}{kor('korrelyaciya_polnyj'):>18}"]
    return st


SOSEDI = (("AI02", "AI02"), ("AI01", "AI01"), ("AG11", "AG11"), ("AG12", "AG12"), ("AD06", "AF05"), ("AC01", "AF05"), ("AD06", "I06"), ("AC01", "AC01"),
          ("AD06", "AD06"), ("AF05", "AF05"), ("I06", "I06"))   # K45b: постоянный список сравнения; лучшая пара — первой строкой, без повтора (`dict.fromkeys`)


def _otvechaet(kat, vid, isp):
    """K43/K45: пара из одного варианта отвечает правилу К-034, если ОБЕ стратегии варианта выполняют условия разработки: Шарп > 0,5 и сделок ≥ 50 — по строке варианта
    `KRUG_N.csv` при исполнении пары (`Dannye.stroka`). (отвечает?, Шарп S2)."""
    r = pt.Dannye(kat, vid).stroka(RAZR, isp)
    ok = all(float(r[f"{s}_sharpe_izbytochnyj"]) > 0.5 and int(r[f"sdelok_vsego_{s}"]) >= 50 for s in ("S1", "S2"))
    return ok, float(r["S2_sharpe_izbytochnyj"])


def luchshaya(kat, out, s1, s2, sosedi=SOSEDI):
    """`PARA_LUCHSHAYA.md` из `PARA_<s1>_<s2>.csv` (в `out`) и файлов ворот каталога `kat`: лучшая пара К-034, её шесть показателей на трёх выборках, рядом одной таблицей —
    мера, планка и (если посчитана) корреляция открытого периода соседних пар на 2022–03.02.2026 (пара без `VOROTA_<id>.csv` пропускается). Имена вариантов — из параметров."""
    out = Path(out)
    t = pd.read_csv(out / f"PARA_{s1}_{s2}.csv")
    t = t[t["rezhim"] == "po_karte"].set_index("period")
    so = pd.read_csv(Path(kat) / "SVOD_OTKRYTIJ.csv")
    krug1 = int(so.loc[so["variant"] == s1, "krug_razrabotki"].iloc[0])
    md = [f"# Лучшая пара по правилу К-034: S1 {s1} + S2 {s2}", "",
          f"К-034: S1 и S2 могут быть из разных вариантов, мера пары — по худшему показателю двух стратегий. Лучшая пара: S1 — {s1} (открытый вариант разрыва на открытии с "
          f"наименьшим худшим отставанием S1, `KRUGI.md`, круг {krug1}), S2 — {s2}. Исполнение — по карточкам (внутридневной — следующий бар, дневной — закрытие t). "
          "Разработка — пересчёт (`PARA_*.csv`), 2022–03.02.2026 и 2022–2025 — из выпущенных файлов ворот. Корреляция — по торговому ряду; на открытом периоде — "
          f"«{NE_POSCHITANO}» до запуска `para_smesh_vorota`. 2022–03.02.2026 — выборка отбора, цифры — потолок.", ""]
    for p, polno in PERIODY:
        r = t.loc[p]
        md += [f"Период {polno}:", *blokom(_shest_tablica(r, s1, s2, (r["isp_S1"], r["isp_S2"]))), ""]
    st = [f"{'пара S1/S2':<14}{'исп.':>8}{'мера, %':>10}{'планка':>8}{'задаёт':>8}{'корр.':>8}"]
    odin = []
    for a, b in dict.fromkeys(((s1, s2), *sosedi)):
        if not all((Path(kat) / f"VOROTA_{x}.csv").exists() for x in (a, b)):
            continue
        isp = ispolneniya(kat, a, b)["po_karte"]
        r = otkrytyj(kat, a, b, "osnovnoj", isp)
        zad = max(((s, k) for s in ("S1", "S2") for k in KEY), key=lambda sk: r[f"otst_{sk[0]}_{sk[1]}"])[0]
        kor = korr_otkrytogo(kat, a, b, "po_karte", "osnovnoj", isp=isp)
        st.append(f"{a + '/' + b:<14}{'/'.join({ZAKR: 'зак', SLED: 'сл'}[x] for x in isp):>8}{r['mera']:>10.1f}{int(r['planka']):>8}{zad:>8}"
                  f"{'—' if kor != kor else format(kor, '.3f'):>8}")
        if a == b:
            odin.append((a, *_otvechaet(kat, a, isp[0])))
    net = [f"{a} ({z:.2f})" for a, ok, z in odin if not ok]
    da = [f"{a} ({z:.2f})" for a, ok, z in odin if ok]
    md += ["Рядом — пары на 2022–03.02.2026 (исполнение по карточкам; зак = закрытие t, сл = следующий бар; «задаёт» — стратегия с наибольшим из восьми отставаний, т. е. с мерой пары; "
           "«корр.» — корреляция дневных рядов открытого периода, «—» — не посчитана):",
           *blokom(st), "",
           "Пары из одного варианта — ворота варианта как есть. Правилу К-034 не отвечает пара, где одна из стратегий не прошла условия разработки (Шарп > 0,5 и сделок ≥ 50 по `KRUG_N.csv` при исполнении пары; в скобках Шарп S2): "
           f"{', '.join(net) or 'таких нет'}. Отвечают: {', '.join(da) or 'таких нет'}.", "",
           f"Планка на разработке — выборка отбора {s1 if s1 == s2 else s1 + ' и ' + s2} (Шарп S1 {t.loc[RAZR, 'S1_sharpe_izbytochnyj']:.2f}, S2 "
           f"{t.loc[RAZR, 'S2_sharpe_izbytochnyj']:.2f} при пороге 0,5): не независимая проверка.", ""]
    (out / "PARA_LUCHSHAYA.md").write_text("\n".join(md), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vhod", default=None, help="каталог входов (по умолчанию — --out)")
    ap.add_argument("--isp-s1", default=None, choices=(ZAKR, SLED))
    ap.add_argument("--isp-s2", default=None, choices=(ZAKR, SLED))
    ap.add_argument("--luchshaya", action="store_true", help="собрать PARA_LUCHSHAYA.md из готовых PARA_<s1>_<s2>.csv и файлов ворот (без пересчёта)")
    a = ap.parse_args(argv)
    kat = a.vhod or a.out
    if a.luchshaya:
        return luchshaya(kat, a.out, a.s1, a.s2)
    postroit(kat, a.out, a.s1, a.s2, razrabotka_real(kat, a.s1, a.s2), a.isp_s1, a.isp_s2)


if __name__ == "__main__":
    main()
