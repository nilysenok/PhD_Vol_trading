"""K67: раздел 6 текста пакета пары — счётчики по кругам 1–57 (варианты, попытки, открытия, просмотры, нарастающим итогом) и DSR/PSR основной пары.
Только готовые файлы: `KRUG_<n>.csv`, `SVOD_OTKRYTIJ.csv`, `VOROTA_REESTR.csv`, `PROSMOTRY.csv`, `OTCHET_<n>.md`, `KRUGI.md`, ряды пары. Свод для csv — `schetchiki`."""
import re

import pandas as pd

from . import dsr
from .para_paket_tekst_obshee import blok, ch, shapka, strochka

KONEC_2025 = "2025-12-31"
VID_PARY = "para_"


def nomera_krugov(K):
    """Номера кругов по именам файлов `KRUG_<n>.csv` каталога (имена, не содержимое)."""
    return sorted(int(m[1]) for p in K.kat.glob("KRUG_*.csv") if (m := re.fullmatch(r"KRUG_(\d+)\.csv", p.name)))


def chteniya_pary(pr, s2):
    """Строки пакета пары (К-071): виды `para_*` по варианту S2 пары."""
    return pr[pr["vid"].str.startswith(VID_PARY) & (pr["variant"] == s2)]


def schetchiki(K, P):
    """(таблица свода, итоги). Таблица: круги, затем «пакет пары», затем «итого»; просмотры по кругу — по кругу открытия варианта (в PROSMOTRY круга нет)."""
    so, pr, kr = K.csv("SVOD_OTKRYTIJ"), K.csv("PROSMOTRY"), nomera_krugov(K)
    para = chteniya_pary(pr, P.s2)
    ostalnye = pr.drop(para.index)
    krug_varianta = dict(zip(so["variant"], so["krug_razrabotki"]))
    ostalnye = ostalnye.assign(krug=ostalnye["variant"].map(krug_varianta))
    rows, nar = [], [0, 0, 0]
    for n in kr:
        t = K.csv(f"KRUG_{n}")
        v = [int(t["variant"].nunique()), len(t), int((so["krug_razrabotki"] == n).sum()), int((ostalnye["krug"] == n).sum())]
        nar = [nar[0] + v[1], nar[1] + v[2], nar[2] + v[3]]
        rows.append(dict(tip="krug", imya=str(n), variantov=v[0], popytok=v[1], otkrytij=v[2], prosmotrov=v[3], narast_popytok=nar[0], narast_otkrytij=nar[1], narast_prosmotrov=nar[2]))
    bez_kruga = int(ostalnye["krug"].isna().sum())
    if bez_kruga:
        nar[2] += bez_kruga
        rows.append(dict(tip="bez_kruga", imya="без круга", variantov=0, popytok=0, otkrytij=0, prosmotrov=bez_kruga, narast_popytok=nar[0], narast_otkrytij=nar[1], narast_prosmotrov=nar[2]))
    nar[2] += len(para)
    rows.append(dict(tip="para_paket", imya="пакет пары (К-071)", variantov=0, popytok=0, otkrytij=0, prosmotrov=len(para), narast_popytok=nar[0], narast_otkrytij=nar[1], narast_prosmotrov=nar[2]))
    for vid, n in para["vid"].value_counts().sort_index().items():
        rows.append(dict(tip="para_paket_vid", imya=vid, variantov=0, popytok=0, otkrytij=0, prosmotrov=int(n), narast_popytok=None, narast_otkrytij=None, narast_prosmotrov=None))
    df = pd.DataFrame(rows)
    krugi = df[df["tip"].isin(["krug", "bez_kruga"])]
    itogi = dict(variantov=int(krugi["variantov"].sum()), popytok=int(krugi["popytok"].sum()), otkrytij=int(krugi["otkrytij"].sum()),
                 prosmotrov_krugi=int(krugi["prosmotrov"].sum()), prosmotrov_pary=len(para), prosmotrov_vsego=len(pr), bez_kruga=bez_kruga,
                 otkrytij_svod=len(so), otkrytij_reestr=len(K.csv("VOROTA_REESTR")), pereschet_stavki=int((pr["vid"] == "pereschet_stavki").sum()))
    df = pd.concat([df, pd.DataFrame([dict(tip="itogo", imya="итого", variantov=itogi["variantov"], popytok=itogi["popytok"], otkrytij=itogi["otkrytij"],
                                           prosmotrov=itogi["prosmotrov_krugi"] + len(para), narast_popytok=nar[0], narast_otkrytij=nar[1], narast_prosmotrov=nar[2])])], ignore_index=True)
    return df, itogi


def _tablica_krugov(df):
    t = [f"{'круг':<6}{'вар.':>5}{'поп.':>6}{'откр.':>6}{'просм.':>7}{'нар.п':>7}{'нар.о':>6}{'нар.пр':>7}"]
    for r in df[df["tip"].isin(["krug", "bez_kruga", "para_paket", "itogo"])].itertuples():
        nm = {"para_paket": "пара", "itogo": "итого", "bez_kruga": "б/к"}.get(r.tip, r.imya)
        t.append(f"{nm:<6}{r.variantov:>5}{r.popytok:>6}{r.otkrytij:>6}{r.prosmotrov:>7}{int(r.narast_popytok):>7}{int(r.narast_otkrytij):>6}{int(r.narast_prosmotrov):>7}")
    return t


def _iz_otcheta(K, n):
    t = K.tekst(f"OTCHET_{n}.md")
    m = re.search(r"N = попыток (\d+); N = открытий (\d+); V дневных Шарпов = ([0-9.eE+-]+)", t)
    if not m:
        raise ValueError(f"в OTCHET_{n}.md нет строки «N = попыток …; N = открытий …; V дневных Шарпов = …»")
    return int(m[1]), int(m[2]), float(m[3])


def _krugi_md(K):
    tk = K.tekst("KRUGI.md")
    return {nazv: int(m[-1]) for nazv, m in ((n, re.findall(rf"\| {n}[^|]*\| \**(\d+)", tk)) for n in ("Попыток на разработке", "Открытий", "Просмотров открытого периода")) if m}


def momenty_pary(K, P, srez, s):
    """(SR дневной = mean(избыточного) / std(полного, ddof=1), T, γ₃, γ₄) торгового ряда стратегии s пары на срезе — из `PARA_<s1>_<s2>_ryady.csv`."""
    r = K.csv(P.f("ryady"))
    x = r[r["period"] == "osnovnoj"]
    if srez == "2022_2025":
        x = x[x["data"] <= KONEC_2025]
    t, _, _, g3, g4 = dsr.momenty_ryada(x[f"{s}_izb"].values)
    return float(x[f"{s}_izb"].mean() / x[s].std(ddof=1)), t, g3, g4


def razdel6(K, P):
    df, it = schetchiki(K, P)
    n_otch = max(nomera_krugov(K))
    pop, otk, V = _iz_otcheta(K, n_otch)
    pr = it["prosmotrov_vsego"]
    ns = (("N=откр.", it["otkrytij"]), ("N=откр.+просм.", it["otkrytij"] + pr), ("N=поп.+откр.+просм.", it["popytok"] + it["otkrytij"] + pr))
    md = ["## 6. Счётчики и поправка", "", _tekst_schetchikov(K, P, df, it, n_otch, pop, otk), ""]
    md += blok(_tablica_krugov(df)) + [""] + _vidy(df) + _sverka(K, it, n_otch, pop, otk)
    return md + _dsr(K, P, ns, V, n_otch, pop, otk), df


def _tekst_schetchikov(K, P, df, it, n_otch, pop, otk):
    return (f"{shapka('круги 1–' + str(n_otch), '`KRUG_<n>.csv`, `SVOD_OTKRYTIJ.csv`, `PROSMOTRY.csv`', ispolnenie='не применимо (счётчики)')} Вариантов — разных `variant` в `KRUG_<n>.csv`; попыток — строк в нём "
            "(вариант × исполнение); открытий — строк `SVOD_OTKRYTIJ.csv` с этим кругом разработки; просмотров — строк `PROSMOTRY.csv` (все виды, включая `pereschet_stavki`) по кругу, в котором открыт вариант строки: "
            "столбца «круг» в `PROSMOTRY.csv` нет, просмотр без варианта в кругах отнесён к «без круга» (таких: "
            f"{it['bez_kruga']}). «нар.п / нар.о / нар.пр» — нарастающим итогом попыток, открытий, просмотров; строка «пара» — просмотры пакета пары (К-071), виды `para_*` по варианту {P.s2}.")


def _vidy(df):
    t = [f"{'просмотры пакета пары по видам':<34}{'строк':>6}"]
    t += [f"{r.imya:<34}{r.prosmotrov:>6}" for r in df[df["tip"] == "para_paket_vid"].itertuples()]
    t.append(f"{'всего':<34}{int(df[df['tip'] == 'para_paket']['prosmotrov'].iloc[0]):>6}")
    return blok(t) + [""]


def _sverka(K, it, n_otch, pop, otk):
    ok = (it["otkrytij"] == it["otkrytij_svod"] == it["otkrytij_reestr"] == otk) and it["popytok"] == pop and it["prosmotrov_krugi"] + it["prosmotrov_pary"] == it["prosmotrov_vsego"]
    md = [f"Сверка с реестрами ({'сошлась' if ok else 'РАСХОЖДЕНИЕ'}): открытий по кругам {it['otkrytij']}, строк `SVOD_OTKRYTIJ.csv` {it['otkrytij_svod']}, строк `VOROTA_REESTR.csv` {it['otkrytij_reestr']}, "
          f"`OTCHET_{n_otch}.md` {otk}; попыток по кругам {it['popytok']}, `OTCHET_{n_otch}.md` {pop}; просмотров по кругам {it['prosmotrov_krugi']} + пара {it['prosmotrov_pary']} = "
          f"{it['prosmotrov_krugi'] + it['prosmotrov_pary']}, строк `PROSMOTRY.csv` {it['prosmotrov_vsego']} (из них `pereschet_stavki` {it['pereschet_stavki']}; по К-034 в N поправки они не входят — здесь, по заданию, учтены все строки)."]
    kr = _krugi_md(K)
    if kr:
        md.append("`KRUGI.md` (последний свод): " + ", ".join(f"{k.lower()} {v}" for k, v in kr.items()) + (f"; число просмотров в своде не равно строкам `PROSMOTRY.csv` ({it['prosmotrov_vsego']}); по каким строкам свод считал, из файлов каталога не видно — здесь взяты строки файла."
              if kr.get("Просмотров открытого периода", it["prosmotrov_vsego"]) != it["prosmotrov_vsego"] else "."))
    return md + [""]


def _dsr(K, P, ns, V, n_otch, pop, otk):
    st = K.csv(P.f("paket_stroki"))
    bs = K.csv(P.f("paket_butstrap"))
    md = ["### DSR и PSR основной пары", "",
          f"Формулы и определения — `dsr.py`, те же функции (`dsr.dsr`, `dsr.psr`, `dsr.momenty_ryada`), что в отчётах кругов (`otchet.py`). SR дневной = mean(избыточного ряда) / std(полного ряда, ddof = 1) торгового ряда пары из "
          f"`{P.f('ryady')}.csv`; γ₃ и γ₄ (γ₄ полный, у нормального 3) — моменты избыточного ряда; T — число дней. k = годовой Шарп таблицы / SR дневной (шкала года; ≈ 16,3).",
          f"Дисперсия V дневных Шарпов по попыткам: **{V:.3e}** — дисперсия дневных Шарпов всех {pop} попыток на разработке (круги 1–{n_otch}, основное определение), `dsr.dispersiya_sharpov` в `otchet.py`; "
          f"взята из `OTCHET_{n_otch}.md`, раздел «2. DSR» (строка «V дневных Шарпов»), напечатана с четырьмя значащими цифрами; одна V — для всех трёх N. "
          "Попытки пары BI03 входят в V (круг 57).", ""]
    mom, dsr_rows, csv_rows = [f"{'':<10}{'SR дн.':>8}{'T':>6}{'γ3':>7}{'γ4':>8}{'k':>8}"], [f"{'':<10}{'PSR':>7}" + "".join(f"{n.split('=')[0] + '=' + str(v):>9}" for n, v in ns)], []
    for srez, korotko in (("osnovnoj", "осн."), ("2022_2025", "22-25")):
        for s in ("S1", "S2"):
            sr, t, g3, g4 = momenty_pary(K, P, srez, s)
            if t != int(strochka_b(bs, srez)["dnej"]):
                raise ValueError(f"{srez} {s}: дней в ряде {t} != дней бутстрапа {int(strochka_b(bs, srez)['dnej'])}")
            tab = float(strochka(st, "osnovnaya", srez)[f"{s}_sharpe_izbytochnyj"])
            d = [dsr.dsr(sr, t, g3, g4, V, n) for _, n in ns]
            mom.append(f"{korotko + ' ' + s:<10}{sr:>8.4f}{t:>6}{g3:>7.2f}{g4:>8.2f}{tab / sr:>8.3f}")
            dsr_rows.append(f"{korotko + ' ' + s:<10}{dsr.psr(sr, t, g3, g4, 0.0):>7.3f}" + "".join(f"{x:>9.4f}" for x in d))
    md += [shapka("2022–03.02.2026 и 2022–2025", f"`{P.f('ryady')}.csv`, `{P.f('paket_stroki')}.csv`, `OTCHET_{n_otch}.md`", ispolnenie="по карточкам (ряд пары)"), ""] + blok(mom) + [""] + blok(dsr_rows) + [""]
    md += [f"N: откр. = {ns[0][1]} (все открытия); откр.+просм. = {ns[1][1]} (открытия + все строки `PROSMOTRY.csv`); поп.+откр.+просм. = {ns[2][1]} (попытки {ns[2][1] - ns[1][1]} + открытия + просмотры). "
           "PSR — вероятность, что истинный дневной Шарп выше нуля (N = 1). DSR — доля 0…1. Пара выбрана по 2022–03.02.2026 из открытых вариантов, поэтому цифры — потолок; "
           "N с просмотрами растёт с каждым чтением открытого периода.", ""]
    return md


def strochka_b(b, srez):
    x = b[b["srez"] == srez]
    if len(x) != 1:
        raise ValueError(f"бутстрап: для среза {srez} найдено строк {len(x)}, нужна одна")
    return x.iloc[0]
