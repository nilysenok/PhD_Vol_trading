"""K31 (К-032 п. 2): разделы 5–7 пакета — устойчивость на разработке, устойчивость на 2022–03.02.2026 по файлам ворот, счётчики и поправка.
Только чтение готовых csv, JSON и `OTCHET_19.md`; повторный счёт на 2022–2026 вне сценария ворот не делается."""
import json
import math
import re
import textwrap
from statistics import NormalDist

import pandas as pd

from . import dsr, paket_stavka as ps, paket_ustoj2226 as u26
from .paket_tablicy import SLED, ZAKR, ch, shapka, v_kod

Z95 = NormalDist().inv_cdf(0.975)
BUMAG = 17                      # бумаг в портфеле, равные веса 1/17 (`DANNYE.md`)


def razdel5(D):
    """На разработке: без каждой бумаги, сдвиг параметров, бутстрап (файлы `USTOJCHIVOST_<id>_*`)."""
    md = ["## 5. Устойчивость на разработке 27.03.2015–30.12.2021", "",
          "### 5а. Без каждой бумаги", "", shapka("разработка", "с дивидендами", D.isp_nazv, f"`USTOJCHIVOST_{D.vid}_bez_bumagi.csv`")
          + f" `<` — наименьший Шарп среди 17, `>` — наибольший. Отрасли и {'закрытие t' if D.isp == SLED else 'следующий бар'} — в csv.", ""]
    bb = D.csv(f"USTOJCHIVOST_{D.vid}_bez_bumagi")
    z = bb[bb["ispolnenie"] == D.isp]
    chast = {s: z[z["strategiya"] == s].set_index("bez_bumagi") for s in ("S1", "S2")}
    bumagi = [b for b in chast["S1"].index if chast["S1"].loc[b, "tip"] == "бумага"]
    lo = {s: chast[s].loc[bumagi, "sharpe"].idxmin() for s in chast}
    hi = {s: chast[s].loc[bumagi, "sharpe"].idxmax() for s in chast}
    st = [f"{'без бумаги':<12}{'S1 Шарп':>9}{'дох,%':>7}{'S2 Шарп':>9}{'дох,%':>7}"]
    for b in ["(все 17)", *bumagi]:
        yach = []
        for s in ("S1", "S2"):
            m = "<" if b == lo[s] else (">" if b == hi[s] else " ")
            yach.append(f"{ch(chast[s].loc[b, 'sharpe'], 2, 8)}{m}{ch(chast[s].loc[b, 'dohodnost_pct'], 2, 7)}")
        st.append(f"{b:<12}" + "".join(yach))
    md += v_kod(st) + ["", f"Наименьший Шарп без бумаги: S1 — {lo['S1']} ({chast['S1'].loc[lo['S1'], 'sharpe']:.2f}), S2 — {lo['S2']} ({chast['S2'].loc[lo['S2'], 'sharpe']:.2f}); "
                       f"наибольший: S1 — {hi['S1']} ({chast['S1'].loc[hi['S1'], 'sharpe']:.2f}), S2 — {hi['S2']} ({chast['S2'].loc[hi['S2'], 'sharpe']:.2f}).", ""]
    md5b, csv5b = _sdvig(D)
    md5d, csv5d = _sdvig_dop(D)
    md5c, csv5c = _butstrap(D)
    csvs = {"PAKET_I06_5a_bez_bumagi": bb, "PAKET_I06_5b_sdvig": csv5b, "PAKET_I06_5c_butstrap": csv5c}
    if csv5d is not None:
        csvs["PAKET_I06_5d_dop"] = csv5d
    return md + md5b + md5d + md5c, csvs


def _metka(parametr, znachenie):
    m = re.search(r"\(([^)]*)\)", parametr)
    return f"{m.group(1) if m else parametr}={float(znachenie):g}"


def _sdvig_po_strategiyam(D, sd):
    """K40b: внутридневной вариант — условия каждой стратегии отдельно на следующем баре (карточка 25, К-034): (б) — Шарп > 0,5 и сделок ≥ 50; (е) — без трёх лучших дней > 0,5."""
    md = ["### 5б. Сдвиг параметров", "", shapka("разработка", "с дивидендами", "следующий бар", f"`USTOJCHIVOST_{D.vid}_sdvig.csv`")
          + " `*` — базовое значение; Шарп и сделки — стратегии на следующем баре; (б) — Шарп > 0,5 и сделок ≥ 50; (е) — Шарп без трёх лучших дней > 0,5. "
          "Условия — для каждой стратегии отдельно; кандидат — S1. Закрытие t — в csv.", ""]
    z = sd[sd["ispolnenie"] == SLED]
    z0 = z[z["bazovoe"] == 0]
    n = len(z0)
    k = {s: (int(z0[f"b_{s}"].sum()), int((z0[f"b_{s}"] * z0[f"e_{s}"]).sum())) for s in ("S1", "S2")}
    md += v_kod(_stroki_strategij(z))
    z1 = z0[~z0["parametr"].str.contains("porog@S2", regex=False)]      # K40c (Д2): сдвиги порога S2 S1 не меняют (S1 равен базе) — в счёт S1 не входят
    n1 = len(z1)
    k1 = (int(z1["b_S1"].sum()), int((z1["b_S1"] * z1["e_S1"]).sum()))
    s2 = f"Сдвиги порога S2 ({n - n1}) S1 не меняют. " if n > n1 else "Сдвиги меняют обе стратегии. "          # K40e: у правил с порогом по стороне порога S2 отдельно нет
    md += ["", f"Сдвигов на один шаг: {n}. По сдвигам, меняющим S1 ({n1}): условие (б) сохраняют {k1[0]} из {n1}, (б) и (е) — {k1[1]} из {n1}. "
           f"{s2}S2 (справочно), все {n} сдвигов: (б) — {k['S2'][0]} из {n}, (б) и (е) — {k['S2'][1]} из {n}.", ""]
    return md, sd


def _stroki_strategij(z):
    """Строки таблицы сдвигов (внутридневной, по стратегиям): параметр=значение, у каждой стратегии Шарп, сделки, (б), (е); `*` — базовое значение."""
    st = [f"{'параметр=значение':<17}{'S1':>5}{'сд':>4}{'б':>4}{'е':>4}  {'S2':>5}{'сд':>4}{'б':>4}{'е':>4}"]
    for r in z.itertuples():
        nazv = _metka(r.parametr, r.znachenie) + ("*" if r.bazovoe == 1 else "")
        st.append(f"{nazv:<17}" + "  ".join(f"{ch(getattr(r, f'sharpe_{s}'), 2, 5)}{int(getattr(r, f'sdelok_{s}')):>4}{'да' if getattr(r, f'b_{s}') else 'нет':>4}"
                                            f"{'да' if getattr(r, f'e_{s}') else 'нет':>4}" for s in ("S1", "S2")))
    return st


def _sdvig_dop(D):
    """K40e: дополнительные шаги разработки (вес, без `ili`) — файл `USTOJCHIVOST_<id>_dop.csv`, если он есть (правила с порогом по стороне); в ворота не идут."""
    if not (D.kat / f"USTOJCHIVOST_{D.vid}_dop.csv").exists():
        return [], None
    dp = D.csv(f"USTOJCHIVOST_{D.vid}_dop")
    z = dp[dp["ispolnenie"] == SLED]
    md = ["### 5б'. Дополнительные шаги разработки (вес, без ili)", "", shapka("разработка", "с дивидендами", "следующий бар", f"`USTOJCHIVOST_{D.vid}_dop.csv`")
          + " Только на разработке, в точную устойчивость на 2022–03.02.2026 не входят. `ves` — обеим стратегиям одно значение (базовое показано по S1; у S2 своё); "
          "`bez_ili=1` — S1 без блока `ili` (S2 его не имеет и не меняется). Условия (б), (е) — как в 5б.", ""]
    md += v_kod(_stroki_strategij(z))
    return md + [""], dp


def _sdvig_s2(D, sd):
    """K43: предмет — S2 (S1 тождественна S1 открытого ранее варианта и сдвигами не меняется): условия (а), (б), (е) по S2 на следующем баре; итог «сохраняют k из n»."""
    md = ["### 5б. Сдвиг параметров (предмет — S2)", "", shapka("разработка", "с дивидендами", "следующий бар", f"`USTOJCHIVOST_{D.vid}_sdvig.csv`")
          + " `*` — базовое значение; Шарп и сделки — на следующем баре; (б) — Шарп S2 > 0,5 и сделок ≥ 50 (сделок ≥ 50 — условие (а)); (е) — Шарп S2 без трёх лучших дней > 0,5. "
          "Все сдвиги меняют только S2; S1 дана справочно (не меняется). Закрытие t — в csv.", ""]
    z = sd[sd["ispolnenie"] == SLED]
    st = [f"{'параметр=значение':<19}{'S1':>5}{'S2':>6}{'сд':>4}{'б':>4}{'е':>4}"]
    for r in z.itertuples():
        nazv = _metka(r.parametr, r.znachenie) + ("*" if r.bazovoe == 1 else "")
        st.append(f"{nazv:<19}{ch(r.sharpe_S1, 2, 5)}{ch(r.sharpe_S2, 2, 6)}{int(r.sdelok_S2):>4}{'да' if r.b_S2 else 'нет':>4}{'да' if r.e_S2 else 'нет':>4}")
    z0 = z[z["bazovoe"] == 0]
    n, b, be = len(z0), int(z0["b_S2"].sum()), int((z0["b_S2"] * z0["e_S2"]).sum())
    s1 = int(((z0["sharpe_S1"] - z[z["bazovoe"] == 1]["sharpe_S1"].iloc[0]).abs() > 1e-9).sum())
    md += v_kod(st) + ["", f"Сдвигов на один шаг (S2): {n}. Условие (б) сохраняют {b} из {n}; (б) и (е) вместе — {be} из {n}. "
                       f"Сдвигов, изменивших S1: {s1} из {n} (должно быть 0).", ""]
    return md, sd


def _sdvig(D):
    sd = D.csv(f"USTOJCHIVOST_{D.vid}_sdvig")
    if D.isp == SLED and D.predmet == "S2":
        return _sdvig_s2(D, sd)
    if D.isp == SLED:
        return _sdvig_po_strategiyam(D, sd)
    md = ["### 5б. Сдвиг параметров", "", shapka("разработка", "с дивидендами", "закрытие t и следующий бар (зак. / след.)", f"`USTOJCHIVOST_{D.vid}_sdvig.csv`")
          + " `*` — базовое значение; (б) — выполнено ли условие (б) (Шарп S1 и S2 > 0,5 при обоих исполнениях; мин4 — наименьший из четырёх Шарпов этого значения; сд.S1, сд.S2 — число сделок S1 и S2: у значений `vyhod.max_bar` и `trend.okno` они различаются).", ""]
    st = [f"{'параметр=значение':<19}{'исп.':>6}{'S1':>6}{'S2':>6}{'сд.S1':>6}{'сд.S2':>6}{'мин4':>6}{'(б)':>4}"]
    for r in sd.itertuples():
        nazv = _metka(r.parametr, r.znachenie) + ("*" if r.bazovoe == 1 else "")
        st.append(f"{nazv:<19}{'зак.' if r.ispolnenie == ZAKR else 'след.':>6}{ch(r.sharpe_S1, 2, 6)}{ch(r.sharpe_S2, 2, 6)}{int(r.sdelok_S1):>6}"
                  f"{int(r.sdelok_S2):>6}{ch(r.min4, 2, 6)}{'да' if r.b_vypolneno == 1 else 'нет':>4}")
    k = sd[sd["bazovoe"] == 0].groupby(["parametr", "znachenie"])["b_vypolneno"].min()
    n = len(k)
    md += v_kod(st)
    md += ["", f"Сдвигов на один шаг: {n}; условие (б) сохраняют {int(k.sum())} из {n}; (д) «не менее половины» — "
           + ("выполнено" if 2 * int(k.sum()) >= n else "не выполнено") + ". Сдвиг считается сохранившим (б), если (б) выполнено при обоих исполнениях.", ""]
    return md, sd


def _butstrap(D):
    bs = D.csv(f"USTOJCHIVOST_{D.vid}_butstrap")
    md = ["### 5в. Бутстрап", "", shapka("разработка", "с дивидендами", "закрытие t и следующий бар", f"`USTOJCHIVOST_{D.vid}_butstrap.csv`")
          + (" Блочный бутстрап дневного ряда портфеля (блок 21, 5000 повторов, зерно 20261204 — как `vorota_ustoj_schet`; в самом csv параметров нет)." if D.posle else
             " Блочный бутстрап дневного ряда портфеля (блок 21, 5000 повторов — по `VERIFY_I06.md`, строка о бутстрапе; в самом csv параметров нет)."), ""]
    st = [f"{'':<9}{'Шарп':>7}{'SE':>7}{'2,5%':>7}{'97,5%':>7}{'>0':>7}{'>0,5':>7}"]
    for r in bs[bs["strategiya"].isin(["S1", "S2"]) & bs["sharpe"].notna()].itertuples():
        st.append(f"{(('зак. ' if r.ispolnenie == ZAKR else 'след. ') + r.strategiya):<9}{ch(r.sharpe, 2, 7)}{ch(r.se, 2, 7)}{ch(r.p2_5, 2, 7)}{ch(r.p97_5, 2, 7)}"
                  f"{r.dolya_gt0 * 100:6.1f}%{r.dolya_gt0_5 * 100:6.1f}%")
    for r in bs[bs["sharpe"].isna() & bs["strategiya"].str.contains("оба|все четыре")].itertuples():
        nazv = "все 4" if "все четыре" in r.strategiya else ("зак. оба" if r.ispolnenie == ZAKR else "след. оба")
        st.append(f"{nazv:<9}{'':>28}{r.dolya_gt0 * 100:6.1f}%{r.dolya_gt0_5 * 100:6.1f}%")
    md += v_kod(st) + ["", "Доли — доля повторов, где Шарп выше порога (для строк «оба» и «все 4» — все названные Шарпы сразу). Строки «вклад 5 лучших сделок» — в csv.", ""]
    return md, bs


def ravenstvo(port, sred):
    """Фраза о проверке «доходность портфеля = среднее по бумагам» (допуск 1e-6 п. п.); при расхождении — разность и пометка «не точная»."""
    if abs(port - sred) <= 1e-6:
        return f"равна среднему по {BUMAG} бумагам"
    return f"НЕ равна среднему по {BUMAG} (разность {port - sred:.6g} п. п.): оценка «без бумаги» не точная"


def vklad_bumag(D):
    """(строки таблицы, csv, разность портфеля и среднего по 17) для раздела 6а по файлам ворот `_tikery` и `VOROTA_<id>`."""
    t = D.tikery("osnovnoj")
    rows, razn = [], {}
    for isp in (ZAKR, SLED):
        v = D.stroka("osnovnoj", isp, ryad=None)             # доходность от ставки не зависит
        for s in ("S1", "S2"):
            x = t[(t["ispolnenie"] == isp) & (t["strategiya"] == s)].sort_values("tiker")
            n = BUMAG
            if len(x) != n:
                raise ValueError(f"{D.imya_vor(suffiks='_tikery')}.csv: {isp} {s}: бумаг {len(x)}, нужно {n}")
            r, summa = x["dohodnost_pct"], float(x["dohodnost_pct"].sum())
            razn[(isp, s)] = (float(v[f"{s}_dohodnost_pct"]), summa / n)
            top = set(x.loc[r.nlargest(3).index, "tiker"])
            for tk, d in zip(x["tiker"], r):
                rows.append({"ispolnenie": isp, "strategiya": s, "tiker": tk, "dohodnost_pct": float(d), "bez_bumagi_pct": (summa - float(d)) / n,
                             "v_trojke_luchshih": int(tk in top)})
    return pd.DataFrame(rows), razn


def razdel6(D):
    """На 2022–03.02.2026 по файлам ворот: вклад бумаг, открытые соседи, интервал Шарпа по моментам ряда."""
    md0, c0 = u26.svodka(D)
    md = ["## 6. Устойчивость на 2022–03.02.2026", "", "### 6. Точный счёт (K33)", "", *md0,
          "Ниже — прежние замены по файлам ворот (вклад бумаг по доходности, открытые соседи, интервал по моментам); они остаются как дополнение к точному счёту.", "",
          "### 6а. Вклад каждой бумаги", "", shapka("2022–03.02.2026", "с дивидендами", D.isp_nazv, f"`{D.imya_vor(suffiks='_tikery')}.csv`, `{D.imya_vor()}.csv`")
          + " Без бумаги = (сумма доходностей по 17 − доходность бумаги) / 17 при равных весах 1/17; только доходность (Шарп без бумаги по этим файлам не считается).", ""]
    vk, razn = vklad_bumag(D)
    z = vk[vk["ispolnenie"] == D.isp]
    s1, s2 = (z[z["strategiya"] == s].set_index("tiker") for s in ("S1", "S2"))
    st = [f"{'бумага':<8}{'S1 дох':>9}{'S1 без':>9}{'S2 дох':>9}{'S2 без':>9}"]
    for tk in s1.index:
        mark = "*" if s1.loc[tk, "v_trojke_luchshih"] else " "
        st.append(f"{tk + mark:<8}" + "".join(ch(a.loc[tk, c], 2, 9) for a in (s1, s2) for c in ("dohodnost_pct", "bez_bumagi_pct")))
    md += v_kod(st) + ["`*` — одна из трёх лучших бумаг по доходности для S1 (для S2 — в csv).", ""]
    for isp in (ZAKR, SLED):
        for s in ("S1", "S2"):
            port, sred = razn[(isp, s)]
            x = vk[(vk["ispolnenie"] == isp) & (vk["strategiya"] == s)]
            top, summa = x[x["v_trojke_luchshih"] == 1], x["dohodnost_pct"].sum()
            dolya = f"{top['dohodnost_pct'].sum() / summa * 100:.1f} %" if summa > 0 else "не определена (сумма ≤ 0)"
            ok = ravenstvo(port, sred)
            md.append(f"- {'закрытие t' if isp == ZAKR else 'след. бар'} {s}: доходность портфеля {port:.6f} % {ok} ({sred:.6f}); три лучшие ({', '.join(top['tiker'])}) дают {dolya} суммы.")
    md += [""]
    m2, c2 = sosedi(D)
    m3, c3 = momenty_interval(D)
    return md + m2 + m3, {"PAKET_I06_6_ustoj_2226": c0, "PAKET_I06_6a_vklad_bumag": vk, "PAKET_I06_6b_sosedi": c2, "PAKET_I06_6c_momenty": c3}


def _plosk(j):
    """{путь поля: (значение S1, значение S2)} по листьям JSON плюс верхние поля dividendy и den."""
    def flat(d, p=""):
        o = {}
        for a, b in d.items():
            o.update(flat(b, p + a + ".") if isinstance(b, dict) else {p + a: b})
        return o
    f1, f2 = flat(j["S1"]), flat(j["S2"])
    o = {a: (f1.get(a), f2.get(a)) for a in sorted(set(f1) | set(f2))}
    o.update({"den": (j.get("den"), j.get("den"))})
    return o


BLOKI_FILTRA = ("rynok", "trend")   # блок фильтра целиком — одно отличие


def otlichiya(j0, j1):
    """Отличия двух JSON: [(параметр или блок, значение у первого, значение у второго)]. Параметр — путь листа (различие в S1 или S2 — одно);
    блок фильтра `rynok`, `trend` — одно отличие, как бы много листьев в нём ни различалось (нет блока — «нет»). `dividendy` не сравнивается."""
    a, b = _plosk(j0), _plosk(j1)
    def v(t):
        return t[0] if t[0] == t[1] else f"S1:{t[0]}|S2:{t[1]}"
    out, bloki = [], {}
    for k in sorted(set(a) | set(b)):
        if a.get(k) == b.get(k):
            continue
        blok = k.split(".")[0]
        if blok in BLOKI_FILTRA:
            x, y = bloki.setdefault(blok, ([], []))
            x.append(f"{k[len(blok) + 1:]}={v(a.get(k, (None, None)))}" if k in a else None)
            y.append(f"{k[len(blok) + 1:]}={v(b.get(k, (None, None)))}" if k in b else None)
        else:
            out.append((k, v(a.get(k, (None, None))), v(b.get(k, (None, None)))))
    for blok, (x, y) in bloki.items():
        x, y = [s for s in x if s], [s for s in y if s]
        out.append((blok, ",".join(x) or "нет", ",".join(y) or "нет"))
    return sorted(out)


def sosedi(D):
    """Открытые варианты, отличающиеся от открытого одним–двумя параметрами (`otlichiya`), и их Шарпы."""
    so = D.csv("SVOD_OTKRYTIJ")
    j0 = json.loads((D.kat / "varianty" / f"{D.vid}.json").read_text(encoding="utf-8"))
    sp = []
    for r in so.to_dict("records"):
        j = json.loads((D.kat / "varianty" / f"{r['variant']}.json").read_text(encoding="utf-8"))
        if r["variant"] == D.vid or "S1" not in j:
            continue
        d = otlichiya(j0, j)
        if 1 <= len(d) <= 2:
            sp.append((r, d))
    md = ["### 6б. Открытые соседи (сдвиг параметров на открытом периоде)", "",
          "Правило отбора соседей: открытый вариант из `SVOD_OTKRYTIJ.csv`, JSON которого (`varianty/<id>.json`) отличается от варианта не более чем двумя "
          "отличиями: отличие — либо один параметр (путь листа, например `vyhod.max_bar`; различие в S1 или в S2 — одно), либо один блок фильтра "
          "(`rynok` или `trend`) целиком — сколько бы листьев в блоке ни различалось и даже если блока нет совсем (так I06 без фильтра рынка — одно отличие). "
          "Не сравниваются `id`, `opisanie`, `semejstvo`, `ogovorka` и флаг `dividendy`: он задаёт определение круга, а не параметр стратегии: у E02, E03, E06 он `false` в JSON, но они открыты по перепроверке на текущем коде "
          "в основном определении (с дивидендами; столбец `opredelenie_razr` в csv — у всех соседей `s_dividendami`; сосед с другим определением был бы отмечен «без див.»). Под id — «чем отличается» (параметр или блок, значение у соседа). "
          "Шарп — избыточный, годовой, календарная шкала; разработка — основное определение круга разработки; 2022–03.02.2026 — закрытие t, определение ворот. "
          f"Источник: `SVOD_OTKRYTIJ.csv`. Соседей: {len(sp)}.", ""]
    st = [f"{'id':<6}{'разр.S1':>9}{'разр.S2':>9}{'вор.S1':>9}{'вор.S2':>9}"]
    rows = []
    for r, d in [(D.otkr.to_dict(), []), *sp]:
        st.append(f"{r['variant'] + ('*' if r['variant'] == D.vid else ''):<6}"
                  + "".join(ch(r[c], 2, 9) for c in ("S1_sharpe_razr", "S2_sharpe_razr", "S1_sharpe_vorota", "S2_sharpe_vorota")))
        txt = "; ".join(f"{k} {a}→{b}" for k, a, b in d) or "(сам вариант)"
        if r["opredelenie_razrabotki"] != "s_dividendami":
            txt += " (без див.)"
        st += textwrap.wrap(txt, 58, initial_indent="  ", subsequent_indent="    ")
        rows.append({"variant": r["variant"], "otlichiya": txt, "S1_razr": r["S1_sharpe_razr"], "S2_razr": r["S2_sharpe_razr"],
                     "S1_vorota": r["S1_sharpe_vorota"], "S2_vorota": r["S2_sharpe_vorota"], "opredelenie_razr": r["opredelenie_razrabotki"]})
    return md + v_kod(st) + ["", "`*` — сам вариант. Все соседи открыты и показаны без отбора по результату.", ""], pd.DataFrame(rows)


def se_sharpe(sr, n, g3, g4):
    """Стандартная ошибка дневного Шарпа по моментам ряда (Мертенс): SE = √((1 − γ₃·SR + (γ₄ − 1)/4·SR²) / n), γ₄ — полный куртозис (у нормального 3);
    под корнем та же величина, что в `dsr.psr`."""
    return math.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / n)


def interval_godovoj(sr_tab, sr_d, n, g3, g4):
    """(k, SE годовой, нижняя, верхняя 95 %, P(Шарп > 0)): k = годовой Шарп таблицы / дневной Шарп."""
    k = sr_tab / sr_d
    se = se_sharpe(sr_d, n, g3, g4) * k
    return k, se, sr_tab - Z95 * se, sr_tab + Z95 * se, NormalDist().cdf(sr_tab / se)


def interval_ryada(k, srednee, std, n, g3, g4):
    """Шарп самого избыточного ряда из файла моментов (среднее / std этого же ряда) на шкале k и (SE, нижняя, верхняя 95 %, P(Шарп > 0)) для него."""
    sr_d = srednee / std
    _, se, lo, hi, p = interval_godovoj(sr_d * k, sr_d, n, g3, g4)
    return sr_d * k, se, lo, hi, p


def momenty_interval(D):
    """Интервал Шарпа по моментам `VOROTA_<id>_momenty.csv` (формула, не бутстрап); шкала — отношение годового Шарпа таблицы к дневному."""
    mo = D.csv(D.imya_vor(suffiks="_momenty"))
    md = ["### 6в. Интервал Шарпа по моментам ряда", "",
          shapka("2022–03.02.2026", "с дивидендами и без", "закрытие t и следующий бар", f"`{D.imya_vor(suffiks='_momenty')}.csv`, Шарп таблицы — `{D.imya_vor()}.csv`, `{D.imya_vor(True)}.csv`"), "",
          "**Формула, не бутстрап.** SE дневного Шарпа = √((1 − γ₃·SR + (γ₄ − 1)/4·SR²) / n) — одна запись, она же в расчёте и в `dsr.psr`; "
          "γ₄ — полный куртозис: столбец файла называется `ekscess`, но это m4/m2² (`dsr.momenty_ryada`: «не избыточный», у нормального 3), поэтому берётся как есть. "
          "95 % = Шарп ± 1,96·SE·k; P(Шарп > 0) = Φ(Шарп / SE); k — годовая шкала. Дни считаются независимыми — при автокорреляции интервал шире.", "",
          "**Что за ряд в файле моментов и два разных Шарпа.** Столбцы `srednee`, `std`, `asimmetriya`, `ekscess` — моменты избыточного ряда портфеля (доходность минус ставка за день). "
          "Шарп таблицы = mean(избыточного ряда) · √(N/G) / std(полного ряда, до вычета ставки) (так записано в заголовке модуля счёта кругов, строка 14: `sharpe_dnevnoj` = mean(excess)/std(total));"
          "знаменатель шире, чем `std` избыточного ряда (колеблется ставка × календарные дни), поэтому `sharpe_dnevnoj` ≠ `srednee / std`. "
          "Это два разных Шарпа, показаны раздельно, каждый со своим названием: **(1) Шарп таблицы** — интервал и P(Шарп > 0) гибридные: центр — Шарп таблицы, "
          "SE — по моментам избыточного ряда (смешение двух знаменателей); **(2) Шарп самого избыточного ряда** = `srednee / std` · k (k — та же шкала) — "
          "интервал и P(Шарп > 0) для него по тем же моментам, без смешения. Один за другой не выдаётся.", "",
          ("**Какой ряд ставки.** Вариант открыт после смены ряда ставки: файл моментов `_momenty` посчитан на основном ряде; шкала k, SE и блок (2) — по его моментам. "
           "Шарп таблицы на прежнем ряде — столбец `sharpe_tablicy_prezh` csv (из столбцов `…_prezhnyaya_stavka`)." if D.posle else
           "**Какой ряд ставки.** Центр интервала (1) — Шарп таблицы на основном ряде ставки. Файл моментов `_momenty` посчитан на прежнем ряде, а моментов основного ряда нет "
           "(открытый период заново не читался): шкала k, SE и весь блок (2) — по моментам **прежнего ряда**; блок (2) оставлен прежним с этой пометкой. Шарп таблицы на прежнем ряде — столбец `sharpe_tablicy_prezh` csv."), ""]
    rows = []
    for r in mo.itertuples():
        bez = r.opredelenie == "bez_dividendov"
        tab = D.stroka(r.srez, r.ispolnenie, bezdiv=bez)[f"{r.strategiya}_sharpe_izbytochnyj"]
        tab_p = D.stroka(r.srez, r.ispolnenie, bezdiv=bez, ryad="prezhnij")[f"{r.strategiya}_sharpe_izbytochnyj"]
        k, se, _, _, _ = interval_godovoj(float(tab if D.posle else tab_p), r.sharpe_dnevnoj, int(r.dnej), r.asimmetriya, r.ekscess)     # шкала и SE — по моментам ряда файла
        lo, hi, p = float(tab) - Z95 * se, float(tab) + Z95 * se, NormalDist().cdf(float(tab) / se)               # центр — Шарп таблицы на основном ряде
        sr2, se2, lo2, hi2, p2 = interval_ryada(k, r.srednee, r.std, int(r.dnej), r.asimmetriya, r.ekscess)
        rows.append({"srez": r.srez, "opredelenie": r.opredelenie, "ispolnenie": r.ispolnenie, "strategiya": r.strategiya, "dnej": int(r.dnej),
                     "sharpe_tablicy": float(tab), "sharpe_tablicy_prezh": float(tab_p), "sharpe_dnevnoj": r.sharpe_dnevnoj, "k_shkala": k,
                     "k_proverka_sqrt_dnej_let": math.sqrt(r.dnej / r.let),
                     "asimmetriya": r.asimmetriya, "kurtozis_polnyj": r.ekscess, "se_god": se, "nizhn_2_5": lo, "verhn_97_5": hi, "p_sharpe_gt_0": p,
                     "sharpe_ryada": sr2, "se_ryada_god": se2, "nizhn_ryada_2_5": lo2, "verhn_ryada_97_5": hi2, "p_ryada_gt_0": p2})
    c = pd.DataFrame(rows)
    o = c[c["srez"] == "osnovnoj"]
    def metka(r):
        return ("без " if r.opredelenie == "bez_dividendov" else "див ") + ("зак " if r.ispolnenie == ZAKR else "след ") + r.strategiya
    st1 = [f"{'(1) Шарп табл.':<14}{'Шарп':>6}{'SE':>6}{'2,5%':>7}{'97,5%':>7}{'P(>0)':>8}"]
    st2 = [f"{'(2) избыт. ряд':<14}{'Шарп':>6}{'SE':>6}{'2,5%':>7}{'97,5%':>7}{'P(>0)':>8}"]
    for r in o.itertuples():
        st1.append(f"{metka(r):<14}{ch(r.sharpe_tablicy, 2, 6)}{ch(r.se_god, 2, 6)}{ch(r.nizhn_2_5, 2, 7)}{ch(r.verhn_97_5, 2, 7)}{r.p_sharpe_gt_0 * 100:7.1f}%")
        st2.append(f"{metka(r):<14}{ch(r.sharpe_ryada, 2, 6)}{ch(r.se_ryada_god, 2, 6)}{ch(r.nizhn_ryada_2_5, 2, 7)}{ch(r.verhn_ryada_97_5, 2, 7)}{r.p_ryada_gt_0 * 100:7.1f}%")
    rasha = (c["k_shkala"] / c["k_proverka_sqrt_dnej_let"] - 1).abs().max()
    md += ["(1) Шарп таблицы (гибрид: центр — таблица, SE — по моментам):", *v_kod(st1), "", "(2) Шарп самого избыточного ряда (`srednee / std` · k):", *v_kod(st2), "",
           f"Шкала k: от {c['k_shkala'].min():.3f} до {c['k_shkala'].max():.3f}; расхождение с √(дней / лет) не больше {rasha:.1e} — это про шкалу k (год к дню), "
           "а не про сходство Шарпов: числитель у обоих один, знаменатели разные. Строки 2022–2025 — в csv.", ""]
    return md, c


def _iz_otcheta(kat, vid, n_otcheta=19):
    """Из `OTCHET_<n_otcheta>.md` (I06 — 19; K40: открытые после смены ряда — отчёт круга их разработки): (число попыток, число открытий, номер и время открытия
    варианта, {заголовок: строки блока DSR})."""
    t = (kat / f"OTCHET_{n_otcheta}.md").read_text(encoding="utf-8")
    m = re.search(r"N = попыток (\d+); N = открытий (\d+)", t)
    o = re.search(rf"№(\d+) {vid} (\S+)", t)
    if not m or not o:
        raise ValueError(f"в OTCHET_{n_otcheta}.md нет строки «N = попыток …; N = открытий …» или номера открытия варианта")
    dsr, lines = {}, t.splitlines()
    for i, s in enumerate(lines):
        if s.startswith("DSR лучшего") or s.startswith("DSR того же"):
            dsr[s] = lines[i + 2:i + 5]
    return int(m[1]), int(m[2]), o[1], o[2], dsr


def razdel7(D):
    """Счётчики и поправка: номер открытия, попытки 728, открытий 44, DSR из `OTCHET_19.md`, знак."""
    otch = f"OTCHET_{D.krug if D.posle else 19}.md"
    pop, otk, nomer, vremya, dsr = _iz_otcheta(D.kat, D.vid, D.krug if D.posle else 19)
    o = D.otkr
    s1, s2, _, _ = ps.sharpe_vorota(D.ryady, D.vid)
    znak = [int(math.copysign(1, o[f"{s}_sharpe_razr"]) == math.copysign(1, x)) for s, x in (("S1", s1), ("S2", s2))]
    zn = f"- Знак совпал: S1 {znak[0]}, S2 {znak[1]}, оба {int(all(znak))} (1 — да; ряд ставки основной)." if D.posle else (
        f"- Знак совпал (прежний ряд): S1 {int(o['znak_S1_sovpal'])}, S2 {int(o['znak_S2_sovpal'])}, оба {int(o['znak_oba_sovpali'])} (1 — да); "
        f"на основном ряде: S1 {znak[0]}, S2 {znak[1]}, оба {int(all(znak))}.")
    md = ["## 7. Счётчики и поправка", "",
          (f"### 7а. Состояние на открытии (круги 1–{D.krug}, {otk} открытий, основной ряд ставки)" if D.posle else
           "### 7а. Прежнее состояние (круги 1–19, 44 открытия, прежний ряд ставки)"), "",
          (f"Источник: `{otch}` (разделы «Три числа», 1–2) и `SVOD_OTKRYTIJ.csv`; эти числа не пересчитывались (7б — с просмотрами устойчивости)." if D.posle else
           f"Источник: `OTCHET_19.md` (разделы «Три числа», 1–2) и `SVOD_OTKRYTIJ.csv`; эти числа не пересчитывались — остаются отдельным блоком рядом с основным рядом (7б)."), "",
          f"- Номер открытия {D.vid}: №{nomer} из {otk} ({vremya}); круг разработки {D.krug}.",
          f"- Попыток на разработке (вариант × исполнение): {pop}; открытий: {otk}. Это N в поправке (`dsr.py`: N = попыток и N = открытий).", zn, ""]
    rows = [{"pokazatel": "nomer_otkrytiya", "znachenie": nomer, "istochnik": otch}, {"pokazatel": "popytok", "znachenie": pop, "istochnik": otch},
            {"pokazatel": "otkrytij", "znachenie": otk, "istochnik": otch},
            {"pokazatel": "znak_oba_sovpali", "znachenie": int(o["znak_oba_sovpali"]), "istochnik": "SVOD_OTKRYTIJ.csv"}]
    for zag, blok in dsr.items():
        if f": {D.vid}" not in zag:
            md.append(f"- Блок «{zag}» относится к другому варианту, не {D.vid}; не берётся.")
            continue
        md += [f"{zag} (DSR — доля, 0…1; N = попыток / N = открытий; {'основной' if D.posle else 'прежний'} ряд ставки)", *v_kod(blok), ""]
        for s in blok[1:]:
            a = s.split()
            rows += [{"pokazatel": f"DSR {zag[:28]} {a[0]} N=popytok", "znachenie": a[-2], "istochnik": otch},
                     {"pokazatel": f"DSR {zag[:28]} {a[0]} N=otkrytij", "znachenie": a[-1], "istochnik": otch}]
    m7, c7 = popravka_stavki(D)
    return md + m7, {"PAKET_I06_7_schetchiki": pd.DataFrame(rows), "PAKET_I06_7b_popravka": c7}


def popravka_stavki(D):
    """7б: DSR и PSR лучшего открытого на основном ряде ставки (прежний — рядом) при N = попыток, открытий и открытий + просмотры устойчивости.
    Числа N — из файлов: открытия `VOROTA_REESTR.csv` + `KARTOCHKA_N.json`, попытки — те же списки, просмотры — `PROSMOTRY.csv`."""
    kat, do = D.kat, (D.krug if D.posle else ps.DO_KRUGA_DSR)             # K40: открытые после смены ряда — состояние поправки на круге их разработки
    otk, pop, chteniya = len(ps.otkrytye(kat, do)), ps.chislo_popytok(kat, do), ps.prosmotry(kat, D.vid)
    n3, V = ps.n_popravki(otk, chteniya), ps.dispersiya_iz_otcheta(kat, pop, do)
    ns = (pop, otk, n3)
    para = ps.chislo_para(kat, D.vid)
    razlozh = (f"N = открытия + устойчивость + пара = {otk} + {chteniya - para} + {para} = {n3} " if para
               else f"N = открытий + просмотры устойчивости = {otk} + {chteniya} = {n3} ")
    mo = D.csv(D.imya_vor(suffiks="_momenty"))
    md = ["", "### 7б. Основной ряд ставки: DSR и PSR при N с просмотрами устойчивости", "",
          f"Состояние: круги 1–{do}. N = попыток {pop}; N = открытий {otk}; {razlozh}"
          "(`PROSMOTRY.csv`: без каждой бумаги, сдвиги, бутстрап" + (", корреляция пары" if para else "") + " на 2022–03.02.2026; строки `pereschet_stavki` в N не входят — "
          f"те же варианты, другая ставка; правило — К-034, толкование п. 4). V дневных Шарпов — из `OTCHET_{do}.md` (общая для всех N). "
          + ("" if D.posle else "Прежнее N = 44 и N = 728 — блок 7а. ")
          + f"{D.isp_nazv.capitalize()}, с дивидендами; DSR — доля 0…1; PSR — против нуля.", "",
          (f"Дневной Шарп основного ряда — из `{D.imya_vor(suffiks='_momenty')}.csv` (файл на основном ряде, вариант открыт после смены ряда); прежнего ряда — он × "
           "(Шарп таблицы на прежнем ряде / на основном); γ₃, γ₄ и число дней — из файла моментов." if D.posle else
           "Дневной Шарп основного ряда = дневной Шарп из `VOROTA_I06_momenty.csv` × (Шарп таблицы на основном ряде / на прежнем); γ₃, γ₄ и число дней — из файла "
           "моментов (прежний ряд; моментов основного ряда нет, открытый период заново не читался)."), ""]
    rows = []
    for srez, nazv in (("osnovnoj", "2022–03.02.2026"), ("2022_2025", "2022–2025")):
        st = [f"{nazv:<18}{'SR дн.':>8}{'PSR':>7}{'N=' + str(pop):>8}{'N=' + str(otk):>7}{'N=' + str(n3):>7}"]
        for ryad, rn in (("osnovnoj", "осн."), ("prezhnij", "прежн.")):
            for s in ("S1", "S2"):
                m = mo[(mo["srez"] == srez) & (mo["ispolnenie"] == D.isp) & (mo["strategiya"] == s) & (mo["opredelenie"] == "s_dividendami")].iloc[0]
                tab = float(D.stroka(srez, D.isp, ryad=ryad)[f"{s}_sharpe_izbytochnyj"])
                tab_p = float(D.stroka(srez, D.isp, ryad="prezhnij")[f"{s}_sharpe_izbytochnyj"])
                tab_o = float(D.stroka(srez, D.isp, ryad="osnovnoj")[f"{s}_sharpe_izbytochnyj"])
                sr, t = m["sharpe_dnevnoj"] * tab / (tab_o if D.posle else tab_p), int(m["dnej"])
                psr = dsr.psr(sr, t, m["asimmetriya"], m["ekscess"], 0.0)
                d = [dsr.dsr(sr, t, m["asimmetriya"], m["ekscess"], V, n) for n in ns]
                st.append(f"{rn + ' ' + s:<18}{sr:>8.4f}{psr:>7.3f}" + "".join(f"{x:>{w}.4f}" for x, w in zip(d, (8, 7, 7))))
                rows.append({"srez": srez, "ryad": ryad, "strategiya": s, "sharpe_tablicy": tab, "sr_dnevnoj": sr, "dnej": t, "psr": psr, "V": V,
                             "n_popytok": pop, "n_otkrytij": otk, "n_prosmotrov": chteniya, "n_popravki": n3,
                             "dsr_n_popytok": d[0], "dsr_n_otkrytij": d[1], "dsr_n_popravki": d[2]})
        md += v_kod(st) + [""]
    return md, pd.DataFrame(rows)
