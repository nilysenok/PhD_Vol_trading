"""K31 (К-032 п. 2): пакет по открытому варианту — доступ к готовым csv и разделы 1–4 (показатели, четыре сочетания, годы и 2026, бумаги).
Ничего не считается заново и цены не читаются: числа берутся из строк `KRUG_N*.csv`, `VOROTA_<id>*.csv`. Каждый раздел — (строки markdown, {имя csv: таблица}).
Строка внутри блока кода не шире 60 знаков (`blokom` из `otchet_tablica`: длиннее — ошибка)."""
import json
from pathlib import Path

import pandas as pd

from . import paket_stavka as ps
from .mera import CELI
from .otchet_tablica import POKAZATELI, blokom, chislo as ch

ZAKR, SLED = "zakrytie_t", "otkrytie_t1"
PERIODY = (("razrabotka", "разраб.", "разработка 27.03.2015–30.12.2021"), ("osnovnoj", "осн.", "2022–03.02.2026"), ("2022_2025", "22-25", "2022–2025"))
SOCHETANIYA = ((False, ZAKR, "див. закр."), (False, SLED, "див. след."), (True, ZAKR, "без див. закр."), (True, SLED, "без див. след."))


def vnutridnevnoj(kat, vid):
    """K40: внутридневной вариант (бары сигнала не дневные и не недельные) — основное исполнение «следующий бар»; дневной и сборка — «закрытие t» (как карточка)."""
    p = Path(kat) / "varianty" / f"{vid}.json"
    j = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return j.get("S1", {}).get("tf_signala", "1d") not in ("1d", "1w")


def predmet(kat, vid):
    """K43: предмет пакета — «S1» или «S2». Внутридневной вариант, у которого S1 (и `den`) совпадает с S1 более РАННЕГО открытого варианта (`SVOD_OTKRYTIJ.csv`, поле `vremya`),
    ничего нового в S1 не приносит: предмет — S2 (так у варианта с S2-двойником: S1 тождественна S1 открытого ранее). Остальные — S1. Признак по содержимому JSON, не по имени."""
    kat = Path(kat)
    p0 = kat / "varianty" / f"{vid}.json"
    j = json.loads(p0.read_text(encoding="utf-8")) if p0.exists() else {}
    if j.get("S1", {}).get("tf_signala", "1d") in ("1d", "1w") or not (kat / "SVOD_OTKRYTIJ.csv").exists():
        return "S1"
    so = pd.read_csv(kat / "SVOD_OTKRYTIJ.csv")
    if "vremya" not in so.columns:
        return "S1"
    vremya = so.loc[so["variant"] == vid, "vremya"]
    if vremya.empty:
        raise ValueError(f"вариант {vid} не открыт: нет строки в SVOD_OTKRYTIJ.csv")
    for r in so[so["vremya"] < vremya.iloc[0]].itertuples():
        p = kat / "varianty" / f"{r.variant}.json"
        k = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if k.get("S1") == j["S1"] and k.get("den") == j.get("den"):
            return "S2"
    return "S1"


class Dannye:
    """Готовые csv каталога `pravila/` по одному открытому варианту (круг разработки — из `SVOD_OTKRYTIJ.csv`)."""

    def __init__(self, kat, vid):
        self.kat, self.vid, self._k, self._ryady = Path(kat), vid, {}, None
        so = self.csv("SVOD_OTKRYTIJ")
        r = so[so["variant"] == vid]
        if r.empty:
            raise ValueError(f"вариант {vid} не открыт: нет строки в SVOD_OTKRYTIJ.csv")
        self.otkr = r.iloc[0]
        self.krug = int(self.otkr["krug_razrabotki"])
        self.isp = SLED if vnutridnevnoj(self.kat, vid) else ZAKR
        self.isp_nazv = "следующий бар" if self.isp == SLED else "закрытие t"
        self._predmet = None

    @property
    def predmet(self):
        """K43: «S1» или «S2» (`predmet`); считается при первом обращении."""
        if self._predmet is None:
            self._predmet = predmet(self.kat, self.vid)
        return self._predmet

    @property
    def posle(self):
        """K40: открыт после смены ряда ставки — основные столбцы файлов ворот уже на основном ряде (по `VOROTA_STAVKA.csv`; читается при первом обращении)."""
        return ps.posle_smeny(self.ryady, self.vid)

    def csv(self, imya):
        if imya not in self._k:
            p = self.kat / f"{imya}.csv"
            if not p.exists():
                raise FileNotFoundError(f"нет {p.name} в {self.kat}")
            self._k[imya] = pd.read_csv(p)
        return self._k[imya]

    def imya_razr(self, bezdiv=False, suffiks=""):
        return f"KRUG_{self.krug}{'_bezdiv' if bezdiv else ''}{suffiks}"

    def imya_vor(self, bezdiv=False, suffiks=""):
        return f"VOROTA_{self.vid}{'_bezdiv' if bezdiv else ''}{suffiks}"

    @property
    def ryady(self):
        if self._ryady is None:
            self._ryady = ps.Ryady(self.kat)
        return self._ryady

    def stroka(self, period, ispolnenie, bezdiv=False, ryad="osnovnoj"):
        """Строка периода «разработка / осн. / 22-25» (одна и только одна, иначе ошибка). На воротах Шарп, мера и планка — на основном ряде ставки
        (`VOROTA_STAVKA.csv`) либо при `ryad="prezhnij"` на прежнем; остальные числа от ставки не зависят и берутся из `VOROTA_<id>.csv`
        (`ryad=None` — строка файла как есть, для чисел вне ставки). На разработке ряд один."""
        if period == "razrabotka":
            t, imya = self.csv(self.imya_razr(bezdiv)), self.imya_razr(bezdiv)
            x = t[(t["variant"] == self.vid) & (t["ispolnenie"] == ispolnenie)]
        else:
            t, imya = self.csv(self.imya_vor(bezdiv)), self.imya_vor(bezdiv)
            x = t[(t["ispolnenie"] == ispolnenie) & (t["srez"] == period)]
        if len(x) != 1:
            raise ValueError(f"{imya}.csv: для {period} / {ispolnenie} найдено строк {len(x)}, нужна одна")
        r = x.iloc[0].copy()
        if period in ps.PODMENA and ryad is not None and self.posle:      # K40: основной ряд — основные столбцы, прежний — столбцы `…_prezhnyaya_stavka`
            for k in ps.KLYUCHI if ryad == "prezhnij" else ():
                r[k] = r[k + ps.SUFFIKS]
        elif period in ps.PODMENA and ryad is not None:
            s = self.ryady.stroka(self.vid, ps.opredelenie(bezdiv), ispolnenie, period)
            for k in ps.KLYUCHI:
                r[k] = s[k + (ps.SUFFIKS if ryad == "prezhnij" else "")]
        return r

    def sharpe_goda(self, god, ispolnenie, strategiya, bezdiv=False, ryad="osnovnoj"):
        """Шарп года ворот 2022–2025 на выбранном ряде ставки (`VOROTA_STAVKA.csv`). Открытые после смены ряда: годы только на основном ряде (`VOROTA_<id>_gody.csv`)."""
        if self.posle:
            if ryad == "prezhnij":
                raise ValueError(f"{self.vid}: Шарп года на прежнем ряде ставки не считался (открыт после смены ряда)")
            g = self.csv(self.imya_vor(bezdiv, "_gody"))
            return float(g[(g["variant"] == self.vid) & (g["ispolnenie"] == ispolnenie) & (g["strategiya"] == strategiya) & (g["god"] == god)]["sharpe_izbytochnyj"].iloc[0])
        s = self.ryady.stroka(self.vid, ps.opredelenie(bezdiv), ispolnenie, god)
        return float(s[f"{strategiya}_sharpe_izbytochnyj" + (ps.SUFFIKS if ryad == "prezhnij" else "")])

    def tikery(self, period, bezdiv=False):
        """Таблица бумаг: разработка — `KRUG_N_tikery`, осн. — `VOROTA_<id>_tikery`."""
        if period == "razrabotka":
            t = self.csv(self.imya_razr(bezdiv, "_tikery"))
            return t[t["variant"] == self.vid]
        t = self.csv(self.imya_vor(bezdiv, "_tikery"))
        return t[t["srez"] == period]


def shapka(period, opredelenie, ispolnenie, istochnik):
    return f"*Период: {period}. Определение: {opredelenie}. Исполнение: {ispolnenie}. Источник: {istochnik}.*"


def v_kod(stroki):
    return blokom(stroki)


def razdel1(D):
    """Шесть показателей S1 и S2 на трёх периодах, мера, планка и цели К-017 (закрытие t, с дивидендами)."""
    md = ["## 1. Шесть показателей S1 и S2, мера и планка", "",
          shapka("разработка 27.03.2015–30.12.2021 / осн. 2022–03.02.2026 / 22-25 = 2022–2025", "с дивидендами", D.isp_nazv,
                 f"`{D.imya_razr()}.csv`, `{D.imya_vor()}.csv`"), ""]
    sr = [D.stroka(p, D.isp) for p, _, _ in PERIODY]
    pr = [D.stroka(p, D.isp, ryad="prezhnij") for p, _, _ in PERIODY[1:]]
    rows = []
    for s in ("S1", "S2"):
        st = [f"{s:<19}{'цель':>7}{'разраб.':>8}{'осн.':>8}{'22-25':>8}"]
        for k, nazv, d in POKAZATELI:
            cel = CELI[s].get(k)
            v = [r.get(f"{s}_{k}") for r in sr]
            st.append(f"{nazv:<19}{ch(cel, d, 7)}" + "".join(ch(x, d, 8) for x in v))
            rows.append({"strategiya": s, "pokazatel": k, "cel": cel, "razrabotka": v[0], "osnovnoj": v[1], "p2022_2025": v[2],
                         "osnovnoj_prezh": pr[0].get(f"{s}_{k}"), "p2022_2025_prezh": pr[1].get(f"{s}_{k}")})
        md += v_kod(st) + [""]
    st = [f"{'выборка':<26}{'разраб.':>8}{'осн.':>8}{'22-25':>8}", f"{'мера, %':<26}" + "".join(ch(r["mera"], 1, 8) for r in sr),
          f"{'планка':<26}" + "".join(str(int(r["planka"])).rjust(8) for r in sr)]
    for k in ("mera", "planka"):
        rows.append({"strategiya": "S1+S2", "pokazatel": k, "cel": None, "razrabotka": sr[0][k], "osnovnoj": sr[1][k], "p2022_2025": sr[2][k],
                     "osnovnoj_prezh": pr[0][k], "p2022_2025_prezh": pr[1][k]})
    sp = [f"{'':<20}{'осн.':>8}{'прежн.':>8}{'22-25':>8}{'прежн.':>8}"]
    for nazv, f, d in (("Шарп S1", "S1_sharpe_izbytochnyj", 3), ("Шарп S2", "S2_sharpe_izbytochnyj", 3), ("мера, %", "mera", 1), ("планка", "planka", 0)):
        sp.append(f"{nazv:<20}" + "".join(ch(r[f], d, 8) for r in (sr[1], pr[0], sr[2], pr[1])))
    istochnik_prezh = (f"столбцы `…_prezhnyaya_stavka` файла `{D.imya_vor()}.csv`; вариант открыт после смены ряда, его основные столбцы — основной ряд"
                       if D.posle else "`VOROTA_STAVKA.csv`; прежние значения совпадают с `VOROTA_I06.csv`")
    md += v_kod(st) + ["", "Шарп, мера и планка на двух рядах ставки: «осн.» и «22-25» — основной ряд (ключевая ставка по датам вступления), «прежн.» — прежний ряд "
                       f"({istochnik_prezh}). Доходность, просадка, доля прибыльных дней, экспозиция и сделки "
                       "от ставки не зависят (мера в этой таблице определяется доходностью и не изменилась) и на двух рядах равны; в csv прежние числа — столбцы `…_prezh`. "
                       "На разработке ряд ставки один и тот же (побитно), столбца «прежн.» там нет.", ""] + v_kod(sp) + ["",
        "Цели К-017 — `mera.CELI` (К-032: Шарп 2,00 / 1,98; доходность 4,3 / 4,4 %; просадка 6,0 / 4,8 % — модуль, как в файлах; прибыльных дней 57,1 / 58,8 %); у экспозиции и сделок в год цели в мере нет.",
        "Мера — наибольшее из восьми отставаний от цели (Шарп, доходность, просадка, доля прибыльных; S1 и S2), %. Планка: 0 — нет; 1 — Шарп обеих > 0,5; 2 — Шарп обеих > 1,0; 3–6 — по мере ≤ 20 / 10 / 5 % / все не хуже цели.", ""]
    return md, {"PAKET_I06_1_pokazateli": pd.DataFrame(rows)}


def razdel2(D):
    """Четыре сочетания (дивиденды × исполнение): Шарп, доходность, просадка S1 и S2 на трёх периодах."""
    md = ["## 2. Четыре сочетания: дивиденды и исполнение", "",
          "Определения: с дивидендами и без (двойник `_bezdiv`); исполнение: закрытие t (зак.) и открытие следующего бара (след.). "
          f"Источники: `{D.imya_razr()}.csv`, `{D.imya_razr(True)}.csv`, `{D.imya_vor()}.csv`, `{D.imya_vor(True)}.csv`.", ""]
    rows = []
    for p, korotko, polno in PERIODY:
        st = [f"{korotko:<14}{'S1':>21}{'S2':>21}", f"{'сочетание':<14}" + f"{'Шарп':>7}{'Дох,%':>7}{'Прос,%':>7}" * 2]
        for bezdiv, isp, nazv in SOCHETANIYA:
            r = D.stroka(p, isp, bezdiv)
            line = f"{nazv:<14}"
            rp = D.stroka(p, isp, bezdiv, "prezhnij") if p != "razrabotka" else None
            for s in ("S1", "S2"):
                v = [r[f"{s}_{k}"] for k in ("sharpe_izbytochnyj", "dohodnost_pct", "prosadka_pct")]
                line += "".join(ch(x, 2, 7) for x in v)
                rows.append({"period": p, "dividendy": "bez" if bezdiv else "s", "ispolnenie": isp, "strategiya": s,
                             "sharpe": v[0], "dohodnost_pct": v[1], "prosadka_pct": v[2],
                             "sharpe_prezh": None if rp is None else rp[f"{s}_sharpe_izbytochnyj"]})
            st.append(line)
        md += [f"Период {polno}:"] + v_kod(st) + [""]
    df = pd.DataFrame(rows)
    sp = [f"{'Шарп, прежний ряд':<18}{'осн.S1':>7}{'осн.S2':>7}{'22-25 S1':>9}{'22-25 S2':>9}"]
    for bezdiv, isp, nazv in SOCHETANIYA:
        v = [df[(df["period"] == p) & (df["dividendy"] == ("bez" if bezdiv else "s")) & (df["ispolnenie"] == isp) & (df["strategiya"] == s)]["sharpe_prezh"].iloc[0]
             for p in ("osnovnoj", "2022_2025") for s in ("S1", "S2")]
        sp.append(f"{nazv:<18}" + "".join(ch(x, 3, w) for x, w in zip(v, (7, 7, 9, 9))))
    md += ["Шарп выше — на основном ряде ставки; на прежнем ряде (`VOROTA_STAVKA.csv`; доходность и просадка от ряда не зависят; на разработке ряд один, "
           "столбец `sharpe_prezh` пуст):"] + v_kod(sp) + [""]
    return md, {"PAKET_I06_2_sochetaniya": df}


def _gody(D, bezdiv, ryad="osnovnoj"):
    """Шарп по годам: разработка — `KRUG_N_gody`, 2022–2026 — `VOROTA_<id>_gody`; годы 2022–2025 — на выбранном ряде ставки (`VOROTA_STAVKA.csv`;
    2026 — отрезок без сделок, 0 на обоих рядах). {(год, ispolnenie, strategiya): Шарп}."""
    razr, vor = D.csv(D.imya_razr(bezdiv, "_gody")), D.csv(D.imya_vor(bezdiv, "_gody"))
    razr = razr[razr["variant"] == D.vid]
    t = pd.concat([razr, vor[vor["variant"] == D.vid]])
    return {(int(r.god), r.ispolnenie, r.strategiya):
            D.sharpe_goda(int(r.god), r.ispolnenie, r.strategiya, bezdiv, ryad) if 2022 <= int(r.god) <= 2025 else r.sharpe_izbytochnyj for r in t.itertuples()}


def razdel3(D):
    """Шарп по годам (2015–2021 разработка, 2022–2025) и январь–февраль 2026 отдельной строкой «по нему ничего не выбирается»."""
    md = ["## 3. Шарп по годам", "",
          "Определения: с дивидендами и без. Исполнение: закрытие t (зак.) и следующий бар (след.). "
          f"Источники: `{D.imya_razr(suffiks='_gody')}.csv`, `{D.imya_vor(suffiks='_gody')}.csv` (и `_bezdiv`); Шарп 2022–2025 — на основном ряде ставки, "
          "рядом блок «прежний ряд» (`VOROTA_STAVKA.csv`); 2015–2021 ряд ставки один, прежнего столбца нет. Годовой Шарп года — по дням года.", ""]
    rows = []
    for bezdiv in (False, True):
        g = _gody(D, bezdiv)
        gp = None if D.posle else _gody(D, bezdiv, "prezhnij")          # K40: у открытых после смены ряда годов на прежнем ряде нет
        st = [f"{'без дивидендов' if bezdiv else 'с дивидендами':<14}{'зак.S1':>9}{'зак.S2':>9}{'след.S1':>9}{'след.S2':>9}"]
        sp = [f"{'прежний ряд':<14}{'зак.S1':>9}{'зак.S2':>9}{'след.S1':>9}{'след.S2':>9}"]
        for god in sorted({k[0] for k in g}):
            if god == 2026:
                continue
            v = [g[(god, i, s)] for i in (ZAKR, SLED) for s in ("S1", "S2")]
            st.append(f"{str(god) + (' разр.' if god <= 2021 else ' вор.'):<14}" + "".join(ch(x, 3, 9) for x in v))
            if god >= 2022 and gp is not None:
                sp.append(f"{str(god) + ' вор.':<14}" + "".join(ch(gp[(god, i, s)], 3, 9) for i in (ZAKR, SLED) for s in ("S1", "S2")))
        v = [g[(2026, i, s)] for i in (ZAKR, SLED) for s in ("S1", "S2")]
        st.append(f"{'янв–фев 2026*':<14}" + "".join(ch(x, 3, 9) for x in v))
        for (god, isp, s), x in sorted(g.items()):
            rows.append({"dividendy": "bez" if bezdiv else "s", "god": god, "ispolnenie": isp, "strategiya": s, "sharpe": x,
                         "sharpe_prezh": gp[(god, isp, s)] if god >= 2022 and gp is not None else None,
                         "otsenka": "2026: по нему ничего не выбирается" if god == 2026 else ("разработка" if god <= 2021 else "ворота")})
        md += v_kod(st) + [""] + (v_kod(sp) + [""] if gp is not None else [])
    md += ["`*` **Январь–февраль 2026 (01.01.2026–03.02.2026, 27 торговых дней) — отдельной строкой; по нему ничего не выбирается** (меры и планки у этого отрезка нет).", ""]
    md2, rows2 = _yanvar_fevral(D)
    return md + md2, {"PAKET_I06_3_gody": pd.DataFrame(rows), "PAKET_I06_3_2026": pd.DataFrame(rows2)}


def _yanvar_fevral(D):
    """Что файлы ворот знают о январе–феврале 2026: Шарп, доходность и сделки за отрезок (`VOROTA_<id>.csv`), доходность по бумагам (`_tikery_gody`)."""
    tg = D.csv(D.imya_vor(suffiks="_tikery_gody"))
    tg = tg[tg["god"] == 2026]
    rows, st = [], [f"{'янв–фев 2026':<28}{'S1':>10}{'S2':>10}"]
    nazvaniya = {ZAKR: "зак.", SLED: "след."}
    for isp in (ZAKR, SLED):
        r = D.stroka("2026_01_02", isp)
        sh = D.csv(D.imya_vor(suffiks="_gody"))
        for nazv, f, d in (("Шарп года 2026", None, 2), ("доходность за отр., %", "otrezok_dohodnost_pct_{}", 2), ("сделок за отрезок", "otrezok_sdelok_{}", 0)):
            if f is None:
                v = [float(sh[(sh["ispolnenie"] == isp) & (sh["strategiya"] == s) & (sh["god"] == 2026)]["sharpe_izbytochnyj"].iloc[0]) for s in ("S1", "S2")]
            else:
                v = [r[f.format(s)] for s in ("S1", "S2")]
            st.append(f"{(nazvaniya[isp] + ' ' + nazv):<28}" + "".join(ch(x, d, 10) for x in v))
            rows.append({"ispolnenie": isp, "pokazatel": nazv, "S1": v[0], "S2": v[1]})
        nz = [int((tg[(tg["ispolnenie"] == isp) & (tg["strategiya"] == s)]["dohodnost_pct"] != 0).sum()) for s in ("S1", "S2")]
        n = int(len(tg[(tg["ispolnenie"] == isp) & (tg["strategiya"] == "S1")]))
        st.append(f"{(nazvaniya[isp] + ' бумаг с доходн. не 0'):<28}" + "".join(f"{k}/{n}".rjust(10) for k in nz))
        rows.append({"ispolnenie": isp, "pokazatel": "bumag_s_dohodnostyu_ne_0", "S1": nz[0], "S2": nz[1]})
    dn = int(D.stroka("2026_01_02", ZAKR)["otrezok_dnej"])
    st.append(f"{'дней в отрезке':<28}{dn:>10}")
    rows.append({"ispolnenie": "", "pokazatel": "dnej", "S1": dn, "S2": dn})
    return ["*Источники: `" + D.imya_vor() + ".csv` (строка `2026_01_02`), `" + D.imya_vor(suffiks="_gody") + ".csv`, `" + D.imya_vor(suffiks="_tikery_gody")
            + ".csv`. Определение: с дивидендами. Шарпа за отрезок в `VOROTA` нет: берётся Шарп года 2026 из `_gody`; доходность и сделки — за отрезок; "
            "доходность по бумагам за 2026 — `_tikery_gody`.*", ""] + v_kod(st) + [""], rows


def _tablica_bumag(t, s, isp):
    x = t[(t["strategiya"] == s) & (t["ispolnenie"] == isp)].sort_values("tiker")
    st = [f"{s:<6}{'Дох,%':>8}{'Прос,%':>8}{'Сделок':>8}{'Эксп,%':>8}{'Приб,%':>8}"]
    for r in x.itertuples():
        st.append(f"{r.tiker:<6}{ch(r.dohodnost_pct, 2, 8)}{ch(r.prosadka_pct, 2, 8)}{int(r.sdelok_vsego):>8}{ch(r.ekspoziciya_pct, 2, 8)}{ch(r.pribylnyh_pct, 1, 8)}")
    return st


def razdel4(D):
    """Таблица 17 бумаг: S1 и S2 на 2022–03.02.2026 и на разработке (основное исполнение варианта, с дивидендами; csv — оба исполнения)."""
    drugoe = "закрытие t" if D.isp == SLED else "следующий бар"
    md = ["## 4. Таблица 17 бумаг", "",
          f"Определение: с дивидендами. Исполнение в тексте: {D.isp_nazv} ({drugoe} — в csv). Числа бумаги — как в файле: доходность и просадка бумаги на её собственный "
          "капитал (среднее доходностей по 17 равно доходности портфеля — проверка в разделе 6). Сделок — всего за период; Приб. — доля прибыльных дней, %.", ""]
    csvs = []
    for p, korotko, polno in (PERIODY[1], PERIODY[0]):
        t = D.tikery(p)
        src = D.imya_vor(suffiks="_tikery") if p != "razrabotka" else D.imya_razr(suffiks="_tikery")
        md += [shapka(polno, "с дивидендами", D.isp_nazv, f"`{src}.csv`"), ""]
        for s in ("S1", "S2"):
            md += v_kod(_tablica_bumag(t, s, D.isp)) + [""]
        c = t.copy()
        c.insert(0, "period", p)
        csvs.append(c.drop(columns=[x for x in ("variant", "srez") if x in c.columns]))
    return md, {"PAKET_I06_4_bumagi": pd.concat(csvs, ignore_index=True)}
