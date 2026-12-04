"""L9: раздел «Главное» (в начале отчёта) и раздел «Что править в тексте диссертации». Каждое число — из таблиц."""
from l9_format import (Otkaz, data_slovami, fmt, fmt_kak_est, fmt_stavka, md_table, period_iz_svoda, stroka,
                       znakov_v_pechati)
from l9_razdely_a import DA, NAZV, ZAG_OPR, dopusk, imya_pokazatelya, kak_schitaetsya

ZNAKOV = {0: "целого числа", 1: "одного знака", 2: "двух знаков", 3: "трёх знаков"}
KOLICHESTVO = {1: "один", 2: "два", 3: "три"}


def konec(dannye, period):
    """Последняя дата периода словами — из диапазона в l7_svod."""
    r = stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period=period)
    return data_slovami(r["diapazon"].split("..")[1])


def dobavleno_dnej(dannye):
    """Число торговых дней, добавленных периодом 2 к периоду 1."""
    d = [int(stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period=p)["dnej"]) for p in ("P1", "P2")]
    return d[1] - d[0]


def _svod(dannye, period, strat, pokazatel):
    return stroka(dannye["l6_svod"], period=period, strategiya=strat, pokazatel=pokazatel)


def punkt_dopusk(dannye):
    """Пункт 1: сколько показателей периода 1 в пределах ±5 % и какие вне допуска."""
    rows = [r for r in dannye["l6_svod"] if r["period"] == "P1"]
    v = sum(r["v_predelah_5pct"] == "да" for r in rows)
    vne = [r for r in rows if r["v_predelah_5pct"] != "да"]
    t = (f"Период печати ({period_iz_svoda(dannye, 'P1')}): в пределах ±5 % от напечатанного {v} из {len(rows)} показателей. ")
    if not vne:
        return t + "Вне допуска — ни одного."
    t += f"Вне допуска {KOLICHESTVO.get(len(vne), len(vne))}"
    for r in vne:
        _, nd, pct = NAZV[r["pokazatel"]]
        t += (f" — {imya_pokazatelya(r)}: расчётное {fmt(r['vosproizvedeno'], nd, pct)}, напечатано "
              f"{fmt_kak_est(r['napechatano'], pct)}, допуск {dopusk(r, pct)}.")
        if r["sovpadaet_pri_okruglenii"] == "да":
            t += (f" Напечатанное {fmt_kak_est(r['napechatano'], pct)} — это {fmt(r['vosproizvedeno'], 3, pct)}, "
                  f"округлённое до {ZNAKOV[znakov_v_pechati(r['napechatano'])]}.")
    return t + " Определений под напечатанное не подбирали."


def punkt_risunok(dannye, n):
    fs = dannye["l6_fig41_sverka"]
    ok = sum(r["sovpadaet"] == "да" for r in fs)
    return ("Сделки в год и доля прибыльных в скрипте рисунка вписаны числами вручную; они равны округлённым средним "
            f"по {n} бумагам из файла показателей по бумагам ({ok} значений из {len(fs)}; в эти значения входят и "
            "доходность, экспозиция, просадка).")


def punkt_otbor(dannye):
    def sh(v, s):
        return fmt(stroka(dannye["l7_svod"], variant=v, strategiya=s, period="P1")["sharpe_ew"], 3)

    return ("Справочно: если параметры года выбирать только по данным до этого года, Шарп при равных весах за 2022–2025 — "
            f"{sh('V1', 'S5')} у S5 и {sh('V1', 'S6')} у S6 против {sh('V0', 'S5')} и {sh('V0', 'S6')} при напечатанном "
            "отборе. В напечатанном отборе окно выбора параметров года включает сам этот год.")


def nulevye_gody(dannye):
    """Годы S5 (кроме хвоста), в которых ни одна бумага с весом не торгует: [(год, бумаг с весом, Шарп схемы)]."""
    g = [r for r in dannye["l6_po_godam"] if r["strategiya"] == "S5"]
    hvost = max(r["god"] for r in g)
    return [(r["god"], r["bumag_s_vesom"], r["sharpe_skhema_pechati"]) for r in g
            if r["god"] != hvost and r["bumag_s_vesom_torguyut"] == "0"]


def punkt_shema(dannye, n):
    s5 = _svod(dannye, "P1", "S5", "sharpe_skhema_pechati")
    t = (f"Напечатанный Шарп S5 ({fmt_kak_est(s5['napechatano'])}; воспроизведено {fmt(s5['vosproizvedeno'], 3)}) получен "
         "по схеме весов, обратных волатильности. Она отдаёт почти весь вес бумагам, которые в прошлые годы не торговали")
    nul = nulevye_gody(dannye)
    if nul:
        t += ": " + ", ".join(f"в {g} году из {b} бумаг с весом не торгует ни одна (Шарп года {fmt(sh, 3)} по построению)"
                              for g, b, sh in nul)
    eq = stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period="P1")["sharpe_ew"]
    return t + f". При равных весах по всем {n} бумагам Шарп S5 — {fmt(eq, 3)}."


def punkt_stavka(dannye):
    st = dannye["l6_stavka"]
    pech = [r for r in st if r["istochnik"].startswith("ряд печати")]
    hv = [r for r in st if not r["istochnik"].startswith("ряд печати")]
    if not pech or not hv:
        raise Otkaz("l6_stavka: нужны отрезки ряда печати и хвоста")
    return (f"Ставка: за 2022–2025 взят ряд, по которому считалась диссертация (в нём {fmt_stavka(pech[-1]['stavka_pct_godovyh'])} "
            f"держится до конца 2025 года); за хвост ({data_slovami(hv[0]['data_nachala'])} — {data_slovami(hv[-1]['data_konca'])}) — "
            f"{fmt_stavka(hv[-1]['stavka_pct_godovyh'])} по датам вступления в силу. Исходного файла ставки и файла владельца "
            "в ветке трендовых стратегий пока нет; пересчёт с ним — те же команды с ключом ставки (раздел 11).")


def punkt_period(dannye):
    return (f"Период до {konec(dannye, 'P2')} сравнивается с числами, напечатанными для 2022–2025; расхождения там — от "
            f"{dobavleno_dnej(dannye)} добавленных дней, причины по каждому показателю — под таблицей 2.")


def glavnoe(dannye, n):
    """Раздел 0: шесть пунктов."""
    pt = [punkt_dopusk(dannye), punkt_risunok(dannye, n), punkt_otbor(dannye), punkt_shema(dannye, n),
          punkt_stavka(dannye), punkt_period(dannye)]
    return ["## 0. Главное", "", *[f"- {p}" for p in pt], ""]


# ---------- что править в тексте диссертации ----------
SDELKI = [("vhody_iz_nulya", "n_dnej/252", "srednee_po_17"), ("vhody_iz_nulya", "n_dnej/252", "srednee_po_bumagam_s_poziciyami"),
          ("otrezki_odnogo_znaka", "n_dnej/252", "srednee_po_17"), ("vhody_iz_nulya", "4_kalendarnyh_goda", "srednee_po_17")]
DOLYA = [("dni_s_poziciej", "", "srednee_po_17"), ("dni_s_poziciej", "", "srednee_po_bumagam_s_poziciyami"),
         ("sdelki", "", "srednee_po_17")]


def _opr(dannye, pokazatel, osnova, delitel, usrednenie):
    return stroka(dannye["l6_opredeleniya"], pokazatel=pokazatel, osnova=osnova, delitel=delitel, usrednenie=usrednenie)


def tablica_opredelenij(dannye):
    """Короткая таблица: определение генератора печати и соседние, для сделок в год и доли прибыльных."""
    st = []
    for pok, nabor in (("sdelok_v_god", SDELKI), ("dolya_pribylnyh", DOLYA)):
        for osn, delit, usr in nabor:
            r = _opr(dannye, pok, osn, delit, usr)
            nap = f"{fmt_kak_est(r['napechatano_S5'])} / {fmt_kak_est(r['napechatano_S6'])}"
            st.append([("Сделок в год" if pok == "sdelok_v_god" else "Доля прибыльных, %"), kak_schitaetsya(r),
                       fmt(r["S5"], 2), fmt(r["S6"], 2), nap,
                       f"{DA[r['daet_napechatannoe_S5']]} / {DA[r['daet_napechatannoe_S6']]}",
                       DA[r["stoit_v_per_ticker_stats"]]])
    return md_table(ZAG_OPR, st)


def pravki_teksta(dannye, n):
    """Раздел 3: что править в тексте диссертации."""
    s5 = _svod(dannye, "P1", "S5", "sdelok_v_god")
    s6 = _svod(dannye, "P1", "S6", "sdelok_v_god")
    svod5 = stroka(dannye["l7_svod"], variant="V0", strategiya="S5", period="P1")
    bez = int(svod5["bumag_bez_pozicij"])
    dolya = _opr(dannye, "dolya_pribylnyh", "dni_s_poziciej", "", "srednee_po_bumagam_s_poziciyami")
    sh5 = _svod(dannye, "P1", "S5", "sharpe_skhema_pechati")
    out = ["## 3. Что править в тексте диссертации", "",
           f"- Сделок в год, S5: печатать {fmt(s5['vosproizvedeno'], 2)} вместо {fmt_kak_est(s5['napechatano'])}: "
           f"расчётное {fmt(s5['vosproizvedeno'], 3)} вне допуска ±5 % от напечатанного ({dopusk(s5, False)}). "
           f"S6: расчётное {fmt(s6['vosproizvedeno'], 2)}, напечатано {fmt_kak_est(s6['napechatano'])} — при округлении совпадает.",
           f"- Доля прибыльных — это доля прибыльных дней в позиции (не сделок), среднее по {n} бумагам; у S5 {bez} бумаги "
           f"без позиций входят нулями; по {n - bez} бумагам с позициями — {fmt(dolya['S5'], 2, True)}.",
           f"- Период таблиц — по {konec(dannye, 'P1')}, а не по {konec(dannye, 'P2')}.",
           f"- Шарп S5 {fmt_kak_est(sh5['napechatano'])} напечатан по схеме весов, обратных волатильности, а не при равных весах "
           f"(при равных весах {fmt(stroka(dannye['l7_svod'], variant='V0', strategiya='S5', period='P1')['sharpe_ew'], 3)}).",
           "", "Определение, по которому считал генератор печати, и соседние (все определения — в приложении, таблица П1):", ""]
    return out + tablica_opredelenij(dannye) + [""]
