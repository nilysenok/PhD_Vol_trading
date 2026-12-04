"""L9: таблицы 4 (Шарп по годам), 5а–5г (справочные строки), 6 и 6б (без каждой бумаги, l9_tablica6), 7, 7б, 7в. Все числа — из таблиц.
Шарп со ставкой — при основном ряду (ключевая ставка по датам вступления) и рядом при ряде диссертации."""
from l9_format import fmt, fmt_kak_est, fmt_stavka, komissiya, md_table, ochistit, stavki, stroka
from l9_tablica6 import tablica6  # noqa: F401  (раздел 7 собирает l9_otchet)

KOMISSIYA_OTBORA = komissiya("COMM_SNIZHENNAYA")  # из кода l7_varianty.py, «0,05»
VAR = {"V0": "Напечатанный отбор", "V1": "Параметры года выбраны только по данным до этого года¹",
       "V2": f"Отбор параметров при комиссии {KOMISSIYA_OTBORA} %", "V3": "Оба условия сразу"}
KRATKO = {"V0": "напечатанный отбор", "V1": "только по данным до года", "V2": f"комиссия отбора {KOMISSIYA_OTBORA} %",
          "V3": "оба условия"}
KOLONKI = [("dohodnost_pct", "Доходность, % годовых", 2, True), ("ekspoziciya_pct", "Экспозиция", 2, True),
           ("sdelok_vhodov_v_god", "Сделок в год", 2, False), ("prosadka_pct", "Просадка", 2, True),
           ("dolya_pribylnyh_dnej_pct", "Доля прибыльных (дней в позиции)", 2, True)]
PECH = {"dohodnost_pct": "dohodnost_pct", "ekspoziciya_pct": "ekspoziciya_pct", "sdelok_vhodov_v_god": "sdelok_v_god",
        "prosadka_pct": "prosadka_pct", "dolya_pribylnyh_dnej_pct": "dolya_pribylnyh_dnej_pct"}


# ---------- таблица 4 ----------
def po_godam(dannye, n):
    """Раздел 5: Шарп по годам, сделки за год, сколько бумаг с весом торгует; хвост 2026 — отдельной строкой."""
    out = ["## 5. Таблица 4. Шарп по годам 2022–2025", "",
           "Годы считаются срезом ряда за весь период (не пересборкой портфеля на строках года). Строка «хвост 2026» — "
           "отдельно, это не годовой показатель. «Дат в выходные» — сколько дат года приходится на субботу и воскресенье; "
           "делитель «дат / 252» считает их торговыми днями. Шарп — при основном ряду ставки (ключевая по датам вступления) и "
           "при ряде диссертации.", ""]
    st, prim = [], []
    hvost = max(r["god"] for r in dannye["l6_po_godam"])
    for r in dannye["l6_po_godam"]:
        god = r["god"] + (" (хвост, не годовой показатель)" if r["god"] == hvost else "")
        st.append([r["strategiya"], god, r["dnej"], fmt(r["sharpe_ravnye_vesa"], 3), fmt(r["sharpe_ravnye_vesa_ryad_dissertacii"], 3),
                   fmt(r["sharpe_skhema_pechati"], 3), fmt(r["sharpe_skhema_pechati_ryad_dissertacii"], 3),
                   fmt(r["sharpe_torgovyj_ravnye_vesa"], 3), fmt(r["sdelok_vhodov_goda"], 0),
                   f"{r['bumag_s_vesom']} / {r['bumag_s_vesom_torguyut']}", r["dat_v_vyhodnye"]])
        prim += _primechanie_goda(r)
    out += md_table(["Стратегия", "Год", "Дней", f"Шарп при равных весах по всем {n} бумагам (ключевая ставка)",
                     "То же (ряд диссертации)", "Шарп по схеме печати (ключевая ставка)", "То же (ряд диссертации)",
                     "Торговый Шарп без ставки (равные веса)", "Сделок за год (входов)",
                     "Бумаг с весом / из них торгуют (схема печати)", "Дат в выходные"], st)
    out += ["", *prim, ""]
    return out + tablica_hvosta(dannye)


def _primechanie_goda(r):
    """Пояснение к строке года: у S5 — кто получил вес и кто торгует; пометка таблицы."""
    out = []
    if r["strategiya"] == "S5":
        t = (f"- S5, {r['god']}: бумаг с весом {r['bumag_s_vesom']} ({r['bumagi_s_vesom']}), из них торгуют "
             f"{r['bumag_s_vesom_torguyut']}" + (f": {r['bumagi_s_vesom_torguyut']}." if r["bumagi_s_vesom_torguyut"] else "."))
        out.append(t)
    if r["pometka"]:
        out.append(f"- {r['strategiya']}, {r['god']}: {ochistit(r['pometka'])}.")
    return out


def tablica_hvosta(dannye):
    """Шарп хвоста 2026: при основном ряду и при ряде диссертации (ставка хвоста и ставка последнего дня периода 1) — из справочных строк."""
    sp = dannye["l6_spravochnye"]
    pech, hv = stavki(dannye)
    a, b = fmt_stavka(hv["stavka_pct_godovyh"]), fmt_stavka(pech["stavka_pct_godovyh"])
    st = []
    for imya, s, sk in (("S5, равные веса", "S5", "ravnye_vesa_W1_EW"), ("S5, схема печати", "S5", "pechat_W2_InvVol"),
                        ("S6, равные веса (= схема печати)", "S6", "ravnye_vesa_W1_EW")):
        x = stroka(sp, tip="hvost_2026_stavka_hvosta", strategiya=s, skhema=sk)
        y = stroka(sp, tip="hvost_2026_stavka_kak_2025", strategiya=s, skhema=sk)
        st.append([imya, fmt(x["sharpe_stavka"], 3), fmt(x["sharpe_stavka_ryad_dissertacii"], 3),
                   fmt(y["sharpe_stavka_ryad_dissertacii"], 3), fmt(y["delta_ryad_dissertacii"], 3, False, True)])
    return ["### Таблица 4б. Шарп хвоста 2026 при двух рядах ставки (только хвост, не годовой показатель)", "",
            *md_table(["Строка", f"Основной ряд (ключевая ставка), хвост {a}", f"Ряд диссертации, ставка хвоста {a}",
                       f"Ряд диссертации, ставка последнего дня периода 1 {b}", "Изменение (ряд диссертации)"], st), ""]


# ---------- таблицы 5а–5г ----------
def _stroka5(imya, sharpe_p, sharpe_e, row):
    return [imya, *sharpe_p, *sharpe_e] + [fmt(row[k], nd, pct) for k, _, nd, pct in KOLONKI]


SNOSKA = ("¹ В окно отбора попадает один бар: доходность последнего дня прошлого года считается по цене закрытия первого дня "
          "года. Это свойство исходного кода, оно есть и в напечатанном отборе (`P4_VERDIKT.md`, п. 1 раздела «Что не сошлось»). "
          "В хвосте 2026 этот вариант совпадает с напечатанным отбором, потому что исходный код для 2026 года и так отбирает по "
          "данным до 1 января 2026.")


def tablica5(dannye, strat, period, nomer, podpis, n):
    """Справочные строки рядом с напечатанным: одна строка на вариант отбора; Шарп — при основном ряду и при ряде диссертации;
    в конце — итог одной строкой из чисел."""
    sv = dannye["l7_svod"]
    pech = {k: stroka(dannye["l6_svod"], period=period, strategiya=strat, pokazatel=p)["napechatano"]
            for k, p in PECH.items()}
    pech_sh = stroka(dannye["l6_svod"], period=period, strategiya=strat, pokazatel="sharpe_skhema_pechati")["napechatano"]
    st = [["Напечатано в диссертации", "—", fmt_kak_est(pech_sh), "—", "—"] + [fmt_kak_est(pech[k], pct) for k, _, _, pct in KOLONKI]]
    ew = {}
    for v in ("V0", "V1", "V2", "V3"):
        r = stroka(sv, variant=v, strategiya=strat, period=period)
        ew[v] = (fmt(r["sharpe_ew"], 3), fmt(r["sharpe_ew_ryad_dissertacii"], 3))
        st.append(_stroka5(VAR[v], (fmt(r["sharpe_pechat"], 3), fmt(r["sharpe_pechat_ryad_dissertacii"], 3)), ew[v], r))
    itog = ("Шарп при равных весах (ключевая ставка; в скобках — ряд диссертации): "
            + "; ".join(f"{KRATKO[v]} — {ew[v][0]} ({ew[v][1]})" for v in ew) + ".")
    return [f"### Таблица {nomer}. {podpis}", "",
            *md_table(["Вариант отбора", "Шарп по схеме печати (ключевая ставка)", "Шарп по схеме печати (ряд диссертации)",
                       f"Шарп при равных весах по всем {n} бумагам (ключевая ставка)", "То же (ряд диссертации)"] +
                      [t for _, t, _, _ in KOLONKI], st), "", itog, ""]


# ---------- таблицы 7, 7б, 7в ----------
def tablica7(dannye):
    """Таблица 7: Шарп по годам по вариантам отбора — ключевая ставка, в скобках ряд диссертации."""
    pg = dannye["l7_po_godam"]
    gody = sorted({r["god"] for r in pg})
    zag = ["Стратегия", "Вариант отбора"] + [g + (" (хвост)" if g == gody[-1] else "") for g in gody]
    st = []
    for s in ("S5", "S6"):
        for v in ("V0", "V1", "V2", "V3"):
            rr = [stroka(pg, variant=v, strategiya=s, god=g) for g in gody]
            st.append([s, VAR[v]] + [f"{fmt(r['sharpe_ew'], 3)} ({fmt(r['sharpe_ew_ryad_dissertacii'], 3)})" for r in rr])
    prim = sorted({r["primechanie"] for r in pg if r["primechanie"]})
    out = ["### Таблица 7. Шарп при равных весах по годам, по вариантам отбора", "",
           "Ключевая ставка по датам вступления в силу (основной ряд); в скобках — ряд ставки диссертации.", "", *md_table(zag, st), ""]
    out += [f"- Примечание к последнему столбцу: {ochistit(p)}." for p in prim]
    return out + [""]


def tablicy_smen(dannye):
    """Приложение: таблицы 7б и 7в."""
    return [*_smeny(dannye, "nabor_otlichaetsya", "Таблица 7б. Сколько пар (бумага, год) сменили набор параметров "
                    "против напечатанного отбора"),
            *_smeny(dannye, "pozicii_otlichayutsya", "Таблица 7в. У скольких пар (бумага, год) отличаются позиции "
                    "против напечатанного отбора")]


def _smeny(dannye, pole, podpis):
    ps = dannye["l7_parametry_sravnenie"]
    gody = [r["god"] for r in ps if r["variant"] == "V1" and r["strategiya"] == "S5"]
    zag = ["Стратегия", "Вариант отбора"] + [g if g != "все" else "Все годы" for g in gody]
    st = [[s, VAR[v]] + [f"{r[pole]} из {r['kluchej']}" for g in gody
                         for r in [stroka(ps, variant=v, strategiya=s, god=g)]]
          for s in ("S5", "S6") for v in ("V1", "V2", "V3")]
    return [f"### {podpis}", "", *md_table(zag, st), ""]
