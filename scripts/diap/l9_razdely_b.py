"""L9a: разделы 6–8 отчёта — справочные строки (таблицы 5, 6, 6б), таблица 7, «Где лежит». Все числа — из таблиц."""
from l9_format import ROOT, VHODY, fmt, fmt_kak_est, md_table, ochistit, sha256, stroka

VAR = {"V0": "Напечатанный отбор", "V1": "V1: параметры года выбраны только по годам до этого года",
       "V2": "V2: отбор параметров при комиссии 0,05 %", "V3": "V3: оба условия сразу (V1 и V2)"}
KOLONKI = [("dohodnost_pct", "Доходность, % годовых", 2, True), ("ekspoziciya_pct", "Экспозиция", 2, True),
           ("sdelok_vhodov_v_god", "Сделок в год", 2, False), ("prosadka_pct", "Просадка", 2, True),
           ("dolya_pribylnyh_dnej_pct", "Доля прибыльных (дней в позиции)", 2, True)]
PECH = {"dohodnost_pct": "dohodnost_pct", "ekspoziciya_pct": "ekspoziciya_pct", "sdelok_vhodov_v_god": "sdelok_v_god",
       "prosadka_pct": "prosadka_pct", "dolya_pribylnyh_dnej_pct": "dolya_pribylnyh_dnej_pct"}


def _stroka5(imya, sharpe, row):
    return [imya, sharpe] + [fmt(row[k], nd, pct) for k, _, nd, pct in KOLONKI]


def tablica5(dannye, strat, period, nomer, podpis, n):
    """Справочные строки рядом с напечатанным: один Шарп в строке, подпись базы — в названии строки."""
    sv = dannye["l7_svod"]
    pech = {k: stroka(dannye["l6_svod"], period=period, strategiya=strat, pokazatel=p)["napechatano"]
            for k, p in PECH.items()}
    pech_sh = stroka(dannye["l6_svod"], period=period, strategiya=strat,
                     pokazatel="sharpe_skhema_pechati")["napechatano"]
    st = [["Напечатано в диссертации", fmt_kak_est(pech_sh)] +
          [fmt_kak_est(pech[k], pct) for k, _, _, pct in KOLONKI]]
    for v in ("V0", "V1", "V2", "V3"):
        r = stroka(sv, variant=v, strategiya=strat, period=period)
        st.append(_stroka5(f"{VAR[v]}; по схеме печати", fmt(r["sharpe_pechat"], 3), r))
        st.append(_stroka5(f"{VAR[v]}; равные веса по всем {n} бумагам", fmt(r["sharpe_ew"], 3), r))
    return [f"### Таблица {nomer}. {podpis}", "", *md_table(["Строка", "Шарп"] + [t for _, t, _, _ in KOLONKI], st), ""]


def _bez(sp, strat, period, skhema, bumaga):
    return stroka(sp, tip="bez_bumagi", period=period, strategiya=strat, skhema=skhema, isklyucheno=bumaga)


def tablica6(dannye, strat, nomer, podpis, periody, n):
    """Шарп без каждой бумаги по очереди: S5 — две базы, S6 — только равные веса (схемы печати в таблицах нет)."""
    sp = dannye["l6_spravochnye"]
    skhemy = [("ravnye_vesa_stage5", "равные веса", "ravnye_17")]
    if strat == "S5":
        skhemy.append(("pechat_W2_InvVol", "схема печати", "baza_skhema_pechati"))
    zag = ["Исключённая бумага"]
    for _, pn in periody:
        for _, nm, _ in skhemy:
            zag += [f"{pn}: {nm}, Шарп", f"{pn}: {nm}, изменение"]
    baza = [f"Без исключений (все {n} бумаг)"]
    for p, _ in periody:
        for sk, _, tip in skhemy:
            baza += [fmt(stroka(sp, tip=tip, period=p, strategiya=strat, skhema=sk)["sharpe_stavka"], 3), "—"]
    tick = [r["isklyucheno"] for r in sp if r["tip"] == "bez_bumagi" and r["period"] == periody[0][0]
            and r["strategiya"] == strat and r["skhema"] == skhemy[0][0]]
    st = [baza]
    for b in tick:
        row = [b]
        for p, _ in periody:
            for sk, _, _ in skhemy:
                r = _bez(sp, strat, p, sk, b)
                row += [fmt(r["sharpe_stavka"], 3), fmt(r["delta"], 3, False, True)]
        st.append(row)
    out = [f"### Таблица {nomer}. {podpis}", "", *md_table(zag, st)]
    if strat == "S6":
        out += ["", "- нет данных: Шарп схемы печати S6 без каждой бумаги (в таблицах только равные веса)."]
    return out + [""]


def tablica7(dannye):
    """Таблица 7: Шарп по годам по вариантам отбора; сколько пар (бумага, год) сменили параметры."""
    pg = dannye["l7_po_godam"]
    gody = sorted({r["god"] for r in pg})
    zag = ["Стратегия", "Вариант отбора"] + [g + (" (хвост)" if g == gody[-1] else "") for g in gody]
    st = []
    for s in ("S5", "S6"):
        for v in ("V0", "V1", "V2", "V3"):
            st.append([s, VAR[v]] + [fmt(stroka(pg, variant=v, strategiya=s, god=g)["sharpe_ew"], 3) for g in gody])
    prim = sorted({r["primechanie"] for r in pg if r["primechanie"]})
    out = ["### Таблица 7. Шарп при равных весах по годам, по вариантам отбора", "", *md_table(zag, st), ""]
    out += [f"- Примечание к последнему столбцу: {ochistit(p)}." for p in prim]
    return out + ["", *_smeny(dannye, "nabor_otlichaetsya", "Таблица 7б. Сколько пар (бумага, год) сменили набор параметров "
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


def gde_lezhit(papka):
    """Раздел 8: пути, команды пересборки, SHA-256 входных таблиц."""
    out = ["## 8. Где лежит", "", "Отчёт: `docs/plany/diap/OTCHET_A.md`. Таблицы: `docs/plany/diap/tables/`.", "",
           "Команды (из корня рабочей копии):",
           "- таблицы подхода A, период 1 и 2: `python3 scripts/diap/l6_a_tablicy.py` (сверка — с `--check`);",
           "- справочные варианты отбора: `python3 scripts/diap/l7_otbory.py --vyhod docs/plany/diap/vyhod/l7`;",
           "- этот отчёт: `python3 scripts/diap/l9_otchet.py` (сверка файла с таблицами — с `--check`).", "",
           "SHA-256 входных таблиц:", ""]
    for imya in VHODY:
        f = papka / f"{imya}.csv"
        try:
            put = f.relative_to(ROOT)
        except ValueError:
            put = f
        out.append(f"- `{put}` — {sha256(f)}")
    return out + [""]

