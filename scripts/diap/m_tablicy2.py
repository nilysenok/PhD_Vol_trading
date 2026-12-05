"""M3: таблицы круга — варианты (с «пустым» вариантом, проверкой 2018–2021 и ссылкой на прежний круг), пары, лучшая пара за
все круги по бумагам, параметры ансамбля полностью. Определения Д-010: вариант без единого входа за период оценки — «пустой»
(pustoj = «да»): показывается, лучшим и «улучшением» не считается. В таблицах нет данных после 30.12.2025."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_obratnye_vol as OV  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402

VALID_KOLONKI = [f"{k}{R.SUFFIKS}" for k in M.POKAZ] + [f"vhodov_vsego{R.SUFFIKS}"]
SHAG_ULUCHSHENIYA = 0.01  # Д-010, уточнение 2: «улучшение» — снижение меры не меньше чем на 0,01


def sharpe_vyshe_nulya(sharpe):
    """«да» — Шарп СТРОГО выше нуля; ровно 0 (пустая стратегия, 17 бумаг без позиций) — «нет»."""
    return "да" if sharpe > 0 else "нет"


def chitat_validaciyu(tabl=T.TABL, tablica=None):
    """Таблица m_validaciya.csv (нет файла — пустая) или готовая tablica (DataFrame, пересборка в памяти); при нескольких строках
    одного хэша берётся последняя (повторная строка — пересчёт при новом ключе входов)."""
    put = Path(tabl) / "m_validaciya.csv"
    if tablica is None and not put.exists():
        return pd.DataFrame(columns=["hash"] + VALID_KOLONKI)
    f = (pd.read_csv(put) if tablica is None else tablica).drop_duplicates("hash", keep="last")
    return f.rename(columns={k: f"{k}{R.SUFFIKS}" for k in M.POKAZ + ["vhodov_vsego"]})  # в таблицах кругов — с суффиксом


def vse_krugi(tabl=T.TABL, tablicy=None):
    """Таблицы вариантов всех кругов (m_krug<N>_varianty.csv) одной таблицей; столбец pustoj есть всегда. tablicy — готовые
    таблицы кругов (DataFrame, как после чтения файла; пересборка в памяти) вместо файлов tabl."""
    kuski = list(tablicy) if tablicy is not None else [pd.read_csv(p) for p in sorted(Path(tabl).glob("m_krug*_varianty.csv"))]
    for f in kuski:
        if "pustoj" not in f.columns:
            f["pustoj"] = ["да" if x == 0 else "нет" for x in f["vhodov_vsego"]]
    return pd.concat(kuski, ignore_index=True) if kuski else pd.DataFrame()


def _luchshaya_proshlyh(krug, tabl, prezhnie=None):
    """{стратегия: наименьшая мера среди непустых вариантов кругов до krug} по таблицам кругов (файлы или prezhnie — DataFrame
    таблиц прежних кругов в памяти)."""
    vse = vse_krugi(tabl) if prezhnie is None else prezhnie
    if not len(vse):
        return {}
    pr = T.nepustye(vse[vse["krug"] < krug])
    return pr.groupby("strategiya")["mera_strategii"].min().to_dict()


def _stroka_reestra(po_hashu, h, krug):
    """Строка реестра варианта: в круге krug, иначе (вариант уже посчитан в другом круге) — последняя; при нескольких — последняя."""
    rows = po_hashu[h]
    return ([r for r in rows if r["krug"] == str(krug)] or rows)[-1]


def _sverit_klyuchi(spisok, po_hashu, krug, valid, klyuchi):
    """Подстановка столбцов 2018–2021: для каждого варианта, чьи показатели берутся из таблицы валидации, ключи входов строки
    реестра и строки валидации должны действовать при текущих входах (m_klyuchi.proverit_podstanovku)."""
    tek, podtv = klyuchi
    for n, s, _, h in spisok:
        if h in valid.index:
            kv = valid.loc[h, "klyuch_vhodov"] if "klyuch_vhodov" in valid.columns else ""
            KL.proverit_podstanovku(h, _stroka_reestra(po_hashu, h, krug).get("klyuch_vhodov") or "",
                                    "" if pd.isna(kv) else str(kv), tek, podtv, f"вариант {n} {s}")


def tablica_variantov(kart, krug, spisok, put_reestr, pk, tabl=T.TABL, kesh=None, validaciya=None, prezhnie=None, klyuchi=None,
                      rf=None):
    """DataFrame m_krug<N>_varianty: по реестру и малым файлам итогов; строка на (номер, стратегия). Вариант, стоящий в реестре в
    другом круге, берётся из той строки (столбец poschitan_v_kruge). Справа — pustoj и показатели 2018–2021 (m_validaciya.csv);
    для круга 2 и далее — ещё uluchshil_bazu_d010, luchshaya_proshlyh, uluchshil_luchshuyu, poschitan_v_kruge; последним —
    poziciya_na_poslednem_bare (толкование 1 записи Д-011; считается из частей позиций при заданном kesh, иначе столбца нет),
    затем sharpe_obratnye_vol и sharpe_obratnye_vol_2018_2021 (M8a, раздел Б; тоже только при заданном kesh; rf — ряд ставки).
    validaciya / prezhnie — таблицы валидации и прежних кругов в памяти (иначе читаются файлы tabl); klyuchi = (текущие ключи,
    подтверждения) — сверка ключей входов при подстановке столбцов 2018–2021 (нет — без сверки)."""
    po_hashu = {}
    for r in K.chitat_reestr(put_reestr):
        if r.get("strategiya"):
            po_hashu.setdefault(r["hash"], []).append(r)
    rows = []
    for n, s, v, h in spisok:
        r = _stroka_reestra(po_hashu, h, krug)
        dop = K.chitat_dop(pk, h, r["krug"])
        rows.append({"krug": krug, "nomer": int(n), "strategiya": s, "gruppa": kart["varianty"][n]["gruppa"],
                     "otlichie": kart["varianty"][n]["otlichie"], "hash": h, "chestnyj": r["chestnyj"],
                     **{k: float(r[f"{s}_{k}"]) for k in M.POKAZ}, **{f"otkl_{k}": float(r[f"otkl_{s}_{k}"]) for k in M.POKAZ},
                     "mera_strategii": float(r["mera"]), "sharpe_vyshe_nulya": sharpe_vyshe_nulya(float(r[f"{s}_sharpe_ew"])),
                     "bumag_bez_pozicij": dop["bumag_bez_pozicij"], "vhodov_vsego": dop["vhodov_vsego"],
                     "poschitan_v_kruge": int(r["krug"])})
    df = pd.DataFrame(rows)
    baza = _mera_bazy(df, po_hashu)
    df["uluchshil_bazu"] = ["да" if m < baza[s] else "нет" for s, m in zip(df["strategiya"], df["mera_strategii"])]
    df["pustoj"] = ["да" if x == 0 else "нет" for x in df["vhodov_vsego"]]
    valid = chitat_validaciyu(tabl, validaciya).set_index("hash")
    if klyuchi is not None:
        _sverit_klyuchi(spisok, po_hashu, krug, valid, klyuchi)
    for k in VALID_KOLONKI:
        df[k] = [valid[k].get(h) if h in valid.index else None for h in df["hash"]]
    if krug >= 2:
        df["uluchshil_bazu_d010"] = ["да" if (p == "нет" and m < baza[s]) else "нет"
                                     for s, m, p in zip(df["strategiya"], df["mera_strategii"], df["pustoj"])]
        pr = _luchshaya_proshlyh(krug, tabl, prezhnie)
        df["luchshaya_proshlyh"] = [pr.get(s) for s in df["strategiya"]]
        df["uluchshil_luchshuyu"] = ["да" if (p == "нет" and s in pr and m <= pr[s] - SHAG_ULUCHSHENIYA + 1e-12) else "нет"
                                     for s, m, p in zip(df["strategiya"], df["mera_strategii"], df["pustoj"])]
        df = df[[c for c in df.columns if c != "poschitan_v_kruge"] + ["poschitan_v_kruge"]]
    krugi_zapisi = list(df["poschitan_v_kruge"])
    if krug < 2:
        df = df.drop(columns="poschitan_v_kruge")
    if kesh is not None:
        chasti = [K.prochitat_chasti(Path(pk).parent / f"krug{k}", h, kesh.tikery)[0] for h, k in zip(df["hash"], krugi_zapisi)]
        df["poziciya_na_poslednem_bare"] = [T.poziciya_na_poslednem_bare(kesh, itog) for itog in chasti]
        # M8a, раздел Б: Шарп схемы печати (S5 — веса, обратные волатильности; S6 — пусто) за 2022–2025 и за 2018–2021 (из валидации)
        rf = M.stavka_klyuchevaya() if rf is None else rf
        df["sharpe_obratnye_vol"] = [OV.test(kesh, itog, rf, s) for itog, s in zip(chasti, df["strategiya"])]
        df["sharpe_obratnye_vol_2018_2021"] = [valid["sharpe_obratnye_vol"].get(h) if h in valid.index and
                                               "sharpe_obratnye_vol" in valid.columns else None for h in df["hash"]]
        # M9a, раздел Б, п. 1 и 3: доля веса на бумаги без сделок до года (S5) и номер более раннего варианта с теми же позициями
        df["obr_vol_ves_bez_sdelok_pct"] = [OV.ves_bez_sdelok(M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant"), s)
                                            for itog, s in zip(chasti, df["strategiya"])]
        df["povtor_rezultata"] = pd.array(_povtory(kesh, df, chasti, put_reestr, Path(pk).parent), dtype="Int64")
    return df


def _povtory(kesh, df, chasti, put_reestr, papka):
    """Для каждой строки df — номер более раннего варианта той же стратегии (по порядку записи реестра: круг, номер) с побайтно теми
    же позициями на периоде оценки; нет — None. Контроль круга 4: № 402 → 202, № 405 → 204, № 408 → 407."""
    import m_pechat as PE
    pech = [p for p in PE.chitat(PE.put_pechati(put_reestr)) if p["strategiya"] and p["nomer"]]
    kesh_hash = {}

    def hash_pech(p):  # хэш позиций варианта записи печати — по частям его круга, читается один раз
        if (p["krug"], p["hash"]) not in kesh_hash:
            itog, _ = K.prochitat_chasti(Path(papka) / f"krug{p['krug']}", p["hash"], kesh.tikery)
            kesh_hash[(p["krug"], p["hash"])] = T.poz_hash_perioda(kesh, itog)
        return kesh_hash[(p["krug"], p["hash"])]

    itog = []
    for (h, s), ch in zip(zip(df["hash"], df["strategiya"]), chasti):
        svoj = T.poz_hash_perioda(kesh, ch)
        sobstvennaya = next((i for i, p in enumerate(pech) if p["hash"] == h and p["strategiya"] == s), len(pech))
        itog.append(next((int(p["nomer"]) for p in pech[:sobstvennaya] if p["strategiya"] == s and hash_pech(p) == svoj), None))
    return itog


def _mera_bazy(df, po_hashu):
    """{стратегия: мера базы B0}: вариант № 1 таблицы, а если его нет (круг 2) — строка реестра B0 (все поля по умолчанию)."""
    if (df["nomer"] == 1).any():
        return df[df["nomer"] == 1].set_index("strategiya")["mera_strategii"].to_dict()
    return {s: float(po_hashu[M.hash_opisaniya(M.normirovat({"strategiya": s}))][-1]["mera"]) for s in set(df["strategiya"])}


def stroki_parametrov(kesh, s, krug, nomer, karta):
    """Параметры ансамбля полностью: строка на (бумага, дата переотбора, место в ансамбле) — номер конфигурации и все поля
    параметров (sig.* / rm.* / ex.*). Только даты переотбора до конца периода печати; период без позиции — строка с пустым местом."""
    rows = []
    for _, t, data, cfgs in karta:
        if pd.Timestamp(data) > O.P1_END:
            continue
        osnova = {"strategiya": s, "krug": krug, "nomer": nomer, "ticker": t, "data_pereotbora": data}
        if not cfgs:
            rows.append({**osnova, "mesto_v_ansamble": "", "nomer_konfiguracii": "", "bez_pozicii": "да"})
        for mesto, c in enumerate(cfgs, 1):
            d = kesh.opisat_konfig(s, c)
            rows.append({**osnova, "mesto_v_ansamble": mesto, "nomer_konfiguracii": int(c), "bez_pozicii": "нет",
                         **{f"{st}.{k}": val for st in ("sig", "rm", "ex") for k, val in d[st].items()}})
    return rows


def _polya_parametrov(rows):
    """Порядок столбцов: служебные, затем поля sig.*, rm.*, ex.* (по алфавиту внутри ступени), последним — роль варианта (M9a);
    пустое — для полей чужой ступени."""
    sluzh = ["strategiya", "krug", "nomer", "ticker", "data_pereotbora", "mesto_v_ansamble", "nomer_konfiguracii", "bez_pozicii"]
    return sluzh + [k for st in ("sig.", "rm.", "ex.") for k in sorted({x for r in rows for x in r if x.startswith(st)})] + ["rol"]


ROL_LUCHSHIJ, ROL_VYBRAN = "luchshij_po_mere", "vybran_po_2018_2021"


def varianty_s_rolyami(vse, val=None):
    """[(стратегия, строка варианта, роль)]: лучший непустой по мере за все круги (luchshij_po_mere) и выбранный по 2018–2021
    (vybran_po_2018_2021; val — таблица валидации, нет — выбранных нет). Один вариант в двух ролях — одна запись с обеими ролями
    через «; » (строки варианта не задваиваются). Порядок: лучшие S5, S6, затем выбранные, не совпавшие с лучшими."""
    import m_vybor as MV
    lu, vyb, itog = T.luchshij_po_strategii(vse), (MV.vybrannye(vse, val) if val is not None and len(val) else {}), []
    for s in ("S5", "S6"):
        r = lu[s]
        rol = ROL_LUCHSHIJ + (f"; {ROL_VYBRAN}" if s in vyb and vyb[s]["hash"] == r["hash"] else "")
        itog.append((s, r, rol))
    return itog + [(s, r, ROL_VYBRAN) for s, r in vyb.items() if r["hash"] != lu[s]["hash"]]


def stroki_luchshej_pary(kesh, rf, papka, vse, val=None):
    """(строки по бумагам, строки параметров) лучшего непустого S5 и S6 за все круги по Д-010 и выбранных по 2018–2021 (столбец
    rol); параметры ансамбля полностью."""
    po_tikeram, parametry = [], []
    for s, r, rol in varianty_s_rolyami(vse, val):
        itog, karta = K.prochitat_chasti(Path(papka) / f"krug{int(r['krug'])}", r["hash"], kesh.tikery)
        po_tikeram += [{**x, "rol": rol} for x in T.stroki_po_tikeram(kesh, rf, int(r["krug"]), s, int(r["nomer"]), itog, karta, polno=True)]
        parametry += [{**x, "rol": rol} for x in stroki_parametrov(kesh, s, int(r["krug"]), int(r["nomer"]), karta)]
    return po_tikeram, parametry


def stroki_do_d010(kesh, rf, papka, vse):
    """Строки m_luchshij_po_tikeram.csv «до Д-010»: лучшие варианты круга 1 по прежнему правилу (пустой вариант мог быть лучшим),
    параметры не полностью (до 3 конфигураций, остальные — «+N других»). Воспроизводятся из частей позиций, а не хранятся как есть."""
    df1 = vse[vse["krug"] == 1]
    if not len(df1):
        return pd.DataFrame()
    lu, rows = T.luchshij_staroe(df1), []
    for s in ("S5", "S6"):
        r = lu[s]
        itog, karta = K.prochitat_chasti(Path(papka) / "krug1", r["hash"], kesh.tikery)
        rows += T.stroki_po_tikeram(kesh, rf, 1, s, int(r["nomer"]), itog, karta, polno=False)
    return pd.DataFrame(rows).assign(pravilo=T.PRAVILO_STAROE)


def tablicy_luchshej_pary(kesh, rf, papka, vse, staroe, val=None):
    """(m_luchshij_po_tikeram, m_luchshij_parametry): строки staroe («до Д-010», DataFrame или пусто) и строки по Д-010 (лучшие
    за все круги и выбранные по 2018–2021 по таблице валидации val; роль — столбец rol справа). Пересборка с нуля — staroe =
    stroki_do_d010(...); запись прогона круга — строки прежнего файла."""
    po_tikeram, parametry = stroki_luchshej_pary(kesh, rf, papka, vse, val)
    novyj = pd.DataFrame(po_tikeram).assign(pravilo=T.PRAVILO_NOVOE)
    itog = pd.concat([staroe, novyj], ignore_index=True).round(6)
    return itog, pd.DataFrame(parametry, columns=_polya_parametrov(parametry))


def luchshaya_para_vse(kesh, rf, papka, vse, tabl):
    """Лучший непустой S5 и S6 за все круги: таблицы m_luchshij_po_tikeram.csv (параметры полностью) и m_luchshij_parametry.csv.
    Строки «до Д-010» (история круга 1) остаются из прежнего файла; что они воспроизводятся из частей позиций круга 1 —
    проверяет m_proverka.py (пересборка stroki_do_d010 с нуля, побайтно)."""
    put = Path(tabl) / "m_luchshij_po_tikeram.csv"
    staryj = pd.read_csv(put) if put.exists() else pd.DataFrame()
    if len(staryj) and "pravilo" not in staryj.columns:
        staryj["pravilo"] = T.PRAVILO_STAROE
    staryj = staryj[staryj["pravilo"] == T.PRAVILO_STAROE] if len(staryj) else staryj
    po_tikeram, parametry = tablicy_luchshej_pary(kesh, rf, papka, vse, staryj, chitat_validaciyu(tabl))
    po_tikeram.to_csv(put, index=False)
    parametry.to_csv(Path(tabl) / "m_luchshij_parametry.csv", index=False)


def tablicy_kruga(kesh, rf, celi, kart, krug, spisok, put_reestr, pk, tabl=T.TABL, klyuchi=None):
    """Таблицы круга: варианты, пары (круг и лучшая за все круги), лучшая пара по бумагам и параметры; границы M1 не трогаются
    (m_granicy_ryadom.csv пишется, только если файла ещё нет). klyuchi = (текущие ключи, подтверждения) — сверка ключей входов."""
    tabl = Path(tabl)
    df = tablica_variantov(kart, krug, spisok, put_reestr, pk, tabl, kesh=kesh, klyuchi=klyuchi, rf=rf)
    tabl.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(tabl / f"m_krug{krug}_varianty.csv", index=False)
    vse = vse_krugi(tabl)
    pary = T.tablica_pary(krug, df, tabl / "m_pary.csv", vse=vse)
    luchshaya_para_vse(kesh, rf, pk.parent, vse, tabl)
    import m_vybor  # выбор по 2018–2021 — по всем кругам, включая этот (M8a: после круга 4 строка не обновлялась без валидации)
    m_vybor.postroit(tabl)
    if not (tabl / "m_granicy_ryadom.csv").exists():
        T.tablica_granic(celi).round(6).to_csv(tabl / "m_granicy_ryadom.csv", index=False)
    return df, pary
