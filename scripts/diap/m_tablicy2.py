"""M3: таблицы круга — варианты (с «пустым» вариантом, проверкой 2018–2021 и ссылкой на прежний круг), пары, лучшая пара за
все круги по бумагам, параметры ансамбля полностью. Определения Д-010: вариант без единого входа за период оценки — «пустой»
(pustoj = «да»): показывается, лучшим и «улучшением» не считается. В таблицах нет данных после 30.12.2025."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402

VALID_KOLONKI = [f"{k}{R.SUFFIKS}" for k in M.POKAZ] + [f"vhodov_vsego{R.SUFFIKS}"]
SHAG_ULUCHSHENIYA = 0.01  # Д-010, уточнение 2: «улучшение» — снижение меры не меньше чем на 0,01


def sharpe_vyshe_nulya(sharpe):
    """«да» — Шарп СТРОГО выше нуля; ровно 0 (пустая стратегия, 17 бумаг без позиций) — «нет»."""
    return "да" if sharpe > 0 else "нет"


def chitat_validaciyu(tabl=T.TABL):
    """Таблица m_validaciya.csv (нет файла — пустая); при нескольких строках одного хэша берётся последняя."""
    put = Path(tabl) / "m_validaciya.csv"
    if not put.exists():
        return pd.DataFrame(columns=["hash"] + VALID_KOLONKI)
    f = pd.read_csv(put).drop_duplicates("hash", keep="last")
    return f.rename(columns={k: f"{k}{R.SUFFIKS}" for k in M.POKAZ + ["vhodov_vsego"]})  # в таблицах кругов — с суффиксом


def vse_krugi(tabl=T.TABL):
    """Таблицы вариантов всех кругов (m_krug<N>_varianty.csv) одной таблицей; столбец pustoj есть всегда."""
    kuski = []
    for p in sorted(Path(tabl).glob("m_krug*_varianty.csv")):
        f = pd.read_csv(p)
        if "pustoj" not in f.columns:
            f["pustoj"] = ["да" if x == 0 else "нет" for x in f["vhodov_vsego"]]
        kuski.append(f)
    return pd.concat(kuski, ignore_index=True) if kuski else pd.DataFrame()


def _luchshaya_proshlyh(krug, tabl):
    """{стратегия: наименьшая мера среди непустых вариантов кругов до krug} по таблицам кругов."""
    vse = vse_krugi(tabl)
    if not len(vse):
        return {}
    pr = T.nepustye(vse[vse["krug"] < krug])
    return pr.groupby("strategiya")["mera_strategii"].min().to_dict()


def _stroka_reestra(po_hashu, h, krug):
    """Строка реестра варианта: в круге krug, иначе (вариант уже посчитан в другом круге) — последняя; при нескольких — последняя."""
    rows = po_hashu[h]
    return ([r for r in rows if r["krug"] == str(krug)] or rows)[-1]


def tablica_variantov(kart, krug, spisok, put_reestr, pk, tabl=T.TABL):
    """DataFrame m_krug<N>_varianty: по реестру и малым файлам итогов; строка на (номер, стратегия). Вариант, стоящий в реестре в
    другом круге, берётся из той строки (столбец poschitan_v_kruge). Справа — pustoj и показатели 2018–2021 (m_validaciya.csv);
    для круга 2 и далее — ещё uluchshil_bazu_d010, luchshaya_proshlyh, uluchshil_luchshuyu, poschitan_v_kruge."""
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
    valid = chitat_validaciyu(tabl).set_index("hash")
    for k in VALID_KOLONKI:
        df[k] = [valid[k].get(h) if h in valid.index else None for h in df["hash"]]
    if krug >= 2:
        df["uluchshil_bazu_d010"] = ["да" if (p == "нет" and m < baza[s]) else "нет"
                                     for s, m, p in zip(df["strategiya"], df["mera_strategii"], df["pustoj"])]
        pr = _luchshaya_proshlyh(krug, tabl)
        df["luchshaya_proshlyh"] = [pr.get(s) for s in df["strategiya"]]
        df["uluchshil_luchshuyu"] = ["да" if (p == "нет" and s in pr and m <= pr[s] - SHAG_ULUCHSHENIYA + 1e-12) else "нет"
                                     for s, m, p in zip(df["strategiya"], df["mera_strategii"], df["pustoj"])]
        df = df[[c for c in df.columns if c != "poschitan_v_kruge"] + ["poschitan_v_kruge"]]
    else:
        df = df.drop(columns="poschitan_v_kruge")
    return df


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
    """Порядок столбцов: служебные, затем поля sig.*, rm.*, ex.* (по алфавиту внутри ступени); пустое — для полей чужой ступени."""
    sluzh = ["strategiya", "krug", "nomer", "ticker", "data_pereotbora", "mesto_v_ansamble", "nomer_konfiguracii", "bez_pozicii"]
    return sluzh + [k for st in ("sig.", "rm.", "ex.") for k in sorted({x for r in rows for x in r if x.startswith(st)})]


def luchshaya_para_vse(kesh, rf, papka, vse, tabl):
    """Лучший непустой S5 и S6 за все круги: таблицы m_luchshij_po_tikeram.csv (параметры полностью) и m_luchshij_parametry.csv."""
    lu = T.luchshij_po_strategii(vse)
    po_tikeram, parametry = [], []
    for s in ("S5", "S6"):
        r = lu[s]
        itog, karta = K.prochitat_chasti(Path(papka) / f"krug{int(r['krug'])}", r["hash"], kesh.tikery)
        po_tikeram += T.stroki_po_tikeram(kesh, rf, int(r["krug"]), s, int(r["nomer"]), itog, karta, polno=True)
        parametry += stroki_parametrov(kesh, s, int(r["krug"]), int(r["nomer"]), karta)
    put = Path(tabl) / "m_luchshij_po_tikeram.csv"
    staryj = pd.read_csv(put) if put.exists() else pd.DataFrame()
    if len(staryj) and "pravilo" not in staryj.columns:
        staryj["pravilo"] = T.PRAVILO_STAROE
    staryj = staryj[staryj["pravilo"] == T.PRAVILO_STAROE] if len(staryj) else staryj
    novyj = pd.DataFrame(po_tikeram).assign(pravilo=T.PRAVILO_NOVOE)
    pd.concat([staryj, novyj], ignore_index=True).round(6).to_csv(put, index=False)
    pd.DataFrame(parametry, columns=_polya_parametrov(parametry)).to_csv(Path(tabl) / "m_luchshij_parametry.csv", index=False)


def tablicy_kruga(kesh, rf, celi, kart, krug, spisok, put_reestr, pk, tabl=T.TABL):
    """Таблицы круга: варианты, пары (круг и лучшая за все круги), лучшая пара по бумагам и параметры; границы M1 не трогаются
    (m_granicy_ryadom.csv пишется, только если файла ещё нет)."""
    tabl = Path(tabl)
    df = tablica_variantov(kart, krug, spisok, put_reestr, pk, tabl)
    tabl.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(tabl / f"m_krug{krug}_varianty.csv", index=False)
    vse = vse_krugi(tabl)
    pary = T.tablica_pary(krug, df, tabl / "m_pary.csv", vse=vse)
    luchshaya_para_vse(kesh, rf, pk.parent, vse, tabl)
    if not (tabl / "m_granicy_ryadom.csv").exists():
        T.tablica_granic(celi).round(6).to_csv(tabl / "m_granicy_ryadom.csv", index=False)
    return df, pary
