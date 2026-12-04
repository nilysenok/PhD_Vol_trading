"""M2: круг честного отбора по карточке — прогон всех вариантов на стратегию, реестр попыток и таблицы круга.
Запуск: python3 scripts/diap/m_krug.py --kartochka K1 --krug 1 [--processy 4] [--nomera 01,02] [--strategiya S5|S6]
Вспомогательно: --uzkaya (число конфигураций узкой сетки), --sverka-e1 (вариант 01 против E1 из tables/m_etalony.csv).
Вариант считается одной стратегией; описание и хэш — M.normirovat с полем strategiya. Уже записанный в реестр вариант (хэш
описания есть и малый файл итогов есть) не пересчитывается. Позиции частей (по бумаге) — vyhod/m/krug<N>/chast/<хэш>_<бумага>.npz.
Статистики окон считаются один раз на (стратегия, бумага, окно, комиссия) и переиспользуются вариантами одной бумаги
(M.Statistiki): результат тот же, что у отдельного прогона m_otbor.py.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

KARTOCHKI = M.ROOT / "docs/plany/diap/kartochki"
ETALON = T.TABL / "m_etalony.csv"
_K = {}


def zagruzit_kartochku(kartochka):
    return json.loads((KARTOCHKI / f"{kartochka}_varianty.json").read_text(encoding="utf-8"))


def opisanie(kart, nomer, s):
    """Нормализованное описание варианта nomer для стратегии s: поля карточки + узкая сетка (условие на поля) + strategiya."""
    zap = kart["varianty"][nomer]
    v = dict(zap["pole"], strategiya=s)
    if zap.get("uzkaya"):
        v["setka_uslovie"] = kart[f"uzkaya_{s}"]
    return M.normirovat(v)


def spisok_variantov(kart, nomera=None, strategii=("S5", "S6")):
    """[(номер, стратегия, описание, хэш)] в порядке номеров."""
    return [(n, s, v, M.hash_opisaniya(v)) for n in sorted(kart["varianty"]) if not nomera or n in nomera
            for s in strategii for v in [opisanie(kart, n, s)]]


def chislo_uzkoj(kesh, kart):
    """{S5: число, S6: число} конфигураций узкой сетки по условию на поля (карточка K1, толкование 3)."""
    return {s: int(kesh.maska_setki(s, kart[f"uzkaya_{s}"]).sum()) for s in ("S5", "S6")}


def papka_kruga(papka_kesha, krug):
    p = Path(papka_kesha) / f"krug{krug}"
    (p / "chast").mkdir(parents=True, exist_ok=True)
    (p / "dop").mkdir(parents=True, exist_ok=True)
    return p


def _put_chasti(pk, h, t):
    return pk / "chast" / f"{h}_{t}.npz"


def zapisat_chast(pk, h, t, i0, pos, karta_bumagi):
    """Позиции бумаги варианта (с номером первого бара) и карта выбора; запись через временный файл."""
    tmp = _put_chasti(pk, h, t).with_suffix(".tmp.npz")
    np.savez(tmp, i0=np.int64(i0), pos=np.asarray(pos, dtype=np.int8), karta=np.array(json.dumps(karta_bumagi)))
    tmp.replace(_put_chasti(pk, h, t))


def prochitat_chasti(pk, h, tikery):
    """(итог {бумага: (i0, позиции)}, карта [(стратегия, бумага, дата, конфигурации)]) варианта; нет части — FileNotFoundError."""
    itog, karta = {}, []
    for t in tikery:
        z = np.load(_put_chasti(pk, h, t))
        itog[t] = (int(z["i0"]), z["pos"])
        karta += [tuple(x) for x in json.loads(str(z["karta"]))]
    return itog, karta


def vypolnit_zadachu(kesh, pk, s, tikery, varianty, emkost):
    """Варианты (список (хэш, описание)) одной стратегии по бумагам tikery; Statistiki общая; готовые части не пересчитываются."""
    S = M.Statistiki(emkost)
    kluch = lambda x: (x[1]["okno"], x[1]["pereotbor"], x[1]["komissiya_otbora"])  # noqa: E731  варианты одной группы подряд
    for h, v in sorted(varianty, key=kluch):
        if all(_put_chasti(pk, h, t).exists() for t in tikery):
            continue
        karta = []
        itog = M.pozicii_strategii(kesh, s, v, S, tikery=tikery, karta=karta)
        for t in tikery:
            zapisat_chast(pk, h, t, itog[t][0], itog[t][1], [x for x in karta if x[1] == t])


def _rabotnik(z):
    papka, pk, s, t, varianty = z
    if papka not in _K:
        _K[papka] = Kesh(papka)
    kesh = _K[papka]
    vypolnit_zadachu(kesh, Path(pk), s, kesh.tikery if t is None else [t], varianty, 90 if t is None else 8)
    return s, t, len(varianty)


def sostavit_zadachi(papka, pk, k_schetu):
    """Задачи по (стратегия, бумага) для вариантов по бумаге и (стратегия, все бумаги) для общих параметров; S6 первой."""
    zad = []
    for s in ("S6", "S5"):
        po_s = [(h, v) for (_, s2, v, h) in k_schetu if s2 == s]
        obsh = [x for x in po_s if x[1]["ob_ekt"] == "obshchie"]
        if obsh:
            zad.append((str(papka), str(pk), s, None, obsh))
        rest = [x for x in po_s if x[1]["ob_ekt"] != "obshchie"]
        if rest:
            zad += [(str(papka), str(pk), s, t, rest) for t in Kesh(papka).tikery]
    return zad


def chitat_reestr(put=M.F_REESTR):
    with open(put, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _put_dop(pk, h):
    return pk / "dop" / f"{h}.json"


def ocenit_i_zapisat(kesh, rf, celi, krug, pk, v, h, put_reestr):
    """Позиции частей → показатели периода печати → мера стратегии → строка реестра и малый файл итогов варианта."""
    s = v["strategiya"]
    itog, _ = prochitat_chasti(pk, h, kesh.tikery)
    row = O.ocenit(M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant"), rf, s, O.P1_END)[2]
    z = [float(row[k]) for k in M.POKAZ]
    otkl, m, planka = M.mera_strategii(z, celi[s])
    M.zapisat_reestr(v, {s: z}, otkl, m, planka, krug, put_reestr)
    _put_dop(pk, h).write_text(json.dumps({"bumag_bez_pozicij": int(row["bumag_bez_pozicij"]),
                                           "vhodov_vsego": int(row["sdelok_vhodov"])}), encoding="utf-8")
    return m, planka


def tablica_variantov(kart, krug, spisok, put_reestr, pk):
    """DataFrame m_krug<N>_varianty: по реестру (круг, хэш) и малым файлам итогов; строка на (номер, стратегия)."""
    import pandas as pd
    reg = {r["hash"]: r for r in chitat_reestr(put_reestr) if r["krug"] == str(krug) and r["strategiya"]}
    rows = []
    for n, s, v, h in spisok:
        r, dop = reg[h], json.loads(_put_dop(pk, h).read_text(encoding="utf-8"))
        rows.append({"krug": krug, "nomer": int(n), "strategiya": s, "gruppa": kart["varianty"][n]["gruppa"],
                     "otlichie": kart["varianty"][n]["otlichie"], "hash": h, "chestnyj": r["chestnyj"],
                     **{k: float(r[f"{s}_{k}"]) for k in M.POKAZ}, **{f"otkl_{k}": float(r[f"otkl_{s}_{k}"]) for k in M.POKAZ},
                     "mera_strategii": float(r["mera"]), "sharpe_vyshe_nulya": "да" if float(r[f"{s}_sharpe_ew"]) > 0 else "нет",
                     "bumag_bez_pozicij": dop["bumag_bez_pozicij"], "vhodov_vsego": dop["vhodov_vsego"]})
    df = pd.DataFrame(rows)
    baza = df[df["nomer"] == 1].set_index("strategiya")["mera_strategii"]
    df["uluchshil_bazu"] = ["да" if m < baza[s] else "нет" for s, m in zip(df["strategiya"], df["mera_strategii"])]
    return df


def tablicy_kruga(kesh, rf, celi, kart, krug, spisok, put_reestr, pk, tabl=T.TABL):
    """Четыре таблицы круга: варианты, пары, лучшая пара по бумагам, границы рядом."""
    import pandas as pd
    df = tablica_variantov(kart, krug, spisok, put_reestr, pk)
    tabl.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(tabl / f"m_krug{krug}_varianty.csv", index=False)
    pary = T.tablica_pary(krug, df, tabl / "m_pary.csv")
    lu = T.luchshij_po_strategii(df)
    rows = []
    for s in ("S5", "S6"):
        h = next(h for n, s2, v, h in spisok if s2 == s and int(n) == int(lu[s]["nomer"]))
        itog, karta = prochitat_chasti(pk, h, kesh.tikery)
        rows += T.stroki_po_tikeram(kesh, rf, krug, s, int(lu[s]["nomer"]), itog, karta)
    put = tabl / "m_luchshij_po_tikeram.csv"
    staryj = pd.read_csv(put) if put.exists() else pd.DataFrame()
    if len(staryj):
        staryj = staryj[staryj["krug"] != krug]
    pd.concat([staryj, pd.DataFrame(rows)], ignore_index=True).round(6).to_csv(put, index=False)
    T.tablica_granic(celi).round(6).to_csv(tabl / "m_granicy_ryadom.csv", index=False)
    return df, pary


def zapustit_krug(kartochka, krug, processy, papka=M.KESH_PO_UMOLCHANIYU, nomera=None, strategii=("S5", "S6"),
                  put_reestr=M.F_REESTR, stavka=None):
    kart = zagruzit_kartochku(kartochka)
    spisok = spisok_variantov(kart, nomera, strategii)
    pk = papka_kruga(papka, krug)
    gotovo = {r["hash"] for r in chitat_reestr(put_reestr)} if Path(put_reestr).exists() else set()
    k_schetu = [x for x in spisok if not (x[3] in gotovo and _put_dop(pk, x[3]).exists())]
    print(f"вариантов {len(spisok)}, к счёту {len(k_schetu)}", flush=True)
    t0 = time.time()
    zad = sostavit_zadachi(papka, pk, k_schetu)
    with mp.get_context("spawn").Pool(processy) as p:
        for s, t, n in p.imap_unordered(_rabotnik, zad):
            print(f"  {s} {t or 'общие'}: {n} вариантов, {time.time() - t0:.0f} с", flush=True)
    kesh, rf, celi = Kesh(papka), M.stavka_klyuchevaya(stavka), M.prochitat_celi()
    for n, s, v, h in k_schetu:
        m, pl = ocenit_i_zapisat(kesh, rf, celi, krug, pk, v, h, put_reestr)
        print(f"  {n} {s}: мера {m:.4f} {pl}", flush=True)
    if not nomera and tuple(strategii) == ("S5", "S6"):
        tablicy_kruga(kesh, rf, celi, kart, krug, spisok, put_reestr, pk)
    print(f"готово за {time.time() - t0:.0f} с", flush=True)


def sverka_e1(kartochka, krug, put_reestr=M.F_REESTR, etalon=ETALON, dopusk=1e-9):
    """Вариант 01 (реестр, круг krug) против строк E1 в m_etalony.csv: 12 показателей; возвращает макс. разность."""
    import pandas as pd
    kart, et = zagruzit_kartochku(kartochka), pd.read_csv(etalon)
    reg = {r["hash"]: r for r in chitat_reestr(put_reestr)}
    maks = 0.0
    for s in ("S5", "S6"):
        e = et[et["stroka"].str.startswith("E1") & (et["strategiya"] == s)].iloc[0]
        r = reg[M.hash_opisaniya(opisanie(kart, "01", s))]
        maks = max([maks] + [abs(float(r[f"{s}_{k}"]) - float(e[k])) for k in M.POKAZ])
    if maks > dopusk:
        raise SystemExit(f"E1: расхождение {maks:.3e} > {dopusk}")
    return maks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kartochka", default="K1")
    ap.add_argument("--krug", type=int, default=1)
    ap.add_argument("--processy", type=int, default=4)
    ap.add_argument("--nomera", default=None, help="например 01,02 (подмножество вариантов; таблицы не пишутся)")
    ap.add_argument("--strategiya", default=None, choices=("S5", "S6"))
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    ap.add_argument("--uzkaya", action="store_true")
    ap.add_argument("--sverka-e1", action="store_true")
    a = ap.parse_args()
    if a.uzkaya:
        for s, n in chislo_uzkoj(Kesh(a.kesh), zagruzit_kartochku(a.kartochka)).items():
            print(f"{s} узкая сетка: {n} конфигураций")
    elif a.sverka_e1:
        print(f"E1: 12 показателей совпали, макс. разность {sverka_e1(a.kartochka, a.krug):.2e} ≤ 1e-9")
    else:
        zapustit_krug(a.kartochka, a.krug, a.processy, a.kesh, a.nomera.split(",") if a.nomera else None,
                      (a.strategiya,) if a.strategiya else ("S5", "S6"))


if __name__ == "__main__":
    main()
