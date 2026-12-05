"""M9a, раздел В п. 5: разведка соседей № 501 (карточка K5) — только режим 2018–2021 (кэш обрезан по 31.12.2021 до расчётов), не попытки.
Шесть соседей № 501 (ансамбль 5; ансамбль 20; комиссия отбора 0,10 %; окно 2 года × полгода; окно 3 года × квартал; окно 5 лет ×
полгода) и «узкая сетка × куст × только прибыльные на окне» для S5 и S6; сам № 501 — контроль (0,650 / 0,51 % / 46).
Позиции считает тот же движок, что штатная валидация (m_krug.sostavit_zadachi / vypolnit_zadachi, режим validaciya) — во
временный каталог; ни реестр, ни m_validaciya.csv, ни части кругов не пишутся. Результат: tables/m_razvedka_sosedi.csv
(описание, Шарп, доходность, экспозиция, входов, Шарп по годам, Шарп без лучшей бумаги — бумаги с наибольшей годовой доходностью).
Запуск: python3 scripts/diap/m_razvedka.py [--processy 3] [--kesh vyhod/m]"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import l2_yadro as Y  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
from a_obshchee import portfel_ravnye  # noqa: E402

F_VYHOD = T.TABL / "m_razvedka_sosedi.csv"
KUST = {"kriterij": "dohodnost_k_prosadke", "ansambl_po_raznym_ryadam": True}
OSNOVA_501 = {**KUST, "okno": "poslednie_3_let", "pereotbor": "polgoda"}
KONTROL_501 = (0.650, 0.51, 46)  # Шарп, экспозиция %, входов на 2018–2021 по карточке K5
KOLONKI = ["variant", "strategiya", "opisanie", "hash", "sharpe_ew_2018_2021", "dohodnost_pct_2018_2021", "ekspoziciya_pct_2018_2021",
           "vhodov_vsego_2018_2021", "sharpe_po_godam_2018_2021", "sharpe_bez_luchshej_bumagi_2018_2021", "luchshaya_bumaga"]


def razvedka_variantov():
    """[(идентификатор, стратегия, описание словами, поля поверх базы B0, узкая сетка?)] — контроль № 501, шесть соседей, два «узкая × куст
    × только прибыльные на окне». Идентификатор R5-… ничего не значит для реестра: это не попытки."""
    sosedi = [("ансамбль 5", {"ansambl": 5}), ("ансамбль 20", {"ansambl": 20}), ("комиссия отбора 0,10 %", {"komissiya_otbora": 0.001}),
              ("окно 2 года × переотбор раз в полгода", {"okno": "poslednie_2_let"}),
              ("окно 3 года × переотбор раз в квартал", {"pereotbor": "kvartal"}),
              ("окно 5 лет × переотбор раз в полгода", {"okno": "poslednie_5_let"})]
    itog = [("R5-00", "S6", "контроль: № 501 (куст, окно 3 года, переотбор раз в полгода)", OSNOVA_501, False)]
    itog += [(f"R5-0{i}", "S6", f"№ 501, {tekst}", {**OSNOVA_501, **pole}, False) for i, (tekst, pole) in enumerate(sosedi, 1)]
    return itog + [(f"R5-{9 + i}", s, "узкая сетка × куст × только прибыльные на окне",
                    {**KUST, "sostav": "tolko_pribylnye_na_okne"}, True) for i, s in enumerate(("S5", "S6"))]


def opisaniya(kart_k1, spisok):
    """[(идентификатор, стратегия, описание движка (нормализованное), хэш, словами)]; узкая сетка — условие карточки K1 на поля."""
    itog = []
    for imya, s, tekst, pole, uzkaya in spisok:
        v = dict(pole, strategiya=s, **({"setka": "uzkaya", "setka_uslovie": kart_k1[f"uzkaya_{s}"]} if uzkaya else {}))
        v = M.normirovat(v)
        itog.append((imya, s, v, M.hash_opisaniya(v), tekst))
    return itog


def pokazateli(kesh, rf, itog, s):
    """Показатели 2018–2021 варианта (m_rezhim, формулы валидации), Шарп по годам и Шарп без лучшей бумаги (делитель 16)."""
    tabl = M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant")
    tabl = tabl[tabl["date"] >= R.NACHALO_OCENKI]
    z = R.pokazateli_validacii(tabl, rf)
    d = tabl[tabl["date"] <= R.KONEC_OCENKI].sort_values(["ticker", "date"]).reset_index(drop=True)
    god = [Y.metrics(portfel_ravnye(d[d["date"].dt.year == g], rf, [g]))["sharpe"] for g in R.GODA]
    luchshaya = bez = None
    if z["vhodov_vsego"] > 0:
        luchshaya = Y.stats_table(d).set_index("ticker")["ann_ret_pct"].idxmax()
        bez = R.pokazateli_perioda(d[d["ticker"] != luchshaya], rf, R.KONEC_OCENKI, R.GODA)["sharpe_ew"]
    return z, god, luchshaya, bez


def stroka(imya, s, tekst, h, z, god, luchshaya, bez):
    return {"variant": imya, "strategiya": s, "opisanie": tekst, "hash": h, "sharpe_ew_2018_2021": z["sharpe_ew"],
            "dohodnost_pct_2018_2021": z["dohodnost_pct"], "ekspoziciya_pct_2018_2021": z["ekspoziciya_pct"],
            "vhodov_vsego_2018_2021": z["vhodov_vsego"], "sharpe_po_godam_2018_2021": " / ".join(f"{x:.3f}" for x in god),
            "sharpe_bez_luchshej_bumagi_2018_2021": bez, "luchshaya_bumaga": luchshaya}


def schitat_vse(papka, processy, kart_k1, spisok=None):
    """Строки таблицы: позиции — движком режима validaciya во временный каталог (удаляется), оценка — формулами режима."""
    spisok = opisaniya(kart_k1, spisok or razvedka_variantov())
    kesh = R.kesh_validacii(papka)
    R.proverit_kesh(kesh)  # данные позже 31.12.2021 недоступны
    rf, rows, t0 = M.stavka_klyuchevaya(), [], time.time()
    with tempfile.TemporaryDirectory(prefix="m_razvedka_") as tmp:
        pk = Path(tmp) / "validaciya" / "krug0"
        (pk / "chast").mkdir(parents=True)
        k_schetu = [(imya, s, v, h) for imya, s, v, h, _ in spisok]
        zad = K.sostavit_zadachi(papka, pk, k_schetu, kesh.tikery, "", "validaciya", False)
        K.vypolnit_zadachi(zad, kesh, processy, "", False, t0)
        for imya, s, v, h, tekst in spisok:
            itog, _ = K.prochitat_chasti(pk, h, kesh.tikery)
            rows.append(stroka(imya, s, tekst, h, *pokazateli(kesh, rf, itog, s)))
            print(f"  {imya} {s}: Шарп {rows[-1]['sharpe_ew_2018_2021']:.3f}, входов {rows[-1]['vhodov_vsego_2018_2021']}", flush=True)
    return pd.DataFrame(rows, columns=KOLONKI)


def kontrol_501(df):
    """(совпало ли, строка) — № 501 этим скриптом против карточки K5: Шарп до 0,005, экспозиция до 0,01 п. п., входы точно."""
    r = df[df["variant"] == "R5-00"].iloc[0]
    sh, ek, vh = KONTROL_501
    ok = abs(r["sharpe_ew_2018_2021"] - sh) <= 0.005 and abs(r["ekspoziciya_pct_2018_2021"] - ek) <= 0.01 and r["vhodov_vsego_2018_2021"] == vh
    return ok, (f"контроль № 501: {r['sharpe_ew_2018_2021']:.3f} / {r['ekspoziciya_pct_2018_2021']:.2f} % / {int(r['vhodov_vsego_2018_2021'])}"
                f" против карточки {sh:.3f} / {ek:.2f} % / {vh}: {'совпало' if ok else 'РАСХОЖДЕНИЕ (не подгонять)'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processy", type=int, default=3)
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    ap.add_argument("--vyhod", default=str(F_VYHOD))
    a = ap.parse_args()
    t0 = time.time()
    df = schitat_vse(a.kesh, a.processy, K.zagruzit_kartochku("K1"))
    df.round(6).to_csv(a.vyhod, index=False)
    print(kontrol_501(df)[1])
    print(f"записано {a.vyhod}: {len(df)} строк, {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
