"""M6a: пересборка таблиц честного отбора с нуля — из реестра попыток, частей позиций (vyhod/m/krug<N>/chast, validaciya/krug<N>/chast),
карточек K<N>_varianty.json и режимных рядов; ничего не пишет без --zapisat. Тот же код, что строит таблицы в прогоне круга
(m_tablicy2, m_krug_tablicy, m_vybor, m_validaciya), поэтому совпадение побайтно проверяет и воспроизводимость файлов (строки
«до Д-010» воспроизводятся из частей круга 1, а не лежат в файле как есть).
Запуск: python3 scripts/diap/m_perestroit.py [--zapisat] — по умолчанию печатает, какие файлы расходятся с пересборкой."""
import argparse
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_obratnye_vol as OV  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_tablicy2 as T2  # noqa: E402
import m_validaciya as VD  # noqa: E402
import m_vybor as MV  # noqa: E402
from m_chtenie import Kesh  # noqa: E402


def nomera_kartochek(put_reestr=M.F_REESTR):
    """Номера кругов, у которых есть и карточка K<N>_varianty.json, и строки в реестре (круг ещё не посчитан — его нет)."""
    posch = {r["krug"] for r in K.chitat_reestr(put_reestr) if r.get("strategiya")}
    return [n for n in range(1, 50) if (K.KARTOCHKI / f"K{n}_varianty.json").exists() and str(n) in posch]


def tablica_validacii(papka, rf, kesh_val, stroki_faila, krugi):
    """m_validaciya.csv с нуля: показатели 2018–2021 из частей режима validaciya (формулы m_rezhim); ключ входов и режим строки
    берутся из прежнего файла по (круг, номер, стратегия) — ключ из частей не восстановить после подтверждения пересчётом."""
    po_klyuchu = {(r["krug"], r["nomer"], r["strategiya"]): r for r in stroki_faila}
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, VD.KOLONKI)
    w.writeheader()
    for krug in krugi:
        pk = VD.papka_validacii(papka, krug)
        for n, s, v, h in K.spisok_variantov(K.zagruzit_kartochku(f"K{krug}")):
            itog, _ = K.prochitat_chasti(pk, h, kesh_val.tikery)
            tabl = M.tablica_pozicij(kesh_val, itog, dict(M.STRAT)[s], "variant")
            z = {**R.pokazateli_validacii(tabl, rf), "sharpe_obratnye_vol": OV.validaciya(tabl, rf, s)}
            staraya = po_klyuchu.get((str(krug), str(int(n)), s), {})
            w.writerow({**VD.stroka_validacii(krug, n, s, h, z, staraya.get("klyuch_vhodov", "")),
                        "rezhim": staraya.get("rezhim", "validaciya")})
    return buf.getvalue()


def sobrat_vse(papka=M.KESH_PO_UMOLCHANIYU, put_reestr=M.F_REESTR, tabl=T.TABL, stavka=None):
    """{имя файла: текст} всех таблиц кругов, пар, валидации, выбора по валидации и лучшей пары — с нуля, в памяти."""
    kesh, kesh_val, rf = Kesh(papka), R.kesh_validacii(papka), M.stavka_klyuchevaya(stavka)
    krugi = nomera_kartochek(put_reestr)
    tekst = {"m_validaciya.csv": tablica_validacii(papka, rf, kesh_val, VD.chitat_tablicu(Path(tabl) / "m_validaciya.csv"), krugi)}
    val = pd.read_csv(io.StringIO(tekst["m_validaciya.csv"]))
    kuski = []
    for krug in krugi:
        kart = K.zagruzit_kartochku(f"K{krug}")
        df = T2.tablica_variantov(kart, krug, K.spisok_variantov(kart), put_reestr, Path(papka) / f"krug{krug}", tabl, kesh=kesh,
                                  validaciya=val, prezhnie=T2.vse_krugi(tablicy=[k.copy() for k in kuski]), rf=rf)
        tekst[f"m_krug{krug}_varianty.csv"] = df.round(6).to_csv(index=False)
        kuski.append(pd.read_csv(io.StringIO(tekst[f"m_krug{krug}_varianty.csv"])))
    vse = T2.vse_krugi(tablicy=[k.copy() for k in kuski])
    tekst["m_pary.csv"] = T.pary_iz_tablic({n: k for n, k in zip(krugi, kuski)}, vse).to_csv(index=False)
    po_tikeram, parametry = T2.tablicy_luchshej_pary(kesh, rf, papka, vse, T2.stroki_do_d010(kesh, rf, papka, vse),
                                                     T2.chitat_validaciyu(tablica=val))
    tekst["m_luchshij_po_tikeram.csv"], tekst["m_luchshij_parametry.csv"] = po_tikeram.to_csv(index=False), parametry.to_csv(index=False)
    tekst["m_vybor_po_validacii.csv"] = MV.sobrat(vse, T2.chitat_validaciyu(tablica=val))[1].to_csv(index=False)
    return tekst


def raskhozhdeniya(tekst, tabl=T.TABL):
    """Имена файлов tabl, чьи байты не равны пересборке (нет файла — тоже расхождение)."""
    return [imya for imya, t in tekst.items() if not (Path(tabl) / imya).exists() or (Path(tabl) / imya).read_bytes() != t.encode("utf-8")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--zapisat", action="store_true", help="записать пересобранные файлы (иначе только сверка)")
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    a = ap.parse_args()
    tekst = sobrat_vse(a.kesh)
    plohie = raskhozhdeniya(tekst)
    print("расходятся с пересборкой:", ", ".join(plohie) or "нет")
    if a.zapisat:
        for imya in plohie:
            (T.TABL / imya).write_bytes(tekst[imya].encode("utf-8"))
        print("записано:", ", ".join(plohie) or "ничего")


if __name__ == "__main__":
    main()
