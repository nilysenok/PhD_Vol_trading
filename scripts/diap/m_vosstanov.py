"""M8a, замечание 1: восстановление удалённых частей позиций (или файла итогов) готового варианта одной командой повтора круга
(`m_krug.py --kartochka K<N> --krug N`, в том числе `--period validaciya`) — без второй строки реестра и без второй строки таблицы
валидации. Вариант с действующим ключом входов (m_klyuchi.gotov_po_klyuchu) пересчитывается текущим кодом во временный каталог;
шесть показателей сверяются со строкой реестра (режим test) или таблицы валидации (режим validaciya) — после округления до шести
знаков разность должна быть нулевой, иначе отказ VosstanovlenieRashoditsya, ничего не записывается. При совпадении в папку
круга копируются только недостающие части (существующие не трогаются) и дописывается недостающий файл итогов варианта.
Пересчёт детерминирован (в файле части нет времени: zip пишется с датой 1980-01-01; ключ входов — ключ уцелевших частей варианта,
klyuch_chastej): восстановленная часть побайтно равна удалённой."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import l7_ocenka as O  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_vhody as V  # noqa: E402


class VosstanovlenieRashoditsya(V.OtkazVhodov):
    """Пересчитанный вариант не совпал со строкой реестра (таблицы валидации): восстановление отказано."""


def papka_varianta(papka, rezhim, krug_stroki):
    """Папка круга, где лежат части варианта: по кругу его строки (вариант мог быть посчитан в другом круге)."""
    import m_krug as K
    import m_validaciya as VD
    return K.papka_kruga(papka, krug_stroki) if rezhim == "test" else VD.papka_validacii(papka, krug_stroki)


def nedostayushchie(pk, h, tikery):
    """(список бумаг без файла части, нет ли файла итогов) варианта h в папке круга pk."""
    return ([t for t in tikery if not (Path(pk) / "chast" / f"{h}_{t}.npz").exists()], not (Path(pk) / "dop" / f"{h}.json").exists())


def k_vosstanovleniyu(spisok, stroki_po_hashu, rezhim, papka, tikery):
    """[(вариант, строка, папка круга)] готовых вариантов списка (строка с хэшем есть), у которых недостаёт частей или файла итогов.
    stroki_po_hashu — {хэш: [строки реестра или таблицы валидации]}; строка берётся последняя."""
    itog = []
    for x in spisok:
        rows = stroki_po_hashu.get(x[3], [])
        if rows:
            pk = papka_varianta(papka, rezhim, rows[-1]["krug"])
            bez_chastej, bez_dop = nedostayushchie(pk, x[3], tikery)
            if bez_chastej or bez_dop:
                itog.append((x, rows[-1], pk))
    return itog


def pokazateli_i_sverka(kesh, rf, itog, s, rezhim, row):
    """(показатели, число входов, бумаг без позиций, список расхождений со строкой row после округления до шести знаков)."""
    tabl = M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant")
    if rezhim == "test":
        z = O.ocenit(tabl, rf, s, O.P1_END)[2]
        znach, vhodov, bez = {k: z[k] for k in M.POKAZ}, int(z["sdelok_vhodov"]), int(z["bumag_bez_pozicij"])
        hranitsya = {k: row[f"{s}_{k}"] for k in M.POKAZ}
    else:
        z = R.pokazateli_validacii(tabl, rf)
        znach, vhodov, bez = {k: z[k] for k in M.POKAZ}, int(z["vhodov_vsego"]), int(z["bumag_bez_pozicij"])
        hranitsya = {k: row[k] for k in M.POKAZ}
    plohie = [f"{k}: пересчёт {round(float(znach[k]), 6)}, в строке {hranitsya[k]}" for k in M.POKAZ
              if round(float(znach[k]), 6) != round(float(hranitsya[k]), 6)]
    if rezhim != "test" and vhodov != int(row["vhodov_vsego"]):
        plohie.append(f"vhodov_vsego: пересчёт {vhodov}, в строке {row['vhodov_vsego']}")
    return znach, vhodov, bez, plohie


def forma_soseda(pk):
    """Ключ любой другой части папки круга pk: None — у неё нет поля ключа (часть до правила Д5), строка — есть; нет частей — «»."""
    import m_krug as K
    for p in sorted((Path(pk) / "chast").glob("*.npz")):
        if not p.name.endswith(".tmp.npz"):
            h, t = p.stem.split("_", 1)
            return K.chitat_chast(pk, h, t)["klyuch"]
    return ""


def klyuch_chastej(pk, h, tikery, row):
    """Ключ, с которым записываются восстановленные части: ключ уцелевших частей этого варианта (если он один; None — у них нет
    поля ключа), без уцелевших — форма соседних частей круга (нет поля — None), иначе ключ строки варианта. Так восстановленная
    часть побайтно равна удалённой и у старых частей (круг 1: поля ключа нет — 884 части), и у новых: файл части хранит ключ
    входов, при которых она посчитана (после смены кода он отличается от текущего, пока строка не пересчитана заново), и
    больше ничего недетерминированного нет (M9a, замечание 1: прежде поле ключа появлялось у частей без него — 0 из 17)."""
    import m_krug as K
    kl = [K.chitat_chast(pk, h, t)["klyuch"] for t in tikery if (Path(pk) / "chast" / f"{h}_{t}.npz").exists()]
    if len(set(kl)) == 1:
        return kl[0]
    return None if forma_soseda(pk) is None else (row.get("klyuch_vhodov") or "")


def vosstanovit(kesh, papka, rf, x, row, pk, rezhim, kl, vh, processy=0):
    """Один вариант x = (номер, стратегия, описание, хэш): пересчёт во временный каталог, сверка, копирование недостающего.
    Возвращает число скопированных частей; расхождение — VosstanovlenieRashoditsya, файлы круга не меняются."""
    import m_krug as K
    import m_validaciya as VD
    n, s, _, h = x
    kl_chasti = klyuch_chastej(pk, h, kesh.tikery, row)
    with tempfile.TemporaryDirectory(prefix="m_vosstanov_") as tmp:
        pt = K.papka_kruga(tmp, 1) if rezhim == "test" else VD.papka_validacii(tmp, 1)
        K.vypolnit_zadachi(K.sostavit_zadachi(papka, pt, [x], kesh.tikery, kl_chasti, rezhim, False), kesh, processy, kl_chasti)
        itog, _ = K.prochitat_chasti(pt, h, kesh.tikery)
        znach, vhodov, bez, plohie = pokazateli_i_sverka(kesh, rf, itog, s, rezhim, row)
        if plohie:
            raise VosstanovlenieRashoditsya(f"вариант {n} {s} ({h}): пересчёт расходится со строкой круга {row['krug']}: "
                                            f"{'; '.join(plohie)}; восстановление отказано, строка и файлы не изменены")
        skopirovano = 0
        for t in kesh.tikery:
            cel = Path(pk) / "chast" / f"{h}_{t}.npz"
            if not cel.exists():
                shutil.copyfile(pt / "chast" / f"{h}_{t}.npz", cel)
                skopirovano += 1
    dop = Path(pk) / "dop" / f"{h}.json"
    if not dop.exists():
        dop.write_text(json.dumps({"bumag_bez_pozicij": bez, "vhodov_vsego": vhodov, "klyuch_vhodov": kl, "vhody": vh})
                       if rezhim == "test" else json.dumps(vh), encoding="utf-8")
    return skopirovano
