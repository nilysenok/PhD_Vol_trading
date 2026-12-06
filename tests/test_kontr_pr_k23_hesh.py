"""K23, G6: хэши всех прежних вариантов (карточки 1–10, `varianty/*.json`) не изменились. Эталон — SHA-256 над строками «id хэш» (по возрастанию id), посчитанный
кодом до K23 (`git archive HEAD` до правок) на тех же файлах: 246 вариантов, 1aa59fc3…; новые значения полей (`ostatok_beta_gruppy`, `ostatok_dva`, `vse`) в хэш
входят как значения, ключей не добавляют."""
import hashlib
import json
from pathlib import Path

from moex_volatility.kontr.pravila import dannye_tf, krug, novye_bazy, variant

ETALON = "1aa59fc3dfaabaffdd840a5f17366a4127184a00ef6131b4ee6190ae12ed685c"
NOVYE = ("ostatok_beta_gruppy", "ostatok_dva")


def ids_kartochek(nomera):
    ids = []
    for n in nomera:
        ids += json.loads((Path(krug.VARIANTY) / f"KARTOCHKA_{n}.json").read_text(encoding="utf-8"))["varianty"]
    return sorted(set(ids))


def test_hesh_variantov_kartochek_1_10_ne_izmenilsya():
    ids = ids_kartochek(range(1, 11))
    assert len(ids) == 246
    strok = [f"{i} {variant.hesh(variant.zagruzit(Path(krug.VARIANTY) / f'{i}.json'))}" for i in ids]
    assert hashlib.sha256("\n".join(strok).encode()).hexdigest() == ETALON


def test_prezhnie_varianty_ne_ispolzuyut_novyh_baz():
    for i in ids_kartochek(range(1, 11)):
        v = variant.zagruzit(Path(krug.VARIANTY) / f"{i}.json")
        assert v.S1.vhod.baza not in NOVYE and v.S2.vhod.baza not in NOVYE and "vse" not in (v.S1.vhod.gruppy, v.S2.vhod.gruppy), i


def test_vse_csv_vhodit_v_sha_koda(tmp_path, monkeypatch):
    """Файл `gruppy/vse.csv` задаёт результат — входит в хэш кода (`dannye_tf.sha_koda` читает все `gruppy/*.csv`)."""
    assert (novye_bazy.PAPKA / "vse.csv").exists()
    a = dannye_tf.sha_koda()
    f = novye_bazy.PAPKA / "vse.csv"
    ish = f.read_text(encoding="utf-8")
    kopiya = tmp_path / "pravila"
    (kopiya / "gruppy").mkdir(parents=True)
    for p in Path(novye_bazy.__file__).parent.glob("*.py"):
        (kopiya / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    for p in novye_bazy.PAPKA.glob("*.csv"):
        (kopiya / "gruppy" / p.name).write_text(ish if p.name == "vse.csv" else p.read_text(encoding="utf-8"), encoding="utf-8")
    assert dannye_tf.sha_koda(kopiya) == a
    (kopiya / "gruppy" / "vse.csv").write_text(ish.replace("LKOH,vse", "LKOH,vse2"), encoding="utf-8")
    assert dannye_tf.sha_koda(kopiya) != a
