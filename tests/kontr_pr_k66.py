"""K66: помощник тестов подробных сделок, капитала и займа — синтетический мир K65 (`kontr_pr_k65.py`: 3 бумаги, 10-минутные бары с 01.03.2022, 70 рабочих дней), каталог входов пары с файлом рядов `PARA_BG11_BI03_ryady.csv`,
посчитанным теми же функциями K65 (`para_paket_schet.ryady`). Сети и настоящих данных нет."""
import pandas as pd

import kontr_pr_k65 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import para_paket as pa, para_paket_schet as psc, para_paket_sdelki as sd, para_paket_stroki as pst, para_smesh as pm, srezy

_KESH = {}


def schet(sb=None):
    """(baza, rez, sink): пара BG11/BI03 синтетического мира, расчёт с захватом сделок (одна копия на сессию тестов)."""
    if "s" not in _KESH:
        import tempfile
        from pathlib import Path
        vd = K.napisat_karty(Path(tempfile.mkdtemp()))
        baza, sink = pst.para_sborka(vd, "BG11", "BI03"), []
        with sd.zahvat(sink):
            rez = pa.raschitat(K.schitat65, baza, 0)
        _KESH["s"] = (baza, rez, sink)
    return _KESH["s"]


def chleny(period="osnovnoj"):
    """Свежие члены пары с подробными сделками и оборотом первого бара (изменять можно: копия)."""
    _, _, sink = schet()
    ch = sd.sobrat(sink, period)
    sd.dobavit_oborot(ch)
    return ch


def ryady_csv(path, rez=None):
    """Файл рядов пары (как пишет K65) — по расчёту `rez` (основная пара) для обоих периодов; на синтетике разработка = тот же расчёт."""
    rez = rez or schet()[1]
    pd.concat([psc.ryady(rez, srezy.OSNOVNOJ), psc.ryady(rez, pm.RAZR)]).to_csv(path, **pm.KW)
    return path


def stroka(df, imya, srez):
    r = df[(df["imya"] == imya) & (df["srez"] == srez)]
    assert len(r) == 1, (imya, srez, len(r))
    return r.iloc[0]


def kuhnya66(tmp_path, log=None):
    """Каталог входов и аргументы `para_paket_sdelki.zapusk`: как `kontr_pr_k65.kuhnya` плюс файл рядов; `schitat` пишет в `log` число строк реестра просмотров на момент чтения."""
    k, baza = K.kuhnya(tmp_path, log)
    ryady_csv(k["vhod"] / "PARA_BG11_BI03_ryady.csv")
    k.pop("stavka_fn")
    return dict(k, stavka_fn=S.stavka_const, stavka_razr=S.stavka_const), baza
