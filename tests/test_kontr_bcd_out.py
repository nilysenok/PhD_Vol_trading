"""K2 / G7: каталог результатов не перезаписывается; плохой вход отклоняется до счёта и до создания каталога."""
import tempfile
from pathlib import Path

import pandas as pd

from moex_volatility.kontr import pereschet, pozicii_a, prognozy


def _out_zanyat(fn):
    """True, если проверка каталога результатов отказывает непустому каталогу."""
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "x.txt").write_text("ранее")
        return bool(fn(td))


def test_out_ne_pust_otkaz_proverki():
    assert _out_zanyat(pereschet.proverit_out)


def test_out_pust_ili_net_prinyat(tmp_path):
    assert pereschet.proverit_out(tmp_path) is None and pereschet.proverit_out(tmp_path / "novyj") is None


def test_mutaciya_out_perezapisyvaetsya_lovitsya():
    assert not _out_zanyat(lambda out: None)          # проверка снята → тест «занят» не проходит


def test_main_otkaz_pri_nepustom_out_nichego_ne_menyaet(tmp_path, capsys):
    (tmp_path / "x.txt").write_text("ранее")
    rc = pereschet.main(["--prognozy", str(tmp_path / "net.parquet"), "--out", str(tmp_path)])
    assert rc == 2 and (tmp_path / "x.txt").read_text() == "ранее" and sorted(p.name for p in tmp_path.iterdir()) == ["x.txt"]
    assert "не пуст" in capsys.readouterr().out


def _vhod_s_izmeneniem(tmp_path, izm):
    """Файл прогнозов на бумагах кода (17 штук, σ ≈ 0,02 с 2022-01-03), измененный `izm`; путь к нему."""
    daty = pd.bdate_range("2022-01-03", periods=6)
    df = pd.DataFrame([(d, t, 0.02, 0.021, 0.022) for t in pozicii_a.spisok_bumag() for d in daty], columns=prognozy.KOLONKI)
    p = tmp_path / "p.parquet"
    izm(df).to_parquet(p, index=False)
    return p


def _dispersiya(df):
    df.loc[:, prognozy.SIGMA] = df[prognozy.SIGMA] ** 2
    return df


def _dubl(df):
    return pd.concat([df, df.iloc[[0]]])


def test_main_dispersiya_vmesto_sigmy_otkaz_do_zapisi_out(tmp_path, capsys):
    out = tmp_path / "out"
    assert pereschet.main(["--prognozy", str(_vhod_s_izmeneniem(tmp_path, _dispersiya)), "--out", str(out)]) == 2
    tekst = capsys.readouterr().out
    assert not out.exists() and "ОТКАЗ" in tekst and "вне [" in tekst


def test_main_dubli_otkaz_do_zapisi_out(tmp_path, capsys):
    out = tmp_path / "out"
    assert pereschet.main(["--prognozy", str(_vhod_s_izmeneniem(tmp_path, _dubl)), "--out", str(out)]) == 2
    assert not out.exists() and "дубли" in capsys.readouterr().out
