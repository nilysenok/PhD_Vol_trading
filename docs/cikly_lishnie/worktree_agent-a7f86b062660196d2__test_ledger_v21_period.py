"""Л7c: ledger 2.1 по периоду (v2 — 2015–2019, 20 кварталов; train4 — 2016–2019, 16) и атомарный manifest.
Причина гонки (воспроизведена 4 процессами: Pisatel.__init__ читает manifest.json, пока другой пишет его write_text →
пустой файл → JSONDecodeError): запись не атомарна. Мутации: прогрев 2014 в суммах; запись manifest без os.replace."""
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import pytest

import fastbt.ledger_v2 as L
from fastbt import stats
from fastbt.metriki_e import sr_dnevnoy
from tests.proverka_progon import manifest, row

G2 = (2015, 2016, 2017, 2018, 2019)


def daty(a, b="2020-01-01"):
    d = np.arange(np.datetime64(a), np.datetime64(b))
    return d[np.is_busday(d)]


D2, D4 = daty("2015-01-01"), daty("2016-01-01")


def konec(d, t):
    return int((d < np.datetime64(f"{t}-01-01")).sum())


def test_v2_20_kvartalov_okno_po_2015_ravno_pryamomu():
    x = np.random.default_rng(1).normal(0, 0.01, D2.size)
    nb, s = L.nbars_kvartalov(D2, G2), L.summy(D2, x, gody=G2)
    assert s.shape == (20, stats.NF) and nb.size == 20 and nb.sum() == D2.size
    assert L.segment_do_goda(2016, G2) == 3 and L.segment_do_goda(2019, G2) == 15
    for t in (2016, 2017, 2018, 2019):
        sh = stats.window(s, nb, L.segment_do_goda(t, G2), 0.0)[0]
        assert abs(sh - sr_dnevnoy(x[:konec(D2, t)]) * np.sqrt(252)) <= 1e-12
    with pytest.raises(ValueError):
        L.segment_do_goda(2015, G2)      # окно до конца 2014 — прогрев, метрик нет


def test_progrev_2014_ne_v_summah_i_mutaciya_lovitsya():
    dp = daty("2014-06-01")
    x = np.random.default_rng(2).normal(0, 0.01, dp.size)
    with pytest.raises(ValueError, match="прогрев"):
        L.summy(dp, x, gody=G2)
    # мутация «прогрев в суммах»: ряд с 2014 целиком даёт другой Шарп окна 2015–2019 — тест её ловит
    m = dp >= np.datetime64("2015-01-01")
    nb, s = L.nbars_kvartalov(dp[m], G2), L.summy(dp[m], x[m], gody=G2)
    ok = stats.window(s, nb, L.segment_do_goda(2019, G2), 0.0)[0]
    kn = konec(dp[m], 2019)
    assert abs(ok - sr_dnevnoy(x[m][:kn]) * np.sqrt(252)) <= 1e-12
    mut = sr_dnevnoy(x[:int((dp < np.datetime64("2019-01-01")).sum())]) * np.sqrt(252)              # то, что дал бы ряд с прогревом в суммах
    assert abs(mut - ok) > 1e-6


def tree_sha(root):
    h = hashlib.sha256()
    for f in sorted(Path(root).rglob("*")):
        if f.is_file():
            h.update(f.relative_to(root).as_posix().encode() + f.read_bytes())
    return h.hexdigest()


def pisat(root, d, _=None, **kw):
    g = np.random.default_rng(5)
    T = d.size
    w = L.Pisatel21(root, "S1", 0, manifest(t=T), shard=3, daty=d, poz=True, **kw)
    for i in range(5):
        pp, pt = np.abs(g.choice([-1.0, 0, 1], T)), np.abs(g.choice([-1.0, 0, 1], (17, T)))
        w.add(row(L, i), g.normal(0, .01, T), g.normal(0, .01, (17, T)), (pp, pt, pp, pt))
    w.close()
    return w


def test_train4_pobajtno_prezhnij_format(tmp_path):
    """Эталон снят до правки (дерево каталога, sha256 по именам и байтам): без gody и с gody=GODY — один и тот же."""
    pisat(tmp_path / "a", D4, L.GODY)
    pisat(tmp_path / "b", D4, L.GODY, gody=L.GODY)
    assert tree_sha(tmp_path / "a") == tree_sha(tmp_path / "b") == "a6e5b1c2b59d9e93f9ee7ace37fcefe637813615cfba68781f550537deed44ef"
    assert "gody" not in json.loads((tmp_path / "a" / "S1" / "manifest.json").read_text())


def test_v2_manifest_pishet_gody_i_chitatel_beryot_iz_nego(tmp_path):
    w = pisat(tmp_path, D2, G2, gody=G2)
    mf = json.loads((tmp_path / "S1" / "manifest.json").read_text())
    assert mf["gody"] == list(G2) and len(mf["nbars"]) == 20
    r = L.Chitatel(tmp_path, "S1")
    assert r.gody == G2 and r.summy(sub="port").shape[1:] == (20, stats.NF) and w.gody == G2
    sh = r.okno(2019)[0]
    assert np.isfinite(sh).all()


def test_smeshenie_periodov_otkaz(tmp_path):
    pisat(tmp_path, D2, G2, gody=G2)
    with pytest.raises(ValueError, match="gody"):
        L.Pisatel21(tmp_path, "S1", 1, manifest(t=D4.size), daty=D4, poz=True)          # train4 в каталог v2
    pisat(tmp_path / "t4", D4, L.GODY)
    with pytest.raises(ValueError, match="gody"):
        L.Pisatel21(tmp_path / "t4", "S1", 1, manifest(t=D2.size), daty=D2, poz=True, gody=G2)   # v2 в каталог train4


def zapis_i_chtenie(tmp_path, n=200):
    mp = tmp_path / "manifest.json"
    big = {"tikery": [f"T{i}" for i in range(20000)], "T": 1}
    L.zapisat_manifest(mp, big)
    stop, oshibok = threading.Event(), []

    def pisatel():
        for i in range(n):
            L.zapisat_manifest(mp, {**big, "i": i})
        stop.set()

    th = threading.Thread(target=pisatel)
    th.start()
    k = 0
    while not stop.is_set() or k < n:
        try:
            json.loads(mp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            oshibok.append(e)
        k += 1
    th.join()
    return len(oshibok)


def test_gonka_manifest_200_zapisej_bez_oshibok(tmp_path):
    assert zapis_i_chtenie(tmp_path) == 0


def test_mutaciya_zapis_bez_os_replace_lovitsya(tmp_path, monkeypatch):
    def plohaya(mp, m):
        mp.write_text(json.dumps(m, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    monkeypatch.setattr(L, "zapisat_manifest", plohaya)
    assert zapis_i_chtenie(tmp_path) > 0


def test_chitatel_povtor_pri_poluzapisannom(tmp_path, monkeypatch):
    mp = tmp_path / "manifest.json"
    mp.write_text("", encoding="utf-8")
    monkeypatch.setattr(L.time, "sleep", lambda s: mp.write_text('{"a": 1}', encoding="utf-8"))
    assert L.prochitat_manifest(mp) == {"a": 1}
    mp.write_text("", encoding="utf-8")
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    with pytest.raises(json.JSONDecodeError):
        L.prochitat_manifest(mp, popytok=3)
