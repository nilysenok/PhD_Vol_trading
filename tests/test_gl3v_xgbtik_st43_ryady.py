"""ЗК-Л2 (st43_ryady): запись и побитная проверка 48 файлов на синтетике, имена, «версия = ryady_x026 побайтно», чтение VKLAD; подмена файла и «опора с деревьями» ловятся."""
from __future__ import annotations

import pytest
from test_gl3v_xgbtik_st38_ryad import TP_RV, cells

from models_v2.gl3v.xgbtik import st38_ryady as Y38, st43_ryady as Y

FORMS = {1: "T2v", 5: "T2a", 22: "T2a"}


def inputs() -> dict:
    return {h: {"rows_v": cells(4), "rows_o": cells(5), "tp_rv": TP_RV, "form": f} for h, f in FORMS.items()}


def built(dev=None):
    return Y.build_all(inputs(), dev or {1: "T2v", 5: "T2a", 22: "T2v"})


def test_names_and_counts(tmp_path):
    frames, f26 = built()
    assert len(frames) == 24 and len(f26) == 12
    assert sorted(n for n in frames if n.startswith("OPORA_LOGHAR")) == sorted(f"OPORA_LOGHAR{m}_h{h}" for m in ("", "_T2019", "_POTERI_full", "_POTERI_T2019") for h in (1, 5, 22))
    assert all(n.startswith(("XGB_BAZA", "OPORA_LOGHAR")) for n in frames)
    assert "f_dev" in frames["OPORA_LOGHAR_h22"].columns and "f_dev" not in frames["OPORA_LOGHAR_h5"].columns, "f_dev только там, где форма по dev иная"
    assert Y.to_old_name("XGB_BAZA_POTERI_full_h5") == "XGB_X026_POTERI_full_h5"
    sums = Y38.write_frames(frames, tmp_path)
    assert len(sums) == 48 and Y38.check_files(frames, tmp_path) == []


def test_version_files_equal_old_bytewise(tmp_path):
    frames, f26 = built()
    new, old = tmp_path / "n", tmp_path / "o"
    Y38.write_frames(frames, new)
    Y38.write_frames(f26, old)
    assert Y.identical_to_old(new, old) == [], "та же версия: файлы совпали побайтно"
    bad = f26["XGB_X026_h5"].copy()
    bad.loc[0, "f"] *= 1.0000001  # версия «изменилась» — гейт ловит
    Y38.write_frames({**f26, "XGB_X026_h5": bad}, old)
    assert any("XGB_BAZA_h5" in b for b in Y.identical_to_old(new, old))


def test_check_catches_opora_tampering(tmp_path):
    frames, _ = built()
    Y38.write_frames(frames, tmp_path)
    f = tmp_path / "OPORA_LOGHAR_POTERI_full_h1.csv"
    f.write_text(f.read_text().replace(",False,", ",True,", 1))
    assert any("OPORA_LOGHAR_POTERI_full_h1.csv" in b for b in Y38.check_files(frames, tmp_path))


def test_mutant_opora_equals_version_caught():
    frames, _ = built()
    o, v = frames["OPORA_LOGHAR_h1"], frames["XGB_BAZA_h1"]
    assert (o["f"].to_numpy() == v["opora"].to_numpy()).all() and not (o["f"].to_numpy() == v["f"].to_numpy()).all()


def test_vklad_row(tmp_path):
    p = tmp_path / "VKLAD.csv"
    p.write_text("# комментарий\ntip;h;ryad;stupen;forma;okno;m17;razn_pct;p_nw;p_proekt;baza\n"
                 "uroven;1;опора;S;T2v;full;0.376777;-21.9;;;K14\nuroven;1;опора;S;T2v;2019;0.279621;-6.3;;;K14\nuroven;22;опора*;S;T2v;full;0.774428;-14.1;;;K14\n")
    assert Y.vklad_row(1, "full", path=p) == 0.376777 and Y.vklad_row(1, "2019", path=p) == 0.279621 and Y.vklad_row(22, "full", "опора*", p) == 0.774428
    with pytest.raises(ValueError):
        Y.vklad_row(5, "full", path=p)


def test_opora_check_flags_wrong_m17(monkeypatch):
    frames, _ = built()
    monkeypatch.setattr(Y, "N_EXPECT", 6)
    s = frames["OPORA_LOGHAR_h1"]
    L = frames["OPORA_LOGHAR_POTERI_full_h1"]
    monkeypatch.setattr(Y, "K14_PUB", {1: (round(Y.R.m17(L, "A"), 6), round(Y.R.m17(L, "B"), 6))})
    t19 = Y.R.m17(frames["OPORA_LOGHAR_POTERI_T2019_h1"])
    ok, _ = Y.opora_check(frames, 1, s, L, lambda h, o, r="опора": Y.R.m17(L, "A") if o == "full" else t19)
    assert ok == []
    bad, _ = Y.opora_check(frames, 1, s, L, lambda h, o, r="опора": 0.5 if o == "full" else t19)  # VKLAD расходится
    assert any("≠ VKLAD" in b for b in bad)
    k = s.copy()
    k["rv"] = k["rv"] * 1.01  # rv расходится с K14
    bad, _ = Y.opora_check(frames, 1, k, L, lambda h, o, r="опора": Y.R.m17(L, "A") if o == "full" else t19)
    assert any("rv не совпал" in b for b in bad)
