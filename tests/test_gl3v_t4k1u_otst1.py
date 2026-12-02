"""П4-K1U: отступление от предрегистрации 1 в отчёте K1S_UST (обе версии плацебо), справочный эффект без пяти дат, сторож перезаписи и карточка при регистрации.
Мутанты: «R ≠ 10 000 или зерно ≠ 20261202», «Холм с m ≠ 36». Боевой реестр и файлы только читаются; записи — во временные копии."""
import shutil

import numpy as np
import pytest

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.t4k1u import plc as PL, reg, rep, spec as S


@pytest.fixture(scope="module")
def O():
    return rep.compute()


def test_both_versions_in_report_files_and_check_is_green(O):
    md = (rep.OUT / "K1S_UST.md").read_text(encoding="utf-8")
    csv = (rep.OUT / "K1S_UST.csv").read_text(encoding="utf-8")
    assert "## 7. Отступление от предрегистрации 1" in md and "R = 10000" in md and "20261202" in md and "20261201" in md
    assert "отступление 1: перестановки R = 10000, зерно 20261202" in csv
    assert rep.check() == []


def test_p_and_verdicts_known_answers(O):
    for h in S.HS:
        for w in ("dev", "full"):
            x, v = O["res"][(h, w, "plc")], O["v2"][h][w]
            n_ge = int((np.asarray(x["perm2"]) >= x["fact"]).sum())
            assert len(x["perm2"]) == 10_000 and v["n_ge2"] == n_ge
            assert v["p_perm2"] == pytest.approx((1 + n_ge) / 10_001)
            assert x["summary"]["p_perm"] == pytest.approx((1 + int((np.asarray(x["perm"]) >= x["fact"]).sum())) / 201)   # прежняя версия R = 200 не тронута
    h1 = O["v2"][1]
    assert h1["r200"]["holm"]["verdict"] == "частично"                       # Ж-331: при R = 200 по Холму «частично»
    assert h1["r10k"]["holm"]["d"] and h1["r10k"]["holm"]["verdict"] == h1["r10k"]["raw"]["verdict"]
    assert h1["r200"]["raw"]["verdict"] == O["rule"][1]["verdict"]            # сырые p версии R = 200 совпадают с прежним вердиктом


def test_holm_m36_in_new_version_not_row_count(O):
    v = O["v2"][1]["dev"]
    ks = [(f, 1) for f in rep.FAMS]
    ps = [O["res"][(1, "dev", f)]["v1"]["p"] for f, _ in ks] + [v["p_perm2"]]
    want = stats.holm(ps, 36)
    assert v["p_holm2"] == pytest.approx(want[-1])
    assert v["p_holm2"] > stats.holm(ps, len(ps))[-1]                        # мутант m = число строк мягче
    assert v["p_holm2"] > v["p_perm2"]


def test_mutation_R_or_seed_changed_refuses(O, monkeypatch):
    monkeypatch.setattr(PL, "R_PERM2", 200)
    with pytest.raises(PL.Refusal):
        rep.versions(O, 1)
    monkeypatch.setattr(PL, "R_PERM2", 10_000)
    monkeypatch.setattr(PL, "SEED2", 20261201)
    with pytest.raises(PL.Refusal):
        rep.versions(O, 1)


def test_mutation_holm_m_not_36_refuses(O, monkeypatch):
    monkeypatch.setattr(S, "n_pairs", lambda: 12)
    with pytest.raises(PL.Refusal):
        rep.holm_plc(O, 1, "dev", 0.001)


def test_reference_without_five_dates_full_h1(O):
    for fam in rep.FAMS:
        x = O["res"][(1, "full", fam)]
        assert x["v1"]["n_dropped"] == 85 and x["v1"]["delta"] > 0
    md = (rep.OUT / "K1S_UST.md").read_text(encoding="utf-8")
    assert "## 8. Справочно, не для вердикта" in md and "положителен во всех четырёх строках" in md


def test_rewrite_refuses_when_section7_present_and_differs(tmp_path):
    for n in ("K1S_UST.md", "K1S_UST.csv"):
        shutil.copy(rep.OUT / n, tmp_path / n)
    p = tmp_path / "K1S_UST.md"
    p.write_text(p.read_text(encoding="utf-8") + "\nправка\n", encoding="utf-8")
    with pytest.raises(rep.Refusal):
        rep.rewrite(out=tmp_path)


def test_rewrite_refuses_on_changed_registry_result(tmp_path, monkeypatch):
    import pandas as pd
    reg_copy = tmp_path / "R.csv"
    shutil.copy(reestr.REESTR, reg_copy)
    df = pd.read_csv(reg_copy, dtype=str, keep_default_na=False)
    i = df.index[(df["kind"] == "res") & (df["id"] == "T4K1U1.A.v6")][0]
    df.loc[i, "qlike_dev"] = "0.5"
    df.to_csv(reg_copy, index=False)
    with pytest.raises(rep.Refusal):
        rep.rewrite(path=reg_copy, out=tmp_path)
    assert not (tmp_path / "K1S_UST.md").exists()


def test_main_flags_refuse_without_write():
    with pytest.raises(SystemExit):
        rep.main(["--rewrite-otstuplenie1", "--check"])


def test_card_amendment_3a_does_not_break_registration_hash():
    txt = (reestr.ROOT / S.CARD).read_bytes()
    assert b"## 3\xd0\xb0. " in txt
    cut = reg.card_at_registration(txt)
    assert b"3\xd0\xb0." not in cut and b"## 4. " in cut and b"## 3. " in cut
    assert reg.card_at_registration(cut) == cut                              # идемпотентно
    assert reg.check() == []
