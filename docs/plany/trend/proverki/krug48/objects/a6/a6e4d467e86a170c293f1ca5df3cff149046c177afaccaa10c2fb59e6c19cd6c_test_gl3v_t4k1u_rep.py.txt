"""П3-K1U: сторож регистрации, `--check` генератора (только чтение) и порядок «регистрация → результат». Боевой реестр только читается; записи идут во временные копии."""
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1u import rep, reg, spec as S


def _rows():
    return reestr.read()


def test_honest_check_is_green_and_reads_only():
    before = reestr.REESTR.read_bytes(), (rep.OUT / "K1S_UST.md").read_bytes(), (rep.OUT / "K1S_UST.csv").read_bytes()
    assert rep.check() == []
    assert before == (reestr.REESTR.read_bytes(), (rep.OUT / "K1S_UST.md").read_bytes(), (rep.OUT / "K1S_UST.csv").read_bytes())


def test_registered_36_before_any_result_and_n_own():
    rows = [r for r in _rows() if r["id"].startswith(S.PREFIX)]
    reg_t = [r["time"] for r in rows if r["kind"] == "reg"]
    res_t = [r["time"] for r in rows if r["kind"] == "res"]
    assert len(reg_t) == 36 == reg.n_own() and len(res_t) == 36
    assert max(reg_t) <= min(res_t)
    assert reg.check() == []


def test_guard_refuses_incomplete_registration(tmp_path):
    p = tmp_path / "R.csv"
    reestr.register("T4K1U1.A.v1", "T4", "K1U", "dev", "c", "p", "x", p, h=1)
    with pytest.raises(rep.Refusal):
        rep.guard(p)


def test_guard_refuses_when_results_exist_and_nothing_written(tmp_path):
    p = tmp_path / "R.csv"
    shutil.copy(reestr.REESTR, p)
    with pytest.raises(rep.Refusal):
        rep.guard(p)                                    # в боевой копии результаты уже есть: перезапись запрещена
    assert p.read_bytes() == reestr.REESTR.read_bytes()


def test_register_refuses_after_results(tmp_path):
    p = tmp_path / "R.csv"
    shutil.copy(reestr.REESTR, p)
    with pytest.raises(reg.Refusal):
        reg.register(p, dry=False)                      # регистрация после счёта (№ 174)
    assert p.read_bytes() == reestr.REESTR.read_bytes()


def test_unknown_flag_refuses_without_write():
    with pytest.raises(SystemExit):
        rep.main(["--help"])
    with pytest.raises(SystemExit):
        rep.main(["--check", "--write"])


def test_check_catches_changed_report(tmp_path, monkeypatch):
    for n in ("K1S_UST.md", "K1S_UST.csv"):
        shutil.copy(rep.OUT / n, tmp_path / n)
    t = (tmp_path / "K1S_UST.md").read_text(encoding="utf-8")
    (tmp_path / "K1S_UST.md").write_text(t.replace("**устойчив**", "**не устойчив**", 1), encoding="utf-8")
    monkeypatch.setattr(rep, "OUT", tmp_path)
    assert any("K1S_UST.md" in b for b in rep.check())


def test_check_catches_changed_registry_result(tmp_path):
    p = tmp_path / "R.csv"
    shutil.copy(reestr.REESTR, p)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    i = df.index[(df["kind"] == "res") & (df["id"] == "T4K1U1.A.v6")][0]
    df.loc[i, "qlike_dev"] = "0.5"
    df.to_csv(p, index=False)
    assert any("T4K1U1.A.v6" in b for b in rep.check(p))


def test_holm_uses_registered_pairs_not_row_count():
    O = rep.compute()
    s = O["res"][(1, "dev", "plc")]["summary"]
    from models_v2.gl3v.common import stats
    ps = [O["res"][(1, "dev", f)]["v1"]["p"] for f in rep.FAMS] + [s["p_perm"]]
    want = stats.holm(ps, 36)
    assert s["p_holm"] == pytest.approx(want[-1])
    assert O["res"][(1, "dev", "A")]["v1"]["p_holm"] == pytest.approx(want[0])
    assert s["p_holm"] > stats.holm(ps, len(ps))[-1]    # мутант m = число строк мягче объявленного


def test_card_rule_is_unchanged_by_this_module():
    txt = (reestr.ROOT / S.CARD).read_text(encoding="utf-8")
    for need in ("p_плацебо = (1 + #{Δ_плацебо ≥ Δ_факт}) / (R + 1)", "R = 200", "20261201", "k ∈ {−20, −10, −5, +5, +10, +20}", "Ни одно сдвинутое плацебо k"):
        assert need in txt
    assert (S.R_PERM, S.SEED, S.SHIFTS) == (200, 20261201, (-20, -10, -5, 5, 10, 20))
