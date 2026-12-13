"""KT, G5/G7 (реальные): `main` — коды возврата; реальный `--check` rc 0 и снимок (sha + mtime) охраняемых файлов не меняется (класс № 204 г); сверка боевого CSV с независимым счётом по сохранённым рядам (чтение)."""
import math

import s18_dre_power_helpers as H

P = H.P
Z95, Z80 = H.Phiinv(0.95), H.Phiinv(0.80)


def test_main_return_codes_follow_check_and_write(monkeypatch, capsys):
    monkeypatch.setattr(P, "check", lambda ps=None: ["расхождение"])
    assert P.main(["--check"]) == 1 and "расхождение" in capsys.readouterr().out
    monkeypatch.setattr(P, "check", lambda ps=None: [])
    assert P.main(["--check"]) == 0
    monkeypatch.setattr(P, "write", lambda ps=None: {"nh": 1150})
    assert P.main(["--write"]) == 0 and "N_H = 1150" in capsys.readouterr().out


def test_cli_usage_and_real_check_reads_only_and_ok(capsys):
    assert P.main(["--bogus"]) == 2 and P.main([]) == 2
    capsys.readouterr()
    root = H.ROOT
    watch = list((root / P.OUT).glob("*")) + list((root / "docs/otchety/harj_struct/W15").glob("*.csv")) + list((root / "docs/otchety/harj_struct/W15/DR").glob("*")) \
        + [root / "docs/otchety/harj_x1/CHECKPOINT.json", root / "docs/otchety/harj_x1/ALL_TRIALS.csv"] + list((root / "data/regen/harj_struct/W15/DR").glob("*"))
    s = H.snap(watch)
    assert len(s) >= 20
    assert P.check() == [] and P.main(["--check"]) == 0 and capsys.readouterr().out.startswith("OK:")
    assert H.snap(watch) == s                                                                                        # снимок до/после, а не отсутствие файлов


def test_real_csv_equals_independent_calculation_from_saved_series():
    data = P.load()
    L, tp, act = data["L"], data["tp"], data["act"]
    df = P.parse((H.ROOT / P.OUT / P.CSV_NAME).read_text(encoding="utf-8"))
    c, base = H.columns_oracle(L)
    n = int(act.sum())
    s2, lag = H.nw_var(c["H1"][act])
    assert n == 1549 and abs(H.val(df, "sigma", "act", "H1", "sigma_lr", None, n) - math.sqrt(s2)) < 1e-9 and H.val(df, "sigma", "act", "H1", "lag", None, n) == lag
    q = float(base["H1"][act].mean())
    assert abs(H.val(df, "hw_pct", "act", "H1", "", None, 500) - 100 * Z95 * math.sqrt(s2) / math.sqrt(500) / q) < 1e-9
    g2, _ = H.nw_var(c["Gavg"][act])
    na = math.ceil(((Z95 + Z80) * math.sqrt(g2) / abs((0.0085 - 0.03) * float(base["Gavg"][act].mean()))) ** 2)
    assert int(H.val(df, "horizon", "act", "Gminus_avg", "main:n_analytic", 0.05, 0)) == na
    nh = int(H.val(df, "horizon", "act", "Gminus_avg", "main:N_H", 0.05, 0))
    assert nh % 50 == 0 and nh >= math.ceil(na / 50) * 50 and H.val(df, "horizon", "act", "Gminus_avg", "main:sim_power_at_N_H", 0.05, 0) >= 0.80
    doc = (H.ROOT / P.OUT / P.DOC_NAME).read_text(encoding="utf-8")
    assert "**N_H = %s закрытых" % P._i(nh) in doc                                                                    # число в документе — из CSV
