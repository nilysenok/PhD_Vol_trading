"""E1T, G1–G3: правила готовности дня (main / full), аргументы, неизменяемость дня, один писатель. Сеть подменена, запись — в tmp."""
import datetime as dt

import pandas as pd
import pytest

import fwd2_helpers as H
from fwd2_helpers import D1, D2, HM, L, X, net_guard  # noqa: F401


def test_main_not_before_1850_plus_delay_and_boundary_1905(tmp_path):
    w = H.world([D1])
    for hm in ("18:49", "19:04"):                                       # 18:50 + 15 мин = 19:05; раньше — main нет
        r = H.go(tmp_path / hm.replace(":", ""), w, D1, D1, HM(D1, hm))
        assert not [x for x in r["written"] if x[2] == "main"] and H.parquets(tmp_path / hm.replace(":", "") / "fwd2") == []
        assert {s[2:] for s in r["skipped"] if s[2] == "main"} and any("рано" in s[3] for s in r["skipped"])
    out = tmp_path / "ok"
    r = H.go(out, w, D1, D1, HM(D1, "19:05"))                           # ровно граница — main пишется
    assert sorted(x[0] for x in r["written"] if x[2] == "main") == sorted(H.SEC3)
    m = pd.read_parquet(H.X.day_path(out / "fwd2", "SBER", D1, "main"))
    assert len(m) == 54 and str(m["begin"].max()) == "%s 18:50:00" % D1 and not (m["begin"] > pd.Timestamp("%s 18:50" % D1)).any()
    assert m.equals(w["SBER"][w["SBER"]["begin"] <= pd.Timestamp("%s 18:50" % D1)].reset_index(drop=True))


def test_main_requires_bar_1840_and_nothing_substituted(tmp_path):
    w = H.world([D1], no_1840=True)
    r = H.go(tmp_path, w, D1, D1, HM(D2, "00:30"))
    assert not [x for x in r["written"] if x[2] == "main"] and sum("нет бара 18:40" in s[3] for s in r["skipped"]) == 3
    assert not list((tmp_path / "fwd2").rglob("*_main.parquet"))
    full = pd.read_parquet(H.X.day_path(tmp_path / "fwd2", "SBER", D1, "full"))       # full без 18:40 — как пришёл, без подстановки
    assert len(full) == len(w["SBER"]) and (full["begin"] != pd.Timestamp("%s 18:40" % D1)).all()


def test_delay_below_ten_refused_and_nothing_written(tmp_path):
    for dm in (9, 0, -5):
        with pytest.raises(H.X.Refusal):
            H.go(tmp_path, H.world([D1]), D1, D1, HM(D1, "23:00"), delay_min=dm)
    assert not (tmp_path / "fwd2").exists()
    assert H.go(tmp_path, H.world([D1]), D1, D1, HM(D1, "19:00"), delay_min=10)["written"]    # 10 — допустимо


def test_full_only_after_end_of_day_with_all_bars(tmp_path):
    w = H.world([D1])
    r = H.go(tmp_path / "a", w, D1, D1, HM(D1, "23:59"))
    assert not [x for x in r["written"] if x[2] == "full"] and any("день не окончен" in s[3] for s in r["skipped"])
    assert [x for x in r["written"] if x[2] == "main"]
    out = tmp_path / "b"
    r = H.go(out, w, D1, D1, HM(D2, "00:00"))
    assert sorted(x[0] for x in r["written"] if x[2] == "full") == sorted(H.SEC3)
    assert pd.read_parquet(H.X.day_path(out / "fwd2", "AFLT", D1, "full")).equals(w["AFLT"])


def test_two_stage_main_then_full_pair_consistent_and_check_ok(tmp_path):
    w = H.world([D1])
    H.go(tmp_path, w, D1, D1, HM(D1, "19:10"))
    r = H.go(tmp_path, w, D1, D1, HM(D2, "00:30"))
    assert len([x for x in r["noop"] if x[2] == "main"]) == 3 and len([x for x in r["written"] if x[2] == "full"]) == 3
    assert H.fails(tmp_path / "fwd2") == []


@pytest.mark.parametrize("frm,till,now", [(D1.replace(day=2), D1, "23:00"), (D2, D1, "23:00"), (D1, D1.replace(day=20), "19:30")])
def test_period_refusals_before_any_write(tmp_path, frm, till, now):
    with pytest.raises(X.Refusal):                       # from < 2026-11-03; till < from; till позже сегодняшней даты по часам
        H.go(tmp_path, H.world([D1]), frm, till, HM(D1, now))
    assert not (tmp_path / "fwd2").exists()


def test_same_run_twice_is_noop_manifest_and_tree_identical(tmp_path):
    w = H.world([D1])
    r1 = H.go(tmp_path, w, D1, D1, HM(D2, "00:30"))
    s = H.snap(tmp_path / "fwd2", lock=False)
    r2 = H.go(tmp_path, w, D1, D1, HM(D2, "03:00"))
    assert len(r1["written"]) == 6 and r2["written"] == [] and len(r2["noop"]) == 6
    assert H.snap(tmp_path / "fwd2", lock=False) == s               # байты и mtime файлов и манифеста те же


def test_different_content_refused_and_snapshot_unchanged_even_with_new_day_elsewhere(tmp_path):
    w = H.world([D1])
    H.go(tmp_path, w, D1, D1, HM(D2, "00:30"))
    s = H.snap(tmp_path / "fwd2", lock=False)
    w2 =H.world([D1, D2])
    w2["AFLT"].loc[w2["AFLT"]["begin"] == pd.Timestamp("%s 12:00" % D1), "close"] += 0.01       # иной close в дне, который уже записан
    with pytest.raises(X.Refusal, match="неизменяем"):
        H.go(tmp_path, w2, D1, D2, HM(D2, "19:30"))
    assert H.snap(tmp_path / "fwd2", lock=False) == s    # новый день у SBER/IMOEX тоже не записан (отказ до записи)


def test_write_atomic_refuses_overwrite_and_leaves_no_tmp(tmp_path):
    p = tmp_path / "x" / "a.parquet"
    X.write_atomic(p, H.day_bars(D1))
    b = p.read_bytes()
    with pytest.raises(X.Refusal):
        X.write_atomic(p, H.day_bars(D2))
    assert p.read_bytes() == b and [q.name for q in p.parent.iterdir()] == ["a.parquet"]


def test_second_writer_refused_by_lock_nothing_written(tmp_path):
    (tmp_path / "fwd2").mkdir()
    with X.Lock(tmp_path / "fwd2"):
        with pytest.raises(X.Refusal, match="писатель"):
            H.go(tmp_path, H.world([D1]), D1, D1, HM(D2, "00:30"))
    assert H.parquets(tmp_path / "fwd2") == []


def test_existing_file_without_manifest_row_is_recovered_not_rewritten(tmp_path):
    w = H.world([D1])
    H.go(tmp_path, w, D1, D1, HM(D2, "00:30"))
    (tmp_path / "fwd2" / "manifest.jsonl").unlink()
    s = {k: v for k, v in H.snap(tmp_path / "fwd2").items() if k.endswith(".parquet")}
    r = H.go(tmp_path, w, D1, D1, HM(D2, "03:00"))
    assert len(r["recovered"]) == 6 and r["written"] == [] and {k: v for k, v in H.snap(tmp_path / "fwd2").items() if k.endswith(".parquet")} == s
    assert H.fails(tmp_path / "fwd2") == []


def test_cli_refusals_do_not_touch_network_or_disk(capsys):
    assert L.main(["--fetch", "--till", "2026-11-12", "--delay-min", "5"]) == 2      # отказ по задержке — до любого запроса
    assert L.main(["--fetch", "--till", "2099-01-01"]) == 2                          # till позже сегодняшнего дня — до любого запроса
    assert L.main(["--fetch", "--till", "2026-11-02"]) == 2                          # till < from (по умолчанию 2026-11-03)
    assert "ОТКАЗ" in capsys.readouterr().out
