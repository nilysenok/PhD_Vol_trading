"""E5T / лист E2, `dre2_src` (К1): ARX1, PIT1, OTK1, OTK2, files_used (№ 178), last_session. Синтетический fwd2 — только во временном каталоге; цены боевого data/fwd2 не читаются."""
import json

import pandas as pd
import pytest

from dre2_helpers import IO, S, day_bars, day_file, fwd2, fwd2_template, guard, make_fwd2, manifest_append, paths2, refuses, resync_manifest  # noqa: F401
from models_v2.s17 import fwd_src as FS

CUT = "2026-11-12"


def test_arx1_src2_equals_fwd_src_bitwise_real_archive():
    assert S.check_arx() == []       # 3 cut × 18 инструментов: begins, bars (exact), index_days


def test_arx1_check_arx_detects_a_difference(monkeypatch):
    real = FS.Src.begins
    monkeypatch.setattr(S.Src2, "begins", lambda self, inst, cut: real(self, inst, cut).iloc[:-1])
    assert any(x.startswith("begins") for x in S.check_arx(cuts=("2026-06-30",))), "check_arx не видит расхождения"


def test_pit1_corruption_after_cut_changes_nothing(fwd2):
    s = S.Src2(paths2(fwd2, lock=True))
    ref = {i: (s.bars(i, CUT), s.begins(i, CUT)) for i in ("SBER", "IMOEX", "AFLT")}
    idays, fu = s.index_days(CUT), s.files_used(CUT)
    for inst in S.INSTRUMENTS:
        for d in ("2026-11-12", "2026-11-13", "2026-11-14", "2026-11-16"):
            p = day_file(fwd2, inst, d)
            df = pd.read_parquet(p)
            bad = (df["begin"] > pd.Timestamp(CUT + " 18:40")) | (df["begin"].dt.normalize() > pd.Timestamp(CUT))
            df.loc[bad, ["open", "high", "low", "close", "value"]] = 1e9
            df.loc[bad, "volume"] = 7
            df.to_parquet(p, index=False)
    resync_manifest(fwd2)
    s2 = S.Src2(paths2(fwd2, lock=True))
    for i, (b, g) in ref.items():
        pd.testing.assert_frame_equal(b, s2.bars(i, CUT), check_exact=True)
        pd.testing.assert_frame_equal(g, s2.begins(i, CUT), check_exact=True)
    assert s2.index_days(CUT) == idays and s2.bars("SBER", CUT)["begin"].max() == pd.Timestamp(CUT + " 18:40")
    assert set(s2.files_used(CUT)) == set(fu), "порча файлов дней > d изменила состав входов"


def test_pit1_evening_and_18_50_bar_cut_off(fwd2):
    s = S.Src2(paths2(fwd2, lock=True))
    b = s.begins("SBER", "2026-11-11")["begin"]
    assert (b <= pd.Timestamp("2026-11-11 18:40")).all() and (b == pd.Timestamp("2026-11-11 18:40")).any() and not (b == pd.Timestamp("2026-11-11 18:50")).any()


def test_otk1_prices_sealed_without_lock_and_only_begin_read(fwd2, monkeypatch):
    calls, real = [], pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (calls.append((str(p), k.get("columns"))), real(p, *a, **k))[1])
    s = S.Src2(paths2(fwd2, lock=False))
    b = s.begins("SBER", CUT)
    assert list(b.columns) == ["begin"] and len(b) > 0
    refuses(FS.SealedError, s.bars, "SBER", CUT)
    refuses(FS.SealedError, s.bars, "AFLT", "2026-11-16")
    fw = [c for c in calls if "fwd2" in c[0] or str(fwd2) in c[0]]
    assert fw and all(cols == ["begin"] for _, cols in fw), "до замка r3 прочитаны не только begin (№ 30): %s" % [c for c in fw if c[1] != ["begin"]][:2]
    (fwd2 / "OPENED_DRE_r3.json").write_text("{}")
    bb = S.Src2(paths2(fwd2)).bars("SBER", CUT)
    assert len(bb) == len(b) and set(bb.columns) >= {"open", "close", "value", "volume"}


def test_otk1_archive_days_need_no_r3_lock(fwd2):
    pd.testing.assert_frame_equal(S.Src2(paths2(fwd2, lock=False)).bars("SBER", "2026-11-10"), FS.Src().bars("SBER", "2026-11-10"), check_exact=True)


def test_otk2_sha_missing_chain_torn_refuse_before_count(fwd2):
    P = paths2(fwd2, lock=True)
    p = day_file(fwd2, "SBER", "2026-11-12")
    raw = p.read_bytes()
    df = pd.read_parquet(p)
    df.loc[3, "close"] += 1
    df.to_parquet(p, index=False)
    for fn in (S.Src2(P).begins, S.Src2(P).bars):
        refuses(IO.Refusal, fn, "SBER", CUT)
    refuses(IO.Refusal, S.Src2(P).files_used, CUT)
    S.Src2(P).begins("SBER", "2026-11-11")                              # день до порчи цел
    p.unlink()
    refuses(IO.Refusal, S.Src2(P).begins, "SBER", CUT)                  # файла нет
    p.write_bytes(raw)
    S.Src2(P).begins("SBER", CUT)
    mf = fwd2 / "fwd2/manifest.jsonl"
    good = mf.read_bytes()
    mf.write_bytes(good.replace(b'"rows": 54', b'"rows": 53', 1))      # правка прежней строки — цепочка prev
    refuses(IO.Refusal, S.Src2(P).begins, "SBER", CUT)
    mf.write_bytes(good[:-1])                                            # оборвана последняя строка
    refuses(IO.Refusal, S.Src2(P).begins, "SBER", "2026-11-16")


def test_otk2_incomplete_day_refused_not_filled(tmp_path):
    make_fwd2(tmp_path, skip={("IMOEX", "2026-11-12")})
    s = S.Src2(paths2(tmp_path, lock=True))
    s.begins("SBER", "2026-11-11")
    refuses(IO.Refusal, s.begins, "SBER", CUT)


def test_incomplete_weekend_day_must_not_block_next_weekday_issue(tmp_path):
    """D1 (найдено E5T, исправлено E2 20.11): неполный набор в выходном дне (сб: у IMOEX нет файла) пн 11-16 не блокирует; выходной не канонический день."""
    make_fwd2(tmp_path, skip={("IMOEX", "2026-11-14")})                   # суббота: без файла IMOEX (нет баров 18:40 → E1 `_main` не пишет)
    s = S.Src2(paths2(tmp_path, lock=True))
    assert len(s.begins("SBER", "2026-11-16")) > 0 and len(s.begins("IMOEX", "2026-11-16")) > 0
    assert pd.Timestamp("2026-11-14") not in s.index_days("2026-11-16") and pd.Timestamp("2026-11-16") in s.index_days("2026-11-16")


@pytest.mark.parametrize("inst,day", [("IMOEX", "2026-11-13"), ("SBER", "2026-11-13"), ("AFLT", "2026-11-12")])
def test_incomplete_weekday_still_refused_also_for_later_cut(tmp_path, inst, day):
    """Будний неполный день по-прежнему отказ (Д4): и на самом дне, и на любом более позднем cut (пн 11-16), даже когда суббота тоже неполна. Читает инструмент, у которого файл дня ЕСТЬ."""
    make_fwd2(tmp_path, skip={(inst, day), ("IMOEX", "2026-11-14")})
    s = S.Src2(paths2(tmp_path, lock=True))
    reader = "AFLT" if inst == "SBER" else "SBER"
    refuses(IO.Refusal, s.begins, reader, "2026-11-16")
    refuses(IO.Refusal, s.begins, reader, day)


@pytest.mark.xfail(strict=True, reason="E5T-D2 (минор, не из правок 20.11): `_days(inst)` берёт дни из строк манифеста самого инструмента, поэтому будний день без файла у САМОГО читаемого инструмента не виден ему "
                   "(begins('SBER') отдаёт ряд без дня 13.11, пока SBER не отказан по соседу); цепочка читает все 18 инструментов, и отказ даёт любой сосед — на выпуск не влияет")
def test_weekday_hole_of_the_read_instrument_itself_is_refused(tmp_path):
    make_fwd2(tmp_path, skip={("SBER", "2026-11-13")})
    refuses(IO.Refusal, S.Src2(paths2(tmp_path, lock=True)).begins, "SBER", "2026-11-16")


def test_otk2_two_different_sha_for_one_file_refused(fwd2):
    rows = [json.loads(x) for x in (fwd2 / "fwd2/manifest.jsonl").read_text().splitlines()]
    r = next(x for x in rows if x["secid"] == "SBER" and x["day"] == "2026-11-12")
    manifest_append(fwd2 / "fwd2", {**{k: v for k, v in r.items() if k != "prev"}, "sha256": "0" * 64})
    refuses(IO.Refusal, S.Src2(paths2(fwd2, lock=True)).begins, "SBER", CUT)


def test_otk2_schema_of_file_must_match_r2(fwd2):
    p = day_file(fwd2, "SBER", "2026-11-12")
    pd.read_parquet(p).assign(extra=1.0).to_parquet(p, index=False)
    resync_manifest(fwd2)
    refuses(IO.Refusal, S.Src2(paths2(fwd2, lock=True)).bars, "SBER", CUT)


def test_files_used_ignores_later_days_and_unlisted_file(fwd2):
    s = S.Src2(paths2(fwd2, lock=True))
    fu = s.files_used(CUT)
    assert any("2026-11-12" in k for k in fu) and not any(x in k for k in fu for x in ("2026-11-13", "2026-11-14", "2026-11-16"))
    day_bars("2026-11-17", 5).to_parquet(day_file(fwd2, "SBER", "2026-11-17"), index=False)      # файл вне манифеста — недоверенный
    s2 = S.Src2(paths2(fwd2, lock=True))
    assert s2.files_used(CUT) == fu and s2.last_session() == pd.Timestamp("2026-11-16")
    assert len(s2.files_used("2026-11-13")) > len(fu)
    assert all(v == IO.sha_file(IO.ROOT / k) if not k.startswith("/") else v == IO.sha_file(k) for k, v in fu.items() if "fwd2" in k)


def test_last_session_from_manifest_no_hardcode(tmp_path):
    assert S.Src2(paths2(tmp_path)).last_session() == S.R2_END       # манифеста нет — граница r2
    make_fwd2(tmp_path, days=["2026-11-11"], insts=("SBER",))        # у IMOEX дня нет — день не последний
    assert S.Src2(paths2(tmp_path)).last_session() == S.R2_END
    make_fwd2(tmp_path / "b", days=["2026-11-11", "2026-11-19"])
    assert S.Src2(paths2(tmp_path / "b")).last_session() == pd.Timestamp("2026-11-19")


def test_instruments_equal_loader_list():
    import sys
    sys.path.insert(0, str(IO.ROOT / "scripts/dannye"))
    import fwd2_m10_io as X
    assert S.INSTRUMENTS == ("SBER",) + tuple(X.M.INSTRUMENTS[:-1]) + ("IMOEX",) and len(S.INSTRUMENTS) == 18


def test_manifest_written_by_loader_e1_is_read(tmp_path):
    import datetime as dt
    import sys
    sys.path.insert(0, str(IO.ROOT / "scripts/dannye"))
    import fwd2_m10_io as X
    out = tmp_path / "fwd2"
    for inst in S.INSTRUMENTS:
        df = day_bars("2026-11-11", 3)
        p = X.day_path(out, inst, dt.date(2026, 11, 11), "main")
        X.write_atomic(p, df)
        X.manifest_append(out, dict(secid=inst, day="2026-11-11", kind="main", sha256=IO.sha_file(p), rows=len(df), first_begin=str(df.begin.min()), last_begin=str(df.begin.max()),
                                    loaded_at="2026-11-20T19:00:00", pages=1, delay_min=15, loader_sha256="x"))
    s = S.Src2(paths2(tmp_path, lock=True))
    assert s.last_session() == pd.Timestamp("2026-11-11") and len(s.bars("SBER", "2026-11-11")) > 0     # ключ писателя E1 = ключ читателя (№ 172)
