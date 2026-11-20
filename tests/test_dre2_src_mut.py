"""E5T / лист E2, мутанты `dre2_src` (копии модуля в DRE2_MUT_DIR). Каждая проверка проходит на боевом модуле и падает на копии. Корень синтетического fwd2 — фикстура `fwd2` (tmp)."""
import contextlib
import json
import shutil

import pandas as pd
import pytest

from dre2_helpers import IO, assert_caught, day_file, fwd2, fwd2_template, guard, make_fwd2, manifest_append, paths2, refuses  # noqa: F401
from models_v2.s17 import fwd_src as FS

CUT = "2026-11-12"
src2 = lambda m, root, lock=True: m.Src2(paths2(root, lock=lock))  # noqa: E731


@contextlib.contextmanager
def spy_reads():
    calls, real = [], pd.read_parquet
    pd.read_parquet = lambda p, *a, **k: (calls.append((str(p), k.get("columns"))), real(p, *a, **k))[1]
    try:
        yield calls
    finally:
        pd.read_parquet = real


def c_lock(m, root):
    refuses(FS.SealedError, src2(m, root, lock=False).bars, "SBER", CUT)


def c_lock_before_read(m, root):
    with spy_reads() as calls:
        refuses(FS.SealedError, src2(m, root, lock=False).bars, "SBER", CUT)
    bad = [c for c in calls if str(root) in c[0] and c[1] != ["begin"]]
    assert not bad, "цены fwd2 прочитаны до проверки замка (№ 30): %s" % bad[:1]


def c_sha(m, root):
    p = day_file(root, "SBER", "2026-11-12")
    df = pd.read_parquet(p)
    df.loc[3, "close"] += 1
    df.to_parquet(p, index=False)
    refuses(IO.Refusal, src2(m, root).begins, "SBER", CUT)


def c_missing(m, root):
    day_file(root, "SBER", "2026-11-12").unlink()
    refuses(IO.Refusal, src2(m, root).begins, "SBER", CUT)


def c_cut(m, root):
    b = src2(m, root).begins("SBER", "2026-11-11")["begin"]
    assert b.max() == pd.Timestamp("2026-11-11 18:40")
    assert src2(m, root).bars("SBER", "2026-11-11")["begin"].max() == pd.Timestamp("2026-11-11 18:40")


def c_chain(m, root):
    mf = root / "fwd2/manifest.jsonl"
    mf.write_bytes(mf.read_bytes().replace(b'"rows": 54', b'"rows": 53', 1))
    refuses(IO.Refusal, src2(m, root).begins, "SBER", CUT)


def c_complete(m, tmp):
    make_fwd2(tmp, skip={("IMOEX", "2026-11-12")})
    refuses(IO.Refusal, src2(m, tmp).begins, "SBER", CUT)


def c_weekend_incomplete(m, tmp):
    make_fwd2(tmp, skip={("IMOEX", "2026-11-14")})
    assert len(src2(m, tmp).begins("SBER", "2026-11-16")) > 0, "неполный выходной день заблокировал Src2 (D1)"


def c_weekday_incomplete_later(m, tmp):
    make_fwd2(tmp, skip={("IMOEX", "2026-11-13"), ("IMOEX", "2026-11-14")})
    refuses(IO.Refusal, src2(m, tmp).begins, "SBER", "2026-11-16")


def c_files_used(m, root):
    fu = src2(m, root).files_used(CUT)
    assert not any(x in k for k in fu for x in ("2026-11-13", "2026-11-14", "2026-11-16")), "в входах дня d файлы дней > d (№ 178)"


def c_last(m, tmp):
    make_fwd2(tmp, days=["2026-11-11", "2026-11-19"])
    assert src2(m, tmp).last_session() == pd.Timestamp("2026-11-19")


def c_schema(m, root):
    p = day_file(root, "SBER", "2026-11-12")
    pd.read_parquet(p).assign(extra=1.0).to_parquet(p, index=False)
    from dre2_helpers import resync_manifest
    resync_manifest(root)
    refuses(IO.Refusal, src2(m, root).bars, "SBER", CUT)


def c_cache(m, root):
    s = src2(m, root)
    s.begins("SBER", CUT)
    rows = [json.loads(x) for x in (root / "fwd2/manifest.jsonl").read_text().splitlines()]
    r = next(x for x in rows if x["secid"] == "SBER" and x["day"] == "2026-11-12")
    manifest_append(root / "fwd2", {**{k: v for k, v in r.items() if k != "prev"}, "sha256": "0" * 64})
    refuses(IO.Refusal, s.begins, "SBER", CUT)           # тот же экземпляр: изменение манифеста обязано быть замечено


CASES = [
    ("lock_always_open", c_lock, [("return self.p2.lock.exists()", "return True")], True),
    ("read_before_lock", c_lock_before_read, [("        if not self.is_open_r3():\n            raise FS.SealedError(", "        self._new2(inst, cut, None)\n        if not self.is_open_r3():\n            raise FS.SealedError(")], True),
    ("sha_not_verified", c_sha, [("if sha_file(p) != want:", "if False:")], True),
    ("missing_file_not_refused", c_missing, [("if not p.is_file():", "if False:")], True),
    ("cut_not_applied", c_cut, [('parts.append(df[df["begin"] <= lim])', "parts.append(df)")], True),
    ("chain_not_verified", c_chain, [('if r["prev"] != (sha_bytes(raw[:pos]) if pos else EMPTY_SHA):', "if False:")], True),
    ("incomplete_day_accepted", c_complete, [("if miss:", "if False:")], False),
    ("weekend_completeness_required", c_weekend_incomplete, [("            if d.dayofweek >= 5:\n                continue\n", "            if False:\n                continue\n")], False),
    ("weekend_skip_for_all_days", c_weekday_incomplete_later, [("            if d.dayofweek >= 5:\n                continue\n", "            if True:\n                continue\n")], False),
    ("files_used_takes_later_days", c_files_used, [("for d in self._days(inst, cut):\n                p = self._verified(inst, d)", "for d in self._days(inst, pd.Timestamp('2100-01-01')):\n                p = self._verified(inst, d)")], True),
    ("last_session_hardcoded", c_last, [("return max(both | {R2_END})", "return pd.Timestamp('2026-11-10')")], False),
    ("schema_not_checked", c_schema, [("if columns is None and {c: str(t) for c, t in df.dtypes.items()} != SCHEMA:", "if False:")], True),
    ("manifest_cache_forever", c_cache, [("if self._mf and self._mf[0] == st:", "if self._mf:")], True),
]


@pytest.mark.parametrize("tag,check,edits,use_template", CASES, ids=[c[0] for c in CASES])
def test_src_mutant_is_caught(tag, check, edits, use_template, fwd2_template, tmp_path):
    n = iter(range(9))

    def fresh(m):        # каждый прогон проверки (боевой и мутант) — на свежей копии каталога
        root = tmp_path / ("r%d" % next(n))
        root.mkdir()
        if use_template:
            shutil.copytree(fwd2_template / "fwd2", root / "fwd2")
        check(m, root)
    assert_caught(fresh, "dre2_src", edits, tag)
