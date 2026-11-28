"""Р5-FIXV2 (класс б): после выпуска FIX роли S2 уже в манифесте — кандидаты S2 не дублируются в таблице сложности V2."""
import json

from models_v2.gl3v.stat import slozhnost2 as G, slozhnost2_rows as R


def _snap():
    return json.loads(G.SNAP.read_text(encoding="utf-8"))


def test_version_appears_once_per_model_and_horizon():
    rows = R.build_rows(_snap())
    keys = [(r["h"], r["model"], r["version"]) for r in rows]
    assert len(keys) == len(set(keys)), sorted({k for k in keys if keys.count(k) > 1})


def test_s2_candidate_in_fix_is_not_repeated_as_waiting():
    snap = _snap()
    in_fix = {(int(h), v["model"], v["series_id"]) for h, m in snap["fix"].items() for v in m["versions"]}
    rows = R.build_rows(snap)
    for h, m, vid in R.S2C:
        n = sum(1 for r in rows if (r["h"], r["model"], r["version"]) == (h, m, vid))
        assert n == 1, (h, m, vid)
        waiting = [r for r in rows if (r["h"], r["model"], r["version"]) == (h, m, vid) and r["status"].startswith("ждёт проверки")]
        assert not waiting or (h, m, vid) not in in_fix


def test_candidate_not_in_fix_still_listed_once(monkeypatch):
    """Мутация: кандидат, которого нет в манифесте, по-прежнему даёт строку «ждёт проверки» (правка не выбрасывает все S2)."""
    snap = _snap()
    ver = snap["fix"]["22"]["versions"]
    snap["fix"]["22"]["versions"] = [v for v in ver if v["series_id"] != "T2S2.K3"]
    rows = [r for r in R.build_rows(snap) if (r["h"], r["model"], r["version"]) == (22, "XGBoost", "T2S2.K3")]
    assert len(rows) == 1 and rows[0]["status"].startswith("ждёт проверки")
