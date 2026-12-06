"""Ц11л: вариант карточки с `"kontrol": true` и его двойник не идут в `--kandidaty`; печатается строка «контроль, не кандидат»."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvojniki as DJ  # noqa: E402
import c_reestr as RE  # noqa: E402
import test_c_dvojniki as T  # noqa: E402


def _karta_s_kontrolem(kd, imya, stroki, kontrol_idx):
    kd.mkdir(exist_ok=True)
    var = []
    for i, r in enumerate(stroki, 1):
        v = {"nomer": 1000 + i, "opisanie": json.loads(r["opisanie"])}
        if i in kontrol_idx:
            v["kontrol"] = True
        var.append(v)
    (kd / f"{imya}_varianty.json").write_text(json.dumps({"v": 1, "kartochka": imya, "krug": 10, "dopusk": DJ.DOPUSK_DVOJNIKA, "varianty": var}), encoding="utf-8")


def test_kontrol_ne_kandidat(tmp_path):
    T._ryady()
    kd, cel = tmp_path / "kart", tmp_path / "cel"
    a, b = T._stroka_h(0.11, 0.30, "C10d"), T._stroka_h(0.12, 0.40, "C10d")      # a — лучше по мере, но контроль
    _karta_s_kontrolem(kd, "C10d", [a, b], {1})
    for r in (a, b):
        RE.dopisat(r, cel)
    res = DJ.kandidaty(["C10d"], papka=cel, papka_kart=kd, **T.mody())
    assert T._hashi(res) == [b["hash"]] and T._vzyato(res) == [12]
    assert [r["hash"] for r in res["kontrol"]["S5"]] == [a["hash"]]
    assert f"S5: контроль, не кандидат: № реестра 1, № карт. 11, hash {a['hash']}" in res["tekst"]


def test_dvojniki_perenosit_kontrol(tmp_path):
    kd = T._karta_istochnik(tmp_path / "kart")
    k = json.loads((kd / "C7_varianty.json").read_text(encoding="utf-8"))
    k["varianty"][0]["kontrol"] = True
    (kd / "C7_varianty.json").write_text(json.dumps(k), encoding="utf-8")
    RE.dopisat(T._stroka_c7(1, 1.0), tmp_path / "cel")                                # номер в карточке 1 — контроль
    RE.dopisat(T._stroka_c7(2, 1.0), tmp_path / "cel")                                # номера 2 в карточке нет — не контроль
    m = T.mody()
    m["dvizhok"] = T.DvizhokDvojnikov()
    m["pokaz"] = T.Lin(lambda x: abs(x - 0.37))
    res = DJ.dvojniki("C7", "C7d", papka=tmp_path / "cel", papka_kart=kd, **m)
    assert {v["nomer"]: v.get("kontrol") for v in res["kartochka"]["varianty"]} == {1001: True, 1002: None}


def test_kontrol_ne_chitaetsya_mutaciya(tmp_path, monkeypatch):
    """Мутация «ключ не читается»: без чтения `kontrol` контрольный вариант попадает в кандидаты — тест выше обязан упасть."""
    monkeypatch.setattr(DJ, "_hashi_kontrolya", lambda *a, **k: set())
    with pytest.raises(AssertionError):
        test_kontrol_ne_kandidat(tmp_path)
