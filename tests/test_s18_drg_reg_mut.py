"""RG, T1: мутанты регистрации `drg_reg` (CARD разд. 7: N = числу строк № 103, максимум по ключам № 178, N из ключа DR 1091; запись до отказа № 174; реестр по позиции № 164) — копии в scratchpad `rgt1/`."""
from __future__ import annotations

import pytest
import s18_drg_helpers as H
import s18_drg_reg_checks as G

from models_v2.s18 import drg_reg as REG


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


KEY = "    key = dict(registered_at=now, n=N,"
IDS = 'ids = set(pd.read_csv(ps.trials, comment="#", dtype=str, keep_default_na=False)["id"])'
MUT = {
    ("n_iz_klyucha_dr_1091", "success"): [("N, NW = N_BASE + ROWS, 3953", "N, NW = 1091, 3953")],
    ("n_chislo_strok", "success"): [(KEY, "    key = dict(registered_at=now, n=len(ids) + ROWS,")],
    ("n_maksimum_po_klyucham", "success"): [(KEY, '    key = dict(registered_at=now, n=max(v["n"] for v in cp.values() if isinstance(v, dict) and "n" in v),')],
    ("n_wide_chislo_strok", "success"): [("n_wide=NW,", "n_wide=len(ids) + 2 * ROWS,")],
    ("ostalnye_klyuchi_ne_pobitno", "success"): [("    cp[R.KEY] = key", "    cp[R.KEY] = key\n    cp.pop(sorted(cp)[0])")],
    ("perezapis_trials_vmesto_dopisyvaniya", "success"): [('trials=prior.decode("utf-8") + ("" if prior.endswith(b"\\n") else "\\n") + txt', "trials=txt")],
    ("reestr_po_pozicii_hvost", "success"): [(IDS, IDS[:-1] + '.tail(1))')],
    ("reestr_po_pozicii_hvost5", "refusals"): [(IDS, IDS[:-1] + ".tail(5))")],      # RG-e в середине файла не виден — отказ «уже зарегистрированы» обязан идти по id где угодно
    ("zapis_do_otkaza_admit", "refusals"): [('    if p["admit"]:', '    ps.trials.write_text(p["trials"], encoding="utf-8")\n    if p["admit"]:')],
    ("zapis_ckpt_do_otkaza", "refusals"): [('    if p["admit"]:', '    ps.ckpt.with_name(ps.ckpt.name + ".tmp").write_text(p["ckpt"], encoding="utf-8")\n    if p["admit"]:')],
    ("bez_otkaza_po_admit", "refusals"): [('    if p["admit"]:', "    if False:")],
    ("bez_otkaza_klyuch_est", "refusals"): [('out += ["ключ %s уже есть" % R.KEY] if R.KEY in cp else []', "out += []")],
    ("bez_otkaza_id_est", "refusals"): [('out += ["уже зарегистрированы: %s" % sorted(set(R.IDS) & ids)] if set(R.IDS) & ids else []', "out += []")],
    ("bez_otkaza_format", "refusals"): [('out += ["CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys"] if _dump(cp) != raw else []', "out += []")],
    ("bez_otkaza_w15_n", "refusals"): [('if (v.get("n"), v.get("n_wide")) != (N_W15, NW_W15)]', "if False]")],
    ("bez_otkaza_net_w15", "refusals"): [('out += ["нет ключей S.W15.*.registered"] if not w15 else []', "out += []")],
    ("bez_otkaza_net_fwd", "refusals"): [("if not set(FWD) <= ids else []", "if False else []")],
    ("bez_otkaza_vyhody_est", "refusals"): [("any(p.is_file() for p in ps.out.rglob(\"*\")) else []", "False else []")],
    ("bez_otkaza_reg_card", "refusals"): [('if reg.get("card_sha256") != R.sha(ps.doc / "CARD.md"):', "if False:")],
    ("bez_otkaza_reg_rol", "refusals"): [('if r.get("id") in ROLES and r.get("role") != ROLES[r["id"]]]', "if False]")],
    ("bez_otkaza_reg_pustoe_pole", "refusals"): [("for f in COLS[:5] if not (isinstance(r.get(f), str) and r[f].strip())]", "for f in COLS[:5] if False]")],
    ("bez_otkaza_reg_v", "refusals"): [('reg.get("v") == "drg-reg-1" and ', "")],
    ("bez_otkaza_admit_v", "refusals"): [('ad.get("v") == "drg-admit-1" and ', "")],
}


@pytest.mark.parametrize("name,sc", sorted(MUT))
def test_reg_mutant_caught(name, sc, tmp_path):
    fn = G.success if sc == "success" else G.refusals
    fn(REG, tmp_path / "honest")                       # честный модуль проходит сценарий
    M = H.mutant("drg_reg", MUT[(name, sc)], name)
    with pytest.raises(H.CAUGHT):
        fn(M, tmp_path / "mut")
