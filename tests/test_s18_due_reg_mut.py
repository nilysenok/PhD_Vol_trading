"""UE, Т-А: мутанты регистрации `due_reg` (STAT_PLAN разд. 4: N = числу строк № 103, максимум по ключам № 178, N из ключа RG 1098; запись до отказа № 174; реестр по позиции № 164; `--dry-run` пишет № 123; CLI без `__main__` № 187).
Копии модуля в scratchpad `ut_a/`; каждый мутант обязан уронить сценарий из `test_s18_due_reg.py`, честный модуль — пройти."""
from __future__ import annotations

import pytest
import s18_due_helpers as H
import test_s18_due_reg as T

KEY = "    key = dict(registered_at=now, n=N,"
IDS = 'ids = set(pd.read_csv(ps.trials, comment="#", dtype=str, keep_default_na=False)["id"])'
ADM = '    if p["admit"]:'
MUT = {
    ("n_iz_klyucha_rg_1098", "success"): [("N, NW = N_BASE + ROWS, NW_BASE + 2 * ROWS", "N, NW = 1098, 3953")],
    ("n_chislo_strok", "success"): [(KEY, "    key = dict(registered_at=now, n=len(ids) + ROWS,")],
    ("n_maksimum_po_klyucham", "success"): [(KEY, '    key = dict(registered_at=now, n=max(v["n"] for v in cp.values() if isinstance(v, dict) and "n" in v),')],
    ("n_wide_chislo_strok", "success"): [("n_wide=NW,", "n_wide=len(ids) + 2 * ROWS,")],
    ("n_base_podmenen", "success"): [("n_base=N_BASE,", "n_base=N,")],
    ("ostalnye_klyuchi_ne_pobitno", "success"): [("    cp[R.KEY] = key", "    cp[R.KEY] = key\n    cp.pop(sorted(cp)[0])")],
    ("perezapis_trials_vmesto_dopisyvaniya", "success"): [('trials=prior.decode("utf-8") + ("" if prior.endswith(b"\\n") else "\\n") + txt', "trials=txt")],
    ("registered_at_ne_now", "success"): [("registered_at=now, n=N,", 'registered_at="01.01.2000 00:00:00", n=N,')],
    ("admit_sha_pustoj", "success"): [("admit_sha256=R.sha(ps.admit),", "admit_sha256='',")],
    ("reg_sha_pustoj", "success"): [("reg_sha256=reg_sha,", "reg_sha256='',")],
    ("reestr_po_pozicii_hvost1", "refusals"): [(IDS, IDS[:-1] + ".tail(1))")],
    ("reestr_po_pozicii_hvost5", "refusals"): [(IDS, IDS[:-1] + ".tail(5))")],
    ("zapis_trials_do_otkaza_admit", "refusals"): [(ADM, '    ps.trials.write_text(p["trials"], encoding="utf-8")\n' + ADM)],
    ("zapis_ckpt_do_otkaza_admit", "refusals"): [(ADM, '    ps.ckpt.write_text(p["ckpt"], encoding="utf-8")\n' + ADM)],
    ("bez_otkaza_po_admit", "refusals"): [(ADM, "    if False:")],
    ("bez_otkaza_klyuch_est", "refusals"): [('out += ["ключ %s уже есть" % R.KEY] if R.KEY in cp else []', "out += []")],
    ("bez_otkaza_id_est", "refusals"): [('out += ["уже зарегистрированы: %s" % sorted(set(R.IDS) & ids)] if set(R.IDS) & ids else []', "out += []")],
    ("bez_otkaza_format", "refusals"): [('out += ["CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys"] if _dump(cp) != raw else []', "out += []")],
    ("bez_otkaza_rg_n", "refusals"): [('if (base.get("n"), base.get("n_wide")) != (N_BASE, NW_BASE) else []', "if False else []")],
    ("bez_otkaza_net_rg", "refusals"): [("if not isinstance(base, dict):", "if False:")],
    ("bez_otkaza_pozdnij_klyuch", "refusals"): [("if later else [])", "if False else [])")],
    ("bez_otkaza_vyhody_est", "refusals"): [('ps.out.exists() and any(p.is_file() for p in ps.out.rglob("*"))', "False")],
    ("bez_otkaza_reg_card", "refusals"): [('if reg.get("card_sha256") != R.sha(ps.doc / "CARD.md"):', "if False:")],
    ("bez_otkaza_reg_rol", "refusals"): [('if r.get("id") in ROLES and r.get("role") != ROLES[r["id"]]]', "if False]")],
    ("bez_otkaza_reg_id", "refusals"): [('if sorted(str(r.get("id")) for r in rows) != sorted(R.IDS):', "if False:")],
    ("bez_otkaza_reg_pustoe_pole", "refusals"): [("for f in COLS[:5] if not (isinstance(r.get(f), str) and r[f].strip())]", "for f in COLS[:5] if False]")],
    ("bez_otkaza_reg_v", "refusals"): [('reg.get("v") == "due-reg-1" and ', "")],
    ("bez_otkaza_reg_team", "refusals"): [('reg.get("team") == "UE" and ', "")],
    ("bez_otkaza_admit_v", "refusals"): [('ad.get("v") == "due-admit-1" and ', "")],
    ("dry_run_pishet", "dry"): [("    if not write:\n        return p\n", "")],
    ("cli_bez_main_guard", "cli"): [('if __name__ == "__main__":\n    sys.exit(main(sys.argv[1:]))', 'if False:\n    sys.exit(main(sys.argv[1:]))')],
}
SC = {"success": T.chk_success, "refusals": T.chk_refusals, "dry": T.chk_dry, "cli": T.chk_cli}


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


@pytest.mark.parametrize("sc", sorted(SC))
def test_honest_module_passes_scenario(sc, tmp_path):
    SC[sc](T.REG, tmp_path)


@pytest.mark.parametrize("name,sc", sorted(MUT))
def test_reg_mutant_caught(name, sc, tmp_path):
    M = H.mutant("due_reg", MUT[(name, sc)], name)
    with pytest.raises(H.CAUGHT):
        SC[sc](M, tmp_path)
