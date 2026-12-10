"""
Unit tests for the RCS validation suite: manifest, generated testmods, helpers and scorecard.

Run from this directory with:  python -m pytest -q
"""

import filecmp
import os
import re
import xml.etree.ElementTree as ET

import pytest

import rcs_perts
import rcs_validate

HERE = os.path.dirname(os.path.abspath(__file__))
SRCROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
DEFAULTS_XML = os.path.join(SRCROOT, "components", "eamxx", "cime_config",
                            "namelist_defaults_eamxx.xml")
TESTS_PY = os.path.join(SRCROOT, "cime_config", "tests.py")


@pytest.fixture(scope="module", name="manifest")
def fixture_manifest():
    return rcs_validate.load_manifest()


# --------------------------------------------------------------------------------------------------
# Manifest, testmods and suites stay in sync
# --------------------------------------------------------------------------------------------------
def test_generated_testmods_match_committed(manifest, tmp_path):
    rcs_validate.gen_testmods(manifest, root=str(tmp_path))
    for case in manifest["cases"]:
        rel = rcs_validate.case_dir_rel(manifest, case)
        for fname in ("include_user_mods", "shell_commands"):
            committed = os.path.join(rcs_validate.TESTMODS_ROOT, rel, fname)
            assert filecmp.cmp(committed, str(tmp_path / rel / fname), shallow=False), (
                f"{rel}/{fname} is stale; run rcs-validate gen-testmods"
            )


def test_suites_list_every_case(manifest):
    with open(TESTS_PY, encoding="utf-8") as f:
        text = f.read()
    for case in manifest["cases"]:
        assert rcs_validate.case_testmods(manifest, case) in text


def test_expected_case_counts(manifest):
    by_expect = {}
    for case in manifest["cases"]:
        by_expect.setdefault(case["expect"], []).append(case["name"])
    roundoff = [n for n in by_expect["pass"] if n.startswith("roundoff_")]
    assert len(roundoff) == 20
    assert "pe_layout" in by_expect["pass"]
    assert {"tms_off", "autoconv_x0p5"} <= set(by_expect["fail"])
    assert {"gwd_off", "zm_after_mam"} <= set(by_expect["info"])


def _default_value(scoped_name):
    """Find the default text of proc::param in namelist_defaults_eamxx.xml (no selectors)."""
    proc, param = scoped_name.split("::")
    root = ET.parse(DEFAULTS_XML).getroot()
    for node in root.iter(proc):
        for child in node:
            if child.tag == param and not (set(child.attrib) - {"type", "doc", "constraints"}):
                return child.text.strip()
    raise KeyError(scoped_name)


def test_roundoff_changes_survive_text_round_trip(manifest):
    for case in manifest["cases"]:
        for name, factor in case.get("config", {}).get("param_scale", {}).items():
            old = _default_value(name)
            new = rcs_perts.scaled_value(old, factor)
            if factor == 0.0:
                assert float(new) == 0.0
            else:
                assert float(new) != float(old), (name, old, new)
                assert abs(float(new) / float(old) - factor) < 1e-15


# --------------------------------------------------------------------------------------------------
# rcs_perts helpers used at setup time
# --------------------------------------------------------------------------------------------------
NML = """
<namelist_defaults>
  <physics>
    <atm_procs_list>rayleigh_friction,zm,gw,mac_aero_mic,spc,rrtmgp,cosp</atm_procs_list>
  </physics>
  <mac_aero_mic><atm_procs_list type="array(string)">tms,shoc,cld_fraction,spa,p3</atm_procs_list>
  </mac_aero_mic>
</namelist_defaults>
"""


def test_procs_in_namelist():
    procs = rcs_perts.procs_in_namelist(NML)
    assert {"zm", "gw", "tms", "p3", "mac_aero_mic"} <= procs


def test_zm_swap_order():
    procs = rcs_perts.parse_proc_list("rayleigh_friction,zm,gw,mac_aero_mic,spc,rrtmgp,cosp")
    procs = rcs_perts.move_proc(procs, "zm", "mac_aero_mic")
    procs = rcs_perts.move_proc(procs, "gw", "zm")
    assert procs == ["rayleigh_friction", "mac_aero_mic", "zm", "gw", "spc", "rrtmgp", "cosp"]
    assert rcs_perts.parse_proc_list("['a', 'b']") == ["a", "b"]
    with pytest.raises(ValueError):
        rcs_perts.move_proc(procs, "tms", "zm")


def test_swap_testmods():
    old = ("rcs_val_x/RCS_Vmct_C32.ne4pg2_ne4pg2.F2010xx-BETA.pm-gpu_gnugpu."
           "eamxx-rcs_val-tms_off")
    new = rcs_perts.swap_testmods(old, "eamxx-rcs_val-control")
    assert new == ("rcs_val_x/RCS_Vmct_C32.ne4pg2_ne4pg2.F2010xx-BETA.pm-gpu_gnugpu."
                   "eamxx-rcs_val-control")


def test_salt_changes_seeds_but_empty_salt_does_not():
    h = "abc"
    unsalted = rcs_perts.member_seed(h, "test", "m01", 1)
    assert unsalted == rcs_perts.member_seed(h, "test", "m01", 1, "")
    a = set(rcs_perts.ensemble_seeds(h, "test", "m01", 32, "run1").values())
    b = set(rcs_perts.ensemble_seeds(h, "test", "m01", 32, "run2").values())
    assert not a & b


# --------------------------------------------------------------------------------------------------
# Outcome classification and scorecard
# --------------------------------------------------------------------------------------------------
def _status(name, run="PASS", baseline="PASS"):
    lines = [f"PASS {name} CREATE_NEWCASE", f"PASS {name} SETUP", f"PASS {name} MODEL_BUILD",
             f"{run} {name} RUN"]
    if baseline:
        lines.append(f"{baseline} {name} BASELINE")
    return "\n".join(lines) + "\n"


def test_classify():
    p = rcs_validate.parse_teststatus
    assert rcs_validate.classify(p(_status("t"))) == "PASS"
    assert rcs_validate.classify(p(_status("t", baseline="FAIL"))) == "FAIL"
    assert rcs_validate.classify(p(_status("t", run="FAIL", baseline=None))) == "ERROR"
    assert rcs_validate.classify(p(_status("t", baseline=None))) == "PEND"
    assert rcs_validate.classify({"SETUP": "FAIL"}, "ERROR: RCS_VAL_NOT_APPLICABLE: x") == "N/A"
    # A comparison that raised is a crash, not a verdict
    crashed = _status("t", baseline=None) + "FAIL t BASELINE exception\n"
    assert rcs_validate.classify(p(crashed)) == "ERROR"


def test_scorecard_counts(manifest, tmp_path):
    def write(case_name, family, tid, baseline):
        case = next(c for c in manifest["cases"]
                    if c["name"] == case_name and c["family"] == family)
        tname = rcs_validate.test_name(manifest, case, "ne4pg2_ne4pg2", 32, "m", "c")
        # CIME inserts .C (compare) before the test id
        d = tmp_path / f"{tname}.C.{tid}"
        d.mkdir()
        (d / "TestStatus").write_text(_status(tname, baseline=baseline))

    for tid, null_res, tms_res in (("r1", "PASS", "FAIL"), ("r2", "FAIL", "FAIL"),
                                   ("r3", "PASS", "PASS")):
        write("null", "eamxx", tid, null_res)
        write("tms_off", "eamxx", tid, tms_res)
        write("autoconv_x0p5", "eamxx", tid, "FAIL")
    outcomes = rcs_validate.collect_outcomes(manifest, str(tmp_path), ["r1", "r2", "r3"])
    text = rcs_validate.scorecard(manifest, outcomes, ["r1", "r2", "r3"])
    assert "False-alarm rate (must-pass cases): 1/3" in text
    assert re.search(r"Miss rate \(must-fail cases\): +1/6", text)
    assert "p3_autoconversion x0.5   3/3" in text
