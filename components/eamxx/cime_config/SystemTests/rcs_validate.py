#!/usr/bin/env python3
"""
Validation suite for the RCS test itself.

The RCS test is only useful if it passes when the climate is unchanged and fails when it is
changed. This module runs a set of cases with known expected outcomes, all from one commit, and
scores the outcomes. The cases live in a manifest (testmods_dirs/eamxx/rcs_val/manifest.json);
each case is its family's control testmod plus one change.

Workflow for one repeat:
    1. create_test the family controls with -g, into a baseline named rcs_val_<test id>
    2. create_test every other case with -c against the same baseline name; each case
       compares against its family control (rcs_config 'baseline_testmod')
    3. scorecard reads TestStatus for that test id and compares outcomes with the manifest

Every repeat uses a new test id, and the validation testmods salt the seeds with the test id, so
repeats draw fresh ensembles and outcome rates can be accumulated across repeats.

Subcommands:
    gen-testmods   write the testmod directories from the manifest
    list           print the test names for a machine/compiler/grid
    launch         run steps 1 and 2 through create_test
    scorecard      print expected vs actual for one or more test ids
"""

import argparse
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TESTMODS_ROOT = os.path.join(HERE, "..", "testdefs", "testmods_dirs")
RCS_VAL_DIR = os.path.join(TESTMODS_ROOT, "eamxx", "rcs_val")
MANIFEST = os.path.join(RCS_VAL_DIR, "manifest.json")
SRCROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

NOT_APPLICABLE_MARKER = "RCS_VAL_NOT_APPLICABLE"
PRE_COMPARE_PHASES = (
    "CREATE_NEWCASE", "XML", "SETUP", "SHAREDLIB_BUILD", "MODEL_BUILD", "SUBMIT", "RUN",
)


# --------------------------------------------------------------------------------------------------
# Manifest and test names
# --------------------------------------------------------------------------------------------------
def load_manifest(path=MANIFEST):
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    seen = set()
    for case in manifest["cases"]:
        key = (case["family"], case["name"])
        if key in seen:
            raise ValueError(f"Duplicate case {key} in {path}")
        if case["family"] not in manifest["families"]:
            raise ValueError(f"Case {key} has unknown family")
        if case["expect"] not in manifest["expect_meaning"]:
            raise ValueError(f"Case {key} has unknown expect '{case['expect']}'")
        seen.add(key)
    for fam in manifest["families"]:
        if (fam, "control") not in seen:
            raise ValueError(f"Family {fam} has no control case")
    return manifest


def case_testmods(manifest, case):
    return f"{manifest['families'][case['family']]['testmods_prefix']}-{case['name']}"


# pylint: disable=too-many-arguments, too-many-positional-arguments
def test_name(manifest, case, grid, members, machine, compiler):
    fam = manifest["families"][case["family"]]
    return (f"{manifest['testcase']}_C{members}.{grid}.{fam['compset']}."
            f"{machine}_{compiler}.{case_testmods(manifest, case)}")


def select_cases(manifest, families=None, names=None):
    out = []
    for case in manifest["cases"]:
        if families and case["family"] not in families:
            continue
        if names and case["name"] not in names and case["expect"] != "control":
            continue
        out.append(case)
    return out


# --------------------------------------------------------------------------------------------------
# Testmod generation
# --------------------------------------------------------------------------------------------------
def _json_heredoc(filename, payload):
    body = json.dumps(payload, indent=1)
    return f"cat > {filename} <<'RCS_VAL_EOF'\n{body}\nRCS_VAL_EOF\n"


def case_dir_rel(manifest, case):
    """
    Testmod directory of a case, relative to testmods_dirs.

    The testmods name maps to a path by CIME's rule (single hyphen = path separator), so
    'eamxx-rcs_val-tms_off' lives in eamxx/rcs_val/tms_off.
    """
    return os.path.join(*case_testmods(manifest, case).split("-"))


def gen_testmods(manifest, root=TESTMODS_ROOT):
    """Write each case's {include_user_mods,shell_commands} under root; returns paths written."""
    written = []
    controls = {c["family"]: c for c in manifest["cases"] if c["expect"] == "control"}
    for case in manifest["cases"]:
        fam = manifest["families"][case["family"]]
        case_dir = os.path.join(root, case_dir_rel(manifest, case))
        os.makedirs(case_dir, exist_ok=True)

        header = (
            "#!/bin/bash\n"
            "# Generated from rcs_val/manifest.json by rcs_validate.py gen-testmods; "
            "edit the manifest, not this file.\n"
            f"# {case['description']}\n\n"
        )
        if case["expect"] == "control":
            include = os.path.relpath(os.path.join(root, "eamxx", "perturb"), case_dir) + "\n"
            cfg = {
                "salt_with_testid": True,
                "baseline_testmod": f"{fam['testmods_prefix']}-control",
            }
            reqs = sorted(set(fam.get("requires", [])) | set(case.get("requires", [])))
            if reqs:
                cfg["requires_procs"] = reqs
            body = _json_heredoc("rcs_config.json", cfg)
        else:
            control_dir = os.path.join(root, case_dir_rel(manifest, controls[case["family"]]))
            include = os.path.relpath(control_dir, case_dir) + "\n"
            cfg = dict(case.get("config", {}))
            reqs = sorted(set(case.get("requires", [])) | set(fam.get("requires", [])))
            if reqs:
                cfg["requires_procs"] = reqs
            body = _json_heredoc("rcs_config_case.json", cfg)
            if case.get("shell"):
                body += "\n" + "\n".join(case["shell"]) + "\n"

        with open(os.path.join(case_dir, "include_user_mods"), "w", encoding="utf-8") as f:
            f.write(include)
        sc_path = os.path.join(case_dir, "shell_commands")
        with open(sc_path, "w", encoding="utf-8") as f:
            f.write(header + body)
        os.chmod(sc_path, 0o755)
        written.append(case_dir)
    return written


# --------------------------------------------------------------------------------------------------
# Outcome classification
# --------------------------------------------------------------------------------------------------
def parse_teststatus(text):
    """
    Return {phase: status} from a CIME TestStatus file.

    CIME marks a phase that raised an exception as FAIL with the comment 'exception'; that is
    returned as ERROR so a crash is not mistaken for a verdict.
    """
    phases = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] in ("PASS", "FAIL", "PEND", "DIFF", "NLFAIL"):
            status = parts[0]
            if status == "FAIL" and parts[3:4] == ["exception"]:
                status = "ERROR"
            phases[parts[2]] = status
    return phases


def classify(phases, log_text=""):
    """
    Map one test's phases to PASS, FAIL, ERROR, N/A or PEND.

    PASS/FAIL are the RCS verdict (the BASELINE phase). ERROR is a failure before the comparison
    (setup, build, run) or an exception during the comparison itself. N/A is a case whose
    required processes are not in the compset.
    """
    if NOT_APPLICABLE_MARKER in log_text:
        return "N/A"
    if any(phases.get(p) in ("FAIL", "ERROR") for p in PRE_COMPARE_PHASES):
        return "ERROR"
    status = phases.get("BASELINE")
    if status == "ERROR":
        return "ERROR"
    if status == "PASS":
        return "PASS"
    if status == "FAIL":
        return "FAIL"
    return "PEND"


def score(expect, outcome):
    """Return 'ok', 'false_alarm', 'miss' or '' (not scored)."""
    if outcome not in ("PASS", "FAIL"):
        return ""
    if expect == "pass":
        return "ok" if outcome == "PASS" else "false_alarm"
    if expect == "fail":
        return "ok" if outcome == "FAIL" else "miss"
    return ""


def collect_outcomes(manifest, test_root, test_ids):
    """
    Return {(family, name): {test_id: outcome}} for every non-control case found on disk.
    """
    by_testmods = {case_testmods(manifest, c): c for c in manifest["cases"]}
    out = defaultdict(dict)
    for tid in test_ids:
        for status_file in glob.glob(os.path.join(test_root, f"*.{tid}", "TestStatus")):
            case_dir = os.path.dirname(status_file)
            # CIME inserts .C (compare) or .G (generate) before the test id
            parts = os.path.basename(case_dir)[: -len(f".{tid}")].split(".")
            if parts[-1] in ("C", "G", "GC", "CG"):
                parts = parts[:-1]
            testmods = parts[-1]
            case = by_testmods.get(testmods)
            if case is None or case["expect"] == "control":
                continue
            with open(status_file, "r", encoding="utf-8") as f:
                phases = parse_teststatus(f.read())
            log_text = ""
            log_file = os.path.join(case_dir, "TestStatus.log")
            if os.path.isfile(log_file):
                with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                    log_text = f.read()
            out[(case["family"], case["name"])][tid] = classify(phases, log_text)
    return out


# pylint: disable=too-many-locals
def scorecard(manifest, outcomes, test_ids):
    """Return the scorecard as text."""
    lines = []
    cases = [c for c in manifest["cases"] if c["expect"] != "control"]
    width = max(len(f"{c['family']}/{c['name']}") for c in cases)
    head = f"{'case':{width}s}  {'expect':7s}  " + "  ".join(f"{t[-10:]:>10s}" for t in test_ids)
    head += "   fail/n"
    lines += [head, "-" * len(head)]

    totals = defaultdict(lambda: [0, 0])
    ladder = defaultdict(lambda: [0, 0])
    for case in cases:
        key = (case["family"], case["name"])
        res = outcomes.get(key, {})
        row = [res.get(t, "-") for t in test_ids]
        scored = [r for r in row if r in ("PASS", "FAIL")]
        n_fail = sum(r == "FAIL" for r in scored)
        marks = []
        for r in row:
            s = score(case["expect"], r)
            marks.append(f"{r}{'!' if s in ('false_alarm', 'miss') else ''}")
        lines.append(f"{case['family'] + '/' + case['name']:{width}s}  {case['expect']:7s}  "
                     + "  ".join(f"{m:>10s}" for m in marks)
                     + f"   {n_fail}/{len(scored)}")
        totals[case["expect"]][0] += n_fail
        totals[case["expect"]][1] += len(scored)
        if case.get("ladder"):
            ladder[(case["ladder"], case["level"])][0] += n_fail
            ladder[(case["ladder"], case["level"])][1] += len(scored)

    lines += ["",
              "'!' marks a false alarm (must-pass that failed) or a miss (must-fail that passed)",
              ""]
    fa, n_pass = totals["pass"]
    hit, n_fail_cases = totals["fail"]
    lines.append(f"False-alarm rate (must-pass cases): {fa}/{n_pass}"
                 + (f" = {fa / n_pass:.3f}" if n_pass else ""))
    lines.append(f"Miss rate (must-fail cases):        {n_fail_cases - hit}/{n_fail_cases}"
                 + (f" = {(n_fail_cases - hit) / n_fail_cases:.3f}" if n_fail_cases else ""))
    if ladder:
        lines += ["", "Ladders (FAIL fraction by level):"]
        for (name, level), (nf, n) in sorted(ladder.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            lines.append(f"  {name} x{level:<5g} {nf}/{n}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def _create_test(tests, mode, baseline_name, test_id, extra, wait):
    cmd = [os.path.join(SRCROOT, "cime", "scripts", "create_test"), *tests,
           mode, "-b", baseline_name, "-t", test_id, *extra]
    if wait:
        cmd.append("--wait")
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("gen-testmods", help="write testmod directories from the manifest")

    for name in ("list", "launch"):
        p = sub.add_parser(name)
        p.add_argument("--machine", required=True)
        p.add_argument("--compiler", required=True)
        p.add_argument("--grid", default="ne4pg2_ne4pg2")
        p.add_argument("--members", type=int, default=32)
        p.add_argument("--families", nargs="*", help="limit to these families")
        p.add_argument("--cases", nargs="*", help="limit to these case names (controls always run)")
        if name == "launch":
            p.add_argument("--test-id", required=True,
                           help="unique per repeat; also salts the seeds")
            p.add_argument("--no-wait-cases", action="store_true",
                           help="do not wait for the comparison cases to finish")
            p.add_argument("extra", nargs=argparse.REMAINDER,
                           help="arguments after -- go to create_test (e.g. --test-root, -p)")

    p = sub.add_parser("scorecard")
    p.add_argument("--test-root", required=True)
    p.add_argument("--test-ids", nargs="+", required=True)

    args = parser.parse_args(argv)
    manifest = load_manifest()

    if args.cmd == "gen-testmods":
        for d in gen_testmods(manifest):
            print(os.path.relpath(d, TESTMODS_ROOT))
        return 0

    if args.cmd in ("list", "launch"):
        cases = select_cases(manifest, args.families, args.cases)
        names = {
            kind: [test_name(manifest, c, args.grid, args.members, args.machine, args.compiler)
                   for c in cases if (c["expect"] == "control") == (kind == "controls")]
            for kind in ("controls", "cases")
        }
        if args.cmd == "list":
            for kind, tests in names.items():
                print(f"# {kind}")
                print("\n".join(tests))
            return 0
        extra = [a for a in args.extra if a != "--"]
        baseline = f"rcs_val_{args.test_id}"
        rc = _create_test(names["controls"], "-g", baseline, args.test_id, extra, wait=True)
        if rc != 0:
            print("Control generation failed; not launching the cases.", file=sys.stderr)
            return rc
        return _create_test(names["cases"], "-c", baseline, args.test_id, extra,
                            wait=not args.no_wait_cases)

    outcomes = collect_outcomes(manifest, args.test_root, args.test_ids)
    print(scorecard(manifest, outcomes, args.test_ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
