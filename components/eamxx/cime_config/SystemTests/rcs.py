"""
Reproducible Climate Statistics testing using multi-instance capability.

This test runs multiple EAMxx instances with different perturbation seeds
and uses statistical tests to verify that the climate state is identical
between different runs.

Two designs are available, selected by the 'design' entry of the RCS
configuration (see RCS_DEFAULTS below and the optional rcs_config.json in
CASEROOT):

- seasonal (default): one short run per start month (boreal winter and
  boreal summer by default). The first averaging chunks are discarded as
  spin-up and the rest are averaged, giving one value per member, per
  season, per latitude band. Each of those samples is iid across members.
  Every (variable, season, region, test) is one sub-test, and the overall
  decision applies one multiple-testing correction across the whole family.
- pooled: the legacy design, a 12-month run whose member x month global
  means are pooled into one sample per variable.

RCS inherits from SystemTestsCommon and only overrides:
- setup_phase (to check the multi-instance setup)
- run_phase (to run each season with per-instance seeds and output files)
- generate_baseline_phase (move needed hist files to baseline directory)
- compare_baseline_phase (to run the statistical tests)

RCS relies on two util files:
- rcs_perts.py: seeds, and functions to duplicate and modify yaml files
- rcs_stats.py: functions to conduct statistical testing
"""

import glob
import json
import logging
import sys
from pathlib import Path

import CIME.test_status
import CIME.utils
from CIME.status import append_testlog
from CIME.SystemTests.system_tests_common import SystemTestsCommon
from CIME.utils import expect

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------------
# Default configuration
#
# Any key can be overridden by an rcs_config.json file in CASEROOT, for example written by a
# testmod's shell_commands. Ensemble size is set by the test name (_C32 or _N32), not here.
# --------------------------------------------------------------------------------------------------
RCS_DEFAULTS = {
    # 'seasonal' (iid design) or 'pooled' (legacy member x month design)
    "design": "seasonal",
    # seasonal design: start months, start day, run length, spin-up discard and averaging chunk
    "start_months": [1, 7],
    "start_day": 1,
    "run_days": 40,
    "discard_days": 10,
    "avg_chunk_days": 10,
    # seasonal design: latitude bands, each [name, lat_min, lat_max]
    "regions": [
        ["global", -90.0, 90.0],
        ["sh_polar", -90.0, -60.0],
        ["sh_midlat", -60.0, -30.0],
        ["tropics", -30.0, 30.0],
        ["nh_midlat", 30.0, 60.0],
        ["nh_polar", 60.0, 90.0],
    ],
    # seasonal design: tests run on every sample, and the family-wide correction
    "tests": ["ks", "ttest"],
    "alpha": 0.01,
    "correction": "fdr",
    "max_failed": 0,
    # pooled design: run length in months, single test, correction over variables
    "pooled_months": 12,
    "pooled_test": "ks",
    "pooled_correction": "bonferroni",
    # seeds: 'hashed' (disjoint between baseline and test) or 'index' (legacy, seed = member)
    "seed_scheme": "hashed",
    # extra seed salt; with salt_with_testid the CIME test id is appended, so repeated
    # validation runs at one commit draw fresh seeds
    "seed_salt": "",
    "salt_with_testid": False,
    # validation cases: compare against the baseline of the same test with these testmods
    # (e.g. 'eamxx-rcs_val-v1-control') instead of the test's own baseline
    "baseline_testmod": None,
    # validation cases: processes that must be in the atm process tree, else the case is N/A
    "requires_procs": [],
    # validation cases: changes applied right after case.setup
    #   param_scale: {"tms::drag_scaling_factor": 0.5} scales the current value
    #   proc_move:   [{"group": "physics", "proc": "zm", "after": "mac_aero_mic"}]
    #   proc_remove: [{"group": "mac_aero_mic", "proc": "tms"}]
    #   atmchanges:  ["p3::do_ice_production=false"] passed to atmchange as is
    "param_scale": {},
    "proc_move": [],
    "proc_remove": [],
    "atmchanges": [],
}

# Marker that the validation scorecard reads to report a case as not applicable
NOT_APPLICABLE_MARKER = "RCS_VAL_NOT_APPLICABLE"

# CASEROOT/rcs_config*.json files are merged in name order, so a validation testmod can write
# rcs_config.json (shared settings) and rcs_config_case.json (its own change)
CONFIG_FILE_GLOB = "rcs_config*.json"
SEEDS_FILE_NAME = "rcs_seeds.json"


# pylint: disable=too-few-public-methods
class RCS(SystemTestsCommon):
    """Reproducible Climate Statistics Test using multi-instance capability"""

    # File pattern for multi-instance ensemble output files
    # Use ???? as placeholder for 4-digit instance number
    ENSEMBLE_FILE_PATTERN = "*.scream_????.h.AVERAGE.*.nc"
    # Seasonal design: {tag} is the season tag, e.g. m01
    SEASONAL_FILE_PATTERN = "*.scream_{tag}_????.h.AVERAGE.*.nc"

    # ----------------------------------------------------------------------------------------------
    # Configuration helpers
    # ----------------------------------------------------------------------------------------------
    def _rcs_config(self):
        """Return RCS_DEFAULTS updated with CASEROOT/rcs_config*.json, validated."""
        cfg = json.loads(json.dumps(RCS_DEFAULTS))
        caseroot = Path(self._case.get_value("CASEROOT"))
        for cfg_file in sorted(caseroot.glob(CONFIG_FILE_GLOB)):
            with open(cfg_file, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            unknown = sorted(set(user_cfg) - set(cfg))
            expect(not unknown, f"Unknown keys in {cfg_file}: {unknown}")
            cfg.update(user_cfg)

        expect(cfg["design"] in ("seasonal", "pooled"), f"Unknown design {cfg['design']}")
        expect(cfg["seed_scheme"] in ("hashed", "index"),
               f"Unknown seed_scheme {cfg['seed_scheme']}")
        if cfg["design"] == "seasonal":
            chunk = cfg["avg_chunk_days"]
            expect(chunk > 0, "avg_chunk_days must be positive")
            expect(cfg["run_days"] % chunk == 0 and cfg["discard_days"] % chunk == 0,
                   "run_days and discard_days must be multiples of avg_chunk_days")
            expect(cfg["run_days"] > cfg["discard_days"],
                   "run_days must be longer than discard_days")
            expect(len(set(cfg["start_months"])) == len(cfg["start_months"]),
                   "start_months must be unique")
        return cfg

    @staticmethod
    def _season_tag(month):
        return f"m{int(month):02d}"

    def _role(self):
        """'baseline' when generating a baseline, otherwise 'test'."""
        return "baseline" if self._case.get_value("GENERATE_BASELINE") else "test"

    def _seed_salt(self, cfg):
        salt = str(cfg["seed_salt"] or "")
        if cfg["salt_with_testid"]:
            testid = self._case.get_value("TEST_TESTID") or ""
            salt = f"{salt}:{testid}" if salt else testid
        return salt

    def _git_hash(self):
        srcroot = self._case.get_value("SRCROOT")
        commit = CIME.utils.get_current_commit(repo=srcroot)
        return commit.strip() if commit else "unknown"

    @staticmethod
    def _import_sibling(name):
        """Import rcs_perts or rcs_stats from this directory."""
        path = Path(__file__).parent / f"{name}.py"
        expect(path.exists(), f"Cannot find {name}.py at {path}")
        script_dir = str(Path(__file__).parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        # pylint: disable=import-outside-toplevel
        import importlib
        return importlib.import_module(name)

    def _patterns(self, cfg):
        if cfg["design"] == "pooled":
            return [self.ENSEMBLE_FILE_PATTERN]
        return [self.SEASONAL_FILE_PATTERN.replace("{tag}", self._season_tag(m))
                for m in cfg["start_months"]]

    # ----------------------------------------------------------------------------------------------
    # Phases
    # ----------------------------------------------------------------------------------------------
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    def setup_phase(
        self,
        clean=False,
        test_mode=False,
        reset=False,
        keep=False,
        disable_git=False,
    ):
        """setup phase implementation"""
        # first call the parent method and flush
        self.setup_indv(
            clean=clean,
            test_mode=test_mode,
            reset=reset,
            keep=keep,
            disable_git=disable_git,
        )
        self._case.flush()

        # get n_inst
        n_inst = int(self._case.get_value("NINST_ATM"))
        # we really don't want people to run this test with n_inst=1
        expect(
            n_inst > 1,
            f"NINST_ATM = {n_inst}. This test requires NINST_ATM > 1. "
            "Consider setting NINST_ATM > 1 in your env_run.xml "
            "or use _C# specifier in test name for a multi-driver "
            "multi-instance setup (producing # pelayout copies), "
            "or _N# for a single-driver multi-instance setup "
            "(dividing specified pelayout among # instances)."
        )
        # validate the configuration early, so a bad rcs_config.json fails at setup
        cfg = self._rcs_config()
        self._apply_case_changes(cfg)

    # ----------------------------------------------------------------------------------------------
    # Validation-case changes, applied once namelist_scream.xml exists
    # ----------------------------------------------------------------------------------------------
    def _atm_cmd(self, tool, args):
        """Run atmquery or atmchange in CASEROOT and return its stdout."""
        caseroot = self._case.get_value("CASEROOT")
        script = Path(self._case.get_value("SRCROOT")) / "components" / "eamxx" / "scripts" / tool
        cmd = " ".join([str(script)] + [f"'{a}'" for a in args])
        return CIME.utils.run_cmd_no_fail(cmd, from_dir=caseroot).strip()

    def _apply_case_changes(self, cfg):
        """Check required processes, then apply param_scale, proc_move and atmchanges."""
        if not any(cfg[k] for k in ("requires_procs", "param_scale", "proc_move",
                                    "proc_remove", "atmchanges")):
            return
        perts = self._import_sibling("rcs_perts")
        caseroot = Path(self._case.get_value("CASEROOT"))
        nml = caseroot / "namelist_scream.xml"
        expect(nml.is_file(), f"{nml} not found after case.setup")

        present = perts.procs_in_namelist(nml.read_text(encoding="utf-8"))
        missing = sorted(set(cfg["requires_procs"]) - present)
        expect(
            not missing,
            f"{NOT_APPLICABLE_MARKER}: this case needs atm processes {missing}, which are not "
            f"in this compset's process tree {sorted(present)}",
        )

        # atmchange edits env_run.xml (the change buffer); flush first and re-read after, so
        # this Case object neither clobbers nor misses those edits
        self._case.flush()
        log = []
        for name, factor in sorted(cfg["param_scale"].items()):
            old = self._atm_cmd("atmquery", ["--value", name])
            new = perts.scaled_value(old, factor)
            self._atm_cmd("atmchange", [f"{name}={new}"])
            now = self._atm_cmd("atmquery", ["--value", name])
            expect(float(factor) == 1.0 or float(now) != float(old),
                   f"{name} did not change: {old} -> {now} (factor {factor})")
            log.append(f"{name}: {old} -> {now}")
        for move in cfg["proc_move"]:
            key = f"{move['group']}::atm_procs_list"
            old = perts.parse_proc_list(self._atm_cmd("atmquery", ["--value", key]))
            new = perts.move_proc(old, move["proc"], move["after"])
            self._atm_cmd("atmchange", [f"{key}={','.join(new)}"])
            log.append(f"{key}: {','.join(old)} -> {','.join(new)}")
        for rm in cfg["proc_remove"]:
            key = f"{rm['group']}::atm_procs_list"
            old = perts.parse_proc_list(self._atm_cmd("atmquery", ["--value", key]))
            expect(rm["proc"] in old, f"{rm['proc']} is not in {key} = {old}")
            new = [p for p in old if p != rm["proc"]]
            self._atm_cmd("atmchange", [f"{key}={','.join(new)}"])
            log.append(f"{key}: {','.join(old)} -> {','.join(new)}")
        for change in cfg["atmchanges"]:
            self._atm_cmd("atmchange", [change])
            log.append(f"atmchange {change}")
        self._case.read_xml()
        append_testlog("RCS validation changes:\n  " + "\n  ".join(log), self._orig_caseroot)

    def run_phase(self):
        """Run one ensemble per season (seasonal) or one 12-month ensemble (pooled)."""
        cfg = self._rcs_config()
        perts = self._import_sibling("rcs_perts")

        run_dir = Path(self._case.get_value("RUNDIR"))
        n_inst = int(self._case.get_value("NINST_ATM"))
        input_yaml = str(run_dir / "data" / "scream_input.yaml")
        output_yaml = str(run_dir / "data" / "monthly_average.yaml")

        role = self._role()
        git_hash = self._git_hash()
        salt = self._seed_salt(cfg)
        seed_log = {
            "design": cfg["design"],
            "role": role,
            "git_hash": git_hash,
            "salt": salt,
            "seed_scheme": cfg["seed_scheme"],
            "seeds": {},
        }

        def seeds_for(tag):
            if cfg["seed_scheme"] == "index":
                return {i: i for i in range(1, n_inst + 1)}
            return perts.ensemble_seeds(git_hash, role, tag, n_inst, salt)

        if cfg["design"] == "pooled":
            self._case.set_value("STOP_OPTION", "nmonths")
            self._case.set_value("STOP_N", int(cfg["pooled_months"]))
            self._case.flush()
            seeds = seeds_for("")
            seed_log["seeds"]["pooled"] = seeds
            perts.prepare_instance_yamls(input_yaml, output_yaml, seeds)
            self._write_seed_log(run_dir, seed_log)
            self.run_indv()
            return

        orig_start = self._case.get_value("RUN_STARTDATE")
        year = orig_start.split("-")[0]
        n_chunks = cfg["run_days"] // cfg["avg_chunk_days"]
        try:
            for month in cfg["start_months"]:
                tag = self._season_tag(month)
                start = f"{year}-{int(month):02d}-{int(cfg['start_day']):02d}"
                self._case.set_value("RUN_STARTDATE", start)
                self._case.set_value("STOP_OPTION", "ndays")
                self._case.set_value("STOP_N", int(cfg["run_days"]))
                self._case.flush()

                seeds = seeds_for(tag)
                seed_log["seeds"][tag] = seeds
                perts.prepare_instance_yamls(
                    input_yaml,
                    output_yaml,
                    seeds,
                    tag=tag,
                    freq=int(cfg["avg_chunk_days"]),
                    freq_units="ndays",
                )
                self._write_seed_log(run_dir, seed_log)
                logger.info(
                    "RCS season %s: start %s, %d days in %d chunks, %d members, role %s",
                    tag, start, cfg["run_days"], n_chunks, n_inst, role,
                )
                append_testlog(
                    f"RCS season {tag}: start {start}, role {role}, "
                    f"seeds {sorted(seeds.values())}",
                    self._orig_caseroot,
                )
                self.run_indv(suffix=None)
        finally:
            self._case.set_value("RUN_STARTDATE", orig_start)
            self._case.flush()

    @staticmethod
    def _write_seed_log(run_dir, seed_log):
        with open(run_dir / SEEDS_FILE_NAME, "w", encoding="utf-8") as f:
            json.dump(seed_log, f, indent=1)

    def generate_baseline_phase(self):
        """generate a new baseline case based on the current test"""
        # might as well call the parent method first
        psuccess, pshort, plong = super().generate_baseline_phase()
        cfg = self._rcs_config()

        with CIME.utils.SharedArea():
            # get the baseline and run directories
            baseline_root = Path(self._case.get_value("BASELINE_ROOT"))
            basegen_case = self._case.get_value("BASEGEN_CASE")
            base_gen_dir = baseline_root / basegen_case
            run_dir = Path(self._case.get_value("RUNDIR"))

            for pattern in self._patterns(cfg):
                # remove stale baseline files for this pattern, so a smaller
                # ensemble does not inherit members from an older baseline;
                # this is safe because cime forces users to use -o
                for old in glob.glob(str(base_gen_dir / pattern)):
                    Path(old).unlink()

                for src in sorted(glob.glob(str(run_dir / pattern))):
                    tgt = base_gen_dir / Path(src).name
                    plong += f"Copying ... \n \t {src} \n ... to ... \n \t {tgt} \n\n"
                    CIME.utils.safe_copy(str(src), str(tgt), preserve_meta=False)

            seed_src = run_dir / SEEDS_FILE_NAME
            if seed_src.is_file():
                CIME.utils.safe_copy(
                    str(seed_src), str(base_gen_dir / SEEDS_FILE_NAME), preserve_meta=False
                )

        return psuccess, pshort, plong

    def _seed_overlap_note(self, run_dir, base_dir):
        """Return a warning line if the run and baseline share any seed, else ''."""
        run_file = Path(run_dir) / SEEDS_FILE_NAME
        base_file = Path(base_dir) / SEEDS_FILE_NAME
        if not (run_file.is_file() and base_file.is_file()):
            return "Seed overlap check skipped: rcs_seeds.json missing on one side\n"
        with open(run_file, "r", encoding="utf-8") as f:
            run_seeds = json.load(f)["seeds"]
        with open(base_file, "r", encoding="utf-8") as f:
            base_seeds = json.load(f)["seeds"]
        shared = {}
        for tag, seeds in run_seeds.items():
            common = set(seeds.values()) & set(base_seeds.get(tag, {}).values())
            if common:
                shared[tag] = len(common)
        if shared:
            return (f"WARNING: run and baseline share seeds {shared}; "
                    "members with equal seeds are not independent draws\n")
        return "Seed overlap check: run and baseline seeds are disjoint\n"

    def compare_baseline_phase(self):
        """compare phase implementation"""
        # if we are resubmitting, then we don't do the comparison
        if int(self._case.get_value("RESUBMIT")) > 0:
            return True, "", "Skipping due to resubmit"

        cfg = self._rcs_config()

        # get the run and baseline directories
        run_dir = self._case.get_value("RUNDIR")
        baseline_root = Path(self._case.get_value("BASELINE_ROOT"))
        basecmp_case = self._case.get_value("BASECMP_CASE")
        if cfg["baseline_testmod"]:
            perts = self._import_sibling("rcs_perts")
            basecmp_case = perts.swap_testmods(basecmp_case, cfg["baseline_testmod"])
        base_dir = baseline_root / basecmp_case
        expect(base_dir.is_dir(), f"Baseline directory {base_dir} does not exist")

        # note be extra safe and import whole file
        # because we want to avoid import errors of needed pkgs
        rcss = self._import_sibling("rcs_stats")

        if cfg["design"] == "pooled":
            comments, new_ts = rcss.run_stats_comparison(
                run_dir,
                str(base_dir),
                analysis_type="spatiotemporal",
                test_type=cfg["pooled_test"],
                alpha=cfg["alpha"],
                correction_method=cfg["pooled_correction"],
                max_failed_vars=cfg["max_failed"],
                run_file_pattern=self.ENSEMBLE_FILE_PATTERN,
                base_file_pattern=self.ENSEMBLE_FILE_PATTERN,
            )
        else:
            comments, new_ts = rcss.run_seasonal_comparison(
                run_dir,
                str(base_dir),
                [self._season_tag(m) for m in cfg["start_months"]],
                file_pattern=self.SEASONAL_FILE_PATTERN,
                n_discard=cfg["discard_days"] // cfg["avg_chunk_days"],
                regions=cfg["regions"],
                tests=cfg["tests"],
                alpha=cfg["alpha"],
                correction=cfg["correction"],
                max_failed=cfg["max_failed"],
            )

        comments = self._seed_overlap_note(run_dir, base_dir) + comments
        return new_ts == "PASS", "", comments
