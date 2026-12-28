"""Tests for studio_plugin_watch.py: python3 -m unittest discover -s scripts -p 'test_*.py'"""

import unittest

from studio_plugin_watch import COMPARE_FILE_LIMIT, Comparison, decide, is_plugin_source

OLD = "a" * 40
NEW = "b" * 40


def run(title="docs: tidy", status="completed", conclusion="success", updated="2026-01-01T10:00:00Z", event="push"):
    return {"displayTitle": title, "status": status, "conclusion": conclusion, "updatedAt": updated, "url": "run-url", "event": event}


def started_for(sha, **kw):
    return run(title=f"Plugins changed (laminate-physics {sha[:12]})", event="workflow_dispatch", **kw)


def ahead(*files):
    return Comparison("ahead", list(files))


class PluginSourceTests(unittest.TestCase):
    def test_what_goes_into_a_bundled_plugin(self):
        for path in [
            "lam_hullwave/hullwave.lay",
            "stdlib/vec.lam",
            "lam_hydro/hydrostatics.guide.md",
            "lam_cad/Sources/CadImport/StepReader.swift",
            "lam_cad/Sources/CLamBundleABI/include/lam_bundle_abi.h",
            "lam_cad/Package.swift",
            "lam_cad/package_lamp.sh",
            "lam_cad/defs.bzl",
            "lam_cad/BUILD.bazel",
            "BUILD.bazel",
            "bazel/lam.bzl",
            "MODULE.bazel",
            "MODULE.bazel.lock",
            ".bazelversion",
            "laminate.toml",
        ]:
            self.assertTrue(is_plugin_source(path), path)

    def test_what_does_not(self):
        for path in [
            "README.md",
            "CLAUDE.md",
            "docs/SOLVERS.md",
            "docs/solvers.html",
            "scripts/test_hullwave.py",
            "validation/kcs/resistance.json",
            "lam_cad/README.md",
            "lam_cad/Tests/CadImportTests/StepTests.swift",
            "lam_cad/Tests/CadImportTests/Fixtures/boxhole.step",
            "bazel/check_lamp_guides.py",
            ".github/workflows/ci.yml",
            "archive/lam_rankine/rankine.lay",
            "archive/lam_urans/BUILD.bazel",
            "lam_hullwave/hullwave.layout.md",
        ]:
            self.assertFalse(is_plugin_source(path), path)


class DecideTests(unittest.TestCase):
    def test_nothing_to_do_when_the_release_is_built_from_the_tip(self):
        d = decide(NEW, NEW, [], None)
        self.assertFalse(d.build)
        self.assertFalse(d.alert)

    def test_a_changed_plugin_source_starts_a_release(self):
        d = decide(OLD, NEW, [run()], ahead("docs/x.md", "lam_les/les.lay"))
        self.assertTrue(d.build)
        self.assertIn("lam_les/les.lay", d.reason)
        self.assertNotIn("docs/x.md", d.reason)

    def test_other_changes_do_not(self):
        d = decide(OLD, NEW, [run()], ahead("docs/x.md", "scripts/test_les.py", "archive/lam_urans/urans.lay"))
        self.assertFalse(d.build)
        self.assertIn("3 file(s) changed", d.reason)

    def test_a_renamed_plugin_source_counts_under_either_name(self):
        self.assertTrue(decide(OLD, NEW, [], ahead("notes/old.txt", "lam_les/les.lay")).build)

    def test_a_release_that_does_not_say_what_it_was_built_from_is_rebuilt(self):
        self.assertTrue(decide(None, NEW, [run()], None).build)

    def test_an_unreadable_or_rewritten_history_is_rebuilt(self):
        self.assertTrue(decide(OLD, NEW, [], None).build)
        self.assertTrue(decide(OLD, NEW, [], Comparison("diverged", [])).build)
        self.assertTrue(decide(OLD, NEW, [], Comparison("behind", [])).build)

    def test_a_change_list_that_may_be_cut_short_is_rebuilt(self):
        many = ahead(*[f"docs/{i}.md" for i in range(COMPARE_FILE_LIMIT)])
        self.assertTrue(decide(OLD, NEW, [], many).build)
        fewer = ahead(*[f"docs/{i}.md" for i in range(COMPARE_FILE_LIMIT - 1)])
        self.assertFalse(decide(OLD, NEW, [], fewer).build)

    def test_waits_while_any_release_is_under_way(self):
        for status in ["queued", "in_progress", "waiting", "requested", "pending"]:
            d = decide(OLD, NEW, [run(status=status, conclusion="")], ahead("lam_les/les.lay"))
            self.assertFalse(d.build, status)
            self.assertFalse(d.alert, status)
        self.assertFalse(decide(None, NEW, [run(status="in_progress", conclusion="")], None).build)

    def test_one_attempt_for_each_physics_commit(self):
        files = ahead("lam_les/les.lay")
        self.assertFalse(decide(OLD, NEW, [started_for(NEW, status="in_progress", conclusion="")], files).build)
        self.assertFalse(decide(OLD, NEW, [started_for(NEW, conclusion="success")], files).build)
        failed = decide(OLD, NEW, [started_for(NEW, conclusion="failure")], files)
        self.assertFalse(failed.build)
        self.assertIn("failure", failed.reason)
        # An attempt for an earlier commit does not hold back a new one.
        self.assertTrue(decide(OLD, NEW, [started_for(OLD, conclusion="failure")], files).build)

    def test_a_failed_attempt_is_raised_once(self):
        files = ahead("lam_les/les.lay")
        failed = [started_for(NEW, conclusion="failure", updated="2026-01-01T10:20:00Z")]
        # The first check after the failure raises it.
        self.assertTrue(decide(OLD, NEW, failed, files, last_check="2026-01-01T10:07:00Z").alert)
        # The check after that has already seen it.
        self.assertFalse(decide(OLD, NEW, failed, files, last_check="2026-01-01T10:37:00Z").alert)
        # With no earlier check to go by, it is raised.
        self.assertTrue(decide(OLD, NEW, failed, files, last_check=None).alert)
        for conclusion in ["cancelled", "timed_out", "startup_failure"]:
            d = decide(OLD, NEW, [started_for(NEW, conclusion=conclusion)], files)
            self.assertFalse(d.build, conclusion)
            self.assertTrue(d.alert, conclusion)

    def test_a_pushed_commit_that_names_the_physics_commit_is_not_an_attempt(self):
        pushed = run(title=f"chore: build against laminate-physics {NEW[:12]}", conclusion="failure")
        self.assertTrue(decide(OLD, NEW, [pushed], ahead("lam_les/les.lay")).build)

    def test_a_release_built_from_the_tip_settles_it_whatever_ran_before(self):
        d = decide(NEW, NEW, [started_for(NEW, conclusion="failure")], None)
        self.assertFalse(d.build)
        self.assertFalse(d.alert)


if __name__ == "__main__":
    unittest.main()
