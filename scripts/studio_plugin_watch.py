#!/usr/bin/env python3
"""Start a Lam Studio release when the plugins bundled from laminate-physics have changed.

Lam Studio.app ships the `.lamp` plugins built from the tip of laminate-physics `main`, but a
push there starts nothing in this repository. `.github/workflows/studio-plugin-watch.yml` runs
this script on a schedule instead. It compares the laminate-physics commit the published
release was built from (`physicsCommit` in the release's `update.json`) with the tip of
laminate-physics `main`, and starts `release-studio` when a file that goes into a bundled
plugin changed in between.

Nothing is stored between runs. What has been tried is read from the `release-studio` runs
themselves: a run this script starts is titled with the laminate-physics commit it was started
for (`run-name` in release-stage.yml), and each such commit gets one release attempt. If that
attempt fails, the first scheduled check to see the failure exits non-zero, because a run started
with the workflow token notifies nobody by itself. Only runs on main are read: a run on another
branch is a trial that publishes nothing.

Usage: studio_plugin_watch.py [--dry-run]     (needs `gh` and a token in GH_TOKEN)
"""

import argparse
import json
import os
import re
import subprocess
import sys
from typing import NamedTuple, Optional

STUDIO_REPO = os.environ.get("GITHUB_REPOSITORY") or "electricshipwrights/laminate"
PHYSICS_REPO = os.environ.get("LAMINATE_PHYSICS_REPO") or "electricshipwrights/laminate-physics"
RELEASE_WORKFLOW = "release-stage.yml"
WATCH_WORKFLOW = "studio-plugin-watch.yml"
RELEASE_TAG = "studio-latest"

# The compare API lists at most this many files; a longer change list may hide a plugin source.
COMPARE_FILE_LIMIT = 300
# A release run is titled with this many characters of the commit it was started for.
SHA_LEN = 12

# Files in laminate-physics that can change what `bazel build //:studio_lamps` produces. This is
# wider than the exact input list (it also matches kernel sources no bundled plugin imports),
# so that a plugin added later is covered without touching this file.
PLUGIN_SOURCE = re.compile(
    r"""
    (?: .*\.(?:lay|lam)                              # kernels and the libraries they import
      | .*\.guide\.md                                # the guide shipped inside each plugin
      | (?:.*/)?BUILD\.bazel | .*\.bzl               # what is built, and how
      | MODULE\.bazel(?:\.lock)? | \.bazelrc | \.bazelversion | \.bazelignore
      | laminate\.toml
      | [^/]+/Package\.(?:swift|resolved)            # native Swift plugins (lam_cad)
      | [^/]+/package_lamp\.sh
      | [^/]+/Sources/.*
    )\Z
    """,
    re.VERBOSE,
)
# Superseded solvers: excluded from Bazel and from the bundled set.
NOT_BUNDLED = re.compile(r"archive/")

RUNNING = {"queued", "in_progress", "requested", "waiting", "pending"}


def is_plugin_source(path: str) -> bool:
    return not NOT_BUNDLED.match(path) and PLUGIN_SOURCE.match(path) is not None


class Comparison(NamedTuple):
    """What changed in laminate-physics between the released commit and the tip of main."""

    status: str  # "ahead" when the tip simply follows the released commit
    files: list  # changed paths, both names of a rename


class Decision(NamedTuple):
    build: bool
    reason: str
    alert: bool = False  # exit non-zero: a release this script started has failed


def decide(
    recorded: Optional[str],
    head: str,
    runs: list,
    comparison: Optional[Comparison],
    last_check: Optional[str] = None,
) -> Decision:
    """Whether to start a release.

    recorded    laminate-physics commit the published release was built from, if it says
    head        tip of laminate-physics main
    runs        recent release-studio runs: status, conclusion, displayTitle, updatedAt, url
    comparison  recorded...head, or None when it could not be had (or recorded is unknown)
    last_check  when the previous check started (ISO 8601), if there was one
    """
    if recorded and recorded == head:
        return Decision(False, f"the published release was built from laminate-physics {head[:SHA_LEN]}, the tip of main")

    attempt = next(
        (r for r in runs if r.get("event") == "workflow_dispatch" and head[:SHA_LEN] in (r.get("displayTitle") or "")),
        None,
    )
    if attempt is not None:
        where = attempt.get("url") or "release-studio"
        if attempt.get("status") in RUNNING:
            return Decision(False, f"a release for laminate-physics {head[:SHA_LEN]} is already under way ({where})")
        if attempt.get("conclusion") == "success":
            return Decision(False, f"a release for laminate-physics {head[:SHA_LEN]} already succeeded ({where})")
        # ISO 8601 UTC timestamps of one format compare as text.
        fresh = last_check is None or (attempt.get("updatedAt") or "") >= last_check
        return Decision(
            False,
            f"the release started for laminate-physics {head[:SHA_LEN]} ended as "
            f"{attempt.get('conclusion') or 'unknown'} ({where}); it is not started again for the same commit. "
            "Re-run it once the cause is fixed, or the next plugin change will start a new one",
            alert=fresh,
        )

    if any(r.get("status") in RUNNING for r in runs):
        return Decision(False, "a release build is already under way; the next check compares against what it publishes")

    if not recorded:
        return Decision(True, "the published release does not say which laminate-physics commit it was built from")
    if comparison is None:
        return Decision(True, f"laminate-physics {recorded[:SHA_LEN]} could not be compared with {head[:SHA_LEN]}")
    if comparison.status != "ahead":
        return Decision(True, f"laminate-physics main was rewritten since {recorded[:SHA_LEN]} (comparison is '{comparison.status}')")
    if len(comparison.files) >= COMPARE_FILE_LIMIT:
        return Decision(True, f"{COMPARE_FILE_LIMIT} or more files changed since laminate-physics {recorded[:SHA_LEN]}; the list may be cut short")

    changed = sorted({f for f in comparison.files if is_plugin_source(f)})
    if not changed:
        return Decision(
            False,
            f"{len(comparison.files)} file(s) changed between laminate-physics {recorded[:SHA_LEN]} and "
            f"{head[:SHA_LEN]}, none of them plugin sources",
        )
    shown = ", ".join(changed[:6]) + (f", and {len(changed) - 6} more" if len(changed) > 6 else "")
    return Decision(True, f"{len(changed)} plugin source file(s) changed since laminate-physics {recorded[:SHA_LEN]}: {shown}")


# ---- GitHub access ----------------------------------------------------------------------------


class GhError(RuntimeError):
    def __init__(self, args, stderr):
        super().__init__(f"gh {' '.join(args)}: {stderr.strip()}")
        self.stderr = stderr


def gh(*args: str) -> str:
    done = subprocess.run(["gh", *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise GhError(args, done.stderr)
    return done.stdout


def published_physics_commit() -> Optional[str]:
    """`physicsCommit` of the published update.json. A failed download is an error, not 'unknown'."""
    feed = json.loads(gh("release", "download", RELEASE_TAG, "--repo", STUDIO_REPO, "--pattern", "update.json", "--output", "-"))
    commit = feed.get("physicsCommit")
    return commit if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) else None


def physics_head() -> str:
    return gh("api", f"repos/{PHYSICS_REPO}/commits/main", "--jq", ".sha").strip()


def compare(recorded: str, head: str) -> Optional[Comparison]:
    try:
        data = json.loads(gh("api", f"repos/{PHYSICS_REPO}/compare/{recorded}...{head}?per_page=1"))
    except GhError as err:
        if "HTTP 404" in err.stderr:  # the released commit is no longer in the repository
            return None
        raise
    files = []
    for f in data.get("files") or []:
        files.append(f["filename"])
        if f.get("previous_filename"):
            files.append(f["previous_filename"])
    return Comparison(data.get("status") or "", files)


def release_runs() -> list:
    """Recent release-studio runs on main. A run on another branch is a trial: it publishes nothing,
    so it neither counts as a commit's release attempt nor is worth waiting for."""
    return json.loads(
        gh("run", "list", "--repo", STUDIO_REPO, "--workflow", RELEASE_WORKFLOW, "--branch", "main", "--limit", "40",
           "--json", "databaseId,status,conclusion,displayTitle,event,createdAt,updatedAt,url")
    )


def previous_check_started() -> Optional[str]:
    """When the scheduled check before this one started, read from this workflow's own runs.

    Only a scheduled check asks. Its failure notifies whoever owns the schedule, and should do so
    once for each failed release. A check run by hand has no earlier check to go by, so it reports
    a failed release every time, to the person who ran it, and does not use up the scheduled alert.
    """
    if os.environ.get("GITHUB_EVENT_NAME") != "schedule":
        return None
    current = os.environ.get("GITHUB_RUN_ID")
    try:
        runs = json.loads(
            gh("run", "list", "--repo", STUDIO_REPO, "--workflow", WATCH_WORKFLOW, "--event", "schedule", "--limit", "5",
               "--json", "databaseId,createdAt")
        )
    except GhError:  # not knowing costs at most a repeated alert
        return None
    earlier = [r["createdAt"] for r in runs if str(r["databaseId"]) != current]
    return max(earlier) if earlier else None


def report(text: str) -> None:
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(text + "\n\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="report the decision without starting a release")
    args = parser.parse_args(argv)

    recorded = published_physics_commit()
    head = physics_head()
    runs = release_runs()
    comparison = compare(recorded, head) if recorded and recorded != head else None
    decision = decide(recorded, head, runs, comparison, previous_check_started())

    if not decision.build:
        report(f"No release started: {decision.reason}.")
        if decision.alert:
            print(f"::error::{decision.reason}.")
            return 1
        return 0
    if args.dry_run:
        report(f"Dry run. A release would be started: {decision.reason}.")
        return 0
    gh("workflow", "run", RELEASE_WORKFLOW, "--repo", STUDIO_REPO, "--ref", "main", "-f", f"physics_commit={head[:SHA_LEN]}")
    report(f"Started release-studio: {decision.reason}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
