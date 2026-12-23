"""``kedi PROGRAM --durable`` and ``kedi durable``, as typed: Kedi's own command line, in a process
of its own, with programs that ask no model."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import SRC

STEPS = (
    "```\nimport os\nimport time\ndef cut(x):\n    if os.environ.get('CUT'):\n"
    "        time.sleep(0.3)  # the lines before are in the journal by then\n        os._exit(9)\n"
    "    return x\ndef broken(x):\n    if os.environ.get('BROKEN'):\n"
    "        raise ValueError('no network')\n    return x\n```\n"
    "[seen: list[str]] = `[str(args.city)]`\n`seen.append(str(os.getpid()))`\n"
    "`cut(1)`\n`broken(1)`\n= <`seen[0]`>\n"
)


def kedi(folder: Path, *arguments: str, **env: str) -> subprocess.CompletedProcess[str]:
    paths = [str(SRC), os.environ.get("PYTHONPATH", "")]
    return subprocess.run(
        [sys.executable, "-c", "from kedi.cli import main; main(prog_name='kedi')", *arguments],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths)), **env},
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "steps.kedi").write_text(STEPS)
    return tmp_path


def typed_again(stderr: str) -> list[str]:
    """The command Kedi said continues the run, without ``kedi``."""
    [line] = {line.strip() for line in stderr.splitlines() if line.startswith("  kedi ")}
    return shlex.split(line)[1:]


def test_a_cut_run_continues_with_the_command_it_printed(folder: Path) -> None:
    """The result alone is on standard output, so a pipe gets nothing else."""
    cut = kedi(folder, "steps.kedi", "--durable", "--city", "New York", CUT="1")
    assert cut.returncode == 9 and cut.stdout == ""
    again = typed_again(cut.stderr)
    assert again[:3] == ["steps.kedi", "--durable", "--run-id"] and again[4:] == [
        "--city",
        "New York",
    ]
    run_id = again[3]
    assert re.fullmatch(r"steps-\d{8}-\d{6}-[0-9a-f]{4}", run_id)
    assert run_id in cut.stderr.split("continue it with:")[0]

    listed = kedi(folder, "durable", "--list").stdout.splitlines()
    assert listed[0].split() == ["RUN", "STATUS", "UPDATED", "PROGRAM"]
    assert listed[1].split()[:2] == [run_id, "stopped"]

    resumed = kedi(folder, *again)
    assert (resumed.returncode, resumed.stdout) == (0, "New York\n")
    assert resumed.stderr.splitlines()[-1] == (
        f"Continued {run_id}: 2 units replayed, 3 live, 1 interrupted tools run again"
    )
    assert "continue it with" not in resumed.stderr
    shown = kedi(folder, "durable", "--show", run_id).stdout
    assert re.search(r"^status +finished$", shown, re.M)
    assert re.search(r"^done +python +Python at line 14 ", shown, re.M), shown
    assert "error" not in shown
    # Finished: the same command answers from the journal, and `--quiet` says nothing.
    whole = kedi(folder, *again, "--quiet", CUT="1")
    assert (whole.returncode, whole.stdout, whole.stderr) == (0, "New York\n", "")


def test_a_failed_run_says_how_to_continue_after_its_error(folder: Path) -> None:
    failed = kedi(folder, "steps.kedi", "--durable", "--run-id", "r1", BROKEN="1")
    assert failed.returncode == 1 and failed.stdout == ""
    error, hint = failed.stderr.split("Continue the run with:")
    assert "no network" in error and hint.strip() == "kedi steps.kedi --durable --run-id r1"
    shown = kedi(folder, "durable", "--show", "r1").stdout
    assert re.search(r"^status +failed$", shown, re.M) and "no network" in shown
    assert kedi(folder, "steps.kedi", "--durable", "--run-id", "r1").returncode == 0


def test_the_programs_arguments_stay_behind_the_dashes(folder: Path) -> None:
    cut = kedi(folder, "--durable", "steps.kedi", "--", "--city", "x", CUT="1")
    again = typed_again(cut.stderr)
    assert again[0] == "--durable" and again[3:] == ["steps.kedi", "--", "--city", "x"]
    assert kedi(folder, *again).stdout == "x\n"


def test_a_run_is_continued_as_it_was_started(folder: Path) -> None:
    """Each of these stops before the program runs, says why, and leaves the run as it was."""
    run = ["steps.kedi", "--durable", "--run-id", "r1", "--journal", "j.sqlite"]
    assert kedi(folder, *run, BROKEN="1").returncode == 1
    (folder / "forms.json").write_text(json.dumps({"g": {"text": "= other"}}))
    for more, why in (
        (["--adapter", "langchain"], "started with adapter 'pydantic' (now 'langchain')"),
        (["--agent", "pydantic"], "started with mode 'direct' (now 'agent')"),
        (["--adapter-model", "openai/x"], "(now 'openai/x')"),
        (["--city", "x"], "started with other arguments"),
        (["--forms", "forms.json"], "started with other forms"),
        (["--artifact-expiry", "soon"], "artifact_expiry"),
    ):
        refused = kedi(folder, *run, *more)
        assert refused.returncode == 1 and why in refused.stderr, refused.stderr
        assert refused.stderr.startswith("Error: ") and "Continue the run" not in refused.stderr
    program = folder / "steps.kedi"
    program.write_text(STEPS.replace("seen[0]", "seen[0] + '!'"))
    changed = kedi(folder, *run)
    assert changed.returncode == 1 and "pass --lenient" in changed.stderr
    assert re.search(
        r"^r1 +failed ", kedi(folder, "durable", "--list", "--journal", "j.sqlite").stdout, re.M
    )
    assert kedi(folder, *run, "--lenient").returncode == 0


def test_kedi_durable_says_what_it_cannot_show(folder: Path) -> None:
    missing = kedi(folder, "durable", "--list")
    assert missing.returncode == 1 and "There is no journal at" in missing.stderr
    assert not (folder / ".kedi").exists()  # looking makes nothing
    assert kedi(folder, "steps.kedi", "--durable", "--run-id", "r1").returncode == 0
    unknown = kedi(folder, "durable", "--show", "r2")
    assert unknown.returncode == 1 and "has no run 'r2'" in unknown.stderr
    for wrong in ([], ["--list", "--show", "r1"]):
        neither = kedi(folder, "durable", *wrong)
        assert neither.returncode == 2 and "Give one of --list and --show RUN-ID" in neither.stderr
    assert "--show RUN-ID" in kedi(folder, "durable", "--help").stdout
    (folder / "old.sqlite").write_text("not a journal")
    broken = kedi(folder, "durable", "--list", "--journal", "old.sqlite")
    assert broken.returncode == 1 and "old.sqlite" in broken.stderr
