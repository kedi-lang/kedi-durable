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


def told(folder: Path, before: str) -> str:
    """What `kedi steps.kedi --durable` says where that code ran first. Nothing ran, and nothing was
    written."""
    source = f"{before}\nfrom kedi.cli import main; main(prog_name='kedi')"
    paths = [str(SRC), os.environ.get("PYTHONPATH", "")]
    refused = subprocess.run(
        [sys.executable, "-c", source, "steps.kedi", "--durable"],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (refused.returncode, refused.stdout) == (1, ""), refused.stderr
    assert "Traceback" not in refused.stderr
    assert not (folder / ".kedi").exists()
    return " ".join(refused.stderr.split())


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
    journal = folder.resolve() / ".kedi" / "durable.sqlite"
    assert cut.stderr.startswith(f"Durable run {run_id} is new. Journal: {journal}\n")

    listed = kedi(folder, "durable", "--list").stdout.splitlines()
    assert listed[0].split() == ["RUN", "STATUS", "UPDATED", "PROGRAM"]
    assert listed[1].split()[:2] == [run_id, "stopped"]

    resumed = kedi(folder, *again)
    assert (resumed.returncode, resumed.stdout) == (0, "New York\n")
    assert resumed.stderr.splitlines()[-1] == (
        f"Continued {run_id}: 2 steps replayed, 3 live (1 interrupted before)"
    )
    assert resumed.stderr.startswith(
        f"Durable run {run_id} goes on after 2 finished steps. Journal: {journal}\n"
    )
    assert "continue it with" not in resumed.stderr
    shown = kedi(folder, "durable", "--show", run_id).stdout
    assert re.search(r"^status +finished$", shown, re.MULTILINE)
    assert re.search(r"^done +python +Python at line 14 ", shown, re.MULTILINE), shown
    assert "error" not in shown
    # Finished: the same command answers from the journal, and `--quiet` says nothing.
    ended = kedi(folder, *again, CUT="1")
    assert (ended.returncode, ended.stdout, ended.stderr) == (
        0,
        "New York\n",
        f"Durable run {run_id} has finished already, and this is its result. Journal: {journal}\n",
    )
    whole = kedi(folder, *again, "--quiet", CUT="1")
    assert (whole.returncode, whole.stdout, whole.stderr) == (0, "New York\n", "")


def test_a_failed_run_says_how_to_continue_after_its_error(folder: Path) -> None:
    failed = kedi(folder, "steps.kedi", "--durable", "--run-id", "r1", BROKEN="1")
    assert failed.returncode == 1 and failed.stdout == ""
    error, hint = failed.stderr.split("Continue the run with:")
    assert "no network" in error and hint.strip() == "kedi steps.kedi --durable --run-id r1"
    shown = kedi(folder, "durable", "--show", "r1").stdout
    assert re.search(r"^status +failed$", shown, re.MULTILINE) and "no network" in shown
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
        r"^r1 +failed ",
        kedi(folder, "durable", "--list", "--journal", "j.sqlite").stdout,
        re.MULTILINE,
    )
    assert kedi(folder, *run, "--lenient").returncode == 0


def test_finished_steps_run_again_once_the_command_says_so(folder: Path) -> None:
    run = ["steps.kedi", "--durable", "--run-id", "r1", "--lenient"]
    assert kedi(folder, *run, BROKEN="1").returncode == 1
    program = folder / "steps.kedi"
    program.write_text(STEPS.replace("[str(args.city)]", "['x']"))
    asked = kedi(folder, *run)
    assert asked.returncode == 1 and "add --go-back" in asked.stderr, asked.stderr
    assert "Python at line 15 (seen.append(str(os.getpid())))" in asked.stderr
    agreed = kedi(folder, *run, "--go-back", BROKEN="1")
    assert agreed.returncode == 1 and "no network" in agreed.stderr
    assert typed_again(agreed.stderr) == run  # it was said of that start
    assert kedi(folder, *run).stdout == "x\n"


@pytest.mark.parametrize(
    "other",
    [
        "from kedi import _durability; _durability.INTERFACE += 1",
        "from kedi import _durability; del _durability.INTERFACE",
        "import sys; sys.modules['kedi._durability'] = None",
    ],
    ids=["newer", "older", "no-hook"],
)
def test_a_kedi_it_was_not_written_for_is_refused(folder: Path, other: str) -> None:
    """Each release of Kedi names the kedi-durable it goes with; two that were installed one by one
    can differ."""
    other = f"import kedi.cli, kedi_durable.cli; {other}"
    said = told(folder, other)
    assert "do not belong together" in said
    assert "pip install --upgrade 'kedi[durable]'" in said


def test_windows_is_refused(folder: Path) -> None:
    """Only there is no ``fcntl``. (CI runs the same on a Windows machine.)"""
    said = told(folder, "import sys; sys.modules['fcntl'] = None")
    assert "durable runs need Linux or macOS" in said


def test_kedi_durable_says_what_it_cannot_show(folder: Path) -> None:
    missing = kedi(folder, "durable", "--list")
    assert missing.returncode == 1 and "There is no journal at" in missing.stderr
    assert not (folder / ".kedi").exists()  # looking makes nothing
    assert kedi(folder, "steps.kedi", "--durable", "--run-id", "r1").returncode == 0
    unknown = kedi(folder, "durable", "--show", "r2")
    assert unknown.returncode == 1 and "has no run 'r2'" in unknown.stderr
    for wrong in ([], ["--list", "--show", "r1"], ["--show", "r1", "--forget", "r1"]):
        neither = kedi(folder, "durable", *wrong)
        assert neither.returncode == 2 and "Give one of --list, --show RUN-ID" in neither.stderr
    assert "--show RUN-ID" in kedi(folder, "durable", "--help").stdout
    (folder / "old.sqlite").write_text("not a journal")
    broken = kedi(folder, "durable", "--list", "--journal", "old.sqlite")
    assert broken.returncode == 1 and "old.sqlite" in broken.stderr


def test_a_run_can_be_forgotten_with_all_it_held(folder: Path) -> None:
    for city in ("Oslo", "Paris"):
        kedi(folder, "steps.kedi", "--durable", "--run-id", city, "--city", f"secret-{city}")
    kept = folder / ".kedi" / "durable.sqlite-artifacts"
    for made in kept.glob("*"):
        (made / "note").write_text("an artifact")
    gone = kedi(folder, "durable", "--forget", "Oslo")
    assert (gone.returncode, gone.stdout) == (0, "Deleted the run Oslo and its 5 steps.\n")
    listed = kedi(folder, "durable", "--list").stdout
    assert "Oslo" not in listed and "Paris" in listed
    left = b"".join(path.read_bytes() for path in (folder / ".kedi").rglob("*") if path.is_file())
    assert b"secret-Oslo" not in left and b"secret-Paris" in left
    assert [path.name.partition("-")[0] for path in kept.glob("*")] in ([], ["Paris"])
    again = kedi(folder, "durable", "--forget", "Oslo")
    assert again.returncode == 1 and "has no run 'Oslo'" in again.stderr


def test_a_run_that_goes_on_is_not_forgotten(folder: Path) -> None:
    (folder / "steps.kedi").write_text(
        "```\nimport pathlib, time\ndef wait():\n    pathlib.Path('here').touch()\n"
        "    while not pathlib.Path('go').exists():\n        time.sleep(0.01)\n```\n"
        "`wait()`\n= done\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", "from kedi.cli import main; main()", "steps.kedi", "--durable"]
        + ["--run-id", "r1"],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC), os.environ["PYTHONPATH"]])},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as running:
        while not (folder / "here").exists():
            assert running.poll() is None
        refused = kedi(folder, "durable", "--forget", "r1")
        assert refused.returncode == 1 and "is running in process" in refused.stderr
        (folder / "go").touch()
    assert kedi(folder, "durable", "--forget", "r1").returncode == 0


def test_a_commit_of_the_folder_leaves_the_journal_out(folder: Path) -> None:
    def staged() -> set[str]:
        said = subprocess.run(
            ["git", "add", "--dry-run", "."], cwd=folder, capture_output=True, text=True, check=True
        )
        return set(re.findall(r"add '(.+)'", said.stdout))

    subprocess.run(["git", "init", "--quiet"], cwd=folder, check=True)
    (folder / ".kedi").mkdir()
    (folder / ".kedi" / ".gitignore").write_text("mine")  # with no line end
    kedi(folder, "steps.kedi", "--durable", CUT="1")
    kedi(folder, "steps.kedi", "--durable")
    (folder / ".kedi" / "subagents.json").write_text("{}")
    assert staged() == {"steps.kedi", ".kedi/.gitignore", ".kedi/subagents.json"}
    assert (folder / ".kedi" / ".gitignore").read_text() == "mine\n/durable.sqlite*\n"
    # A journal that stands somewhere else is where its user wants it.
    kedi(folder, "steps.kedi", "--durable", "--journal", "runs/j.sqlite")
    assert "runs/j.sqlite" in staged()
