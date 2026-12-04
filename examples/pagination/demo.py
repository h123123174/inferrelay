"""Run the scheduler against the two bundled pagination patches."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import sys

from hybrid_inference.contracts import Check, Feedback, Model, ModelReply, Run, SourceFile, Task
from hybrid_inference.core import CodingTaskRouter, run_task
from hybrid_inference.verifier import GitPatchVerifier


FIXTURE = Path(__file__).resolve().parent


def load_task() -> Task:
    data = json.loads((FIXTURE / "task.json").read_text(encoding="utf-8"))
    return Task(
        task_id=data["task_id"],
        base_revision=data["base_revision"],
        prompt=data["prompt"],
        difficulty=data["difficulty"],
        files=tuple(
            SourceFile(path, (FIXTURE / "base" / path).read_text(encoding="utf-8"))
            for path in data["source_paths"]
        ),
        allowed_paths=tuple(data["allowed_paths"]),
        check_ids=tuple(data["check_ids"]),
    )


def run_pagination_checks(workspace: Path) -> list[str]:
    """Run the bundled checks for candidates supplied by the offline demos."""
    shutil.copyfile(FIXTURE / "pagination_checks.py", workspace / "pagination_checks.py")
    result = subprocess.run(
        [sys.executable, "pagination_checks.py"],
        cwd=workspace, text=True, encoding="utf-8",
        capture_output=True, check=True, timeout=10,
    )
    try:
        failed_ids = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise OSError("Invalid pagination check output.") from error
    if not isinstance(failed_ids, list) or any(not isinstance(item, str) for item in failed_ids):
        raise OSError("Invalid pagination check output.")
    return failed_ids


pagination_verifier = GitPatchVerifier({"pagination_unit_tests": run_pagination_checks})


def verify_fixture(task: Task, candidate: str) -> Check:
    if candidate not in (
        (FIXTURE / "partial.patch").read_text(encoding="utf-8"),
        (FIXTURE / "complete.patch").read_text(encoding="utf-8"),
    ):
        return Check(False, "unknown_fixture_patch", "Select a bundled patch.", "candidate_error")
    return pagination_verifier(task, candidate)


def fixture_model(name: str, filename: str) -> Model:
    patch = (FIXTURE / filename).read_text(encoding="utf-8")

    def generate(_task: Task, _feedback: Feedback | None) -> ModelReply:
        return ModelReply(name, patch, finish_reason="stop")

    return generate


def run_demo(*, threshold: float = 0.7, scenario: str = "success") -> Run:
    if scenario not in ("success", "strong-failure"):
        raise ValueError(f"Unknown scenario: {scenario}")
    task = load_task()
    return run_task(
        task,
        router=CodingTaskRouter(threshold),
        models={
            "fast": fixture_model("fixture-fast", "partial.patch"),
            "strong": fixture_model(
                "fixture-strong",
                "partial.patch" if scenario == "strong-failure" else "complete.patch",
            ),
        },
        verify=partial(verify_fixture, task),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.7, help="Minimum score for a strong start.")
    parser.add_argument("--scenario", choices=("success", "strong-failure"), default="success")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    result = run_demo(threshold=args.threshold, scenario=args.scenario)
    print(json.dumps(asdict(result), indent=2))
    return 0 if result.status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
