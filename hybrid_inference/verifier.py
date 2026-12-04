"""Apply unified diffs and pass verified workspaces to configured checks."""

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from typing import Callable, Mapping, Sequence

from .contracts import Check, Task


# A check returns stable IDs for the failed tests in its suite.
CheckRunner = Callable[[Path], Sequence[str]]


def _is_source_path(path: str) -> bool:
    parsed = PurePosixPath(path)
    return (
        bool(parsed.parts)
        and not parsed.is_absolute()
        and parsed.as_posix() == path
        and not any(part.casefold() in (".git", "..") for part in parsed.parts)
        and not any(char in path for char in ("\\", ":", "\0"))
    )


def _git(
    workspace: Path, *args: str, input_bytes: bytes | None = None, check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.run(
        ["git", *args],
        cwd=workspace,
        env=env,
        input=input_bytes,
        capture_output=True,
        check=check,
        timeout=10,
    )


@dataclass(frozen=True)
class GitPatchVerifier:
    """Validate edits to existing files and invoke explicitly configured checks.

    Callers choose how the check runners execute code. The temporary workspace
    gives each candidate a fresh baseline.
    """

    checks: Mapping[str, CheckRunner]

    def __call__(self, task: Task, patch: str) -> Check:
        try:
            patch_bytes = patch.encode("utf-8")
        except UnicodeEncodeError:
            return Check(False, "patch_encoding", "Return a UTF-8 unified diff.", "candidate_error")

        paths = {source.path for source in task.files}
        allowed = set(task.allowed_paths)
        if (
            not paths or len(paths) != len(task.files) or not allowed
            or not allowed <= paths or not all(map(_is_source_path, paths))
        ):
            return Check(
                False, "invalid_baseline", "Configure a valid baseline and edit scope.",
                "environment_error",
            )
        if not task.check_ids or any(check_id not in self.checks for check_id in task.check_ids):
            return Check(
                False, "checks_not_configured", "Configure the checks required by the task.",
                "environment_error",
            )

        try:
            with TemporaryDirectory(prefix="inferrelay-check-") as directory:
                workspace = Path(directory)
                _git(workspace, "init", "--quiet", "--template=")
                for source in task.files:
                    path = workspace / source.path
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(source.text.encode("utf-8"))
                _git(workspace, "--literal-pathspecs", "add", "--force", "--", *sorted(paths))
                baseline = _git(workspace, "write-tree").stdout.decode("ascii").strip()

                applied = _git(
                    workspace, "apply", "--cached", "--whitespace=error", "-",
                    input_bytes=patch_bytes, check=False,
                )
                if applied.returncode:
                    return Check(
                        False, "patch_apply_failed",
                        "Return a complete unified diff that applies to the original baseline.",
                        "candidate_error",
                    )

                # --no-renames reports the old and new paths as separate changes.
                raw = _git(workspace, "diff", "--cached", "--raw", "--no-renames", "-z", baseline)
                entries = raw.stdout.split(b"\0")[:-1]
                if not entries:
                    return Check(False, "empty_patch", "The patch makes no changes.", "candidate_error")
                for fields, path in zip(entries[::2], entries[1::2]):
                    if path.decode("utf-8", errors="surrogateescape") not in allowed:
                        return Check(
                            False, "patch_out_of_scope", "Modify only the files in allowed_paths.",
                            "candidate_error",
                        )
                    if fields.split()[-1] != b"M" or not fields.startswith(b":100644 100644 "):
                        return Check(
                            False, "unsupported_patch_change",
                            "Edit the contents of existing regular files.",
                            "candidate_error",
                        )

                _git(workspace, "checkout-index", "--all", "--force")
                failed = sorted({
                    test_id
                    for check_id in dict.fromkeys(task.check_ids)
                    for test_id in self.checks[check_id](workspace)
                })
        except (OSError, subprocess.SubprocessError, UnicodeError) as error:
            return Check(
                False, "verifier_execution_error",
                f"The verifier could not complete: {type(error).__name__}.",
                "environment_error",
            )

        if failed:
            return Check(
                False, "test_failed:" + ",".join(failed),
                "Failing checks: " + ", ".join(failed), "test_failed",
            )
        return Check(True, "passed", "All selected checks passed.")
