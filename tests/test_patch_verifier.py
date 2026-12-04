from dataclasses import replace
from difflib import unified_diff
from functools import partial
import unittest
from unittest.mock import Mock

from examples.pagination.demo import FIXTURE, load_task, pagination_verifier
from hybrid_inference.contracts import Feedback, ModelReply, SourceFile
from hybrid_inference.core import CodingTaskRouter, run_task
from hybrid_inference.verifier import GitPatchVerifier


def edit(path: str, original: str, updated: str) -> str:
    return "".join(unified_diff(
        original.splitlines(keepends=True), updated.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}",
    ))


class PatchVerifierTests(unittest.TestCase):
    def setUp(self):
        self.task = load_task()
        self.original = self.task.files[0].text
        self.partial_patch = (FIXTURE / "partial.patch").read_text(encoding="utf-8")
        self.complete_patch = (FIXTURE / "complete.patch").read_text(encoding="utf-8")
        self.alternative_patch = edit(
            "pagination.py", self.original,
            "def paginate(items: list, page: int, page_size: int) -> list:\n"
            "    if min(page, page_size) <= 0:\n"
            '        raise ValueError("page and page_size must be positive")\n'
            "    return items[(page - 1) * page_size : page * page_size]\n",
        )

    def test_checks_actual_patches_against_a_fresh_baseline(self):
        first_failure = pagination_verifier(self.task, self.partial_patch)
        self.assertEqual(first_failure.kind, "test_failed")
        self.assertEqual(first_failure.code, "test_failed:test_invalid_page,test_invalid_page_size")
        self.assertTrue(pagination_verifier(self.task, self.complete_patch).passed)
        self.assertNotEqual(self.alternative_patch, self.complete_patch)
        self.assertTrue(pagination_verifier(self.task, self.alternative_patch).passed)
        self.assertEqual(pagination_verifier(self.task, self.partial_patch), first_failure)
        self.assertEqual(self.task.files[0].text, self.original)

    def test_bad_format_and_wrong_baseline_do_not_run_checks(self):
        runner = Mock()
        verifier = GitPatchVerifier({"pagination_unit_tests": runner})
        for candidate in ("plain text", edit("pagination.py", "other version\n", "edit\n")):
            with self.subTest(candidate=candidate):
                result = verifier(self.task, candidate)
                self.assertFalse(result.passed)
                self.assertEqual(result.kind, "candidate_error")
                self.assertEqual(result.code, "patch_apply_failed")
        runner.assert_not_called()

    def test_changes_outside_allowed_paths_are_rejected_before_checks(self):
        runner = Mock()
        verifier = GitPatchVerifier({"pagination_unit_tests": runner})
        task = replace(self.task, files=self.task.files + (SourceFile("helper.py", "value = 1\n"),))
        candidate = self.complete_patch + edit("helper.py", "value = 1\n", "value = 2\n")

        result = verifier(task, candidate)

        self.assertEqual((result.kind, result.code), ("candidate_error", "patch_out_of_scope"))
        runner.assert_not_called()

    def test_candidate_import_errors_are_test_failures(self):
        candidate = edit("pagination.py", self.original, "def paginate(:\n    pass\n")

        result = pagination_verifier(self.task, candidate)

        self.assertFalse(result.passed)
        self.assertEqual(result.kind, "test_failed")
        self.assertIn("test_first_page", result.code)

    def test_environment_failure_is_recorded_and_stops_without_calling_strong(self):
        verifier = GitPatchVerifier({
            "pagination_unit_tests": Mock(side_effect=OSError("runner unavailable")),
        })
        fast = Mock(return_value=ModelReply("demo-fast", self.complete_patch))
        strong = Mock()
        unconfigured = GitPatchVerifier({})

        result = unconfigured(self.task, self.complete_patch)
        self.assertEqual((result.kind, result.code), ("environment_error", "checks_not_configured"))

        run = run_task(
            self.task, router=CodingTaskRouter(), models={"fast": fast, "strong": strong},
            verify=partial(verifier, self.task),
        )

        self.assertEqual(run.status, "verification_error")
        self.assertEqual(run.attempts[0].decision, "stop")
        self.assertEqual(run.attempts[0].check.kind, "environment_error")
        strong.assert_not_called()

    def test_verified_failure_reaches_retries_and_strong_model(self):
        fast = Mock(return_value=ModelReply("demo-fast", self.partial_patch))
        strong = Mock(return_value=ModelReply("demo-strong", self.alternative_patch))
        run = run_task(
            self.task, router=CodingTaskRouter(), models={"fast": fast, "strong": strong},
            verify=partial(pagination_verifier, self.task),
        )

        self.assertEqual(run.status, "passed")
        self.assertEqual([attempt.decision for attempt in run.attempts], ["retry", "escalate", "accept"])
        self.assertEqual(fast.call_args_list[0].args, (self.task, None))
        self.assertEqual(fast.call_args_list[1].args, (
            self.task, Feedback(self.partial_patch, run.attempts[0].check),
        ))
        strong.assert_called_once_with(self.task, Feedback(self.partial_patch, run.attempts[1].check))
        self.assertEqual(run.output, self.alternative_patch)
