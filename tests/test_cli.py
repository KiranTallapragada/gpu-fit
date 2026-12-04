"""CLI routing tests: the subcommands and the backward-compatible bare-model alias.

The bare `gpu-fit MODEL ...` form must keep working after the move to
`plan`/`check`/`probe` subcommands, including `--version` in its old positions.

Uses unittest (not pytest) so `python -m unittest discover -s tests` picks it up,
matching the rest of the suite and CI; the package itself stays dependency-free.
"""
import contextlib
import io
import unittest

from gpu_fit.cli import main


def run(argv):
    """Run main(argv), swallowing output; returns (exit_code, stderr_text)."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            code = main(argv)
        except SystemExit as exc:  # argparse --version / errors exit this way
            code = exc.code
    return code, err.getvalue()


class TestVersion(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(run(["--version"])[0], 0)

    def test_abbreviation(self):
        # argparse prefix matching: `gpu-fit --ver` resolved to --version.
        self.assertEqual(run(["--ver"])[0], 0)

    def test_after_model_alias(self):
        # Regression: `gpu-fit MODEL --version` routes through the plan alias and
        # must still print the version instead of erroring on an unknown flag.
        self.assertEqual(run(["some-model", "--version"])[0], 0)

    def test_on_plan_subcommand(self):
        self.assertEqual(run(["plan", "--version"])[0], 0)


class TestRouting(unittest.TestCase):
    def test_bare_model_routes_to_plan(self):
        # A plan-specific validation error on the bare form proves the alias
        # prepended `plan`: the model was accepted and plan validated --util.
        code, err = run(["some-model", "--util", "2"])
        self.assertEqual(code, 2)
        self.assertIn("gpu-fit plan: error", err)

    def test_no_args_prints_help(self):
        self.assertEqual(run([])[0], 2)


class TestStubs(unittest.TestCase):
    def test_check(self):
        code, err = run(["check", "--url", "http://localhost:8000"])
        self.assertEqual(code, 2)
        self.assertIn("gpu-fit 2.0", err)

    def test_probe(self):
        code, err = run(["probe"])
        self.assertEqual(code, 2)
        self.assertIn("gpu-fit 2.0", err)


if __name__ == "__main__":
    unittest.main()
