"""Run the end-to-end tests against a real API and deriver on the mock provider.

Starts a stack with ``scripts/mock_stack.py`` (a fresh database, the mock LLM
provider, the Honcho API and the deriver), runs ``pytest tests/e2e`` with
``HONCHO_E2E_URL`` pointing at the API, then tears everything down. No model
provider or API key is needed.

    uv run python -m scripts.run_mock_e2e [pytest args...]

The tests load only ``tests/e2e/conftest.py``: the unit suite's conftest builds
its own database and app in-process, which these tests don't use.
"""

import os
import subprocess
import sys

from scripts.mock_stack import PROJECT_ROOT, mock_stack


def main() -> int:
    with mock_stack(deriver=True, db_prefix="e2e") as stack:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/e2e",
                "--confcutdir=tests/e2e",
                # One stack, one deriver worker: tests in parallel would only
                # queue behind each other and blur which one was slow.
                "-n",
                "0",
                *sys.argv[1:],
            ],
            cwd=PROJECT_ROOT,
            env={**os.environ, "HONCHO_E2E_URL": stack.api_url},
        )
        if exited := stack.exited():
            print(f"Stack processes exited during the run: {exited}", file=sys.stderr)
            result.returncode = result.returncode or 1
        stack.failed = result.returncode != 0
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
