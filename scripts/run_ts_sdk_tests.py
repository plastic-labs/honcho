"""Run the TypeScript SDK test suite against a real, throwaway Honcho server.

Starts a stack with ``scripts/mock_stack.py`` (a fresh database, the mock LLM
provider and the Honcho API), runs ``bun test`` in ``sdks/typescript`` with
``HONCHO_TEST_URL`` pointing at the API, then tears everything down. No model
provider or API key is needed: every LLM and embedding call goes to
``src/mock_provider``.

    uv run python -m scripts.run_ts_sdk_tests [bun test args...]

or, from ``sdks/typescript``, ``bun run test``.
"""

import os
import subprocess
import sys

from scripts.mock_stack import PROJECT_ROOT, mock_stack

SDK_PATH = PROJECT_ROOT / "sdks" / "typescript"


def main() -> int:
    with mock_stack(db_prefix="ts_sdk") as stack:
        result = subprocess.run(
            ["bun", "test", *sys.argv[1:]],
            cwd=SDK_PATH,
            env={
                **os.environ,
                "HONCHO_TEST_URL": stack.api_url,
                "HONCHO_MAX_RETRIES": "0",
            },
        )
        stack.failed = result.returncode != 0
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
