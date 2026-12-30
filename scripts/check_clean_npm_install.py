"""Pack the npm packages and exercise them in fresh consumer projects.

The JavaScript counterpart of ``check_clean_install.py``. Run it with Python 3.11+
and with node, npm and bun on PATH:

    python3 scripts/check_clean_npm_install.py --package sdk
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "scripts" / "smoke_installed_npm_package.mjs"
PACKAGES = {
    "sdk": "sdks/typescript",
    "harness-plugin-core": "harness-plugin-core",
    "kilo-honcho": "kilo-honcho",
    "mcp": "mcp",
}
# Kilo supplies these to its plugins, so the package doesn't declare them.
KILO_HOST_PACKAGES = ("@opentui/solid", "solid-js")


def run(args: list[str], cwd: Path) -> str:
    print("+ " + " ".join(args), flush=True)
    # npm is npm.cmd on Windows, which only resolves through which().
    executable = shutil.which(args[0])
    if executable is None:
        raise RuntimeError(f"{args[0]} is not on PATH")
    result = subprocess.run(
        [executable, *args[1:]],
        cwd=cwd,
        env={k: v for k, v in os.environ.items() if not k.startswith("HONCHO_")},
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    if result.returncode:
        print(result.stdout, flush=True)
        result.check_returncode()
    return result.stdout


def pack(package: str, root: Path) -> tuple[dict[str, dict[str, str]], Path]:
    """Build a copy of the package outside the checkout and return its tarball."""
    source = root / "source"
    shutil.copytree(
        REPO / PACKAGES[package],
        source,
        ignore=shutil.ignore_patterns("node_modules", "dist", ".wrangler", ".dev.vars"),
    )
    manifest = json.loads((source / "package.json").read_text(encoding="utf-8"))
    run(["bun", "install", "--frozen-lockfile"], source)
    if "build" in manifest["scripts"]:
        run(["bun", "run", "build"], source)
    packed = json.loads(run(["npm", "pack", "--ignore-scripts", "--json"], source))
    archive = root / packed[0]["filename"]
    shutil.move(source / archive.name, archive)
    # The source must not be reachable, even by accident, at smoke time.
    shutil.rmtree(source)
    return manifest, archive


def add_dev(consumer: Path, versions: dict[str, str], *names: str) -> None:
    # Written to package.json because cmd.exe strips the ^ from npm.cmd's arguments.
    path = consumer / "package.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["devDependencies"] = {name: versions[name] for name in names}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    run(["npm", "install", "--no-audit", "--no-fund"], consumer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", choices=PACKAGES, required=True)
    package = parser.parse_args().package

    with tempfile.TemporaryDirectory(prefix="honcho-clean-npm-install-") as temporary:
        root = Path(temporary).resolve()
        manifest, archive = pack(package, root)
        consumer = root / "consumer"
        consumer.mkdir()
        (consumer / "package.json").write_text('{"private": true}\n', encoding="utf-8")
        smoke = shutil.copy2(SMOKE, consumer / "smoke.mjs").name

        # The MCP server runs on Bun and refuses npm.
        runtime = "bun" if package == "mcp" else "node"
        if runtime == "bun":
            run(["bun", "add", str(archive)], consumer)
        else:
            run(["npm", "install", "--no-audit", "--no-fund", str(archive)], consumer)
        run([runtime, smoke, package], consumer)

        dev = manifest["devDependencies"]
        if package in ("sdk", "harness-plugin-core"):
            # Installed after the smoke run, so they can't hide a missing dependency.
            # The SDK's types use Node's Buffer, so its users need @types/node.
            add_dev(consumer, dev, "typescript", "@types/node")
            (consumer / "types.mts").write_text(
                f'export * from "{manifest["name"]}"\n', encoding="utf-8"
            )
            tsc = "node_modules/typescript/bin/tsc"
            options = "--noEmit --strict --target es2022 --module nodenext --types node"
            run(["node", tsc, *options.split(), "types.mts"], consumer)
        if package == "kilo-honcho":
            add_dev(consumer, dev, *KILO_HOST_PACKAGES)
            run(["bun", smoke, "kilo-honcho-tui"], consumer)
        print(f"{manifest['name']}: passed", flush=True)


if __name__ == "__main__":
    main()
