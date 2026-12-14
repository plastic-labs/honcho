"""plugin.yaml declares only what ``register()`` registers, so ``hermes plugins doctor`` has nothing to
warn about (#1680). Parsed with Hermes' own manifest reader, the one the doctor uses."""

from pathlib import Path
from types import SimpleNamespace

from hermes_cli.plugins_manifest import parse_manifest_file
from hermes_plugin_honcho import register

_PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _registrations():
    seen = SimpleNamespace(hooks=[], tools=[], providers=[])
    ctx = SimpleNamespace(
        register_hook=lambda name, *a, **k: seen.hooks.append(name),
        register_tool=lambda name, *a, **k: seen.tools.append(name),
        register_memory_provider=seen.providers.append,
    )
    register(ctx)
    return seen


def test_declared_hooks_and_tools_match_registrations():
    manifest = parse_manifest_file(
        _PLUGIN_DIR / "plugin.yaml", _PLUGIN_DIR, source="user", prefix=""
    )
    seen = _registrations()

    # on_session_end is a MemoryProvider method Hermes' memory manager calls itself; declaring it as
    # a plugin hook made the doctor report it as declared but never registered.
    assert sorted(manifest.provides_hooks) == sorted(seen.hooks)
    assert sorted(manifest.provides_tools) == sorted(seen.tools)
    assert [p.name for p in seen.providers] == ["honcho"]
