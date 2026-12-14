"""The plugin imports Hermes internals that Hermes moves without shims (#1615). It must load
whichever Hermes it runs on: the function's new home on current Hermes, the old one before."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_PLUGIN_DIR = Path(__file__).resolve().parent.parent
_PROBE = "hermes_plugin_honcho_import_probe"


def _load_plugin_fresh():
    """Execute the plugin's __init__ under a throwaway package name, as Hermes loads a plugin."""
    spec = importlib.util.spec_from_file_location(
        _PROBE,
        _PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(_PLUGIN_DIR)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PROBE] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _drop_probe_modules():
    yield
    for name in [n for n in sys.modules if n == _PROBE or n.startswith(f"{_PROBE}.")]:
        del sys.modules[name]


def test_loads_when_only_the_new_hermes_location_has_the_function(monkeypatch):
    def extract(content):
        return "from session_rules.turns"

    turns = types.ModuleType("session_rules.turns")
    turns.extract_user_instruction_from_skill_message = extract
    package = types.ModuleType("session_rules")
    package.turns = turns
    monkeypatch.setitem(sys.modules, "session_rules", package)
    monkeypatch.setitem(sys.modules, "session_rules.turns", turns)
    # The old module without the name, as after the move with no re-export.
    monkeypatch.setitem(
        sys.modules, "agent.skill_commands", types.ModuleType("agent.skill_commands")
    )

    plugin = _load_plugin_fresh()

    assert plugin.extract_user_instruction_from_skill_message is extract


def test_loads_on_hermes_before_the_move(monkeypatch):
    def extract(content):
        return "from agent.skill_commands"

    old = types.ModuleType("agent.skill_commands")
    old.extract_user_instruction_from_skill_message = extract
    monkeypatch.setitem(sys.modules, "agent.skill_commands", old)
    monkeypatch.setitem(sys.modules, "session_rules", None)  # import raises ImportError
    monkeypatch.setitem(sys.modules, "session_rules.turns", None)

    plugin = _load_plugin_fresh()

    assert plugin.extract_user_instruction_from_skill_message is extract
