"""``sessionStrategy``: chats share a Honcho session per git repository or directory, off by default."""

import json
import subprocess
from unittest.mock import MagicMock

import pytest
from hermes_plugin_honcho import HonchoMemoryProvider
from hermes_plugin_honcho.client import HonchoClientConfig
from hermes_plugin_honcho.config_schema import CONFIG_SCHEMA
from hermes_plugin_honcho.host_config import migrate_block

GATEWAY_TELEGRAM = "agent:main:telegram:dm:12345"


def _config(tmp_path, **block) -> HonchoClientConfig:
    path = tmp_path / "honcho.json"
    path.write_text(json.dumps({"hosts": {"hermes": {"apiKey": "k", **block}}}))
    return HonchoClientConfig.from_global_config(config_path=path)


@pytest.fixture
def repo(tmp_path):
    """A git repository named ``ledger`` with a subdirectory."""
    root = tmp_path / "ledger"
    (root / "src" / "api").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "per-chat"),
        ("per-repo", "per-repo"),
        ("Per-Directory", "per-directory"),
        ("per-session", "per-chat"),  # 1.x's name for one session per chat
        ("global", "per-chat"),
        ("nonsense", "per-chat"),
    ],
)
def test_the_setting_parses(tmp_path, value, expected):
    block = {} if value is None else {"sessionStrategy": value}
    assert _config(tmp_path, **block).session_strategy == expected


def test_per_chat_names_the_session_after_the_chat(repo):
    name = HonchoClientConfig.resolve_session_name(
        session_id="20261221_a3f2b1", strategy="per-chat", cwd=str(repo)
    )
    assert name == "20261221_a3f2b1"


def test_per_repo_shares_one_session_across_the_repository(repo):
    names = {
        HonchoClientConfig.resolve_session_name(
            session_id=sid, strategy="per-repo", cwd=str(cwd)
        )
        for sid, cwd in (("chat-1", repo), ("chat-2", repo / "src" / "api"))
    }
    assert names == {"ledger"}


def test_per_repo_outside_a_repository_uses_the_directory(tmp_path):
    plain = tmp_path / "notes dir"
    plain.mkdir()
    name = HonchoClientConfig.resolve_session_name(
        session_id="chat-1", strategy="per-repo", cwd=str(plain)
    )
    assert name == "notes-dir"


def test_per_directory_splits_subdirectories(repo):
    name = HonchoClientConfig.resolve_session_name(
        session_id="chat-1", strategy="per-directory", cwd=str(repo / "src" / "api")
    )
    assert name == "api"


def test_without_a_working_directory_the_chat_keeps_its_own_session():
    name = HonchoClientConfig.resolve_session_name(
        session_id="chat-1", strategy="per-repo", cwd=None
    )
    assert name == "chat-1"


def test_the_provider_names_a_cli_chat_after_its_repository(tmp_path, repo):
    provider = HonchoMemoryProvider()
    cfg = _config(tmp_path, sessionStrategy="per-repo")
    key = provider._resolve_session_key(cfg, "chat-1", cwd=str(repo / "src"))
    assert key == "ledger"


def test_a_messaging_chat_stays_one_session_per_chat(tmp_path, repo):
    provider = HonchoMemoryProvider()
    cfg = _config(tmp_path, sessionStrategy="per-repo")
    key = provider._resolve_session_key(
        cfg, "chat-1", cwd=str(repo), gateway_session_key=GATEWAY_TELEGRAM
    )
    assert key == "chat-1"


def test_new_chat_in_the_same_repository_keeps_the_shared_session(tmp_path, repo):
    provider = HonchoMemoryProvider()
    provider._config = _config(tmp_path, sessionStrategy="per-repo")
    provider._session_key = provider._resolve_session_key(
        provider._config, "chat-1", cwd=str(repo)
    )
    provider.on_session_switch("chat-2")
    assert provider._session_key == "ledger"


def test_new_chat_in_a_shared_session_recalls_from_its_first_turn(tmp_path, repo):
    """Its turns count from 1 again, so the last chat's turn number must not hold recall back."""
    provider = HonchoMemoryProvider()
    provider._config = _config(tmp_path, sessionStrategy="per-repo")
    provider._session_key = provider._resolve_session_key(
        provider._config, "chat-1", cwd=str(repo)
    )
    provider._manager = MagicMock()
    provider._manager.dialectic_query.return_value = "Prefers tabs."
    provider._session_initialized = True
    provider._last_dialectic_turn, provider._turn_count = 39, 40
    provider._first_turn_seen, provider._first_recall_done = 1, True

    provider.on_session_switch("chat-2")
    provider.on_turn_start(1, "Which formatter should I use?")

    assert provider._prefetch_thread is not None
    provider._prefetch_thread.join(timeout=5)
    provider.on_turn_start(2, "And for tests?")
    assert "Prefers tabs." in provider.prefetch("And for tests?")


def test_new_chat_per_chat_moves_to_a_new_session(tmp_path):
    provider = HonchoMemoryProvider()
    provider._config = _config(tmp_path)
    provider._session_key = provider._resolve_session_key(provider._config, "chat-1")
    provider.on_session_switch("chat-2")
    assert provider._session_key == "chat-2"


@pytest.mark.parametrize(
    ("legacy", "kept"),
    [
        ("per-repo", "per-repo"),
        ("per-directory", "per-directory"),
        ("per-session", None),
        ("global", None),
    ],
)
def test_a_1x_strategy_carries_over_only_when_it_shares_by_place(legacy, kept):
    file = {"hosts": {"hermes": {"apiKey": "k", "sessionStrategy": legacy}}}
    migrate_block(file, "hermes", file)
    block = file["hosts"]["hermes"]
    assert block.get("sessionStrategy") == kept
    removed = (block.get("migration") or {}).get("removed") or []
    assert ("sessionStrategy" in removed) is (kept is None)


def test_1x_unset_default_does_not_carry_over():
    file = {"hosts": {"hermes": {"apiKey": "k"}}}
    migrate_block(file, "hermes", file)
    assert "sessionStrategy" not in file["hosts"]["hermes"]


def test_the_settings_panel_offers_the_three_strategies():
    field = next(f for f in CONFIG_SCHEMA.fields if f.key == "sessionStrategy")
    options = [getattr(o, "value", o) for o in getattr(field, "options", ())]
    assert field.default == "per-chat"
    assert not options or options == ["per-chat", "per-repo", "per-directory"]
