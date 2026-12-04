"""The native host marker is written only after every memory file is complete."""

import json
from unittest.mock import patch

from hermes_plugin_honcho import HonchoMemoryProvider
from test_migration_ledger import _manager, _uploaded_names, _write_memory_files


def _provider(tmp_path, monkeypatch):
    """Bind a real migration manager to the native provider upload entry point."""
    _write_memory_files(tmp_path / "memories", "MEMORY.md", "USER.md")
    manager, remote = _manager(tmp_path, monkeypatch)
    cfg = manager._config
    cfg.hermes_home = tmp_path
    cfg.config_path = tmp_path / "honcho.json"
    cfg.raw = {"hosts": {cfg.host: {"schemaVersion": 2}}}
    cfg.config_path.write_text(json.dumps(cfg.raw))
    provider = HonchoMemoryProvider()
    provider._manager, provider._session_key = manager, "cli:test"
    return provider, cfg, remote


def test_partial_migration_does_not_stamp_native_host_marker(tmp_path, monkeypatch):
    """A later startup retries the failed file without repeating successful files."""
    provider, cfg, remote = _provider(tmp_path, monkeypatch)

    def fail_user_file(*, file, **kwargs):
        if file[0] == "user_profile.md":
            raise RuntimeError("upload failed")

    remote.upload_file.side_effect = fail_user_file
    with patch("hermes_plugin_honcho.host_config.save_host") as save:
        provider._upload_memory_files_once(cfg)
        save.assert_not_called()
        remote.upload_file.reset_mock()
        remote.upload_file.side_effect = None
        provider._upload_memory_files_once(cfg)
        assert _uploaded_names(remote) == ["user_profile.md"]
        save.assert_called_once()
        assert provider._MEMORY_FILES_MARKER in save.call_args.args[2]
        provider._upload_memory_files_once(cfg)
        assert save.call_count == 1


def test_reconciled_upload_completes_native_host_marker(tmp_path, monkeypatch):
    """A crash before local ledger persistence is recovered without re-uploading."""
    provider, cfg, remote = _provider(tmp_path, monkeypatch)
    uploaded = set()
    remote.upload_file.side_effect = lambda **kw: uploaded.add(
        kw["metadata"]["migration_id"]
    )
    remote.messages.side_effect = lambda **kw: (
        [object()] if kw["filters"]["metadata"]["migration_id"] in uploaded else []
    )
    with patch("hermes_plugin_honcho.host_config.save_host") as save:
        with patch(
            "hermes_plugin_honcho.session_migration.atomic_json_write",
            side_effect=OSError("disk full"),
        ):
            provider._upload_memory_files_once(cfg)
        save.assert_not_called()
        provider._upload_memory_files_once(cfg)
        assert _uploaded_names(remote) == ["consolidated_memory.md", "user_profile.md"]
        save.assert_called_once()
