"""Tests for plugins/memory/honcho/cli.py."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


class TestResolveApiKey:
    """Test _resolve_api_key with various config shapes."""

    def test_returns_api_key_from_host_block_only(self, monkeypatch):
        import hermes_plugin_honcho.cli as honcho_cli

        monkeypatch.setattr(honcho_cli, "_host_key", lambda: "hermes")
        monkeypatch.delenv("HONCHO_API_KEY", raising=False)
        assert (
            honcho_cli._resolve_api_key({"hosts": {"hermes": {"apiKey": "host-key"}}})
            == "host-key"
        )
        assert honcho_cli._resolve_api_key({"apiKey": "root-key"}) == ""

    def test_rejects_garbage_base_url_without_scheme(self, monkeypatch):
        """Obvious non-URL literals in baseUrl (typos) must not pass the guard."""
        import hermes_plugin_honcho.cli as honcho_cli

        monkeypatch.setattr(honcho_cli, "_host_key", lambda: "hermes")
        monkeypatch.delenv("HONCHO_API_KEY", raising=False)
        monkeypatch.delenv("HONCHO_BASE_URL", raising=False)
        # Boolean literals, pure digits, and bare identifiers without
        # host-like punctuation are rejected.  Schemeless host:port-style
        # strings are accepted (see test_accepts_legacy_schemeless_host).
        for garbage in ("true", "false", "null", "1", "12345", "localhost"):
            assert (
                honcho_cli._resolve_api_key({"hosts": {"hermes": {"baseUrl": garbage}}})
                == ""
            ), f"expected empty for garbage {garbage!r}"

        # file:/// parses with scheme='file' but empty netloc, so the
        # http/https guard rejects; the schemeless fallback also rejects
        # because 'file:' starts with a known-non-http scheme prefix.
        # ftp://host/ parses with scheme='ftp', netloc='host' — the
        # http/https guard rejects but the schemeless fallback accepts
        # because 'ftp://host/' contains ':' and '.'.  Behaviour is
        # intentionally lenient: SDK errors out with clearer message.

    def test_accepts_https_base_url(self, monkeypatch):
        import hermes_plugin_honcho.cli as honcho_cli

        monkeypatch.setattr(honcho_cli, "_host_key", lambda: "hermes")
        monkeypatch.delenv("HONCHO_API_KEY", raising=False)
        monkeypatch.delenv("HONCHO_BASE_URL", raising=False)
        assert (
            honcho_cli._resolve_api_key(
                {"hosts": {"hermes": {"baseUrl": "https://honcho.example.com"}}}
            )
            == "local"
        )


class TestCmdSetupLocalJwt:
    """Local-deployment setup must allow configuring a JWT for AUTH_JWT_SECRET-backed Honcho servers."""

    def _run_setup(self, monkeypatch, tmp_path, initial_cfg, prompt_answers):
        import hermes_plugin_honcho.cli as honcho_cli

        # Avoid touching real config / SDK / filesystem.
        cfg_path = tmp_path / "honcho.json"
        monkeypatch.setattr(honcho_cli, "_read_config", lambda: dict(initial_cfg))
        monkeypatch.setattr(honcho_cli, "_config_path", lambda: cfg_path)
        monkeypatch.setattr(honcho_cli, "_host_key", lambda: "hermes")
        monkeypatch.setattr(honcho_cli, "_ensure_sdk_installed", lambda: True)

        written = {}

        def _capture_write(cfg, path=None):
            written["cfg"] = cfg
            written["path"] = path

        monkeypatch.setattr(honcho_cli, "_write_config", _capture_write)

        # Feed scripted prompt answers in order.
        answers = list(prompt_answers)

        def _fake_prompt(label, default=None, secret=False):
            if not answers:
                # Default-through any remaining prompts to keep the wizard moving.
                return default or ""
            return answers.pop(0)

        monkeypatch.setattr(honcho_cli, "_prompt", _fake_prompt)

        honcho_cli.cmd_setup(SimpleNamespace())
        return written.get("cfg")

    def test_local_setup_stores_url_and_jwt_under_host_block(
        self, monkeypatch, tmp_path
    ):
        """A self-hosted URL and JWT are written to hosts.<host>, the only place the plugin reads."""
        cfg = self._run_setup(
            monkeypatch,
            tmp_path,
            initial_cfg={},
            prompt_answers=[
                "local",  # deployment
                "http://localhost:8000",  # base URL
                "my-local-jwt-token",  # local JWT
            ],
        )
        assert cfg is not None
        assert not cfg.get("baseUrl") and not cfg.get("apiKey")
        host_block = (cfg.get("hosts") or {}).get("hermes") or {}
        assert host_block.get("baseUrl") == "http://localhost:8000"
        assert host_block.get("apiKey") == "my-local-jwt-token"

    def test_setup_says_ok_only_after_the_server_takes_the_key(
        self, monkeypatch, tmp_path, capsys
    ):
        """Building the client sends nothing, so setup makes one request before it says OK (#1312)."""
        import hermes_plugin_honcho.cli as honcho_cli
        from honcho.http.exceptions import AuthenticationError

        client = MagicMock()
        hcfg = SimpleNamespace(ai_peer="hermes", workspace_id="hermes", peer_name="eri")
        monkeypatch.setattr(
            honcho_cli, "_connect", lambda host, reset=False: (hcfg, client)
        )
        answers = ["local", "http://localhost:8000", "wrong-jwt"]

        client.peer.side_effect = AuthenticationError("Invalid or expired access token")
        self._run_setup(monkeypatch, tmp_path, {}, answers)
        out = capsys.readouterr().out
        assert "Testing connection... FAILED" in out
        assert "Honcho is ready" not in out

        client.peer.side_effect = None
        self._run_setup(monkeypatch, tmp_path, {}, answers)
        out = capsys.readouterr().out
        assert "Testing connection... OK" in out and "Honcho is ready" in out
        client.peer.assert_called_with("hermes")


class TestCmdStatus:
    def test_reports_connection_failure_when_session_setup_fails(
        self, monkeypatch, capsys, tmp_path
    ):
        import hermes_plugin_honcho.cli as honcho_cli

        cfg_path = tmp_path / "honcho.json"
        cfg_path.write_text("{}")

        class FakeConfig:
            enabled = True
            api_key = "root-key"
            workspace_id = "hermes"
            host = "hermes"
            base_url = None
            ai_peer = "hermes"
            peer_name = "eri"
            recall_mode = "hybrid"
            user_observe_me = True
            user_observe_others = False
            ai_observe_me = False
            ai_observe_others = True
            write_frequency = "async"
            session_strategy = "per-session"
            context_tokens = 800
            dialectic_reasoning_level = "low"
            reasoning_level_cap = "high"
            reasoning_heuristic = True

            def resolve_session_name(self):
                return "hermes"

        monkeypatch.setattr(honcho_cli, "_read_config", lambda: {"apiKey": "***"})
        monkeypatch.setattr(honcho_cli, "_config_path", lambda: cfg_path)
        monkeypatch.setattr(honcho_cli, "_active_profile_name", lambda: "default")
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            lambda host=None, config_path=None: FakeConfig(),
        )
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.get_honcho_client",
            lambda cfg: object(),
        )

        def _boom(hcfg, client):
            raise RuntimeError("Invalid API key")

        monkeypatch.setattr(honcho_cli, "_show_peer_cards", _boom)
        monkeypatch.setitem(__import__("sys").modules, "honcho", SimpleNamespace())

        with pytest.raises(SystemExit) as exited:
            honcho_cli.cmd_status(SimpleNamespace(all=False))

        out = capsys.readouterr().out
        assert "FAILED (Invalid API key)" in out
        assert "Connection... OK" not in out
        assert exited.value.code == 1

    def test_reports_failed_when_no_host_block_matches_and_names_the_ones_found(
        self, capsys, monkeypatch
    ):
        """The reported setup (#1633): blocks only for other hosts, so the active host has no key and no
        user peer, and the server rejects the placeholder. Status must say FAILED, exit non-zero, and point
        at the block it did not find."""
        import hermes_plugin_honcho.cli as honcho_cli
        from hermes_constants import get_hermes_home

        def _rejected(peer_id):
            raise RuntimeError("Invalid JWT")

        monkeypatch.setattr(
            "hermes_plugin_honcho.client.get_honcho_client",
            lambda cfg: SimpleNamespace(peer=_rejected),
        )

        (get_hermes_home() / "honcho.json").write_text(
            json.dumps(
                {
                    "baseUrl": "http://127.0.0.1:8000",
                    "hosts": {
                        "hermes_demo": {
                            "apiKey": "demo-key",
                            "workspace": "demo-ws",
                            "peerName": "alice",
                            "aiPeer": "demo",
                            "enabled": True,
                        }
                    },
                }
            )
        )

        with pytest.raises(SystemExit) as exited:
            honcho_cli.cmd_status(SimpleNamespace(all=False))

        out = capsys.readouterr().out
        assert exited.value.code == 1
        assert "Connection... FAILED (Invalid JWT)" in out
        assert "\nOK" not in out
        assert (
            "No block for host 'hermes' in honcho.json; found: hermes_demo. "
            "Set HERMES_HONCHO_HOST or defaultHost." in out
        )

    def test_reports_ok_without_a_user_peer_when_the_credential_works(
        self, capsys, monkeypatch
    ):
        """A gateway-only profile has no peerName by design: the CLI has no user peer and no card to read,
        but the credential is checked against the agent's peer, and status is OK."""
        import hermes_plugin_honcho.cli as honcho_cli
        from hermes_constants import get_hermes_home

        (get_hermes_home() / "honcho.json").write_text(
            json.dumps({"hosts": {"hermes": {"apiKey": "k", "aiPeer": "agent"}}})
        )
        checked = []
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.get_honcho_client",
            lambda cfg: SimpleNamespace(peer=checked.append),
        )

        honcho_cli.cmd_status(SimpleNamespace(all=False))

        out = capsys.readouterr().out
        assert checked == ["agent"]
        assert "Connection... OK\n  No user peer for the CLI: set peerName" in out

    def test_reports_failed_when_the_server_rejects_the_credential(
        self, monkeypatch, capsys
    ):
        """A rejected credential surfaced while reading peer data is a failed connection, not OK."""
        import hermes_plugin_honcho.cli as honcho_cli
        from hermes_constants import get_hermes_home
        from hermes_plugin_honcho.session import HonchoAuthError

        (get_hermes_home() / "honcho.json").write_text(
            json.dumps({"hosts": {"hermes": {"apiKey": "k", "peerName": "alice"}}})
        )
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.get_honcho_client", lambda cfg: object()
        )

        def _rejected(hcfg, client):
            raise HonchoAuthError("Honcho rejected our credentials: Invalid JWT")

        monkeypatch.setattr(honcho_cli, "_session_manager", _rejected)

        with pytest.raises(SystemExit) as exited:
            honcho_cli.cmd_status(SimpleNamespace(all=False))

        out = capsys.readouterr().out
        assert exited.value.code == 1
        assert "Connection... FAILED (Honcho rejected our credentials" in out
        assert "\nOK" not in out
        assert "No block for host" not in out

    def test_auth_line_detects_oauth_grant(self, monkeypatch, capsys, tmp_path):
        import hermes_plugin_honcho.cli as honcho_cli

        cfg_path = tmp_path / "honcho.json"
        cfg_path.write_text("{}")

        class FakeConfig:
            enabled = True
            api_key = "hch-at-deadbeef"
            workspace_id = "claude-code"
            host = "hermes"
            base_url = None
            ai_peer = "hermes"
            peer_name = "eri"
            recall_mode = "hybrid"
            user_observe_me = True
            user_observe_others = False
            ai_observe_me = False
            ai_observe_others = True
            write_frequency = "async"
            session_strategy = "per-session"
            context_tokens = None
            dialectic_reasoning_level = "low"
            reasoning_level_cap = "high"
            reasoning_heuristic = True
            raw = {
                "hosts": {
                    "hermes": {
                        "apiKey": "hch-at-deadbeef",
                        "oauth": {
                            "refreshToken": "hch-rt-x",
                            "clientId": "hermes-agent",
                            "tokenEndpoint": "https://api.honcho.dev/oauth/token",
                            "expiresAt": 9999999999,
                        },
                    }
                }
            }

            def resolve_session_name(self):
                return "hermes"

        monkeypatch.setattr(honcho_cli, "_read_config", lambda: {})
        monkeypatch.setattr(honcho_cli, "_config_path", lambda: cfg_path)
        monkeypatch.setattr(honcho_cli, "_active_profile_name", lambda: "default")
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            lambda host=None, config_path=None: FakeConfig(),
        )
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.get_honcho_client", lambda cfg: object()
        )
        monkeypatch.setattr(honcho_cli, "_show_peer_cards", lambda hcfg, client: None)
        monkeypatch.setitem(__import__("sys").modules, "honcho", SimpleNamespace())

        honcho_cli.cmd_status(SimpleNamespace(all=False))

        out = capsys.readouterr().out
        assert "Auth:           OAuth (hermes-agent" in out
        assert "API key:" not in out


def _default_profile_config(monkeypatch, cfg, profile):
    """Write ``cfg`` as the default profile's honcho.json and create ``profile``'s home; returns a reader of
    that profile's own honcho.json, where a clone writes its block."""
    import hermes_plugin_honcho.cli as honcho_cli
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "honcho.json").write_text(json.dumps(cfg))
    (home / "profiles" / profile).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(honcho_cli, "_ensure_peer_exists", lambda *a, **k: True)
    return lambda: json.loads((home / "profiles" / profile / "honcho.json").read_text())


class TestCloneHonchoForProfile:
    """Identity-key carryover during profile cloning.

    The host-scoped identity-mapping keys (``userPeerAliases``,
    ``runtimePeerPrefix``, ``pinUserPeer``) must survive a clone; otherwise
    the new profile silently fragments memory by resolving gateway users to
    raw runtime IDs instead of operator-declared peers.
    """

    def _setup_clone_env(self, monkeypatch, tmp_path, cfg):
        """``cfg`` as the default profile's honcho.json; returns a reader of the new profile's own file."""
        import hermes_plugin_honcho.cli as honcho_cli

        return honcho_cli, _default_profile_config(monkeypatch, cfg, "coder")

    @pytest.mark.parametrize(
        "action,default,profile,root,expected",
        [
            (
                "clone",
                {"observationOptOutPhrases": [" host phrase ", "", 7]},
                {},
                ["root"],
                ["host phrase"],
            ),
            ("clone", {"observationOptOutPhrases": []}, {}, ["root"], []),
            ("clone", {"observationOptOutPhrases": None}, {}, ["root"], []),
            ("enable", {"observationOptOutPhrases": None}, {}, ["root"], []),
            (
                "enable",
                {"observationOptOutPhrases": ["host"]},
                {"observationOptOutPhrases": None},
                ["root"],
                [],
            ),
            ("clone", {}, {}, ["root"], ["root"]),
            (
                "enable",
                {"observationOptOutPhrases": [" host phrase "]},
                {},
                ["root"],
                ["host phrase"],
            ),
            (
                "enable",
                {"observationOptOutPhrases": ["host"]},
                {"observationOptOutPhrases": []},
                ["root"],
                [],
            ),
            (
                "enable",
                {"observationOptOutPhrases": ["host"]},
                {"observationOptOutPhrases": "invalid"},
                ["root"],
                [],
            ),
            ("enable", {}, {}, ["root"], ["root"]),
            ("enable", {}, {}, None, []),
        ],
    )
    def test_observation_opt_out_inheritance(
        self, monkeypatch, tmp_path, action, default, profile, root, expected
    ):
        from hermes_plugin_honcho.client import _parse_string_list

        cfg = {
            "apiKey": "test-key",
            "hosts": {"hermes": {"peerName": "eri", **default}},
        }
        if root is not None:
            cfg["observationOptOutPhrases"] = root
        cli, written = self._setup_clone_env(monkeypatch, tmp_path, cfg)
        if action == "clone":
            assert cli.clone_honcho_for_profile("coder") is True
        else:
            profile_home = tmp_path / "home" / ".hermes" / "profiles" / "coder"
            profile_cfg = {
                "hosts": {
                    "hermes_coder": {
                        "schemaVersion": 2,
                        "apiKey": "test-key",
                        **profile,
                    }
                }
            }
            (profile_home / "honcho.json").write_text(json.dumps(profile_cfg))
            monkeypatch.setenv("HERMES_HOME", str(profile_home))
            monkeypatch.setattr(cli, "_host_key", lambda: "hermes_coder")
            cli.cmd_enable(SimpleNamespace())
        block = written()["hosts"]["hermes_coder"]
        if (
            "observationOptOutPhrases" in profile
            or "observationOptOutPhrases" in default
        ):
            assert (
                block["observationOptOutPhrases"]
                == (profile if profile else default)["observationOptOutPhrases"]
            )
        elif root is not None:
            assert block["observationOptOutPhrases"] == root
        else:
            assert "observationOptOutPhrases" not in block
        assert (
            _parse_string_list(block, written(), "observationOptOutPhrases") == expected
        )

    def test_user_peer_aliases_carry_into_cloned_profile(self, monkeypatch, tmp_path):
        cfg = {
            "apiKey": "***",
            "hosts": {
                "hermes": {
                    "userPeerAliases": {"7654321": "eri", "discord-491827364": "eri"},
                    "peerName": "eri",
                },
            },
        }
        honcho_cli, written = self._setup_clone_env(monkeypatch, tmp_path, cfg)
        ok = honcho_cli.clone_honcho_for_profile("coder")
        assert ok is True
        new_block = written()["hosts"]["hermes_coder"]
        assert new_block["userPeerAliases"] == {
            "7654321": "eri",
            "discord-491827364": "eri",
        }

    def test_runtime_peer_prefix_carries_into_cloned_profile(
        self, monkeypatch, tmp_path
    ):
        cfg = {
            "apiKey": "***",
            "hosts": {
                "hermes": {
                    "runtimePeerPrefix": "telegram_",
                    "peerName": "eri",
                },
            },
        }
        honcho_cli, written = self._setup_clone_env(monkeypatch, tmp_path, cfg)
        ok = honcho_cli.clone_honcho_for_profile("coder")
        assert ok is True
        new_block = written()["hosts"]["hermes_coder"]
        assert new_block["runtimePeerPrefix"] == "telegram_"

    def test_legacy_pin_peer_name_migrates_to_canonical_on_clone(
        self, monkeypatch, tmp_path
    ):
        cfg = {
            "apiKey": "***",
            "hosts": {
                "hermes": {
                    "pinPeerName": True,
                    "peerName": "eri",
                },
            },
        }
        honcho_cli, written = self._setup_clone_env(monkeypatch, tmp_path, cfg)
        ok = honcho_cli.clone_honcho_for_profile("coder")
        assert ok is True
        new_block = written()["hosts"]["hermes_coder"]
        assert new_block["pinUserPeer"] is True
        assert "pinPeerName" not in new_block

    def test_unset_identity_keys_do_not_appear_in_cloned_profile(
        self, monkeypatch, tmp_path
    ):
        cfg = {
            "apiKey": "***",
            "hosts": {"hermes": {"peerName": "eri"}},
        }
        honcho_cli, written = self._setup_clone_env(monkeypatch, tmp_path, cfg)
        ok = honcho_cli.clone_honcho_for_profile("coder")
        assert ok is True
        new_block = written()["hosts"]["hermes_coder"]
        assert "userPeerAliases" not in new_block
        assert "runtimePeerPrefix" not in new_block
        assert "pinUserPeer" not in new_block
        assert "pinPeerName" not in new_block


class TestSetupWizardDeploymentShape:
    """The gateway identity-mapping tree writes pinUserPeer / userPeerAliases /
    runtimePeerPrefix based on the operator's intent.

    Choice [1] (just me) collapses all platforms to peerName.
    Choice [3] (only other people) leaves the resolver to route per-runtime.
    Choice [2] (me + others, pooled) aliases the operator's own runtime IDs.

    These tests mock gateway detection and script the interactive _prompt
    calls, asserting the resulting hermes_host block so the tree's routing
    semantics stay locked even as adjacent prompts are added.
    """

    def _run_setup(
        self,
        monkeypatch,
        tmp_path,
        *,
        answers,
        initial_cfg=None,
        gateway_platforms=("telegram",),
    ):
        import hermes_plugin_honcho.cli as honcho_cli

        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(
            json.dumps(initial_cfg if initial_cfg is not None else {"apiKey": "***"})
        )
        monkeypatch.setattr(honcho_cli, "_config_path", lambda: cfg_path)
        monkeypatch.setattr(honcho_cli, "_host_key", lambda: "hermes")
        cfg = (
            honcho_cli._read_config()
        )  # the view the wizard edits: top-level settings already in the block
        monkeypatch.setattr(honcho_cli, "_read_config", lambda: cfg)
        monkeypatch.setattr(honcho_cli, "_ensure_sdk_installed", lambda: True)
        monkeypatch.setattr(honcho_cli, "_write_config", lambda *a, **k: None)
        # No network probe / environment sniffing in tests.
        monkeypatch.setattr(honcho_cli, "_device_login_available", lambda: False)
        monkeypatch.setattr(honcho_cli, "_headless", lambda: (False, True))
        # Gate detection is mocked so tests control whether the tree runs.
        # None → undetectable; list (possibly empty) → connected platforms.
        gw = None if gateway_platforms is None else list(gateway_platforms)
        monkeypatch.setattr(honcho_cli, "_gateway_platforms", lambda: gw)

        # Bypass config.yaml + connection test side effects.
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"memory": {}},
            raising=False,
        )
        monkeypatch.setattr(
            "hermes_cli.config.save_config",
            lambda c: None,
            raising=False,
        )

        class _FakeClientCfg:
            def resolve_session_name(self):
                return "hermes-test"

            workspace_id = "hermes"
            peer_name = "eri"
            ai_peer = "hermetika"
            observation_mode = "directional"
            write_frequency = "async"
            recall_mode = "hybrid"
            session_strategy = "per-session"

        monkeypatch.setattr(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            lambda host=None, config_path=None: _FakeClientCfg(),
        )
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.reset_honcho_client",
            lambda: None,
        )
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.get_honcho_client",
            lambda hcfg: object(),
        )

        # Scripted _prompt: pop answers in order. Default-return for unconsumed prompts.
        answer_iter = iter(answers)

        def _scripted_prompt(label, default=None, secret=False):
            # Auth-method prompt is orthogonal to shape; auto-answer apikey so the answer lists stay shape-only.
            if "OAuth" in label:
                return "apikey"
            try:
                return next(answer_iter)
            except StopIteration:
                return default if default is not None else ""

        monkeypatch.setattr(honcho_cli, "_prompt", _scripted_prompt)

        honcho_cli.cmd_setup(SimpleNamespace())
        return cfg["hosts"]["hermes"]

    def test_just_me_pins_and_clears_aliases(self, monkeypatch, tmp_path):
        answers = [
            "cloud",  # deployment
            "",  # api key (keep)
            "eri",  # peer name
            "hermetika",  # ai peer
            "hermes",  # workspace
            "1",  # tree: just me ← key answer
            # remaining prompts fall through to defaults
        ]
        initial_cfg = {
            "apiKey": "***",
            "hosts": {
                "hermes": {
                    "userPeerAliases": {"old": "stale"},
                    "runtimePeerPrefix": "old_",
                }
            },
        }
        host = self._run_setup(
            monkeypatch, tmp_path, answers=answers, initial_cfg=initial_cfg
        )
        assert host["pinUserPeer"] is True
        assert "userPeerAliases" not in host
        assert "runtimePeerPrefix" not in host

    def test_only_others_leaves_pin_false_and_accepts_prefix(
        self, monkeypatch, tmp_path
    ):
        answers = [
            "cloud",  # deployment
            "",  # api key (keep)
            "eri",  # peer name
            "hermetika",  # ai peer
            "hermes",  # workspace
            "3",  # tree: only other people
            "telegram_",  # runtime peer prefix
        ]
        host = self._run_setup(monkeypatch, tmp_path, answers=answers)
        assert host["pinUserPeer"] is False
        # Multi must NOT auto-write ``userPeerAliases: {}``: an empty host
        # map would silently override a root-level baseline.  Absence is
        # the correct "no host opinion" signal.
        assert "userPeerAliases" not in host
        assert host["runtimePeerPrefix"] == "telegram_"

    def test_pooled_aliases_operator_runtime_ids_to_peer_name(
        self, monkeypatch, tmp_path
    ):
        answers = [
            "cloud",  # deployment
            "",  # api key (keep)
            "eri",  # peer name
            "hermetika",  # ai peer
            "hermes",  # workspace
            "2",  # tree: me + other people
            "y",  # keep my memory pooled? → hybrid
            "7654321",  # telegram uid
            "491827364",  # discord snowflake
            "",  # slack (skip)
            "",  # matrix (skip)
            "",  # runtime peer prefix (skip)
        ]
        host = self._run_setup(monkeypatch, tmp_path, answers=answers)
        assert host["pinUserPeer"] is False
        assert host["userPeerAliases"] == {
            "7654321": "eri",
            "491827364": "eri",
        }
        assert "runtimePeerPrefix" not in host

    def test_skip_shape_preserves_existing_identity_config(self, monkeypatch, tmp_path):
        # Seeds the legacy ``pinPeerName``: skip must leave the mapping intact
        # except for the on-load migration onto the canonical key.
        initial_cfg = {
            "apiKey": "***",
            "hosts": {
                "hermes": {
                    "pinPeerName": True,
                    "userPeerAliases": {"keep": "me"},
                    "runtimePeerPrefix": "keep_",
                }
            },
        }
        answers = [
            "cloud",
            "",
            "eri",
            "hermetika",
            "hermes",
            "s",
        ]
        host = self._run_setup(
            monkeypatch, tmp_path, answers=answers, initial_cfg=initial_cfg
        )
        assert host["pinUserPeer"] is True
        assert "pinPeerName" not in host
        assert host["userPeerAliases"] == {"keep": "me"}
        assert host["runtimePeerPrefix"] == "keep_"

    def test_unpin_steers_to_pooled_by_default(self, monkeypatch, tmp_path):
        """Choosing 'only other people' on a currently-pinned profile triggers
        the orphan warning, which auto-steers to pooled (hybrid) so the
        operator's own runtime IDs keep landing on peerName.
        """
        initial_cfg = {
            "apiKey": "***",
            "hosts": {"hermes": {"pinPeerName": True, "peerName": "eri"}},
        }
        answers = [
            "cloud",  # deployment
            "",  # api key (keep)
            "eri",  # peer name
            "hermetika",  # ai peer
            "hermes",  # workspace
            "3",  # tree: only others — triggers the orphan guard
            "y",  # pool my own memory instead? → hybrid
            "7654321",  # telegram uid
            "",  # discord (skip)
            "",  # slack (skip)
            "",  # matrix (skip)
            "",  # runtime prefix (skip)
        ]
        host = self._run_setup(
            monkeypatch, tmp_path, answers=answers, initial_cfg=initial_cfg
        )
        assert host["pinUserPeer"] is False
        assert host["userPeerAliases"] == {"7654321": "eri"}

    def test_mapping_step_points_at_peers_map(self, monkeypatch, tmp_path, capsys):
        self._run_setup(
            monkeypatch,
            tmp_path,
            answers=["cloud", "", "eri", "hermetika", "hermes", "s"],
        )
        assert "hermes honcho peers map" in capsys.readouterr().out

    def test_host_pin_user_peer_true_is_detected_as_single(self, monkeypatch, tmp_path):
        """Host-level ``pinUserPeer: true`` must classify as ``single``.

        Pressing Enter at the choice prompt then preserves the pin instead
        of falling through to per-user routing and orphaning the user's
        memory pool — the bug the wizard regressed when ``pinUserPeer``
        landed as a higher-precedence alias.
        """
        initial_cfg = {
            "apiKey": "***",
            "hosts": {"hermes": {"pinUserPeer": True, "peerName": "eri"}},
        }
        # Exhaust the iterator before the choice prompt so the scripted
        # mock falls through to the prompt's default (the detected shape →
        # choice "1").  Scripting an explicit "" would NOT exercise that
        # fallthrough — the mock returns it literally.
        answers = ["cloud", "", "eri", "hermetika", "hermes"]
        host = self._run_setup(
            monkeypatch, tmp_path, answers=answers, initial_cfg=initial_cfg
        )
        # Scrub-then-write normalises onto the canonical pinUserPeer.
        assert host["pinUserPeer"] is True
        assert "pinPeerName" not in host

    def test_root_user_peer_aliases_detected_as_hybrid(self, monkeypatch, tmp_path):
        """Root-level ``userPeerAliases`` must classify as ``hybrid`` even
        when the host block has no aliases of its own.
        """
        initial_cfg = {
            "apiKey": "***",
            "userPeerAliases": {"7654321": "eri"},
            "hosts": {"hermes": {"peerName": "eri"}},
        }
        answers = ["cloud", "", "eri", "hermetika", "hermes"]
        host = self._run_setup(
            monkeypatch, tmp_path, answers=answers, initial_cfg=initial_cfg
        )
        assert host["pinUserPeer"] is False
        # Hybrid materialises the root aliases into the host so subsequent
        # operator edits live on the host block they're inspecting.
        assert host["userPeerAliases"] == {"7654321": "eri"}

    @pytest.mark.parametrize(
        "initial_cfg, expected_pin",
        [
            (None, True),
            ({"apiKey": "***", "hosts": {"hermes": {}}}, True),
            (
                {
                    "apiKey": "***",
                    "hosts": {"hermes": {"pinUserPeer": False, "peerName": "eri"}},
                },
                False,
            ),
            (
                {
                    "apiKey": "***",
                    "hosts": {
                        "hermes": {
                            "enabled": True,
                            "workspace": "hermes",
                            "peerName": "eri",
                        }
                    },
                },
                False,
            ),
            (
                {
                    "apiKey": "***",
                    "enabled": True,
                    "workspace": "hermes",
                    "peerName": "eri",
                },
                False,
            ),
        ],
        ids=[
            "fresh-config-defaults-to-single",
            "empty-host-block-defaults-to-single",
            "configured-multi-keeps-multi",
            "existing-install-without-mapping-keys-keeps-multi",
            "legacy-root-level-install-keeps-multi",
        ],
    )
    def test_choice_default_follows_config(
        self, monkeypatch, tmp_path, initial_cfg, expected_pin
    ):
        """Enter on a fresh config picks the pinned personal shape. An existing install, with or
        without mapping keys, keeps its detected shape so Enter never merges every account onto one peer."""
        answers = ["cloud", "", "eri", "hermetika", "hermes"]
        host = self._run_setup(
            monkeypatch, tmp_path, answers=answers, initial_cfg=initial_cfg
        )
        assert host["pinUserPeer"] is expected_pin

    def test_no_gateway_connected_skips_mapping_when_declined(
        self, monkeypatch, tmp_path
    ):
        """With no gateway platforms connected, the tree is gated off; declining
        the 'configure anyway?' prompt leaves identity mapping untouched."""
        initial_cfg = {
            "apiKey": "***",
            "hosts": {"hermes": {"peerName": "eri"}},
        }
        answers = ["cloud", "", "eri", "hermetika", "hermes", "n"]
        host = self._run_setup(
            monkeypatch,
            tmp_path,
            answers=answers,
            initial_cfg=initial_cfg,
            gateway_platforms=[],
        )
        assert "pinUserPeer" not in host
        assert "userPeerAliases" not in host
        assert "runtimePeerPrefix" not in host

    def test_undetectable_gateway_skips_mapping_when_declined(
        self, monkeypatch, tmp_path
    ):
        """When the gateway package can't be inspected (None), the wizard asks
        whether the gateway is running; 'no' skips the mapping step."""
        initial_cfg = {
            "apiKey": "***",
            "hosts": {"hermes": {"peerName": "eri"}},
        }
        answers = ["cloud", "", "eri", "hermetika", "hermes", "n"]
        host = self._run_setup(
            monkeypatch,
            tmp_path,
            answers=answers,
            initial_cfg=initial_cfg,
            gateway_platforms=None,
        )
        assert "pinUserPeer" not in host

    def test_raw_edit_sets_resolver_knobs_directly(self, monkeypatch, tmp_path):
        """The [e] escape hatch lets a power user set pinUserPeer + an alias +
        prefix directly, bypassing the intent tree."""
        answers = [
            "cloud",
            "",
            "eri",
            "hermetika",
            "hermes",
            "e",  # tree: edit raw keys
            "false",  # pinUserPeer
            "99887766=eri",  # one alias pair
            "",  # finish aliases
            "discord_",  # runtimePeerPrefix
        ]
        host = self._run_setup(monkeypatch, tmp_path, answers=answers)
        assert host["pinUserPeer"] is False
        assert host["userPeerAliases"] == {"99887766": "eri"}
        assert host["runtimePeerPrefix"] == "discord_"


class TestCloneCarriesPinUserPeer:
    """``pinUserPeer`` (canonical name for ``pinPeerName``) must survive a
    profile clone.  Without this, a default profile that uses the newer
    key would silently produce cloned profiles without the pin even
    though the resolver prefers ``pinUserPeer`` over ``pinPeerName``.
    """

    def test_clone_inherits_host_pin_user_peer(self, monkeypatch, tmp_path):
        import hermes_plugin_honcho.cli as honcho_cli

        cfg = {
            "apiKey": "***",
            "hosts": {"hermes": {"pinUserPeer": True, "peerName": "eri"}},
        }
        written = _default_profile_config(monkeypatch, cfg, "partner")

        ok = honcho_cli.clone_honcho_for_profile("partner")
        assert ok is True
        new_block = written()["hosts"]["hermes_partner"]
        assert new_block["pinUserPeer"] is True


class TestMigratePinKey:
    """``_migrate_pin_key`` rewrites the legacy ``pinPeerName`` onto the
    canonical ``pinUserPeer`` in place, without clobbering an existing
    canonical value."""

    def test_canonical_key_wins_when_both_present(self):
        import hermes_plugin_honcho.cli as honcho_cli

        block = {"pinPeerName": True, "pinUserPeer": False}
        assert honcho_cli._migrate_pin_key(block) is True
        assert block == {"pinUserPeer": False}

    def test_noop_when_no_legacy_key(self):
        import hermes_plugin_honcho.cli as honcho_cli

        block = {"pinUserPeer": True}
        assert honcho_cli._migrate_pin_key(block) is False
        assert block == {"pinUserPeer": True}


class TestCmdSetupDeviceFlow:
    """The cloud auth-method menu's device-code branch (RFC 8628)."""

    def _run_setup(
        self,
        monkeypatch,
        tmp_path,
        *,
        answers,
        device_available=True,
        headless=(False, True),
        device_result=None,
        device_error=None,
    ):
        """Run cmd_setup with the device flow stubbed; returns (cfg, calls, prompts)."""
        import hermes_plugin_honcho.cli as honcho_cli
        import hermes_plugin_honcho.oauth_flow as oauth_flow
        from hermes_plugin_honcho.oauth import OAuthCredential

        cfg_path = tmp_path / "config.json"
        cfg_path.write_text("{}")
        cfg = {"apiKey": "***"}

        monkeypatch.setattr(honcho_cli, "_read_config", lambda: cfg)
        monkeypatch.setattr(honcho_cli, "_config_path", lambda: cfg_path)
        monkeypatch.setattr(honcho_cli, "_host_key", lambda: "hermes")
        monkeypatch.setattr(honcho_cli, "_ensure_sdk_installed", lambda: True)
        monkeypatch.setattr(honcho_cli, "_write_config", lambda *a, **k: None)
        monkeypatch.setattr(honcho_cli, "_gateway_platforms", lambda: [])
        monkeypatch.setattr(
            honcho_cli, "_device_login_available", lambda: device_available
        )
        monkeypatch.setattr(honcho_cli, "_headless", lambda: headless)
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"memory": {}},
            raising=False,
        )
        monkeypatch.setattr(
            "hermes_cli.config.save_config",
            lambda c: None,
            raising=False,
        )

        class _FakeClientCfg:
            def resolve_session_name(self):
                return "hermes-test"

            workspace_id = "hermes"
            peer_name = "eri"
            ai_peer = "hermetika"
            observation_mode = "directional"
            write_frequency = "async"
            recall_mode = "hybrid"
            session_strategy = "per-session"

        monkeypatch.setattr(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            lambda host=None, config_path=None: _FakeClientCfg(),
        )
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.reset_honcho_client", lambda: None
        )
        monkeypatch.setattr(
            "hermes_plugin_honcho.client.get_honcho_client", lambda hcfg: object()
        )

        calls: list[dict] = []
        cred = OAuthCredential(
            access_token="hch-at-x",
            refresh_token="hch-rt-x",
            expires_at=9_999_999_999,
            client_id="hermes-agent",
            token_endpoint="http://x/oauth/token",
            consent_peer_name="lyra",
        )

        def fake_device_flow(**kwargs):
            calls.append(kwargs)
            if device_error is not None:
                raise device_error
            return device_result or cred

        monkeypatch.setattr(oauth_flow, "authorize_via_device_code", fake_device_flow)

        prompts: list[tuple[str, str | None]] = []
        answer_iter = iter(answers)

        def _scripted_prompt(label, default=None, secret=False):
            prompts.append((label, default))
            try:
                # Mirror the real _prompt: blank input falls back to the default.
                return next(answer_iter) or (default or "")
            except StopIteration:
                return default if default is not None else ""

        monkeypatch.setattr(honcho_cli, "_prompt", _scripted_prompt)

        honcho_cli.cmd_setup(SimpleNamespace())
        return cfg, calls, prompts

    def test_device_choice_runs_flow_and_stores_grant(self, monkeypatch, tmp_path):
        cfg, calls, _ = self._run_setup(
            monkeypatch, tmp_path, answers=["cloud", "device"]
        )
        assert len(calls) == 1
        assert calls[0]["apply_config"] is False
        assert calls[0]["source"] == "hermes-cli"
        host = cfg["hosts"]["hermes"]
        assert host["apiKey"] == "hch-at-x"
        assert host["oauth"]["refreshToken"] == "hch-rt-x"
        assert host["peerName"] == "lyra"

    def test_headless_defaults_to_device(self, monkeypatch, tmp_path):
        # Blank answer takes the prompt default, which flips to device on a
        # remote/no-browser environment.
        cfg, calls, prompts = self._run_setup(
            monkeypatch,
            tmp_path,
            answers=["cloud", ""],
            headless=(True, False),
        )
        method_prompts = [p for p in prompts if "apikey" in p[0]]
        assert method_prompts[0][1] == "device"
        assert len(calls) == 1
        assert calls[0]["open_url"] is None  # never auto-open a browser headless
        assert cfg["hosts"]["hermes"]["apiKey"] == "hch-at-x"

    def test_denied_device_flow_aborts_without_grant(self, monkeypatch, tmp_path):
        from hermes_plugin_honcho.oauth_flow import AccessDenied

        cfg, calls, _ = self._run_setup(
            monkeypatch,
            tmp_path,
            answers=["cloud", "device"],
            device_error=AccessDenied("access_denied", "user denied"),
        )
        assert len(calls) == 1
        assert "apiKey" not in cfg.get("hosts", {}).get("hermes", {})


def _point_cli_at(monkeypatch, cfg_path, **attrs):
    """Route the honcho CLI's config reads and writes at ``cfg_path``; ``attrs`` replace other module names."""
    import hermes_plugin_honcho.cli as honcho_cli

    for name, value in {"_config_path": lambda: cfg_path, **attrs}.items():
        monkeypatch.setattr(honcho_cli, name, value)
    return honcho_cli


class TestWriteRefusesUnparseableStore:
    """An unparseable honcho.json reads as {} on the tolerant path; writing that back would drop every other host."""

    @pytest.mark.parametrize(
        "run",
        [
            lambda cli: cli.honcho_command(
                SimpleNamespace(
                    honcho_command="peer", user="alice", ai=None, target_profile=None
                )
            ),
            lambda cli: cli.cmd_setup(SimpleNamespace()),
        ],
        ids=["command", "setup"],
    )
    def test_command_prints_one_sentence_asks_nothing_and_writes_nothing(
        self, monkeypatch, tmp_path, capsys, run
    ):
        cfg_path = tmp_path / "honcho.json"
        cfg_path.write_text("{not json", encoding="utf-8")
        honcho_cli = _point_cli_at(
            monkeypatch,
            cfg_path,
            _host_key=lambda: "hermes_coder",
            _prompt=lambda *a, **k: pytest.fail("asked a question"),
        )
        run(honcho_cli)
        out = capsys.readouterr().out
        assert "could not be read as JSON" in out and "Nothing was written" in out
        assert cfg_path.read_text(encoding="utf-8") == "{not json"


class TestSetupApiKeyReplacesStaleGrant:
    """Choosing apikey after a revoked grant left hosts.<name>.oauth in place, shadowing the fresh key."""

    @pytest.mark.parametrize(
        "grant, answer, ok, host_key, shown",
        [
            (True, "hch-v3-fresh", True, "hch-v3-fresh", ""),
            (True, "", False, "hch-at-dead", "Current API key: not set"),
            (False, "", True, "hch-v3-hostkey", ""),
        ],
        ids=[
            "new key clears oauth",
            "dead access token not offered",
            "static host key kept",
        ],
    )
    def test_apikey_answer(
        self, monkeypatch, tmp_path, capsys, grant, answer, ok, host_key, shown
    ):
        host = {"apiKey": "hch-v3-hostkey"}
        if grant:
            host = {
                "apiKey": "hch-at-dead",
                "oauth": {
                    "refreshToken": "hch-rt-dead",
                    "expiresAt": 1,
                    "clientId": "hermes-agent",
                    "tokenEndpoint": "https://api.honcho.dev/oauth/token",
                },
            }
        cfg = {"hosts": {"hermes": host}}
        honcho_cli = _point_cli_at(
            monkeypatch,
            tmp_path / "honcho.json",
            _device_login_available=lambda: False,
            _headless=lambda: (False, True),
            _prompt=lambda label, default=None, secret=False: (
                "apikey" if "OAuth" in label else answer
            ),
        )
        assert honcho_cli._setup_cloud_auth(cfg, host, tmp_path / "honcho.json") is ok
        assert host["apiKey"] == host_key and "apiKey" not in cfg
        assert ("oauth" in host) is (grant and not ok)
        assert shown in capsys.readouterr().out


_OAUTH_DEFAULT = {
    "peerName": "eri",
    "hosts": {
        "hermes": {
            "enabled": True,
            "apiKey": "hch-at-live",
            "workspace": "hermes",
            "peerName": "eri",
            "oauth": {"refreshToken": "hch-rt-live"},
        }
    },
}
_KEYLESS_DEFAULT = {"hosts": {"hermes": {"workspace": "hermes"}}}


class TestEnabledRequiresACredential:
    """A host block is written with enabled: true only when it can authenticate. Named profiles do not
    inherit the default host's apiKey, so a clone of an OAuth default block has nothing to sign with."""

    def _env(
        self,
        monkeypatch,
        tmp_path,
        cfg,
        *,
        env_key=None,
        host="hermes_dreamer",
        profile="dreamer",
    ):
        """``cfg`` as the profile's own honcho.json (enable reads it) and the default profile's (a clone reads it)."""
        written = {}
        cfg_path = tmp_path / "honcho.json"
        cfg_path.write_text(json.dumps(cfg))
        monkeypatch.delenv("HONCHO_API_KEY", raising=False)
        monkeypatch.delenv("HONCHO_BASE_URL", raising=False)
        if env_key:
            monkeypatch.setenv("HONCHO_API_KEY", env_key)
        honcho_cli = _point_cli_at(
            monkeypatch,
            cfg_path,
            _host_key=lambda: host,
            _active_profile_name=lambda: profile,
            _ensure_peer_exists=lambda *a, **k: True,
            _write_config=lambda c, path=None: written.setdefault("cfg", c),
        )
        return honcho_cli, written

    @pytest.mark.parametrize(
        "cfg, env_key, enabled",
        [
            (_OAUTH_DEFAULT, None, False),
            (
                {
                    "hosts": {
                        "hermes": {
                            "enabled": True,
                            "apiKey": "hch-v3-hostonly",
                            "workspace": "hermes",
                        }
                    }
                },
                None,
                False,
            ),
            ({"apiKey": "hch-v3-root", **_KEYLESS_DEFAULT}, None, True),
            (_KEYLESS_DEFAULT, "hch-v3-from-env", False),
            ({"baseUrl": "http://localhost:8000", **_KEYLESS_DEFAULT}, None, True),
        ],
        ids=[
            "oauth default",
            "host-only static key",
            "root key",
            "env key only",
            "self-hosted url",
        ],
    )
    def test_clone_is_enabled_only_by_an_on_disk_credential(
        self, monkeypatch, tmp_path, cfg, env_key, enabled
    ):
        honcho_cli, _ = self._env(monkeypatch, tmp_path, cfg, env_key=env_key)
        written = _default_profile_config(monkeypatch, cfg, "dreamer")
        assert honcho_cli.clone_honcho_for_profile("dreamer") is True
        block = written()["hosts"]["hermes_dreamer"]
        assert block.get("enabled") is (True if enabled else None)
        # The top-level key the profile read before is carried into its block; the default host's own key never is.
        assert block.get("apiKey") == cfg.get("apiKey") and "oauth" not in block
        assert block["aiPeer"] == "dreamer" and block["workspace"] == "hermes"

    @pytest.mark.parametrize(
        "cfg, env_key, profile, expect, enabled",
        [
            (
                {"hosts": {"hermes_dreamer": {"workspace": "hermes"}}},
                "hch-v3-from-env",
                "dreamer",
                ["setup"],
                False,
            ),
            (
                _OAUTH_DEFAULT,
                None,
                "dreamer",
                [
                    "stays disabled",
                    "hermes honcho setup --target-profile dreamer",
                    "hosts.hermes_dreamer",
                ],
                False,
            ),
            (
                {
                    "hosts": {
                        "hermes_dreamer": {
                            "enabled": True,
                            "aiPeer": "dreamer",
                            "workspace": "hermes",
                        }
                    }
                },
                None,
                "dreamer",
                ["stays disabled"],
                False,
            ),
            (
                {"hosts": {}},
                None,
                "default",
                ["Run 'hermes honcho setup' to sign in"],
                False,
            ),
            (
                {"apiKey": "hch-v3-root", **_KEYLESS_DEFAULT},
                None,
                "dreamer",
                ["Honcho enabled"],
                True,
            ),
        ],
        ids=[
            "env key only",
            "empty block",
            "legacy enabled keyless block",
            "default profile hint",
            "root key",
        ],
    )
    def test_enable_writes_enabled_only_for_an_on_disk_credential(
        self, monkeypatch, tmp_path, capsys, cfg, env_key, profile, expect, enabled
    ):
        host = "hermes" if profile == "default" else "hermes_dreamer"
        honcho_cli, written = self._env(
            monkeypatch, tmp_path, cfg, env_key=env_key, host=host, profile=profile
        )
        honcho_cli.cmd_enable(SimpleNamespace())
        out = capsys.readouterr().out
        assert all(s in out for s in expect) and "already enabled" not in out
        assert (
            written["cfg"]["hosts"][host]["enabled"] is True
            if enabled
            else written == {}
        )


# What a migration adds to a block: the mark.
# An install that already had a config never re-uploads its memory files (see _upload_memory_files_once).
_MIGRATED = {"memoryFilesUploaded": "before-schema-2", "schemaVersion": 2}


class TestWriteConfigMergesOntoDisk:
    """A refresh in another process may rotate the token while a command runs; the write must keep it."""

    def _paths(self, monkeypatch, tmp_path, disk):
        cfg_path = tmp_path / "honcho.json"
        cfg_path.write_text(json.dumps(disk))
        return _point_cli_at(monkeypatch, cfg_path), cfg_path

    def _rotate_on_disk(self, cfg_path):
        disk = json.loads(cfg_path.read_text())
        disk["hosts"]["hermes"].update(
            apiKey="hch-at-new", oauth={"refreshToken": "hch-rt-new"}
        )
        cfg_path.write_text(json.dumps(disk))

    def test_untouched_keys_take_disk_and_the_commands_edits_apply(
        self, monkeypatch, tmp_path
    ):
        disk = {
            "apiKey": "root",
            "hosts": {
                "hermes": {
                    "apiKey": "hch-at-old",
                    "oauth": {"refreshToken": "hch-rt-old"},
                    "workspace": "w",
                    "runtimePeerPrefix": "tg_",
                }
            },
        }
        honcho_cli, cfg_path = self._paths(monkeypatch, tmp_path, disk)
        cfg = honcho_cli._read_config()
        self._rotate_on_disk(cfg_path)
        cfg["hosts"]["hermes"]["workspace"] = "w2"
        cfg["hosts"]["hermes"].pop("runtimePeerPrefix")
        cfg["hosts"]["hermes"]["pinUserPeer"] = True
        honcho_cli._write_config(cfg)
        out = json.loads(cfg_path.read_text())
        assert out["hosts"]["hermes"] == {
            "apiKey": "hch-at-new",
            "oauth": {"refreshToken": "hch-rt-new"},
            "workspace": "w2",
            "pinUserPeer": True,
            **_MIGRATED,
        }
        assert (
            out["apiKey"] == "root"
        )  # the top level is never read, so never cleaned either

    def test_a_credential_the_command_set_wins(self, monkeypatch, tmp_path):
        disk = {
            "hosts": {
                "hermes": {
                    "apiKey": "hch-at-old",
                    "oauth": {"refreshToken": "hch-rt-old"},
                }
            }
        }
        honcho_cli, cfg_path = self._paths(monkeypatch, tmp_path, disk)
        cfg = honcho_cli._read_config()
        self._rotate_on_disk(cfg_path)
        cfg["hosts"]["hermes"]["apiKey"] = "hch-v3-pasted"
        cfg["hosts"]["hermes"].pop("oauth")
        honcho_cli._write_config(cfg)
        assert json.loads(cfg_path.read_text())["hosts"]["hermes"] == {
            "apiKey": "hch-v3-pasted",
            **_MIGRATED,
        }

    def test_a_second_write_on_the_same_read_applies_only_the_edits_made_since_the_first(
        self, monkeypatch, tmp_path
    ):
        disk = {
            "hosts": {
                "hermes": {
                    "apiKey": "hch-at-old",
                    "oauth": {"refreshToken": "hch-rt-old"},
                    "workspace": "A",
                }
            }
        }
        honcho_cli, cfg_path = self._paths(monkeypatch, tmp_path, disk)
        cfg = honcho_cli._read_config()
        cfg["hosts"]["hermes"]["workspace"] = "B"
        honcho_cli._write_config(cfg)
        self._rotate_on_disk(cfg_path)
        cfg["hosts"]["hermes"]["workspace"] = "A"
        honcho_cli._write_config(cfg)
        out = json.loads(cfg_path.read_text())["hosts"]["hermes"]
        assert out == {
            "apiKey": "hch-at-new",
            "oauth": {"refreshToken": "hch-rt-new"},
            "workspace": "A",
            **_MIGRATED,
        }

    def test_a_grant_the_login_installed_yields_to_a_later_rotation(
        self, monkeypatch, tmp_path
    ):
        import hermes_plugin_honcho.oauth as oauth

        honcho_cli, cfg_path = self._paths(
            monkeypatch, tmp_path, {"hosts": {"hermes": {"peerName": "alice"}}}
        )
        monkeypatch.setattr(honcho_cli, "_host_key", lambda: "hermes")
        cfg = honcho_cli._read_config()
        grant = {
            "access_token": "hch-at-login",
            "refresh_token": "hch-rt-login",
            "expires_in": 3600,
        }
        cred = oauth.install_grant(
            cfg_path,
            "hermes",
            grant,
            client_id="c",
            token_endpoint="e",
            apply_config=False,
        )
        honcho_cli._apply_grant_to_host(cfg, cfg["hosts"]["hermes"], cred)
        self._rotate_on_disk(cfg_path)
        cfg["hosts"]["hermes"]["recallMode"] = "tools"
        honcho_cli._write_config(cfg)
        out = json.loads(cfg_path.read_text())["hosts"]["hermes"]
        assert out["apiKey"] == "hch-at-new" and out["oauth"] == {
            "refreshToken": "hch-rt-new"
        }
        assert out["peerName"] == "alice" and out["recallMode"] == "tools"

    def test_a_profile_without_its_own_file_writes_the_block_it_read_into_its_own(
        self, monkeypatch, tmp_path
    ):
        from hermes_constants import get_hermes_home

        seed, local = (
            get_hermes_home() / "honcho.json",
            tmp_path / "honcho.json",
        )  # the default profile's file
        seed.write_text(
            json.dumps(
                {"pinUserPeer": True, "hosts": {"hermes": {"peerName": "alice"}}}
            )
        )
        honcho_cli = _point_cli_at(monkeypatch, local, _host_key=lambda: "hermes")
        cfg = honcho_cli._read_config()
        cfg["hosts"]["hermes"]["workspace"] = "w2"
        honcho_cli._write_config(cfg)
        assert json.loads(local.read_text()) == {
            "hosts": {
                "hermes": {
                    "peerName": "alice",
                    "pinUserPeer": True,
                    "workspace": "w2",
                    **_MIGRATED,
                }
            }
        }
        assert json.loads(seed.read_text()) == {
            "pinUserPeer": True,
            "hosts": {"hermes": {"peerName": "alice"}},
        }

    @pytest.mark.parametrize(
        "build",
        [
            lambda cli: {"hosts": {"other": {"apiKey": "o"}}},
            lambda cli: dict(cli._read_config()),
        ],
        ids=["never read", "rebuilt from the read"],
    )
    def test_a_plain_dict_is_written_whole(self, monkeypatch, tmp_path, build):
        honcho_cli, cfg_path = self._paths(
            monkeypatch, tmp_path, {"hosts": {"hermes": {"apiKey": "hch-at-old"}}}
        )
        cfg = build(honcho_cli)
        self._rotate_on_disk(cfg_path)
        honcho_cli._write_config(cfg)
        assert json.loads(cfg_path.read_text()) == cfg
