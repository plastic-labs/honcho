"""The hold policy: whether an auto workspace holds new accounts, and for how long."""

import datetime

import pytest
from pydantic import ValidationError

from src.config import settings
from src.crud.ingest_hold import hold_window, holds_new_accounts
from src.schemas.configuration import WorkspaceConfiguration


def test_new_accounts_are_held_by_default() -> None:
    assert holds_new_accounts(None) is True
    assert holds_new_accounts({}) is True


def test_a_workspace_can_turn_holding_off() -> None:
    assert holds_new_accounts({"organizer": {"hold_new_accounts": False}}) is False


def test_the_workspace_setting_wins_over_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.ORGANIZER, "HOLD_NEW_ACCOUNTS", False)
    assert holds_new_accounts({}) is False
    assert holds_new_accounts({"organizer": {"hold_new_accounts": True}}) is True


def test_the_hold_window_defaults_to_an_hour() -> None:
    assert hold_window(None) == datetime.timedelta(minutes=60)


def test_a_workspace_sets_its_hold_window(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hold_window({"organizer": {"hold_minutes": 0}}) == datetime.timedelta(0)
    monkeypatch.setattr(settings.ORGANIZER, "HOLD_MINUTES", 15)
    assert hold_window({}) == datetime.timedelta(minutes=15)


def test_a_negative_hold_window_is_refused() -> None:
    with pytest.raises(ValidationError):
        WorkspaceConfiguration.model_validate({"organizer": {"hold_minutes": -1}})


def test_holding_is_off_by_default_when_auto_refresh_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only a refresh releases a held account, so with none coming on its own
    # the server's default doesn't hold; a workspace can still ask to.
    monkeypatch.setattr(settings.ORGANIZER, "AUTO_REFRESH", False)
    assert holds_new_accounts({}) is False
    assert holds_new_accounts({"organizer": {"hold_new_accounts": True}}) is True


def test_a_huge_hold_window_is_capped_not_an_overflow() -> None:
    window = hold_window({"organizer": {"hold_minutes": 10**12}})
    held_at = datetime.datetime(2026, 12, 8, tzinfo=datetime.UTC)
    assert window <= datetime.timedelta(days=366 * 100)
    assert (held_at + window).year < 9999
