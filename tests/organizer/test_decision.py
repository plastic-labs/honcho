"""A decision model's first look: asking over the System One API, and the thresholds."""

import json
from typing import Any

import httpx
import pytest

from src.config import DecisionModelSettings, settings
from src.organizer import decision
from src.organizer.identity import Account, compare, to_judge

# The rules leave these at `low`: a handle shared across platforms, nothing else.
A = Account("d:3", "discord", "g1", names=("Alex",), handle="anguyen4821", peer="d:3")
B = Account(
    "g:3", "github", "gh", names=("anguyen4821",), handle="anguyen4821", peer="g:3"
)
C = Account("d:4", "discord", "g1", names=("Sam",), handle="srodriguez77", peer="d:4")
D = Account(
    "g:4", "github", "gh", names=("srodriguez77",), handle="srodriguez77", peer="g:4"
)


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        settings.ORGANIZER,
        "DECISION_MODEL",
        DecisionModelSettings(BASE_URL="http://kev.test", MODEL="kev-4b", API_KEY="k"),
    )


def _server(
    answers: dict[str, Any],
) -> tuple[httpx.MockTransport, list[dict[str, Any]]]:
    """A System One server answering by which handle the state names."""
    seen: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({**body, "auth": request.headers.get("authorization")})
        for handle_name, answer in answers.items():
            if handle_name in body["state"]:
                if isinstance(answer, int):
                    return httpx.Response(answer)
                return httpx.Response(
                    200,
                    json={
                        "answers": {"same": {"noul": answer}},
                        "usage": {"input_tokens": 120},
                    },
                )
        return httpx.Response(404)

    return httpx.MockTransport(handle), seen


@pytest.mark.asyncio
@pytest.mark.usefixtures("configured")
async def test_confident_answers_settle_pairs_and_the_rest_go_on() -> None:
    pairs = to_judge(compare([A, B, C, D], []))
    assert {c.accounts for c in pairs} == {("d:3", "g:3"), ("d:4", "g:4")}
    transport, seen = _server({"anguyen4821": 0.97, "srodriguez77": 0.5})

    asked = await decision.ask(pairs, [A, B, C, D], [], transport=transport)
    settled = decision.settled(asked)

    assert {pair: p.same for pair, p in asked.items()} == {
        ("d:3", "g:3"): 0.97,
        ("d:4", "g:4"): 0.5,
    }
    assert list(settled) == [("d:3", "g:3")]
    assert settled[("d:3", "g:3")].verdict == "same"
    assert settled[("d:3", "g:3")].tokens == 120
    assert {s["model"] for s in seen} == {"kev-4b"}
    assert {s["auth"] for s in seen} == {"Bearer k"}
    assert all(s["questions"]["same"]["type"] == "noul" for s in seen)


@pytest.mark.asyncio
@pytest.mark.usefixtures("configured")
async def test_a_low_probability_is_different_and_failures_settle_nothing() -> None:
    pairs = to_judge(compare([A, B, C, D], []))
    transport, _ = _server({"anguyen4821": 0.01, "srodriguez77": 500})

    asked = await decision.ask(pairs, [A, B, C, D], [], transport=transport)

    assert list(asked) == [("d:3", "g:3")]
    assert decision.settled(asked)[("d:3", "g:3")].verdict == "different"


@pytest.mark.asyncio
async def test_nothing_is_asked_without_a_decision_model() -> None:
    pairs = to_judge(compare([A, B], []))
    transport, seen = _server({"anguyen4821": 0.99})

    assert not decision.configured()
    assert await decision.ask(pairs, [A, B], [], transport=transport) == {}
    assert seen == []


def test_the_thresholds_must_leave_a_middle_band() -> None:
    with pytest.raises(ValueError, match="DIFFERENT_BELOW"):
        DecisionModelSettings(SAME_ABOVE=0.4, DIFFERENT_BELOW=0.6)


@pytest.mark.asyncio
@pytest.mark.usefixtures("configured")
async def test_an_unusable_answer_still_counts_its_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prometheus_client import REGISTRY

    namespace = "decision-tokens-test"
    monkeypatch.setattr("src.config.settings.METRICS.ENABLED", True)
    monkeypatch.setattr("src.config.settings.METRICS.NAMESPACE", namespace)
    pairs = to_judge(compare([A, B], []))

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"answers": {"same": {"noul": None}}, "usage": {"input_tokens": 120}},
        )

    asked = await decision.ask(pairs, [A, B], [], transport=httpx.MockTransport(handle))

    assert asked == {}
    labels = {
        "namespace": namespace,
        "tenant_id": "",
        "decision": "identity",
        "token_type": "input",
    }
    assert REGISTRY.get_sample_value("organizer_tokens_processed_total", labels) == 120
