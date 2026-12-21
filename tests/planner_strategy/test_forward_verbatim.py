"""How a FORWARD_VERBATIM source is found and read: ``resolve_verbatim_detailed``
and ``extract_by_dot_path``."""

import json

import pytest

from domyn.agents.core import BaseEvent, ExecutionEventType, InteractionContext, Part, ToolAction
from domyn.agents.planner_strategy.utils import extract_by_dot_path, resolve_verbatim_detailed


def _make_tool_end_event(event_id: str, observation) -> BaseEvent:
    return BaseEvent(
        event_id=event_id,
        event_type=ExecutionEventType.TOOL_END,
        author="SomeAgent",
        content=[],
        action=ToolAction(name="some_tool", parameters={}, observation=observation),
    )


def _resolve(observation, source_key: str | None = None):
    context = InteractionContext(
        conversation_id="conv-1",
        user_id="user-1",
        agent_input=BaseEvent(
            event_type=ExecutionEventType.USER_INPUT,
            author="user",
            content=[Part(text="test")],
        ),
        interaction_history=[_make_tool_end_event("evt", observation)],
    )
    return resolve_verbatim_detailed(context, "evt", source_key)


class TestResolveVerbatim:
    def test_a_dict_is_forwarded_as_json(self):
        result = _resolve({"result": "chart data"})
        assert result.found
        assert result.text == json.dumps({"result": "chart data"})

    def test_a_string_is_forwarded_as_is(self):
        assert _resolve("plain text result").text == "plain text result"

    def test_an_empty_string_is_forwarded(self):
        result = _resolve("")
        assert result.found
        assert result.text == ""

    def test_no_observation_is_a_miss(self):
        assert not _resolve(None).found

    def test_an_unknown_id_is_a_miss(self):
        context = InteractionContext(
            conversation_id="conv-1",
            user_id="user-1",
            agent_input=BaseEvent(
                event_type=ExecutionEventType.USER_INPUT, author="user", content=[Part(text="t")]
            ),
        )
        assert not resolve_verbatim_detailed(context, "evt-nonexistent").found

    @pytest.mark.parametrize(
        ("observation", "source_key", "expected"),
        [
            (
                {"status": "success", "result": {"documents": ["a.pdf", "b.pdf"]}},
                "result.documents",
                json.dumps(["a.pdf", "b.pdf"]),
            ),
            ({"result": "plain text answer", "status": "ok"}, "result", "plain text answer"),
            (json.dumps({"summary": "## ESG Results", "count": 42}), "summary", "## ESG Results"),
            (
                {"result": json.dumps({"summary": "## ESG Score Summary", "results": [1, 2, 3]})},
                "result.summary",
                "## ESG Score Summary",
            ),
            (
                json.dumps(
                    {
                        "case_id": "THINK-9",
                        "q4-ledger": {
                            "sec-7": {
                                "final answer": {"slot_02": "### Sales pulse"},
                                "nearly right": {"slot_02": "Internal note"},
                            }
                        },
                    }
                ),
                "q4-ledger.sec-7.final answer.slot_02",
                "### Sales pulse",
            ),
        ],
    )
    def test_a_source_key_reads_the_field(self, observation, source_key, expected):
        result = _resolve(observation, source_key)
        assert result.found
        assert result.text == expected

    @pytest.mark.parametrize(
        ("observation", "source_key"),
        [
            ({"result": "data"}, "nonexistent.path"),
            ("just text", "result"),
            (
                json.dumps(
                    {
                        "preview": True,
                        "sample_data": json.dumps({"transcript": [{"speaker": "A"}]}),
                    }
                ),
                "transcript",
            ),
        ],
    )
    def test_a_source_key_that_reads_nothing_is_a_miss(self, observation, source_key):
        assert not _resolve(observation, source_key).found


NESTED_OBS = {
    "status": "success",
    "result": {
        "documents": [{"name": "a.pdf"}, {"name": "b.pdf"}],
        "total": 2,
    },
    "metadata": {"request_id": "abc"},
}


class TestExtractByDotPath:
    def test_single_key(self):
        assert extract_by_dot_path(NESTED_OBS, "status") == "success"

    def test_nested_two_levels(self):
        assert extract_by_dot_path(NESTED_OBS, "result.documents") == [
            {"name": "a.pdf"},
            {"name": "b.pdf"},
        ]

    def test_nested_three_levels(self):
        assert extract_by_dot_path(NESTED_OBS, "metadata.request_id") == "abc"

    def test_missing_key(self):
        assert extract_by_dot_path(NESTED_OBS, "nonexistent") is None

    def test_missing_nested_key(self):
        assert extract_by_dot_path(NESTED_OBS, "result.missing") is None

    def test_path_through_non_dict(self):
        assert extract_by_dot_path(NESTED_OBS, "status.deeper") is None

    def test_non_dict_input(self):
        assert extract_by_dot_path("just a string", "key") is None

    def test_empty_path_segment(self):
        # "result..documents" has an empty segment
        assert extract_by_dot_path(NESTED_OBS, "result..documents") is None

    def test_list_index_at_root(self):
        """List-rooted observations (common for search-style MCP tools)
        navigate via numeric segments."""
        obs = [
            {"title": "Paper A", "summary": "abstract A"},
            {"title": "Paper B", "summary": "abstract B"},
        ]
        assert extract_by_dot_path(obs, "0.summary") == "abstract A"
        assert extract_by_dot_path(obs, "1.title") == "Paper B"

    def test_list_index_nested(self):
        """Numeric segments resolve list indices anywhere along the path."""
        obs = {"papers": [{"summary": "alpha"}, {"summary": "beta"}]}
        assert extract_by_dot_path(obs, "papers.0.summary") == "alpha"
        assert extract_by_dot_path(obs, "papers.1.summary") == "beta"

    def test_list_index_out_of_range(self):
        obs = [{"a": 1}]
        assert extract_by_dot_path(obs, "5.a") is None
        assert extract_by_dot_path(obs, "-1.a") is None

    def test_list_index_non_numeric(self):
        """Non-numeric segments against a list resolve to None."""
        obs = [{"a": 1}]
        assert extract_by_dot_path(obs, "first.a") is None

    def test_json_string_value_is_decoded(self):
        """When a value along the path is a JSON string, it should be
        transparently decoded so navigation can continue."""
        obs = {"result": json.dumps({"summary": "## ESG Score", "total": 42})}
        assert extract_by_dot_path(obs, "result.summary") == "## ESG Score"
        assert extract_by_dot_path(obs, "result.total") == 42

    def test_json_string_top_level(self):
        """A top-level JSON string should be decoded before applying the path."""
        data = json.dumps({"a": {"b": "deep"}})
        assert extract_by_dot_path(data, "a.b") == "deep"

    def test_non_json_string_returns_none(self):
        """A non-JSON string that can't be decoded returns None."""
        obs = {"result": "plain text, not json"}
        assert extract_by_dot_path(obs, "result.summary") is None

    def test_json_string_nested_two_levels(self):
        """JSON string wrapping can happen at any depth."""
        obs = {"outer": {"inner": json.dumps({"key": "value"})}}
        assert extract_by_dot_path(obs, "outer.inner.key") == "value"
