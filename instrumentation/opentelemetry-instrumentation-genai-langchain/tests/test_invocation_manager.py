# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# tests/test_invocation_manager.py
import sys
import uuid
from unittest import mock

import pytest
from langsmith import Client, tracing_context
from langsmith.run_trees import RunTree

from opentelemetry.instrumentation.genai.langchain import (
    invocation_manager as invocation_manager_module,
)
from opentelemetry.instrumentation.genai.langchain.invocation_manager import (
    _InvocationManager,
    _PromptContext,
)
from opentelemetry.util.genai.invocation import (
    InferenceInvocation,
    LocalAgentInvocation,
    RetrievalInvocation,
    ToolInvocation,
)


@pytest.fixture
def invocation_manager():
    return _InvocationManager()


@pytest.fixture
def mock_invocation():
    return mock.Mock(spec=InferenceInvocation)


def test_add_invocation_state_without_parent(
    invocation_manager, mock_invocation
):
    run_id = uuid.uuid4()
    invocation_manager.add_invocation_state(
        run_id=run_id,
        parent_run_id=None,
        invocation=mock_invocation,
    )

    assert invocation_manager.get_invocation(run_id) == mock_invocation
    assert len(invocation_manager._invocations) == 1
    assert invocation_manager._invocations[run_id].children == []


def test_add_invocation_state_with_parent(invocation_manager):
    parent_id = uuid.uuid4()
    child_id = uuid.uuid4()
    parent_invocation = mock.Mock(spec=InferenceInvocation)
    child_invocation = mock.Mock(spec=InferenceInvocation)

    # Add parent first
    invocation_manager.add_invocation_state(
        run_id=parent_id,
        parent_run_id=None,
        invocation=parent_invocation,
    )

    # Then add child with parent reference
    invocation_manager.add_invocation_state(
        run_id=child_id,
        parent_run_id=parent_id,
        invocation=child_invocation,
    )

    # Check that parent has child in its children list
    assert child_id in invocation_manager._invocations[parent_id].children
    assert invocation_manager.get_invocation(child_id) == child_invocation
    assert invocation_manager.get_invocation(parent_id) == parent_invocation


def test_add_invocation_state_with_nonexistent_parent(
    invocation_manager, mock_invocation
):
    run_id = uuid.uuid4()
    nonexistent_parent_id = uuid.uuid4()

    # Adding with a parent that doesn't exist should still add the child without error
    invocation_manager.add_invocation_state(
        run_id=run_id,
        parent_run_id=nonexistent_parent_id,
        invocation=mock_invocation,
    )

    assert invocation_manager.get_invocation(run_id) == mock_invocation
    assert len(invocation_manager._invocations) == 1
    assert (
        invocation_manager.get_parent_run_id(run_id) == nonexistent_parent_id
    )


def test_get_nonexistent_invocation(invocation_manager):
    nonexistent_id = uuid.uuid4()
    assert invocation_manager.get_invocation(nonexistent_id) is None


@pytest.mark.parametrize(
    "boundary_type",
    [None, InferenceInvocation, ToolInvocation, RetrievalInvocation],
)
@pytest.mark.parametrize("inner_agent", [False, True])
@pytest.mark.parametrize("tool_call", [False, True])
def test_record_agent_call_respects_ownership(
    invocation_manager: _InvocationManager,
    boundary_type: type | None,
    inner_agent: bool,
    tool_call: bool,
) -> None:
    outer_id, boundary_id, inner_id, child_id = (
        uuid.uuid4() for _ in range(4)
    )
    outer = mock.Mock(
        spec=LocalAgentInvocation, inference_calls=0, tool_calls=0
    )
    inner = mock.Mock(
        spec=LocalAgentInvocation, inference_calls=0, tool_calls=0
    )
    invocation_manager.add_invocation_state(outer_id, None, outer)
    boundary = mock.Mock(spec=boundary_type) if boundary_type else None
    invocation_manager.add_invocation_state(boundary_id, outer_id, boundary)
    invocation_manager.add_invocation_state(
        inner_id, boundary_id, inner if inner_agent else None
    )
    invocation_manager.add_invocation_state(child_id, inner_id, None)

    invocation_manager.record_agent_call(child_id, tool_call=tool_call)

    outer_count = int(not inner_agent and boundary_type is None)
    assert outer.inference_calls == (0 if tool_call else outer_count)
    assert outer.tool_calls == (outer_count if tool_call else 0)
    assert inner.inference_calls == (int(inner_agent) if not tool_call else 0)
    assert inner.tool_calls == (int(inner_agent) if tool_call else 0)


@pytest.mark.parametrize("tool_call", [False, True])
def test_record_agent_call_leaves_untracked_counts_unset(
    invocation_manager: _InvocationManager,
    tool_call: bool,
) -> None:
    outer_id, custom_id = uuid.uuid4(), uuid.uuid4()
    outer = mock.Mock(
        spec=LocalAgentInvocation, inference_calls=0, tool_calls=0
    )
    custom = mock.Mock(
        spec=LocalAgentInvocation, inference_calls=None, tool_calls=None
    )
    invocation_manager.add_invocation_state(outer_id, None, outer)
    invocation_manager.add_invocation_state(custom_id, outer_id, custom)
    for parent_id in (custom_id, uuid.uuid4(), None):
        invocation_manager.record_agent_call(parent_id, tool_call=tool_call)
    assert custom.inference_calls is None
    assert custom.tool_calls is None
    assert outer.inference_calls == 0
    assert outer.tool_calls == 0


def test_record_agent_call_counts_each_inference(
    invocation_manager: _InvocationManager,
) -> None:
    agent_id, node_id, child_id = (uuid.uuid4() for _ in range(3))
    agent = mock.Mock(
        spec=LocalAgentInvocation, inference_calls=0, tool_calls=0
    )
    invocation_manager.add_invocation_state(agent_id, None, agent)
    invocation_manager.add_invocation_state(node_id, agent_id, None)
    invocation_manager.add_invocation_state(child_id, node_id, None)
    for _ in range(4):
        invocation_manager.record_agent_call(child_id)
        invocation_manager.record_agent_call(child_id, tool_call=True)
    assert agent.inference_calls == 4
    assert agent.tool_calls == 4

    invocation_manager.delete_invocation_state(child_id)
    invocation_manager.delete_invocation_state(node_id)
    next_node_id = uuid.uuid4()
    invocation_manager.add_invocation_state(next_node_id, agent_id, None)
    invocation_manager.record_agent_call(next_node_id)
    assert agent.inference_calls == 5


def test_delete_invocation_state(invocation_manager, mock_invocation):
    run_id = uuid.uuid4()
    invocation_manager.add_invocation_state(
        run_id=run_id,
        parent_run_id=None,
        invocation=mock_invocation,
    )

    # Verify it was added
    assert invocation_manager.get_invocation(run_id) == mock_invocation

    # Delete it
    invocation_manager.delete_invocation_state(run_id)

    # Verify it was removed
    assert run_id not in invocation_manager._invocations


def test_delete_invocation_state_deferred_while_children_live(
    invocation_manager,
):
    """Deleting a parent while children are still live defers its removal."""
    parent_id = uuid.uuid4()
    child_id = uuid.uuid4()

    parent_invocation = mock.Mock(spec=InferenceInvocation)
    child_invocation = mock.Mock(spec=InferenceInvocation)

    invocation_manager.add_invocation_state(
        run_id=parent_id, parent_run_id=None, invocation=parent_invocation
    )
    invocation_manager.add_invocation_state(
        run_id=child_id, parent_run_id=parent_id, invocation=child_invocation
    )

    # Delete the parent while the child is still live
    invocation_manager.delete_invocation_state(parent_id)

    # Parent should still be present (deferred) because child is live
    assert parent_id in invocation_manager._invocations
    assert invocation_manager._invocations[parent_id].ended is True

    # After the child is deleted, the parent should also be cleaned up
    invocation_manager.delete_invocation_state(child_id)

    assert child_id not in invocation_manager._invocations
    assert parent_id not in invocation_manager._invocations


def test_delete_invocation_state_propagates_upward(invocation_manager):
    """When the last child is removed, an already-ended parent is cleaned up."""
    grandparent_id = uuid.uuid4()
    parent_id = uuid.uuid4()
    child_id = uuid.uuid4()

    for run_id, parent in [
        (grandparent_id, None),
        (parent_id, grandparent_id),
        (child_id, parent_id),
    ]:
        invocation_manager.add_invocation_state(
            run_id=run_id,
            parent_run_id=parent,
            invocation=mock.Mock(spec=InferenceInvocation),
        )

    # Mark grandparent and parent as ended (deferred)
    invocation_manager.delete_invocation_state(grandparent_id)
    invocation_manager.delete_invocation_state(parent_id)

    assert grandparent_id in invocation_manager._invocations  # deferred
    assert parent_id in invocation_manager._invocations  # deferred

    # Removing the last live node should cascade upward
    invocation_manager.delete_invocation_state(child_id)

    assert child_id not in invocation_manager._invocations
    assert parent_id not in invocation_manager._invocations
    assert grandparent_id not in invocation_manager._invocations


def test_delete_invocation_state_with_multiple_children_defers_until_last(
    invocation_manager,
):
    """Parent removal is deferred until all children are gone."""
    parent_id = uuid.uuid4()
    child1_id = uuid.uuid4()
    child2_id = uuid.uuid4()

    parent_invocation = mock.Mock(spec=InferenceInvocation)
    child1_invocation = mock.Mock(spec=InferenceInvocation)
    child2_invocation = mock.Mock(spec=InferenceInvocation)

    invocation_manager.add_invocation_state(
        run_id=parent_id, parent_run_id=None, invocation=parent_invocation
    )
    invocation_manager.add_invocation_state(
        run_id=child1_id, parent_run_id=parent_id, invocation=child1_invocation
    )
    invocation_manager.add_invocation_state(
        run_id=child2_id, parent_run_id=parent_id, invocation=child2_invocation
    )

    # Delete parent while both children live → deferred
    invocation_manager.delete_invocation_state(parent_id)
    assert parent_id in invocation_manager._invocations

    # Remove first child → parent still deferred (child2 is live)
    invocation_manager.delete_invocation_state(child1_id)
    assert parent_id in invocation_manager._invocations

    # Remove last child → parent is now cleaned up
    invocation_manager.delete_invocation_state(child2_id)
    assert parent_id not in invocation_manager._invocations


def test_get_parent_run_id_returns_none_for_unknown(invocation_manager):
    assert invocation_manager.get_parent_run_id(uuid.uuid4()) is None


def test_get_parent_run_id_returns_registered_parent(invocation_manager):
    parent_id = uuid.uuid4()
    child_id = uuid.uuid4()

    invocation_manager.add_invocation_state(
        run_id=parent_id,
        parent_run_id=None,
        invocation=mock.Mock(spec=InferenceInvocation),
    )
    invocation_manager.add_invocation_state(
        run_id=child_id,
        parent_run_id=parent_id,
        invocation=mock.Mock(spec=InferenceInvocation),
    )

    assert invocation_manager.get_parent_run_id(child_id) == parent_id
    assert invocation_manager.get_parent_run_id(parent_id) is None


def test_none_invocation_can_be_stored_and_retrieved(invocation_manager):
    """Nodes with no associated span (None invocation) must still be tracked."""
    run_id = uuid.uuid4()

    invocation_manager.add_invocation_state(
        run_id=run_id, parent_run_id=None, invocation=None
    )

    assert run_id in invocation_manager._invocations
    assert invocation_manager.get_invocation(run_id) is None


def test_delete_nonexistent_run_id_does_not_raise(invocation_manager):
    invocation_manager.delete_invocation_state(uuid.uuid4())  # must not raise


def test_prompt_context_publishes_to_parent_and_is_consumed_once(
    invocation_manager,
):
    parent_id = uuid.uuid4()
    prompt_id = uuid.uuid4()
    context = _PromptContext("greeting", {"name": "Ada"})
    invocation_manager.add_invocation_state(parent_id, None, None)
    invocation_manager.add_invocation_state(prompt_id, parent_id, None)

    invocation_manager.set_prompt_context(prompt_id, context)
    invocation_manager.publish_prompt_context(prompt_id)

    assert invocation_manager.consume_prompt_context(parent_id) == context
    assert invocation_manager.consume_prompt_context(parent_id) is None


def test_most_recent_prompt_context_supersedes_earlier_context(
    invocation_manager,
):
    parent_id = uuid.uuid4()
    first_prompt_id = uuid.uuid4()
    second_prompt_id = uuid.uuid4()
    first_context = _PromptContext("first", {"value": "first"})
    second_context = _PromptContext("second", {"value": "second"})
    invocation_manager.add_invocation_state(parent_id, None, None)
    invocation_manager.add_invocation_state(first_prompt_id, parent_id, None)
    invocation_manager.add_invocation_state(second_prompt_id, parent_id, None)

    invocation_manager.set_prompt_context(first_prompt_id, first_context)
    invocation_manager.publish_prompt_context(first_prompt_id)
    invocation_manager.set_prompt_context(second_prompt_id, second_context)
    invocation_manager.publish_prompt_context(second_prompt_id)

    assert (
        invocation_manager.consume_prompt_context(parent_id) == second_context
    )
    assert invocation_manager.consume_prompt_context(parent_id) is None


def test_prompt_context_is_consumed_from_nearest_ancestor(invocation_manager):
    root_id = uuid.uuid4()
    branch_id = uuid.uuid4()
    model_parent_id = uuid.uuid4()
    root_context = _PromptContext("root", {})
    branch_context = _PromptContext("branch", {})
    invocation_manager.add_invocation_state(root_id, None, None)
    invocation_manager.add_invocation_state(branch_id, root_id, None)
    invocation_manager.add_invocation_state(model_parent_id, branch_id, None)
    invocation_manager._invocations[root_id].pending_prompt_contexts.append(
        root_context
    )
    invocation_manager._invocations[branch_id].pending_prompt_contexts.append(
        branch_context
    )

    assert (
        invocation_manager.consume_prompt_context(model_parent_id)
        == branch_context
    )
    assert invocation_manager.consume_prompt_context(root_id) == root_context


def test_unpublished_prompt_context_is_discarded_on_delete(invocation_manager):
    parent_id = uuid.uuid4()
    prompt_id = uuid.uuid4()
    invocation_manager.add_invocation_state(parent_id, None, None)
    invocation_manager.add_invocation_state(prompt_id, parent_id, None)
    invocation_manager.set_prompt_context(
        prompt_id, _PromptContext("failed", {"value": "secret"})
    )

    invocation_manager.delete_invocation_state(prompt_id)

    assert invocation_manager.consume_prompt_context(parent_id) is None


@pytest.mark.parametrize(
    "scenario",
    [
        "direct",
        "root",
        "no_langsmith_loaded",
        "langsmith_only_root",
        "nested_wrappers",
        "detached",
        "descendant",
        "malformed_descendant",
        "repeated_parent",
        "short_segment",
        "malformed_ancestor",
        "unrelated",
        "no_tree",
        "empty_dotted_order",
        "malformed",
        "error",
    ],
)
def test_resolve_parent_run_id(
    invocation_manager: _InvocationManager,
    scenario: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = mock.Mock(spec=Client)
    root = RunTree(name="root", ls_client=client)
    nearest = root.create_child(name="nearest")
    wrapper = nearest.create_child(name="wrapper")
    inner_wrapper = wrapper.create_child(name="inner_wrapper")
    descendant = inner_wrapper.create_child(name="descendant")

    if scenario != "langsmith_only_root":
        invocation_manager.add_invocation_state(root.id, None, None)
        invocation_manager.add_invocation_state(nearest.id, root.id, None)
        invocation_manager.add_invocation_state(
            descendant.id, nearest.id, None
        )

    parent_id: uuid.UUID | None = inner_wrapper.id
    tree: RunTree | None = inner_wrapper
    lookup_mock: mock.Mock | None = None

    if scenario in ("direct", "root"):
        lookup_mock = mock.Mock(
            side_effect=AssertionError("fast path must not query LangSmith")
        )
        monkeypatch.setattr(
            invocation_manager_module, "_get_current_run_tree", lookup_mock
        )
        if scenario == "direct":
            parent_id = nearest.id
            tree = RunTree(name="unrelated", ls_client=client)
        else:
            parent_id = None
    elif scenario == "no_langsmith_loaded":
        monkeypatch.setitem(sys.modules, "langsmith.run_helpers", None)
    elif scenario == "detached":
        # LangSmith reconstructs trees from dotted order across callback boundaries.
        tree = RunTree.from_dotted_order(
            inner_wrapper.dotted_order, client=client
        )
        assert tree.parent_run is None
    elif scenario == "descendant":
        tree = descendant
    elif scenario == "malformed_descendant":
        tree.dotted_order = f"{inner_wrapper.dotted_order}.invalid"
    elif scenario == "repeated_parent":
        parts = inner_wrapper.dotted_order.split(".")
        # [root, inner_wrapper, nearest, inner_wrapper] -> nearest ancestor is nearest.
        tree.dotted_order = ".".join(
            (parts[0], parts[-1], parts[1], parts[-1])
        )
    elif scenario == "short_segment":
        parent_id = uuid.UUID(int=0)
        tree.dotted_order = "0" * 32
    elif scenario == "malformed_ancestor":
        tree.dotted_order = (
            f"invalid.{inner_wrapper.dotted_order.split('.')[-1]}"
        )
    elif scenario == "unrelated":
        parent_id = uuid.uuid4()
    elif scenario == "no_tree":
        tree = None
    elif scenario == "empty_dotted_order":
        tree.dotted_order = ""
    elif scenario == "malformed":
        tree.dotted_order = "invalid"
    elif scenario == "error":
        monkeypatch.setattr(
            invocation_manager_module,
            "_get_current_run_tree",
            mock.Mock(side_effect=RuntimeError("unavailable context")),
        )

    with tracing_context(parent=tree, enabled=False):
        resolved = invocation_manager.resolve_parent_run_id(parent_id)

    if scenario in (
        "nested_wrappers",
        "detached",
        "descendant",
        "malformed_descendant",
        "repeated_parent",
    ):
        assert resolved == nearest.id
    elif scenario == "langsmith_only_root":
        assert resolved is None
    else:
        assert resolved == parent_id

    if lookup_mock is not None:
        lookup_mock.assert_not_called()
