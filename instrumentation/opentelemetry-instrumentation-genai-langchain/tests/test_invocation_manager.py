# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

# tests/test_invocation_manager.py
import uuid
from unittest import mock

import pytest

from opentelemetry.instrumentation.genai.langchain.invocation_manager import (
    _InvocationManager,
    _PromptContext,
)
from opentelemetry.util.genai.invocation import (
    GenAIInvocation,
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


@pytest.mark.parametrize("tool_call", [False, True])
def test_record_agent_call_skips_workflows(
    invocation_manager: _InvocationManager,
    tool_call: bool,
) -> None:
    agent_id, workflow_id, child_id = (uuid.uuid4() for _ in range(3))
    agent = mock.Mock(
        spec=LocalAgentInvocation,
        operation_name="invoke_agent",
        inference_calls=0,
        tool_calls=0,
    )
    workflow = mock.Mock(
        spec=LocalAgentInvocation,
        operation_name="invoke_workflow",
        inference_calls=0,
        tool_calls=0,
    )
    invocation_manager.add_invocation_state(agent_id, None, agent)
    invocation_manager.add_invocation_state(workflow_id, agent_id, workflow)
    invocation_manager.add_invocation_state(child_id, workflow_id, None)

    invocation_manager.record_agent_call(child_id, tool_call=tool_call)

    assert agent.inference_calls == int(not tool_call)
    assert agent.tool_calls == int(tool_call)
    assert workflow.inference_calls == 0
    assert workflow.tool_calls == 0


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


def test_thread_binding_resolves_the_running_invocation(
    invocation_manager, mock_invocation
):
    run_id = uuid.uuid4()
    invocation_manager.add_invocation_state(
        run_id=run_id, parent_run_id=None, invocation=mock_invocation
    )

    invocation_manager.bind_thread("thread-1", run_id)

    assert (
        invocation_manager.get_thread_invocation("thread-1") is mock_invocation
    )
    assert invocation_manager.get_thread_invocation("thread-2") is None

    invocation_manager.unbind_thread(run_id)

    assert invocation_manager.get_thread_invocation("thread-1") is None


def test_delete_nonexistent_run_id_does_not_raise(invocation_manager):
    invocation_manager.delete_invocation_state(uuid.uuid4())  # must not raise


# ---------------------------------------------------------------------------
# LangGraph thread correlation
# ---------------------------------------------------------------------------


def _bind_run(manager, thread_id, parent_run_id=None):
    run_id = uuid.uuid4()
    invocation = mock.Mock(spec=GenAIInvocation)
    manager.add_invocation_state(
        run_id=run_id, parent_run_id=parent_run_id, invocation=invocation
    )
    manager.bind_thread(thread_id, run_id)
    return run_id, invocation


def test_nested_run_never_displaces_the_run_containing_it(invocation_manager):
    outer_run_id, outer_invocation = _bind_run(invocation_manager, "t")
    _, inner_invocation = _bind_run(
        invocation_manager, "t", parent_run_id=outer_run_id
    )

    # The innermost live run owns the checkpoint.
    assert invocation_manager.get_thread_invocation("t") is inner_invocation

    # When the nested run ends, the run containing it keeps the thread id.
    inner_run_id = invocation_manager._threads["t"][-1][1]
    invocation_manager.unbind_thread(inner_run_id)
    invocation_manager.delete_invocation_state(inner_run_id)

    assert invocation_manager._threads["t"] == [("", outer_run_id)]
    assert invocation_manager.get_thread_invocation("t") is outer_invocation


def test_unrelated_concurrent_runs_on_one_thread_are_dropped(
    invocation_manager,
):
    _bind_run(invocation_manager, "t")
    _bind_run(invocation_manager, "t")

    # Ownership is ambiguous, so nothing is returned rather than guessed.
    assert invocation_manager.get_thread_invocation("t") is None


def test_dead_runs_are_pruned_from_the_thread_binding(invocation_manager):
    abandoned_run_id, _ = _bind_run(invocation_manager, "t")
    invocation_manager.delete_invocation_state(abandoned_run_id)

    _, live_invocation = _bind_run(invocation_manager, "t")

    assert len(invocation_manager._threads["t"]) == 1
    assert invocation_manager.get_thread_invocation("t") is live_invocation


def test_thread_bindings_are_bounded_for_runs_that_never_end(
    invocation_manager,
):
    from opentelemetry.instrumentation.genai.langchain.invocation_manager import (
        _MAX_RUNS_PER_THREAD,
        _MAX_TRACKED_THREADS,
    )

    for _ in range(_MAX_RUNS_PER_THREAD + 10):
        _bind_run(invocation_manager, "abandoned-thread")
    assert (
        len(invocation_manager._threads["abandoned-thread"])
        == _MAX_RUNS_PER_THREAD
    )

    for index in range(_MAX_TRACKED_THREADS + 5):
        _bind_run(invocation_manager, f"thread-{index}")
    assert len(invocation_manager._threads) <= _MAX_TRACKED_THREADS


def test_thread_lookup_is_atomic_against_concurrent_run_teardown(
    invocation_manager,
):
    import threading

    results = []
    errors = []

    def churn():
        try:
            for _ in range(200):
                run_id, invocation = _bind_run(invocation_manager, "t")
                invocation_manager.unbind_thread(run_id)
                invocation_manager.delete_invocation_state(run_id)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def read():
        try:
            for _ in range(200):
                results.append(invocation_manager.get_thread_invocation("t"))
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=churn), threading.Thread(target=read)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    # Every answer is either a live invocation or nothing, never a torn read.
    assert all(
        result is None or isinstance(result, mock.Mock) for result in results
    )


def test_checkpoint_namespace_selects_the_run_that_owns_it(invocation_manager):
    root_run_id = uuid.uuid4()
    child_run_id = uuid.uuid4()
    root_invocation = mock.Mock(spec=GenAIInvocation)
    child_invocation = mock.Mock(spec=GenAIInvocation)
    invocation_manager.add_invocation_state(
        run_id=root_run_id, parent_run_id=None, invocation=root_invocation
    )
    invocation_manager.add_invocation_state(
        run_id=child_run_id,
        parent_run_id=root_run_id,
        invocation=child_invocation,
    )
    invocation_manager.bind_thread("t", root_run_id, "")
    invocation_manager.bind_thread("t", child_run_id, "child:abc")

    # A write made under the child namespace belongs to the child run.
    assert (
        invocation_manager.get_thread_invocation("t", "child:abc")
        is child_invocation
    )
    # And so does a write from a graph nested inside the child.
    assert (
        invocation_manager.get_thread_invocation("t", "child:abc|leaf:def")
        is child_invocation
    )
    # A root namespace write belongs to the root run.
    assert invocation_manager.get_thread_invocation("t", "") is root_invocation
    # A namespace no run is bound for falls back to the nearest enclosing run.
    assert (
        invocation_manager.get_thread_invocation("t", "other:xyz")
        is root_invocation
    )


def test_namespace_write_falls_back_when_the_child_run_has_no_binding(
    invocation_manager,
):
    root_run_id, root_invocation = _bind_run(invocation_manager, "t")

    # Nothing is bound for the child namespace, so the enclosing run owns it.
    assert (
        invocation_manager.get_thread_invocation("t", "child:abc")
        is root_invocation
    )
    assert root_run_id is not None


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
