"""Focused unit tests for astrbot_plugin_minimax_media."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runtime import AgentPermissions, AgentRole, AgentSessionRef
from astrbot.core.utils.active_event_registry import ActiveEventRegistry

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin_modules():
    pkg_name = "astrbot_plugin_minimax_media"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            PLUGIN_DIR / "__init__.py",
            submodule_search_locations=[str(PLUGIN_DIR)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)

    return (
        importlib.import_module(f"{pkg_name}.client"),
        importlib.import_module(f"{pkg_name}.jobs"),
        importlib.import_module(f"{pkg_name}.tools"),
    )


client_mod, jobs_mod, tools_mod = _load_plugin_modules()


def _make_context(
    *,
    umo: str = "test:FriendMessage:u1",
    role: AgentRole = AgentRole.ADMIN,
    send_to_user: bool = True,
    is_subagent: bool = False,
    session_id: str = "conv-1",
    message: list | None = None,
):
    extras: dict = {}

    class FakeEvent:
        unified_msg_origin = umo
        message_obj = SimpleNamespace(message=message or [])

        def get_extra(self, key=None, default=None):
            return extras if key is None else extras.get(key, default)

        def set_extra(self, key, value):
            extras[key] = value

    FakeEvent.role = role.value
    return ContextWrapper(
        context=SimpleNamespace(
            event=FakeEvent(),
            context=SimpleNamespace(get_config=lambda **_kw: {}),
            permissions=AgentPermissions(role),
            send_to_user=send_to_user,
            is_subagent=is_subagent,
            agent_session=AgentSessionRef("astrbot", session_id),
        )
    )


def test_parameter_matrix_validation():
    with pytest.raises(ValueError, match="mutually exclusive"):
        client_mod.build_image_payload(
            prompt="apple", model="MiniMax-H3-Image", size="1024x1024", area="2K"
        )
    with pytest.raises(ValueError, match="disable_prompt_enhanced"):
        client_mod.build_image_payload(
            prompt="apple", model="MiniMax-H3-Image", disable_prompt_enhanced=True
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        client_mod.build_video_content(
            prompt="cat",
            first_frame="https://example.com/a.jpg",
            reference_images=["https://example.com/b.jpg"],
        )

    content, mode = client_mod.build_video_content(prompt="a running cat")
    with pytest.raises(ValueError, match="adaptive"):
        client_mod.build_video_generation_payload(
            model="MiniMax-H3",
            content=content,
            mode=mode,
            resolution="768P",
            duration=5,
            ratio="adaptive",
        )
    with pytest.raises(ValueError, match="resolution"):
        client_mod.build_video_generation_payload(
            model="MiniMax-H3",
            content=content,
            mode=mode,
            resolution="480P",
            duration=5,
            ratio="16:9",
            base_url="https://api.minimax.cn",
        )
    # International endpoint allows flagship 480P, but still enforces known model limits (e.g. H3-Max >= 5s).
    intl = client_mod.build_video_generation_payload(
        model="MiniMax-H3",
        content=content,
        mode=mode,
        resolution="480P",
        duration=5,
        ratio="16:9",
        base_url="https://api.minimax.io",
    )
    assert intl["resolution"] == "480P"
    with pytest.raises(ValueError, match="duration"):
        client_mod.build_video_generation_payload(
            model="MiniMax-H3-Max",
            content=content,
            mode=mode,
            resolution="768P",
            duration=4,
            ratio="16:9",
            base_url="https://api.minimax.io",
        )

    with pytest.raises(ValueError, match="Invalid task_id"):
        client_mod.validate_task_id("../escape")


@pytest.mark.asyncio
async def test_media_resolver_security_and_session_cache(tmp_path):
    from astrbot.core.message import components as Comp

    img_file = tmp_path / "cat.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("SECRET=1", encoding="utf-8")

    resolver = client_mod.MediaInputResolver(temp_dir=tmp_path / "cache")
    member_ctx = _make_context(role=AgentRole.MEMBER, message=[Comp.Image.fromFileSystem(str(img_file))])

    # Member cannot read arbitrary host files, non-media files, or account mm_file:// refs.
    with pytest.raises(ValueError, match="Access denied"):
        await resolver.resolve_many([str(secret_file)], "image", member_ctx.context.event, context=member_ctx)
    with pytest.raises(ValueError, match="Access denied"):
        await resolver.resolve_many([str(img_file)], "image", member_ctx.context.event, context=member_ctx)
    with pytest.raises(ValueError, match="mm_file://"):
        await resolver.resolve_many(["mm_file://123"], "image", member_ctx.context.event, context=member_ctx)

    # current_message persists into the session bucket and stays reusable on wakeup turns.
    urls1, reusable1 = await resolver.resolve_many(
        ["current_message"], "image", member_ctx.context.event, context=member_ctx
    )
    assert urls1[0].startswith("data:image/png;base64,")

    wakeup_ctx = _make_context(role=AgentRole.MEMBER, message=[])
    urls2, _ = await resolver.resolve_many(
        ["current_message"], "image", wakeup_ctx.context.event, context=wakeup_ctx
    )
    assert urls2 == urls1

    # Another conversation cannot read the first conversation's cached attachment.
    other_ctx = _make_context(umo="test:FriendMessage:u2", role=AgentRole.MEMBER)
    with pytest.raises(ValueError, match="Access denied"):
        await resolver.resolve_many([reusable1[0]], "image", other_ctx.context.event, context=other_ctx)


@pytest.mark.asyncio
async def test_task_ownership_and_batch_wait_races(monkeypatch, tmp_path):
    registry = ActiveEventRegistry()
    wakeup = AsyncMock()
    monkeypatch.setattr(jobs_mod, "active_event_registry", registry)
    monkeypatch.setattr(jobs_mod, "wake_main_agent", wakeup)

    client = client_mod.MiniMaxClient(api_key="test-key")
    gate = asyncio.Event()

    async def fake_gen(payload):
        await gate.wait()
        return {
            "request_id": "req-1",
            "output_format": "jpeg",
            "data": [{"url": "https://cdn.example/1.jpg", "size": "1024x1024"}],
            "usage": {"generated_images": 1},
        }

    monkeypatch.setattr(client, "generate_image", fake_gen)
    monkeypatch.setattr(
        client, "download_image", AsyncMock(return_value=(b"\xff\xd8\xff", "image/jpeg"))
    )

    mgr = jobs_mod.MediaJobManager(
        client, client_mod.MediaInputResolver(temp_dir=tmp_path)
    )
    gen_tool = tools_mod.MinimaxGenerateImageTool(manager=mgr)
    tasks_tool = tools_mod.MinimaxTasksTool(manager=mgr)

    owner_ctx = _make_context(umo="test:FriendMessage:u1", role=AgentRole.MEMBER, session_id="conv-owner")
    other_ctx = _make_context(umo="test:FriendMessage:u2", role=AgentRole.MEMBER)

    r1 = json.loads(await gen_tool.call(owner_ctx, prompt="cat 1", background=True))
    r2 = json.loads(await gen_tool.call(owner_ctx, prompt="cat 2", background=True))

    # Cross-user member cannot query, wait, or cancel another session's job.
    assert "Permission denied" in await tasks_tool.call(other_ctx, action="query", id=r1["id"])
    assert "Permission denied" in await tasks_tool.call(other_ctx, action="cancel", id=r1["id"])

    # Invalid ID in a batch must NOT strip auto_wake from valid jobs.
    err = await tasks_tool.call(owner_ctx, action="wait", ids=[r1["id"], "img_missing"])
    assert err.startswith("error:")
    assert mgr._jobs[r1["id"]].auto_wake is True

    # Two concurrent batch waits on the same jobs still wake ONCE with originating agent_session + both images.
    wait_resp = json.loads(
        await tasks_tool.call(owner_ctx, action="wait", ids=[r1["id"], r2["id"]], mode="all")
    )
    await tasks_tool.call(owner_ctx, action="wait", ids=[r1["id"], r2["id"]], mode="all")
    assert wait_resp["status"] == "waiting"

    gate.set()
    pending = list(registry._background_tasks.get(owner_ctx.context.event.unified_msg_origin, ()))
    await asyncio.wait_for(asyncio.gather(*pending), timeout=2)
    assert wakeup.await_count == 1
    assert wakeup.call_args.kwargs["agent_session"] == AgentSessionRef("astrbot", "conv-owner")
    _, tool_result = wakeup.call_args.kwargs["tool_result"]
    assert [b.type for b in tool_result.content] == ["text", "image", "image"]

    # Waiting again on already-delivered jobs returns inline with zero duplicate wakeup.
    again = await tasks_tool.call(owner_ctx, action="wait", ids=[r1["id"]], mode="all")
    assert again.content[0].type == "text"
    assert wakeup.await_count == 1

    # Default image generation (background=False) returns inline with ImageContent and zero wakeup.
    inline_main = await gen_tool.call(owner_ctx, prompt="sync cat")
    assert [b.type for b in inline_main.content] == ["text", "image"]
    assert wakeup.await_count == 1

    # Delegated subagent with is_subagent=True runs inline even when background=True and send_to_user=True.
    sub_ctx = _make_context(is_subagent=True, send_to_user=True)
    inline = await gen_tool.call(sub_ctx, prompt="subagent cat", background=True)
    assert [b.type for b in inline.content] == ["text", "image"]
    assert wakeup.await_count == 1
    await mgr.shutdown()


@pytest.mark.asyncio
async def test_video_cancel_suppresses_waiter_and_preserves_running_status(
    monkeypatch, tmp_path
):
    registry = ActiveEventRegistry()
    wakeup = AsyncMock()
    monkeypatch.setattr(jobs_mod, "active_event_registry", registry)
    monkeypatch.setattr(jobs_mod, "wake_main_agent", wakeup)

    client = client_mod.MiniMaxClient(api_key="test-key")
    monkeypatch.setattr(
        client, "create_video_task", AsyncMock(return_value={"task_id": "4737001"})
    )
    monkeypatch.setattr(
        client,
        "query_video_task",
        AsyncMock(return_value={"id": "4737001", "status": "running"}),
    )
    monkeypatch.setattr(
        client,
        "delete_video_task",
        AsyncMock(side_effect=client_mod.MiniMaxAPIError("cannot cancel running", status=400)),
    )

    mgr = jobs_mod.MediaJobManager(
        client, client_mod.MediaInputResolver(temp_dir=tmp_path), video_poll_interval=3
    )
    vid_tool = tools_mod.MinimaxGenerateVideoTool(manager=mgr)
    tasks_tool = tools_mod.MinimaxTasksTool(manager=mgr)
    ctx = _make_context(role=AgentRole.MEMBER)

    sub = json.loads(
        await vid_tool.call(
            ctx, prompt="ocean", model="MiniMax-H3-Lite", resolution="480P", duration=4, ratio="16:9", auto_wake=False
        )
    )
    await tasks_tool.call(ctx, action="wait", ids=[sub["id"]], mode="all")

    cancelled = json.loads(await tasks_tool.call(ctx, action="cancel", id=sub["id"]))
    assert cancelled["local_polling_stopped"] is True
    assert "cannot cancel running" in cancelled["remote_error"]
    # Remote status is not falsely overwritten as 'cancelled'.
    assert mgr._jobs[sub["id"]].status != "cancelled"

    pending = list(registry._background_tasks.get(ctx.context.event.unified_msg_origin, ()))
    await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=2)
    # Batch waiter stays silent when all its awaited jobs were cancelled by the user.
    wakeup.assert_not_awaited()

    # Subsequent query + wait recovers a live remote task cleanly.
    monkeypatch.setattr(
        client,
        "query_video_task",
        AsyncMock(
            side_effect=[
                {"id": "4737001", "status": "running"},
                {"id": "4737001", "status": "succeeded", "content": {"url": "https://cdn.example/v.mp4"}},
            ]
        ),
    )
    q = json.loads(await tasks_tool.call(ctx, action="query", id=sub["id"]))
    assert q["task"]["status"] == "running"
    w = json.loads(await tasks_tool.call(ctx, action="wait", ids=[sub["id"]], mode="all"))
    assert w["status"] == "waiting"
    pending2 = list(registry._background_tasks.get(ctx.context.event.unified_msg_origin, ()))
    await asyncio.wait_for(asyncio.gather(*pending2, return_exceptions=True), timeout=2)
    assert wakeup.await_count == 1
    await mgr.shutdown()
