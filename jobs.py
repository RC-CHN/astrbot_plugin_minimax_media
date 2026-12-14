"""Reusable MiniMax media execution service and unified async job queue.

Designed to be called directly by Agent FunctionTools (``tools.py``) as well as
future slash commands without duplicating validation, media resolution, or queue logic.
"""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import Any

import mcp

from astrbot.core import logger
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runtime import get_agent_permissions
from astrbot.core.agent.tool import ToolExecResult
from astrbot.core.agent_wakeup import wake_main_agent
from astrbot.core.astr_agent_runtime.context import AstrAgentContext
from astrbot.core.utils.active_event_registry import active_event_registry

from .client import (
    VIDEO_TERMINAL_STATUSES,
    MediaInputResolver,
    MiniMaxAPIError,
    MiniMaxClient,
    build_context_ir_payload,
    build_image_payload,
    build_regeneration_payload,
    build_video_content,
    build_video_generation_payload,
    validate_task_id,
)

_WAKEUP_PROMPT_TEMPLATE = (
    "<system_reminder>\n"
    "A MiniMax background media task you initiated has completed. "
    "Use the existing conversation to decide what to do next. "
    "Do not send a message if no meaningful action is required. "
    "You can use `send_message_to_user` to send images (`path` or `url`) or videos (`url`) to the user, "
    "or chain the output into another MiniMax tool. "
    "Only messages sent through `send_message_to_user` are delivered to the user.\n"
    "{meta}\n"
    "</system_reminder>"
)

_MAX_RETAINED_JOBS = 100


def _json_text(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def _is_inline_caller(context: ContextWrapper[AstrAgentContext]) -> bool:
    """Subagents and non-user-facing turns run inline rather than waking the main session."""
    return bool(
        getattr(context.context, "is_subagent", False)
        or not getattr(context.context, "send_to_user", True)
    )


def _sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Avoid dumping huge data URIs into wakeup metadata."""
    cleaned: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and v.startswith("data:") and len(v) > 120:
            cleaned[k] = f"{v[:40]}...<truncated {len(v)} chars>"
        elif isinstance(v, list):
            cleaned[k] = [
                f"{item[:40]}...<truncated>"
                if isinstance(item, str)
                and item.startswith("data:")
                and len(item) > 120
                else item
                for item in v
            ]
        else:
            cleaned[k] = v
    return cleaned


@dataclass
class MediaJob:
    """In-memory state for a local image job or tracked MiniMax video task."""

    job_id: str
    kind: str  # image_generate | image_edit | video_generate | h3_context_ir | video_regeneration | video_task
    umo: str
    tool_name: str
    tool_args: dict[str, Any]
    auto_wake: bool = True
    status: str = "running"
    result: dict[str, Any] | None = None
    images: list[tuple[bytes, str]] = field(default_factory=list)
    error: str | None = None
    delivered: bool = False
    tracking_stopped: bool = False
    admin_only: bool = False
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    worker_task: asyncio.Task[None] | None = None

    def to_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.job_id,
            "kind": self.kind,
            "status": self.status,
        }
        if self.result is not None:
            out["result"] = self.result
        if self.error is not None:
            out["error"] = self.error
        return out


class MediaJobManager:
    """Core implementation layer for MiniMax media operations and async queue control."""

    def __init__(
        self,
        client: MiniMaxClient,
        resolver: MediaInputResolver,
        *,
        default_image_model: str = "MiniMax-H3-Image",
        default_video_model: str = "MiniMax-H3",
        default_aigc_watermark: bool = False,
        video_poll_interval: int = 10,
    ) -> None:
        self.client = client
        self.resolver = resolver
        self.default_image_model = default_image_model
        self.default_video_model = default_video_model
        self.default_aigc_watermark = default_aigc_watermark
        self.video_poll_interval = max(3, int(video_poll_interval))
        self._jobs: dict[str, MediaJob] = {}
        self._waiter_tasks: set[asyncio.Task[None]] = set()
        self._inline_tasks: set[asyncio.Task[Any]] = set()
        self._closing: bool = False

    def _prune_old_jobs(self) -> None:
        if len(self._jobs) <= _MAX_RETAINED_JOBS:
            return
        completed = [jid for jid, job in self._jobs.items() if job.done_event.is_set()]
        for jid in completed[: len(self._jobs) - _MAX_RETAINED_JOBS]:
            self._jobs.pop(jid, None)

    def _check_admission(self, context: ContextWrapper[AstrAgentContext]) -> str | None:
        if self._closing:
            return "error: MiniMax media plugin is shutting down."
        if active_event_registry.get_background_stop_signal(
            context.context.event
        ).is_set():
            return "error: session stop requested; task not submitted."
        return None

    def _authorize_job(
        self, context: ContextWrapper[AstrAgentContext], raw_id: str
    ) -> tuple[str, MediaJob | None]:
        tid = validate_task_id(raw_id)
        caller_umo = context.context.event.unified_msg_origin
        is_admin = get_agent_permissions(context).is_admin
        job = self._jobs.get(tid)
        if job is not None:
            if (job.admin_only or job.umo != caller_umo) and not is_admin:
                raise PermissionError(f"Permission denied: task '{tid}' is restricted.")
            return tid, job
        if tid.startswith("img_"):
            raise ValueError(f"Unknown local image job id '{tid}'.")
        if not is_admin:
            raise PermissionError(
                f"Permission denied: task '{tid}' was not submitted in this conversation (admin required for external task IDs)."
            )
        return tid, None

    def _build_job_tool_result(
        self, job: MediaJob, *, consume_images: bool = False
    ) -> mcp.types.CallToolResult:
        content: list[Any] = [
            mcp.types.TextContent(type="text", text=_json_text(job.to_summary()))
        ]
        for raw_bytes, mime in job.images:
            content.append(
                mcp.types.ImageContent(
                    type="image",
                    data=base64.b64encode(raw_bytes).decode("ascii"),
                    mimeType=mime,
                )
            )
        if consume_images:
            job.images.clear()
        return mcp.types.CallToolResult(
            content=content,
            isError=job.status == "failed",
        )

    async def _wake_agent(
        self,
        *,
        run_context: ContextWrapper[AstrAgentContext],
        agent_session: Any,
        tool_name: str,
        source_id: str,
        tool_args: dict[str, Any],
        result: mcp.types.CallToolResult,
    ) -> None:
        event = run_context.context.event
        stop_signal = active_event_registry.get_background_stop_signal(event)
        if stop_signal.is_set() or self._closing:
            return
        permissions = get_agent_permissions(run_context)
        meta = _json_text(
            {
                "task_id": source_id,
                "tool_name": tool_name,
                "tool_args": _sanitize_args(tool_args),
            }
        )
        await wake_main_agent(
            ctx=run_context.context.context,
            umo=event.unified_msg_origin,
            source="background_task",
            source_id=source_id,
            user_prompt=_WAKEUP_PROMPT_TEMPLATE.format(meta=meta),
            role=permissions.role.value,
            agent_session=agent_session,
            tool_result=(tool_name, result),
            source_event=event,
            stop_signal=stop_signal,
        )

    async def _run_tracked_inline(self, job: MediaJob, coro: Any) -> Any:
        task = asyncio.create_task(coro)
        job.worker_task = task
        self._inline_tasks.add(task)
        task.add_done_callback(self._inline_tasks.discard)
        return await task

    def _attach_worker(
        self,
        job: MediaJob,
        event: Any,
        coro: Any,
        *,
        done_event: asyncio.Event | None = None,
    ) -> asyncio.Task[None]:
        target_event = done_event or job.done_event
        task = asyncio.create_task(coro)
        job.worker_task = task

        def _ensure_done(done_task: asyncio.Task[None]) -> None:
            if not target_event.is_set():
                if (
                    done_task.cancelled()
                    and not job.tracking_stopped
                    and job.worker_task is done_task
                    and job.status in ("queued", "running")
                ):
                    job.status = "cancelled"
                target_event.set()

        task.add_done_callback(_ensure_done)
        active_event_registry.register_background_task(event, task)
        return task

    async def _execute_image_request(
        self,
        job: MediaJob,
        payload: dict[str, Any],
        *,
        is_edit: bool,
        resolved_inputs: list[str] | None = None,
    ) -> None:
        try:
            resp = (
                await self.client.edit_image(payload)
                if is_edit
                else await self.client.generate_image(payload)
            )
            items_out: list[dict[str, Any]] = []
            downloaded: list[tuple[bytes, str]] = []
            for idx, item in enumerate(resp.get("data") or []):
                entry: dict[str, Any] = {"index": idx}
                if item.get("error"):
                    entry["error"] = item["error"]
                else:
                    url = item.get("url")
                    entry["url"] = url
                    entry["size"] = item.get("size")
                    if item.get("revised_prompt"):
                        entry["revised_prompt"] = item["revised_prompt"]
                    if url:
                        try:
                            img_bytes, mime = await self.client.download_image(url)
                            downloaded.append((img_bytes, mime))
                        except Exception as dl_exc:  # noqa: BLE001
                            entry["preview_download_error"] = str(dl_exc)
                items_out.append(entry)

            result_body: dict[str, Any] = {
                "request_id": resp.get("request_id"),
                "output_format": resp.get("output_format"),
                "images": items_out,
                "usage": resp.get("usage") or {},
            }
            if resolved_inputs:
                result_body["resolved_inputs"] = resolved_inputs
            job.result = result_body
            job.images = downloaded
            job.status = "succeeded"
        except asyncio.CancelledError:
            job.status = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001
            job.status = "failed"
            job.error = str(exc)
        finally:
            job.done_event.set()

    async def _poll_video_task(
        self,
        job: MediaJob,
        *,
        done_event: asyncio.Event | None = None,
        timeout_seconds: float = 1800.0,
        resolved_inputs: dict[str, Any] | None = None,
    ) -> None:
        target_event = done_event or job.done_event
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        consecutive_errors = 0
        try:
            while True:
                try:
                    task_data = await self.client.query_video_task(job.job_id)
                    consecutive_errors = 0
                except MiniMaxAPIError as exc:
                    if exc.status == 404:
                        job.status = "cancelled"
                        job.error = "Task not found or deleted."
                        return
                    is_transient = exc.status == 429 or (
                        exc.status is not None and exc.status >= 500
                    )
                    consecutive_errors += 1
                    if not is_transient or consecutive_errors >= 5:
                        job.status = "failed"
                        job.error = str(exc)
                        return
                    backoff = min(
                        60.0, self.video_poll_interval * (2 ** (consecutive_errors - 1))
                    )
                    await asyncio.sleep(backoff)
                    continue
                except Exception as exc:  # noqa: BLE001
                    consecutive_errors += 1
                    if consecutive_errors >= 5:
                        job.status = "failed"
                        job.error = f"Polling failed after 5 attempts: {exc}"
                        return
                    await asyncio.sleep(
                        min(60.0, self.video_poll_interval * consecutive_errors)
                    )
                    continue

                status = str(task_data.get("status") or "running")
                job.status = status
                if status in VIDEO_TERMINAL_STATUSES:
                    if resolved_inputs:
                        task_data = {**task_data, "resolved_inputs": resolved_inputs}
                    job.result = task_data
                    if status == "failed":
                        err = task_data.get("error") or {}
                        job.error = f"{err.get('code', '')}: {err.get('message', 'Video task failed')}".strip(
                            ": "
                        )
                    else:
                        job.error = None
                    return

                if asyncio.get_running_loop().time() >= deadline:
                    job.status = "failed"
                    job.error = f"Timed out polling MiniMax task {job.job_id} after {int(timeout_seconds)}s."
                    return
                await asyncio.sleep(self.video_poll_interval)
        except asyncio.CancelledError:
            if (
                not job.tracking_stopped
                and target_event is job.done_event
                and job.status in ("queued", "running")
            ):
                job.status = "cancelled"
            raise
        finally:
            target_event.set()

    async def _resolve_video_media(
        self,
        context: ContextWrapper[AstrAgentContext],
        *,
        first_frame: str | None = None,
        last_frame: str | None = None,
        reference_images: Sequence[str] | None = None,
        reference_videos: Sequence[str] | None = None,
        reference_audios: Sequence[str] | None = None,
        base_video: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        event = context.context.event
        budget = [0]
        video_img_limit = 30 * 1024 * 1024
        first_url, first_ref = await self.resolver.resolve_one(
            first_frame,
            "image",
            event,
            context=context,
            budget=budget,
            max_bytes=video_img_limit,
        )
        last_url, last_ref = await self.resolver.resolve_one(
            last_frame,
            "image",
            event,
            context=context,
            budget=budget,
            max_bytes=video_img_limit,
        )
        ref_img_urls, ref_img_refs = await self.resolver.resolve_many(
            reference_images,
            "image",
            event,
            context=context,
            budget=budget,
            max_bytes=video_img_limit,
        )
        ref_vid_urls, ref_vid_refs = await self.resolver.resolve_many(
            reference_videos, "video", event, context=context, budget=budget
        )
        ref_aud_urls, ref_aud_refs = await self.resolver.resolve_many(
            reference_audios, "audio", event, context=context, budget=budget
        )
        base_url, base_ref = await self.resolver.resolve_one(
            base_video, "video", event, context=context, budget=budget
        )

        api_media = {
            "first_frame": first_url,
            "last_frame": last_url,
            "reference_images": ref_img_urls,
            "reference_videos": ref_vid_urls,
            "reference_audios": ref_aud_urls,
            "base_video": base_url,
        }
        reusable: dict[str, Any] = {}
        if first_ref:
            reusable["first_frame"] = first_ref
        if last_ref:
            reusable["last_frame"] = last_ref
        if ref_img_refs:
            reusable["reference_images"] = ref_img_refs
        if ref_vid_refs:
            reusable["reference_videos"] = ref_vid_refs
        if ref_aud_refs:
            reusable["reference_audios"] = ref_aud_refs
        if base_ref:
            reusable["base_video"] = base_ref
        return api_media, reusable

    async def _start_image_job(
        self,
        *,
        context: ContextWrapper[AstrAgentContext],
        tool_name: str,
        tool_args: dict[str, Any],
        payload: dict[str, Any],
        is_edit: bool,
        background: bool = False,
        auto_wake: bool = True,
        resolved_inputs: list[str] | None = None,
    ) -> ToolExecResult:
        if err := self._check_admission(context):
            return err
        event = context.context.event
        job_id = f"img_{uuid.uuid4().hex[:10]}"
        safe_args = _sanitize_args(tool_args)
        job = MediaJob(
            job_id=job_id,
            kind="image_edit" if is_edit else "image_generate",
            umo=event.unified_msg_origin,
            tool_name=tool_name,
            tool_args=safe_args,
            auto_wake=auto_wake,
            status="running",
        )
        self._jobs[job_id] = job
        self._prune_old_jobs()

        # Images run inline by default (typically 5-15s) so the Agent inspects ImageContent
        # in the same turn without extra wakeup overhead. Subagents also always run inline.
        if not background or _is_inline_caller(context):
            await self._run_tracked_inline(
                job,
                self._execute_image_request(
                    job, payload, is_edit=is_edit, resolved_inputs=resolved_inputs
                ),
            )
            job.delivered = True
            return self._build_job_tool_result(job, consume_images=True)

        run_ctx_copy = copy(context)
        agent_session = getattr(context.context, "agent_session", None)

        async def _worker() -> None:
            await self._execute_image_request(
                job, payload, is_edit=is_edit, resolved_inputs=resolved_inputs
            )
            if job.auto_wake and not job.delivered and not job.tracking_stopped:
                result_payload = self._build_job_tool_result(job, consume_images=False)
                try:
                    await self._wake_agent(
                        run_context=run_ctx_copy,
                        agent_session=agent_session,
                        tool_name=tool_name,
                        source_id=job_id,
                        tool_args=safe_args,
                        result=result_payload,
                    )
                    job.delivered = True
                    job.images.clear()
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        f"Failed to wake agent for {job_id}: {exc}", exc_info=True
                    )

        self._attach_worker(job, event, _worker())

        resp: dict[str, Any] = {
            "id": job_id,
            "kind": job.kind,
            "status": "running",
            "auto_wake": auto_wake,
            "next_step": (
                "Do NOT poll with minimax_tasks(action='query'). End your turn now; "
                "you will be automatically woken up with the generated image(s) for review."
                if auto_wake
                else "After submitting all batch jobs, call minimax_tasks(action='wait', ids=[...], mode='all'|'any') and end your turn."
            ),
        }
        if resolved_inputs:
            resp["resolved_inputs"] = resolved_inputs
        return _json_text(resp)

    async def _track_video_job(
        self,
        *,
        context: ContextWrapper[AstrAgentContext],
        task_id: str,
        kind: str,
        tool_name: str,
        tool_args: dict[str, Any],
        auto_wake: bool = True,
        resolved_inputs: dict[str, Any] | None = None,
    ) -> ToolExecResult:
        event = context.context.event
        safe_args = _sanitize_args(tool_args)
        job = MediaJob(
            job_id=task_id,
            kind=kind,
            umo=event.unified_msg_origin,
            tool_name=tool_name,
            tool_args=safe_args,
            auto_wake=auto_wake,
            status="queued",
        )
        # Always record an already-accepted provider task_id so the owner can query/recover it.
        self._jobs[task_id] = job
        self._prune_old_jobs()

        if self._check_admission(context) is not None:
            job.auto_wake = False
            job.tracking_stopped = True
            resp_stopped: dict[str, Any] = {
                "id": task_id,
                "kind": kind,
                "status": "queued",
                "auto_wake": False,
                "note": "Session stopped or plugin shutting down; task_id recorded without starting background polling.",
            }
            if resolved_inputs:
                resp_stopped["resolved_inputs"] = resolved_inputs
            return _json_text(resp_stopped)

        if _is_inline_caller(context):
            await self._run_tracked_inline(
                job,
                self._poll_video_task(
                    job, done_event=job.done_event, resolved_inputs=resolved_inputs
                ),
            )
            job.delivered = True
            return self._build_job_tool_result(job)

        run_ctx_copy = copy(context)
        agent_session = getattr(context.context, "agent_session", None)
        own_done = job.done_event

        async def _worker() -> None:
            await self._poll_video_task(
                job, done_event=own_done, resolved_inputs=resolved_inputs
            )
            if job.auto_wake and not job.delivered and not job.tracking_stopped:
                try:
                    await self._wake_agent(
                        run_context=run_ctx_copy,
                        agent_session=agent_session,
                        tool_name=tool_name,
                        source_id=task_id,
                        tool_args=safe_args,
                        result=self._build_job_tool_result(job),
                    )
                    job.delivered = True
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        f"Failed to wake agent for {task_id}: {exc}", exc_info=True
                    )

        self._attach_worker(job, event, _worker(), done_event=own_done)

        resp: dict[str, Any] = {
            "id": task_id,
            "kind": kind,
            "status": "queued",
            "auto_wake": auto_wake,
            "next_step": (
                "Do NOT poll with minimax_tasks(action='query'). Briefly tell the user if appropriate and end your turn; "
                "you will be automatically woken up when this task finishes."
                if auto_wake
                else "After submitting all batch tasks, call minimax_tasks(action='wait', ids=[...], mode='all'|'any') and end your turn."
            ),
        }
        if resolved_inputs:
            resp["resolved_inputs"] = resolved_inputs
        return _json_text(resp)

    # ------------------------------------------------------------------
    # High-level operations (shared by FunctionTools and future commands)
    # ------------------------------------------------------------------

    async def generate_image(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Validate and start a MiniMax H3 text-to-image job."""
        if err := self._check_admission(context):
            return err
        try:
            self.client._require_key()
            payload = build_image_payload(
                prompt=str(kwargs.get("prompt", "")),
                model=kwargs.get("model") or self.default_image_model,
                n=kwargs.get("n", 1),
                size=kwargs.get("size", "auto"),
                aspect_ratio=kwargs.get("aspect_ratio"),
                area=kwargs.get("area"),
                disable_prompt_enhanced=bool(
                    kwargs.get("disable_prompt_enhanced", False)
                ),
                output_format=kwargs.get("output_format", "jpeg"),
                output_compression=kwargs.get("output_compression"),
                aigc_watermark=kwargs.get(
                    "aigc_watermark", self.default_aigc_watermark
                ),
                is_edit=False,
            )
        except ValueError as exc:
            return f"error: {exc}"

        return await self._start_image_job(
            context=context,
            tool_name="minimax_generate_image",
            tool_args=kwargs,
            payload=payload,
            is_edit=False,
            background=bool(kwargs.get("background", False)),
            auto_wake=bool(kwargs.get("auto_wake", True)),
        )

    async def edit_image(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Validate, resolve authorized images, and start a MiniMax H3 image edit job."""
        if err := self._check_admission(context):
            return err
        try:
            self.client._require_key()
            api_imgs, resolved_inputs = await self.resolver.resolve_many(
                kwargs.get("images"),
                "image",
                context.context.event,
                context=context,
            )
            payload = build_image_payload(
                prompt=str(kwargs.get("prompt", "")),
                model=kwargs.get("model") or self.default_image_model,
                n=kwargs.get("n", 1),
                size=kwargs.get("size", "auto"),
                aspect_ratio=kwargs.get("aspect_ratio"),
                area=kwargs.get("area"),
                output_format=kwargs.get("output_format", "jpeg"),
                output_compression=kwargs.get("output_compression"),
                aigc_watermark=kwargs.get(
                    "aigc_watermark", self.default_aigc_watermark
                ),
                images=api_imgs,
                is_edit=True,
            )
        except ValueError as exc:
            return f"error: {exc}"

        return await self._start_image_job(
            context=context,
            tool_name="minimax_edit_image",
            tool_args=kwargs,
            payload=payload,
            is_edit=True,
            background=bool(kwargs.get("background", False)),
            auto_wake=bool(kwargs.get("auto_wake", True)),
            resolved_inputs=resolved_inputs,
        )

    async def generate_video(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Validate, submit POST /v2/video_generation, and start background tracking."""
        if err := self._check_admission(context):
            return err
        try:
            self.client._require_key()
            api_media, resolved = await self._resolve_video_media(
                context,
                first_frame=kwargs.get("first_frame"),
                last_frame=kwargs.get("last_frame"),
                reference_images=kwargs.get("reference_images"),
                reference_videos=kwargs.get("reference_videos"),
                reference_audios=kwargs.get("reference_audios"),
            )
            content, mode = build_video_content(
                prompt=str(kwargs.get("prompt", "")),
                first_frame=api_media["first_frame"],
                last_frame=api_media["last_frame"],
                reference_images=api_media["reference_images"],
                reference_videos=api_media["reference_videos"],
                reference_audios=api_media["reference_audios"],
            )
            payload = build_video_generation_payload(
                model=kwargs.get("model") or self.default_video_model,
                content=content,
                mode=mode,
                resolution=str(kwargs.get("resolution", "")),
                duration=kwargs.get("duration"),
                ratio=kwargs.get("ratio"),
                generate_audio=bool(kwargs.get("generate_audio", True)),
                prompt_expansion_mode=kwargs.get("prompt_expansion_mode"),
                aigc_watermark=kwargs.get(
                    "aigc_watermark", self.default_aigc_watermark
                ),
                base_url=self.client.base_url,
            )
            if err := self._check_admission(context):
                return err
            resp = await self.client.create_video_task(payload)
            task_id = validate_task_id(str(resp.get("task_id") or ""))
        except (ValueError, MiniMaxAPIError) as exc:
            return f"error: {exc}"

        return await self._track_video_job(
            context=context,
            task_id=task_id,
            kind="video_generate",
            tool_name="minimax_generate_video",
            tool_args=kwargs,
            auto_wake=bool(kwargs.get("auto_wake", True)),
            resolved_inputs=resolved or None,
        )

    async def video_context_ir(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Validate, submit POST /v2/h3_context_ir, and start background tracking."""
        if err := self._check_admission(context):
            return err
        try:
            self.client._require_key()
            api_media, resolved = await self._resolve_video_media(
                context,
                first_frame=kwargs.get("first_frame"),
                last_frame=kwargs.get("last_frame"),
                reference_images=kwargs.get("reference_images"),
                reference_videos=kwargs.get("reference_videos"),
                reference_audios=kwargs.get("reference_audios"),
            )
            content, mode = build_video_content(
                prompt=str(kwargs.get("prompt", "")),
                first_frame=api_media["first_frame"],
                last_frame=api_media["last_frame"],
                reference_images=api_media["reference_images"],
                reference_videos=api_media["reference_videos"],
                reference_audios=api_media["reference_audios"],
            )
            payload = build_context_ir_payload(
                content=content,
                mode=mode,
                duration=kwargs.get("duration"),
                ratio=kwargs.get("ratio"),
            )
            if err := self._check_admission(context):
                return err
            resp = await self.client.create_context_ir_task(payload)
            task_id = validate_task_id(str(resp.get("task_id") or ""))
        except (ValueError, MiniMaxAPIError) as exc:
            return f"error: {exc}"

        return await self._track_video_job(
            context=context,
            task_id=task_id,
            kind="h3_context_ir",
            tool_name="minimax_video_context_ir",
            tool_args=kwargs,
            auto_wake=bool(kwargs.get("auto_wake", True)),
            resolved_inputs=resolved or None,
        )

    async def regenerate_video(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Validate, submit POST /v2/video_regeneration, and start background tracking."""
        if err := self._check_admission(context):
            return err
        try:
            self.client._require_key()
            source_task_id = (kwargs.get("source_task_id") or "").strip() or None
            base_video_raw = (kwargs.get("base_video") or "").strip() or None
            content: list[dict[str, Any]] | None = None

            if source_task_id:
                source_task_id, _ = self._authorize_job(context, source_task_id)

            if base_video_raw:
                api_media, _ = await self._resolve_video_media(
                    context,
                    first_frame=kwargs.get("first_frame"),
                    last_frame=kwargs.get("last_frame"),
                    reference_images=kwargs.get("reference_images"),
                    reference_videos=kwargs.get("reference_videos"),
                    reference_audios=kwargs.get("reference_audios"),
                    base_video=base_video_raw,
                )
                content, _ = build_video_content(
                    prompt=str(kwargs.get("prompt", "")),
                    first_frame=api_media["first_frame"],
                    last_frame=api_media["last_frame"],
                    reference_images=api_media["reference_images"],
                    reference_videos=api_media["reference_videos"],
                    reference_audios=api_media["reference_audios"],
                    base_video=api_media["base_video"],
                    max_prompt_chars=40_000,
                )

            payload = build_regeneration_payload(
                source_task_id=source_task_id,
                content=content,
                generate_audio=kwargs.get("generate_audio"),
                aigc_watermark=kwargs.get(
                    "aigc_watermark", self.default_aigc_watermark
                ),
            )
            if err := self._check_admission(context):
                return err
            resp = await self.client.create_regeneration_task(payload)
            task_id = validate_task_id(str(resp.get("task_id") or ""))
        except (ValueError, PermissionError, MiniMaxAPIError) as exc:
            return f"error: {exc}"

        return await self._track_video_job(
            context=context,
            task_id=task_id,
            kind="video_regeneration",
            tool_name="minimax_regenerate_video",
            tool_args=kwargs,
            auto_wake=bool(kwargs.get("auto_wake", True)),
        )

    def _resume_or_create_video_poller(
        self,
        task_id: str,
        existing: MediaJob | None,
        context: ContextWrapper[AstrAgentContext],
    ) -> MediaJob:
        event = context.context.event
        if existing is not None:
            # Resume polling if remote is not terminal and no active worker is polling it
            # (e.g. after rejected DELETE or after query_task recovered a 429-stopped poller).
            if existing.status not in VIDEO_TERMINAL_STATUSES and (
                existing.worker_task is None or existing.worker_task.done()
            ):
                existing.tracking_stopped = False
                existing.error = None
                fresh_done = asyncio.Event()
                existing.done_event = fresh_done
                self._attach_worker(
                    existing,
                    event,
                    self._poll_video_task(existing, done_event=fresh_done),
                    done_event=fresh_done,
                )
            return existing

        job = MediaJob(
            job_id=task_id,
            kind="video_task",
            umo=event.unified_msg_origin,
            tool_name="minimax_tasks",
            tool_args={"action": "wait", "ids": [task_id]},
            auto_wake=False,
            status="running",
            admin_only=True,
        )
        self._jobs[task_id] = job
        self._attach_worker(
            job,
            event,
            self._poll_video_task(job, done_event=job.done_event),
            done_event=job.done_event,
        )
        return job

    def _build_batch_result(
        self,
        jobs: list[MediaJob],
        mode: str,
        timed_out: bool,
        *,
        consume_images: bool = False,
    ) -> mcp.types.CallToolResult:
        summary = {
            "mode": mode,
            "timed_out": timed_out,
            "tasks": [job.to_summary() for job in jobs],
        }
        content: list[Any] = [
            mcp.types.TextContent(type="text", text=_json_text(summary))
        ]
        for job in jobs:
            for raw_bytes, mime in job.images:
                content.append(
                    mcp.types.ImageContent(
                        type="image",
                        data=base64.b64encode(raw_bytes).decode("ascii"),
                        mimeType=mime,
                    )
                )
            if consume_images:
                job.images.clear()
        return mcp.types.CallToolResult(content=content)

    async def wait_tasks(
        self,
        *,
        context: ContextWrapper[AstrAgentContext],
        ids: list[str],
        mode: str = "all",
        timeout_seconds: float = 900.0,
    ) -> ToolExecResult:
        """Wait for one or more authorized jobs and wake the Agent once when settled."""
        if err := self._check_admission(context):
            return err
        if not ids:
            return "error: ids must be a non-empty list of task/job IDs."
        if mode not in ("all", "any"):
            return "error: mode must be 'all' or 'any'."

        # Step 1: validate and authorize every ID before mutating any job state.
        validated: list[tuple[str, MediaJob | None]] = []
        seen: set[str] = set()
        try:
            for raw_id in ids:
                tid, job = self._authorize_job(context, raw_id)
                if tid in seen:
                    continue
                seen.add(tid)
                validated.append((tid, job))
        except (ValueError, PermissionError) as exc:
            return f"error: {exc}"

        if not validated:
            return "error: no valid IDs provided."

        # Step 2: attach/resume jobs and adopt them to suppress duplicate individual wakeups.
        jobs: list[MediaJob] = []
        for tid, existing in validated:
            if tid.startswith("img_"):
                assert existing is not None
                job = existing
            else:
                job = self._resume_or_create_video_poller(tid, existing, context)
            job.auto_wake = False
            jobs.append(job)

        # If already settled (e.g. already delivered), return inline immediately without a duplicate wakeup.
        settled = (
            all(j.done_event.is_set() for j in jobs)
            if mode == "all"
            else any(j.done_event.is_set() for j in jobs)
        )
        if settled:
            for j in jobs:
                if j.done_event.is_set():
                    j.delivered = True
            return self._build_batch_result(
                jobs, mode, timed_out=False, consume_images=True
            )

        async def _await_settlement() -> bool:
            waiters = [asyncio.create_task(j.done_event.wait()) for j in jobs]
            try:
                return_when = (
                    asyncio.ALL_COMPLETED if mode == "all" else asyncio.FIRST_COMPLETED
                )
                done, pending = await asyncio.wait(
                    waiters, timeout=timeout_seconds, return_when=return_when
                )
                for p in pending:
                    p.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                return not done if mode == "any" else bool(pending)
            except asyncio.CancelledError:
                for w in waiters:
                    w.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)
                raise

        if _is_inline_caller(context):
            wait_task = asyncio.create_task(_await_settlement())
            self._inline_tasks.add(wait_task)
            wait_task.add_done_callback(self._inline_tasks.discard)
            timed_out = await wait_task
            for j in jobs:
                if j.done_event.is_set():
                    j.delivered = True
            return self._build_batch_result(
                jobs, mode, timed_out=timed_out, consume_images=True
            )

        event = context.context.event
        waiter_id = f"wait_{uuid.uuid4().hex[:8]}"
        run_ctx_copy = copy(context)
        agent_session = getattr(context.context, "agent_session", None)

        async def _batch_worker() -> None:
            try:
                timed_out = await _await_settlement()
                if all(j.tracking_stopped for j in jobs):
                    return
                # Prevent duplicate wakeups if another concurrent waiter already delivered all settled jobs.
                settled_jobs = [j for j in jobs if j.done_event.is_set()]
                if settled_jobs and all(
                    j.delivered or j.tracking_stopped for j in settled_jobs
                ):
                    return
                result_payload = self._build_batch_result(
                    jobs, mode, timed_out=timed_out, consume_images=False
                )
                await self._wake_agent(
                    run_context=run_ctx_copy,
                    agent_session=agent_session,
                    tool_name="minimax_tasks",
                    source_id=waiter_id,
                    tool_args={
                        "action": "wait",
                        "ids": [j.job_id for j in jobs],
                        "mode": mode,
                    },
                    result=result_payload,
                )
                for j in settled_jobs:
                    j.delivered = True
                    j.images.clear()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error(f"Batch waiter {waiter_id} failed: {exc}", exc_info=True)

        task = asyncio.create_task(_batch_worker())
        self._waiter_tasks.add(task)
        task.add_done_callback(self._waiter_tasks.discard)
        active_event_registry.register_background_task(event, task)
        return _json_text(
            {
                "wait_id": waiter_id,
                "status": "waiting",
                "mode": mode,
                "ids": [j.job_id for j in jobs],
                "next_step": "Do NOT poll with minimax_tasks(action='query'). End your turn now; you will be automatically woken up once ready.",
            }
        )

    async def query_task(
        self, context: ContextWrapper[AstrAgentContext], raw_id: str
    ) -> ToolExecResult:
        try:
            tid, job = self._authorize_job(context, raw_id)
        except (ValueError, PermissionError) as exc:
            return f"error: {exc}"

        if tid.startswith("img_"):
            assert job is not None
            return self._build_job_tool_result(job)
        try:
            task_data = await self.client.query_video_task(tid)
        except Exception as exc:  # noqa: BLE001
            return f"error: {exc}"
        # Sync fresh remote state back into local job record so recovery after transient 429s works.
        if job is not None and isinstance(task_data, dict):
            remote_status = str(task_data.get("status") or job.status)
            job.status = remote_status
            if remote_status in VIDEO_TERMINAL_STATUSES:
                job.result = task_data
                if remote_status == "succeeded":
                    job.error = None
                job.done_event.set()
            else:
                job.error = None
                if job.worker_task is None or job.worker_task.done():
                    job.done_event = asyncio.Event()
        return _json_text({"id": tid, "task": task_data})

    async def list_tasks(
        self,
        *,
        context: ContextWrapper[AstrAgentContext],
        page_num: int = 1,
        page_size: int = 20,
        status: str | None = None,
        task_ids: list[str] | None = None,
        model: str | None = None,
        task_type: str | None = None,
    ) -> ToolExecResult:
        umo = context.context.event.unified_msg_origin
        is_admin = get_agent_permissions(context).is_admin

        local_images = [
            job.to_summary()
            for job in self._jobs.values()
            if job.job_id.startswith("img_")
            and (is_admin or (not job.admin_only and job.umo == umo))
        ]

        # Non-admin members may only list video tasks owned by their own conversation.
        if not is_admin:
            owned_video_ids = [
                job.job_id
                for job in self._jobs.values()
                if not job.job_id.startswith("img_")
                and not job.admin_only
                and job.umo == umo
            ]
            if task_ids:
                requested = {validate_task_id(t) for t in task_ids}
                owned_video_ids = [t for t in owned_video_ids if t in requested]
            if not owned_video_ids:
                return _json_text(
                    {
                        "local_image_jobs": local_images,
                        "video_tasks": [],
                        "video_total": 0,
                    }
                )
            task_ids = owned_video_ids

        try:
            remote = await self.client.list_video_tasks(
                page_num=page_num,
                page_size=page_size,
                status=status,
                task_ids=task_ids,
                model=model,
                task_type=task_type,
            )
        except Exception as exc:  # noqa: BLE001
            return f"error: {exc}"
        return _json_text(
            {
                "local_image_jobs": local_images,
                "video_tasks": remote.get("items") or [],
                "video_total": remote.get("total", 0),
            }
        )

    async def cancel_task(
        self, context: ContextWrapper[AstrAgentContext], raw_id: str
    ) -> ToolExecResult:
        try:
            tid, job = self._authorize_job(context, raw_id)
        except (ValueError, PermissionError) as exc:
            return f"error: {exc}"

        if job is not None:
            job.tracking_stopped = True
            job.auto_wake = False
            if job.worker_task is not None and not job.worker_task.done():
                job.worker_task.cancel()

        if tid.startswith("img_"):
            assert job is not None
            job.status = "cancelled"
            job.done_event.set()
            return _json_text({"id": tid, "kind": job.kind, "status": "cancelled"})

        try:
            remote = await self.client.delete_video_task(tid)
            if job is not None:
                job.status = str(remote.get("status") or "cancelled")
                job.done_event.set()
            return _json_text(
                {
                    "id": tid,
                    "local_polling_stopped": True,
                    "remote": remote,
                }
            )
        except Exception as exc:  # noqa: BLE001
            # Keep last confirmed remote status (e.g. 'running') rather than falsely marking 'cancelled'.
            if job is not None:
                job.done_event.set()
            return _json_text(
                {
                    "id": tid,
                    "local_polling_stopped": True,
                    "remote_status": job.status if job is not None else "unknown",
                    "remote_error": str(exc),
                }
            )

    async def shutdown(self) -> None:
        self._closing = True
        tasks: list[asyncio.Task[Any]] = [
            job.worker_task
            for job in self._jobs.values()
            if job.worker_task is not None and not job.worker_task.done()
        ]
        tasks.extend(t for t in self._waiter_tasks if not t.done())
        tasks.extend(t for t in self._inline_tasks if not t.done())
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.client.close()
