"""Thin FunctionTool adapters exposing MediaJobManager to AstrBot's Agent runtime."""

from __future__ import annotations

from typing import Any

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_runtime.context import AstrAgentContext

from .client import (
    IMAGE_AREAS,
    IMAGE_MODELS,
    IMAGE_OUTPUT_FORMATS,
    PROMPT_EXPANSION_MODES,
    VIDEO_RATIOS,
)
from .jobs import MediaJobManager

_TOOL_CONFIG = ConfigDict(arbitrary_types_allowed=True)


@pydantic_dataclass(config=_TOOL_CONFIG)
class MinimaxGenerateImageTool(FunctionTool[AstrAgentContext]):
    manager: MediaJobManager = Field(exclude=True)
    name: str = "minimax_generate_image"
    description: str = (
        "Generate 1-10 images from a text prompt using MiniMax H3 Image (POST /v1/images/generations). "
        "By default (background=false), waits inline (~5-15s) and directly returns JSON URLs/metadata PLUS visual ImageContent "
        "in the same turn so you can review and deliver via send_message_to_user immediately. "
        "Set background=true only when fanning out multiple separate image jobs in parallel. Does NOT auto-send to the user."
    )
    execution_timeout: float | None = 610.0
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text description of the desired image (1..32000 chars).",
                },
                "model": {
                    "type": "string",
                    "enum": list(IMAGE_MODELS),
                    "description": "Image model. Defaults to plugin config.",
                },
                "n": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Number of images to generate (1-10, default 1).",
                },
                "size": {
                    "type": "string",
                    "description": "'auto' (default) or explicit 'WxH' (e.g. '1024x1024'). Mutually exclusive with aspect_ratio and area.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "'auto' or 'X:Y' (e.g. '16:9', '1:1', '9:16'). Only valid when size='auto'.",
                },
                "area": {
                    "type": "string",
                    "enum": list(IMAGE_AREAS),
                    "description": "Target pixel area tier: '1K', '2K', or '4K'. Only valid when size='auto'.",
                },
                "disable_prompt_enhanced": {
                    "type": "boolean",
                    "description": "Disable built-in prompt enhancement (default false). If true, must specify size='WxH' or explicit aspect_ratio.",
                },
                "output_format": {
                    "type": "string",
                    "enum": list(IMAGE_OUTPUT_FORMATS),
                    "description": "Output image format (default 'jpeg').",
                },
                "output_compression": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "Compression quality 0-100 for jpeg/webp (default 95).",
                },
                "aigc_watermark": {
                    "type": "boolean",
                    "description": "Add visible AIGC watermark (defaults to plugin config).",
                },
                "background": {
                    "type": "boolean",
                    "description": "Run asynchronously in the background (default false). Leave false for normal requests so you get the image directly in this turn; set true only for parallel multi-job fan-out.",
                },
                "auto_wake": {
                    "type": "boolean",
                    "description": "Only used when background=true: wake automatically on completion (default true). Set false when batching with minimax_tasks(action='wait').",
                },
            },
            "required": ["prompt"],
        }
    )

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        return await self.manager.generate_image(context, **kwargs)


@pydantic_dataclass(config=_TOOL_CONFIG)
class MinimaxEditImageTool(FunctionTool[AstrAgentContext]):
    manager: MediaJobManager = Field(exclude=True)
    name: str = "minimax_edit_image"
    description: str = (
        "Edit or combine 1-16 reference images using MiniMax H3 Image (POST /v1/images/edits). "
        "By default (background=false), waits inline and directly returns JSON URLs/metadata PLUS visual ImageContent in the same turn. "
        "Each item in `images` accepts a public URL, local file path, data URI, mm_file://{id}, or 'current_message' "
        "(auto-extracts images from the user's current/replied/recent message). "
        "Reference pictures in prompt as <Picture 1>, <Picture 2>, etc. Does NOT auto-send to the user."
    )
    execution_timeout: float | None = 610.0
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Editing instructions (1..32000 chars). Refer to input images as <Picture 1>, <Picture 2>, etc.",
                },
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 16,
                    "description": "1-16 input images: URL, local path, data URI, mm_file://{id}, or 'current_message'.",
                },
                "model": {
                    "type": "string",
                    "enum": list(IMAGE_MODELS),
                    "description": "Image model. Defaults to plugin config.",
                },
                "n": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Number of output images (1-10, default 1).",
                },
                "size": {
                    "type": "string",
                    "description": "'auto' (default) or 'WxH'. Mutually exclusive with aspect_ratio and area.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "'auto' or 'X:Y'. Only valid when size='auto'.",
                },
                "area": {
                    "type": "string",
                    "enum": list(IMAGE_AREAS),
                    "description": "Target pixel area tier: '1K', '2K', or '4K'. Only valid when size='auto'.",
                },
                "output_format": {
                    "type": "string",
                    "enum": list(IMAGE_OUTPUT_FORMATS),
                    "description": "Output image format (default 'jpeg').",
                },
                "output_compression": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "Compression quality 0-100 for jpeg/webp (default 95).",
                },
                "aigc_watermark": {
                    "type": "boolean",
                    "description": "Add visible AIGC watermark (defaults to plugin config).",
                },
                "background": {
                    "type": "boolean",
                    "description": "Run asynchronously in the background (default false). Leave false for normal requests.",
                },
                "auto_wake": {
                    "type": "boolean",
                    "description": "Only used when background=true: wake automatically on completion (default true).",
                },
            },
            "required": ["prompt", "images"],
        }
    )

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        return await self.manager.edit_image(context, **kwargs)


@pydantic_dataclass(config=_TOOL_CONFIG)
class MinimaxGenerateVideoTool(FunctionTool[AstrAgentContext]):
    manager: MediaJobManager = Field(exclude=True)
    name: str = "minimax_generate_video"
    description: str = (
        "Submit a MiniMax Hailuo-03 Video V2 generation task (POST /v2/video_generation). "
        "Supports text-to-video (t2va), first/last-frame image-to-video (i2va), and multimodal reference-to-video "
        "(r2va: reference_images<=9, reference_videos<=3, reference_audios<=3). "
        "Model limits: MiniMax-H3 (768P/2K, 4-15s); Highspeed (480P/768P, 4-15s); Lite (480P/768P, 4-15s, no adaptive in r2va); "
        "Max (480P/768P, 5-15s, supports prompt_expansion_mode). "
        "Submits in <0.5s and returns the real MiniMax task_id; polls in background and wakes you automatically when done "
        "(do NOT poll with query in the same turn — end your turn after submitting). Does NOT auto-send to the user."
    )
    execution_timeout: float | None = 1800.0
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Video prompt (required, <=7000 chars). Supports [camera] movement directives.",
                },
                "model": {
                    "type": "string",
                    "description": "Video model (China: MiniMax-H3, MiniMax-H3-Highspeed, MiniMax-H3-Lite, MiniMax-H3-Max; international endpoints may support additional models). Defaults to plugin config.",
                },
                "resolution": {
                    "type": "string",
                    "enum": ["480P", "768P", "2K"],
                    "description": "Output resolution. MiniMax-H3 supports 768P/2K; Highspeed/Lite/Max support 480P/768P.",
                },
                "duration": {
                    "type": "integer",
                    "minimum": 4,
                    "maximum": 15,
                    "description": "Duration in seconds (4-15; MiniMax-H3-Max requires 5-15).",
                },
                "ratio": {
                    "type": "string",
                    "enum": list(VIDEO_RATIOS),
                    "description": "Aspect ratio. Required and non-'adaptive' for text-to-video (t2va) and H3-Lite r2va.",
                },
                "first_frame": {
                    "type": "string",
                    "description": "First-frame image (URL, local path, mm_file://, data URI, or 'current_message'). Mutually exclusive with reference_*.",
                },
                "last_frame": {
                    "type": "string",
                    "description": "Last-frame image (same ref types). Mutually exclusive with reference_*.",
                },
                "reference_images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 9,
                    "description": "Up to 9 reference images (URL, local path, mm_file://, data URI, or 'current_message').",
                },
                "reference_videos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 3,
                    "description": "Up to 3 reference videos (MP4/MOV, 2-15s each, total <=15s).",
                },
                "reference_audios": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 3,
                    "description": "Up to 3 reference audios (WAV/MP3, 2-15s each, total <=15s).",
                },
                "generate_audio": {
                    "type": "boolean",
                    "description": "Generate synchronized audio track (default true).",
                },
                "prompt_expansion_mode": {
                    "type": "string",
                    "enum": list(PROMPT_EXPANSION_MODES),
                    "description": "MiniMax-H3-Max only: 'disabled', 'balanced' (default), or 'quality'.",
                },
                "aigc_watermark": {
                    "type": "boolean",
                    "description": "Add visible AIGC watermark (defaults to plugin config).",
                },
                "auto_wake": {
                    "type": "boolean",
                    "description": "Wake you automatically when the task finishes (default true). Set false when batching with minimax_tasks(action='wait').",
                },
            },
            "required": ["prompt", "resolution", "duration"],
        }
    )

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        return await self.manager.generate_video(context, **kwargs)


@pydantic_dataclass(config=_TOOL_CONFIG)
class MinimaxVideoContextIRTool(FunctionTool[AstrAgentContext]):
    manager: MediaJobManager = Field(exclude=True)
    name: str = "minimax_video_context_ir"
    description: str = (
        "Run MiniMax H3-Context-IR (POST /v2/h3_context_ir) to deeply understand multimodal inputs "
        "(text + optional frame or reference image/video/audio) and produce a structured enhanced video prompt "
        "(returned in content.prompt; does NOT generate video). Ideal first step before minimax_generate_video."
    )
    execution_timeout: float | None = 600.0
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "User's raw video idea (required, <=7000 chars).",
                },
                "duration": {
                    "type": "integer",
                    "minimum": 4,
                    "maximum": 15,
                    "description": "Target video duration in seconds (4-15).",
                },
                "ratio": {
                    "type": "string",
                    "enum": list(VIDEO_RATIOS),
                    "description": "Target aspect ratio. Required and non-'adaptive' for text-only (t2va).",
                },
                "first_frame": {
                    "type": "string",
                    "description": "Optional first-frame image ref or 'current_message'.",
                },
                "last_frame": {
                    "type": "string",
                    "description": "Optional last-frame image ref or 'current_message'.",
                },
                "reference_images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 9,
                },
                "reference_videos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 3,
                },
                "reference_audios": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 3,
                },
                "auto_wake": {
                    "type": "boolean",
                    "description": "Wake you automatically with the enhanced prompt when done (default true).",
                },
            },
            "required": ["prompt", "duration"],
        }
    )

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        return await self.manager.video_context_ir(context, **kwargs)


@pydantic_dataclass(config=_TOOL_CONFIG)
class MinimaxRegenerateVideoTool(FunctionTool[AstrAgentContext]):
    manager: MediaJobManager = Field(exclude=True)
    name: str = "minimax_regenerate_video"
    description: str = (
        "Regenerate a MiniMax-H3 768P video into 2K (POST /v2/video_regeneration). "
        "Provide EITHER `source_task_id` (a succeeded 768P task within 7 days; requires whitelist) "
        "OR `base_video` + the exact `prompt` (and original frame/reference inputs) used to produce that 768P video. "
        "base_video must include an audio track. Submits immediately and wakes you with the 2K video URL."
    )
    execution_timeout: float | None = 1800.0
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "source_task_id": {
                    "type": "string",
                    "description": "Mode 1: task_id of a succeeded MiniMax-H3 768P task (mutually exclusive with base_video).",
                },
                "base_video": {
                    "type": "string",
                    "description": "Mode 2: URL/path/mm_file:// of the 768P MiniMax-H3 source video (must have audio track; mutually exclusive with source_task_id).",
                },
                "prompt": {
                    "type": "string",
                    "description": "Mode 2 only: exact final prompt used for the 768P generation (<=40000 chars).",
                },
                "first_frame": {"type": "string"},
                "last_frame": {"type": "string"},
                "reference_images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 9,
                },
                "reference_videos": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 3,
                },
                "reference_audios": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 3,
                },
                "generate_audio": {
                    "type": "boolean",
                    "description": "Whether output 2K video includes audio.",
                },
                "aigc_watermark": {
                    "type": "boolean",
                    "description": "Add visible AIGC watermark (defaults to plugin config).",
                },
                "auto_wake": {
                    "type": "boolean",
                    "description": "Wake you automatically when 2K video completes (default true).",
                },
            },
        }
    )

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        return await self.manager.regenerate_video(context, **kwargs)


@pydantic_dataclass(config=_TOOL_CONFIG)
class MinimaxTasksTool(FunctionTool[AstrAgentContext]):
    manager: MediaJobManager = Field(exclude=True)
    name: str = "minimax_tasks"
    description: str = (
        "Unified queue control for both local image jobs (img_*) and MiniMax 7-day video/Context-IR/regeneration tasks. "
        "Actions: "
        "'wait' (wait in background for `ids` with `mode='all'|'any'` and wake you once with merged results + ImageContent), "
        "'query' (check status or refresh expired video download URL for `id`), "
        "'list' (list local session image jobs and recent 7-day MiniMax video tasks with optional filters), "
        "'cancel' (cancel an in-flight image job, or stop local polling and call DELETE /v2/video_generation/{id} to cancel queued / delete finished video tasks)."
    )
    execution_timeout: float | None = 1800.0
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["wait", "query", "list", "cancel"],
                    "description": "Queue action to perform.",
                },
                "id": {
                    "type": "string",
                    "description": "Single job/task ID for 'query' or 'cancel'.",
                },
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of job/task IDs for 'wait' (or filter.task_ids for 'list').",
                },
                "mode": {
                    "type": "string",
                    "enum": ["all", "any"],
                    "description": "For 'wait': 'all' (default, wake once all finish) or 'any' (wake on first completion).",
                },
                "timeout_seconds": {
                    "type": "number",
                    "minimum": 10,
                    "maximum": 3600,
                    "description": "Optional timeout for 'wait' in seconds (default 900).",
                },
                "page_num": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "For 'list': 1-based page number.",
                },
                "page_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "For 'list': page size (default 20).",
                },
                "status": {
                    "type": "string",
                    "enum": ["queued", "running", "succeeded", "failed", "cancelled"],
                    "description": "For 'list': filter video tasks by status.",
                },
                "model": {
                    "type": "string",
                    "description": "For 'list': filter video tasks by model name.",
                },
                "task_type": {
                    "type": "string",
                    "enum": ["generation", "h3_context_ir", "regeneration"],
                    "description": "For 'list': filter video tasks by task_type.",
                },
            },
            "required": ["action"],
        }
    )

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        action = str(kwargs.get("action", "")).strip()
        if action == "wait":
            ids = kwargs.get("ids")
            if not ids and kwargs.get("id"):
                ids = [kwargs["id"]]
            return await self.manager.wait_tasks(
                context=context,
                ids=list(ids or []),
                mode=str(kwargs.get("mode", "all")),
                timeout_seconds=float(kwargs.get("timeout_seconds", 900.0)),
            )
        if action == "query":
            tid = str(kwargs.get("id", "")).strip()
            if not tid:
                return "error: 'id' is required for action='query'."
            return await self.manager.query_task(context, tid)
        if action == "list":
            return await self.manager.list_tasks(
                context=context,
                page_num=int(kwargs.get("page_num", 1)),
                page_size=int(kwargs.get("page_size", 20)),
                status=kwargs.get("status"),
                task_ids=kwargs.get("ids"),
                model=kwargs.get("model"),
                task_type=kwargs.get("task_type"),
            )
        if action == "cancel":
            tid = str(kwargs.get("id", "")).strip()
            if not tid:
                return "error: 'id' is required for action='cancel'."
            return await self.manager.cancel_task(context, tid)
        return f"error: unsupported action '{action}'."
