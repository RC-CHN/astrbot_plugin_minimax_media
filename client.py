"""MiniMax H3 Image & Video V2 HTTP client, parameter validation, and hardened media resolver."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runtime import get_agent_permissions
from astrbot.core.astr_agent_runtime.computer.local_file_security import (
    open_file_in_allowed_roots,
)
from astrbot.core.astr_agent_runtime.context import AstrAgentContext
from astrbot.core.astr_agent_runtime.tools.computer_tools.util import (
    get_local_permission_policy,
    is_local_runtime,
    workspace_root_for_context,
)
from astrbot.core.message import components as Comp
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path

IMAGE_MODELS = ("MiniMax-H3-Image", "MiniMax-H3-Image-Highspeed")
IMAGE_AREAS = ("1K", "2K", "4K")
IMAGE_OUTPUT_FORMATS = ("png", "jpeg", "jpg", "webp")

# China endpoint (api.minimax.cn) documented capability matrix.
CHINA_VIDEO_MODELS: dict[str, dict[str, Any]] = {
    "MiniMax-H3": {
        "resolutions": ("768P", "2K"),
        "min_duration": 4,
        "max_duration": 15,
        "allow_r2va_adaptive": True,
        "supports_extra": False,
    },
    "MiniMax-H3-Highspeed": {
        "resolutions": ("480P", "768P"),
        "min_duration": 4,
        "max_duration": 15,
        "allow_r2va_adaptive": True,
        "supports_extra": False,
    },
    "MiniMax-H3-Lite": {
        "resolutions": ("480P", "768P"),
        "min_duration": 4,
        "max_duration": 15,
        "allow_r2va_adaptive": False,
        "supports_extra": False,
    },
    "MiniMax-H3-Max": {
        "resolutions": ("480P", "768P"),
        "min_duration": 5,
        "max_duration": 15,
        "allow_r2va_adaptive": True,
        "supports_extra": True,
    },
}
VIDEO_MODELS = CHINA_VIDEO_MODELS
VIDEO_RATIOS = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
PROMPT_EXPANSION_MODES = ("disabled", "balanced", "quality")
VIDEO_TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})

_SIZE_RE = re.compile(r"^(\d+)x(\d+)$")
_RATIO_RE = re.compile(r"^(\d+):(\d+)$")
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# MiniMax enforces a 64 MiB total HTTP request body cap (base64 expands bytes by ~33%).
_MAX_TOTAL_ENCODED_BYTES = 60 * 1024 * 1024
_MAX_SINGLE_FILE_BYTES = {
    "image": 64 * 1024 * 1024,
    "video": 50 * 1024 * 1024,
    "audio": 15 * 1024 * 1024,
}
_MAX_PREVIEW_DOWNLOAD_BYTES = 25 * 1024 * 1024
_TEMP_TTL_SECONDS = 24 * 3600

_KIND_EXTS: dict[str, dict[str, str]] = {
    "image": {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".heic": "image/heic",
        ".heif": "image/heif",
    },
    "video": {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
    },
    "audio": {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
    },
}


class MiniMaxAPIError(Exception):
    """Explicit error surfaced from MiniMax HTTP responses."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        error_type: str | None = None,
        request_id: str | None = None,
        data: list[dict[str, Any]] | None = None,
    ) -> None:
        self.status = status
        self.error_type = error_type
        self.request_id = request_id
        self.data = data
        parts = []
        if status is not None:
            parts.append(f"HTTP {status}")
        if error_type:
            parts.append(error_type)
        prefix = f"[{' / '.join(parts)}] " if parts else ""
        suffix = f" (request_id={request_id})" if request_id else ""
        if data:
            details = "; ".join(
                f"#{i}: {item.get('error', item)}"
                for i, item in enumerate(data)
                if item.get("error")
            )
            if details:
                message = f"{message} | items: {details}"
        super().__init__(f"{prefix}{message}{suffix}")


def is_china_endpoint(base_url: str) -> bool:
    """Return True for the China MiniMax endpoint (api.minimax.cn / minimaxi.com)."""
    host = (urlsplit(base_url).hostname or "").lower()
    return host.endswith("minimax.cn") or host.endswith("minimaxi.com")


def validate_task_id(task_id: str) -> str:
    """Validate a job/task ID as a safe single URL path segment."""
    tid = task_id.strip()
    if not _TASK_ID_RE.match(tid):
        raise ValueError(
            f"Invalid task_id '{task_id}'. Expected 1-128 characters matching [A-Za-z0-9_-]."
        )
    return tid


def _validate_size_and_ratio(
    *,
    size: str,
    aspect_ratio: str | None,
    area: str | None,
    disable_prompt_enhanced: bool,
) -> None:
    if size != "auto":
        m = _SIZE_RE.match(size)
        if not m:
            raise ValueError(
                f"Invalid size '{size}'. Use 'auto' or 'WxH' (e.g. '1024x1024')."
            )
        w, h = int(m.group(1)), int(m.group(2))
        px = w * h
        if not (655_360 <= px <= 20_000_000):
            raise ValueError(
                f"size '{size}' total pixels ({px}) must be in [655360, 20000000]."
            )
        ratio = w / h if h else 0
        if not (1 / 3 <= ratio <= 3):
            raise ValueError(f"size '{size}' aspect ratio must be between 1:3 and 3:1.")
        if aspect_ratio is not None or area is not None:
            raise ValueError(
                "size='WxH' is mutually exclusive with aspect_ratio and area; omit both when specifying WxH."
            )
        return

    if aspect_ratio is not None and aspect_ratio != "auto":
        m = _RATIO_RE.match(aspect_ratio)
        if not m:
            raise ValueError(
                f"Invalid aspect_ratio '{aspect_ratio}'. Use 'auto' or 'X:Y' (e.g. '16:9')."
            )
        x, y = int(m.group(1)), int(m.group(2))
        if not (1 <= x <= 300 and 1 <= y <= 300) or not (1 / 3 <= x / y <= 3):
            raise ValueError(
                f"aspect_ratio '{aspect_ratio}' must have integers 1..300 and ratio within 1:3..3:1."
            )
    if area is not None and area not in IMAGE_AREAS:
        raise ValueError(f"Invalid area '{area}'. Allowed: {', '.join(IMAGE_AREAS)}.")
    if disable_prompt_enhanced and (not aspect_ratio or aspect_ratio == "auto"):
        raise ValueError(
            "When disable_prompt_enhanced=true, you must specify either size='WxH' or an explicit aspect_ratio='X:Y'."
        )


def build_image_payload(
    *,
    prompt: str,
    model: str,
    n: int = 1,
    size: str = "auto",
    aspect_ratio: str | None = None,
    area: str | None = None,
    disable_prompt_enhanced: bool = False,
    output_format: str = "jpeg",
    output_compression: int | None = None,
    aigc_watermark: bool = False,
    images: Sequence[str] | None = None,
    is_edit: bool = False,
) -> dict[str, Any]:
    """Validate and build a payload for /v1/images/generations or /v1/images/edits."""
    if model not in IMAGE_MODELS:
        raise ValueError(
            f"Unsupported image model '{model}'. Allowed: {', '.join(IMAGE_MODELS)}."
        )
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    if len(prompt) > 32_000:
        raise ValueError(f"prompt length ({len(prompt)}) exceeds 32000 characters.")
    if not isinstance(n, int) or isinstance(n, bool) or not (1 <= n <= 10):
        raise ValueError("n must be an integer between 1 and 10.")
    if output_format not in IMAGE_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output_format '{output_format}'. Allowed: {', '.join(IMAGE_OUTPUT_FORMATS)}."
        )
    if output_compression is not None:
        if (
            not isinstance(output_compression, int)
            or isinstance(output_compression, bool)
            or not (0 <= output_compression <= 100)
        ):
            raise ValueError("output_compression must be an integer between 0 and 100.")

    if is_edit:
        if disable_prompt_enhanced:
            raise ValueError(
                "/v1/images/edits always enables prompt enhancement and does not support disable_prompt_enhanced."
            )
        if not images or not (1 <= len(images) <= 16):
            raise ValueError("images must contain between 1 and 16 image inputs.")

    _validate_size_and_ratio(
        size=size,
        aspect_ratio=aspect_ratio,
        area=area,
        disable_prompt_enhanced=disable_prompt_enhanced,
    )

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": n,
        "size": size,
        "output_format": output_format,
        "response_format": "url",
        "stream": False,
        "aigc_watermark": aigc_watermark,
    }
    if not is_edit and disable_prompt_enhanced:
        payload["disable_prompt_enhanced"] = True
    if size == "auto":
        if aspect_ratio is not None:
            payload["aspect_ratio"] = aspect_ratio
        if area is not None:
            payload["area"] = area
    if output_compression is not None and output_format != "png":
        payload["output_compression"] = output_compression
    if is_edit and images is not None:
        payload["images"] = [{"image_url": url} for url in images]
    return payload


def build_video_content(
    *,
    prompt: str,
    first_frame: str | None = None,
    last_frame: str | None = None,
    reference_images: Sequence[str] | None = None,
    reference_videos: Sequence[str] | None = None,
    reference_audios: Sequence[str] | None = None,
    base_video: str | None = None,
    max_prompt_chars: int = 7_000,
) -> tuple[list[dict[str, Any]], str]:
    """Validate and build the Video V2 content array, returning (content, mode)."""
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    if len(prompt) > max_prompt_chars:
        raise ValueError(
            f"prompt length ({len(prompt)}) exceeds {max_prompt_chars} characters."
        )

    ref_imgs = list(reference_images or ())
    ref_vids = list(reference_videos or ())
    ref_auds = list(reference_audios or ())
    has_frames = bool(first_frame or last_frame)
    has_refs = bool(ref_imgs or ref_vids or ref_auds)

    if has_frames and has_refs:
        raise ValueError(
            "first_frame/last_frame cannot be combined with reference_images/reference_videos/reference_audios."
        )
    if len(ref_imgs) > 9:
        raise ValueError(
            f"reference_images allows at most 9 items (got {len(ref_imgs)})."
        )
    if len(ref_vids) > 3:
        raise ValueError(
            f"reference_videos allows at most 3 items (got {len(ref_vids)})."
        )
    if len(ref_auds) > 3:
        raise ValueError(
            f"reference_audios allows at most 3 items (got {len(ref_auds)})."
        )

    total_media = (
        int(bool(first_frame))
        + int(bool(last_frame))
        + len(ref_imgs)
        + len(ref_vids)
        + len(ref_auds)
        + int(bool(base_video))
    )
    if total_media > 12:
        raise ValueError(f"Total media items ({total_media}) exceeds maximum of 12.")

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if first_frame:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": first_frame},
                "role": "first_frame",
            }
        )
    if last_frame:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": last_frame},
                "role": "last_frame",
            }
        )
    for url in ref_imgs:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": url},
                "role": "reference_image",
            }
        )
    for url in ref_vids:
        content.append(
            {
                "type": "video_url",
                "video_url": {"url": url},
                "role": "reference_video",
            }
        )
    for url in ref_auds:
        content.append(
            {
                "type": "audio_url",
                "audio_url": {"url": url},
                "role": "reference_audio",
            }
        )
    if base_video:
        content.append(
            {
                "type": "video_url",
                "video_url": {"url": base_video},
                "role": "base_video",
            }
        )

    mode = "i2va" if has_frames else ("r2va" if has_refs else "t2va")
    return content, mode


def build_video_generation_payload(
    *,
    model: str,
    content: list[dict[str, Any]],
    mode: str,
    resolution: str,
    duration: int,
    ratio: str | None = None,
    generate_audio: bool = True,
    prompt_expansion_mode: str | None = None,
    aigc_watermark: bool = False,
    base_url: str = "https://api.minimax.cn",
) -> dict[str, Any]:
    """Validate and build a payload for POST /v2/video_generation."""
    if not model or not model.strip():
        raise ValueError("model must be a non-empty string.")
    if not isinstance(duration, int) or isinstance(duration, bool):
        raise ValueError(f"duration must be an integer (got {duration}).")
    if ratio is not None and ratio not in VIDEO_RATIOS:
        raise ValueError(
            f"Unsupported ratio '{ratio}'. Allowed: {', '.join(VIDEO_RATIOS)}."
        )
    if mode == "t2va" and (not ratio or ratio == "adaptive"):
        raise ValueError(
            "Text-to-video (t2va) requires an explicit ratio other than 'adaptive' (e.g. '16:9', '9:16', '1:1')."
        )
    if (
        prompt_expansion_mode is not None
        and prompt_expansion_mode not in PROMPT_EXPANSION_MODES
    ):
        raise ValueError(
            f"Invalid prompt_expansion_mode '{prompt_expansion_mode}'. "
            f"Allowed: {', '.join(PROMPT_EXPANSION_MODES)}."
        )

    # Apply the capability matrix: China endpoint enforces exact China specs;
    # international endpoint additionally permits MiniMax-H3 at 480P and newer international models,
    # while still enforcing documented restrictions on known models.
    spec = CHINA_VIDEO_MODELS.get(model)
    if is_china_endpoint(base_url):
        if spec is None:
            raise ValueError(
                f"Unsupported video model '{model}' on China endpoint. "
                f"Allowed: {', '.join(CHINA_VIDEO_MODELS)}."
            )
        allowed_res = spec["resolutions"]
    else:
        allowed_res = (
            ("480P", "768P", "2K")
            if model == "MiniMax-H3"
            else (spec["resolutions"] if spec is not None else ("480P", "768P", "2K"))
        )

    if resolution not in allowed_res:
        raise ValueError(
            f"Model '{model}' does not support resolution '{resolution}'. "
            f"Allowed: {', '.join(allowed_res)}."
        )
    min_dur = spec["min_duration"] if spec is not None else 4
    max_dur = spec["max_duration"] if spec is not None else 15
    if not (min_dur <= duration <= max_dur):
        raise ValueError(
            f"Model '{model}' requires integer duration in [{min_dur}, {max_dur}] (got {duration})."
        )
    if (
        spec is not None
        and mode == "r2va"
        and not spec["allow_r2va_adaptive"]
        and (not ratio or ratio == "adaptive")
    ):
        raise ValueError(
            f"Model '{model}' does not support ratio='adaptive' in reference mode (r2va); specify an explicit ratio."
        )
    if (
        spec is not None
        and prompt_expansion_mode is not None
        and not spec["supports_extra"]
    ):
        raise ValueError(
            f"prompt_expansion_mode is only supported by 'MiniMax-H3-Max' (got '{model}')."
        )

    payload: dict[str, Any] = {
        "model": model,
        "content": content,
        "resolution": resolution,
        "duration": duration,
        "generate_audio": generate_audio,
        "aigc_watermark": aigc_watermark,
    }
    if ratio is not None:
        payload["ratio"] = ratio
    if prompt_expansion_mode is not None:
        payload["extra"] = {"prompt_expansion_mode": prompt_expansion_mode}
    return payload


def build_context_ir_payload(
    *,
    content: list[dict[str, Any]],
    mode: str,
    duration: int,
    ratio: str | None = None,
) -> dict[str, Any]:
    """Validate and build a payload for POST /v2/h3_context_ir."""
    if (
        not isinstance(duration, int)
        or isinstance(duration, bool)
        or not (4 <= duration <= 15)
    ):
        raise ValueError(f"duration must be an integer in [4, 15] (got {duration}).")
    if ratio is not None and ratio not in VIDEO_RATIOS:
        raise ValueError(
            f"Unsupported ratio '{ratio}'. Allowed: {', '.join(VIDEO_RATIOS)}."
        )
    if mode == "t2va" and (not ratio or ratio == "adaptive"):
        raise ValueError(
            "H3-Context-IR in text-only mode (t2va) requires an explicit ratio other than 'adaptive'."
        )
    payload: dict[str, Any] = {
        "model": "MiniMax-H3",
        "content": content,
        "duration": duration,
    }
    if ratio is not None:
        payload["ratio"] = ratio
    return payload


def build_regeneration_payload(
    *,
    source_task_id: str | None = None,
    content: list[dict[str, Any]] | None = None,
    generate_audio: bool | None = None,
    aigc_watermark: bool = False,
) -> dict[str, Any]:
    """Validate and build a payload for POST /v2/video_regeneration."""
    if bool(source_task_id) == bool(content):
        raise ValueError(
            "Provide exactly one of source_task_id OR base_video (+ prompt/original inputs), not both or neither."
        )
    payload: dict[str, Any] = {
        "model": "MiniMax-H3",
        "resolution": "2K",
        "aigc_watermark": aigc_watermark,
    }
    if source_task_id:
        payload["source_task_id"] = validate_task_id(source_task_id)
    else:
        payload["content"] = content
    if generate_audio is not None:
        payload["generate_audio"] = generate_audio
    return payload


def _umo_bucket(umo: str) -> str:
    return hashlib.sha256((umo or "default").encode("utf-8")).hexdigest()[:16]


class MediaInputResolver:
    """Resolve URLs, authorized local paths, and chat attachments into MiniMax-ready refs."""

    def __init__(self, temp_dir: Path | None = None) -> None:
        self.temp_dir = (
            temp_dir or (Path(get_astrbot_temp_path()) / "minimax_media")
        ).resolve(strict=False)
        self._recent_media: dict[str, dict[str, list[str]]] = {}

    def _umo_temp_dir(self, umo: str) -> Path:
        bucket = self.temp_dir / _umo_bucket(umo)
        if bucket.is_symlink():
            raise ValueError("Refusing to use symlinked session media cache directory.")
        return bucket

    def _cleanup_expired_temp_files(self, directory: Path) -> None:
        if directory.is_symlink() or not directory.is_dir():
            return
        cutoff = time.time() - _TEMP_TTL_SECONDS
        for entry in directory.iterdir():
            try:
                if (
                    entry.is_file()
                    and not entry.is_symlink()
                    and entry.stat().st_mtime < cutoff
                ):
                    entry.unlink(missing_ok=True)
            except OSError:
                pass

    def _persist_copy(self, src_path: str, kind: str, umo: str) -> str:
        target_dir = self._umo_temp_dir(umo)
        target_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_expired_temp_files(target_dir)
        src = Path(src_path)
        suffix = src.suffix.lower()
        if suffix not in _KIND_EXTS[kind]:
            suffix = {"image": ".jpg", "video": ".mp4", "audio": ".mp3"}[kind]
        dst = target_dir / f"{kind}_{uuid.uuid4().hex[:10]}{suffix}"
        # Use copyfile (not copy2) so the cached copy gets a fresh mtime for the 24h TTL.
        shutil.copyfile(src, dst)
        return str(dst)

    async def _allowed_local_roots(
        self, context: ContextWrapper[AstrAgentContext] | None, umo: str
    ) -> tuple[list[Path], bool, Path | None]:
        """Return (allowed_roots, allow_any_host_file, workspace_dir) for caller authorization."""
        umo_dir = self._umo_temp_dir(umo)
        roots: list[Path] = [umo_dir]
        ws_dir: Path | None = None

        if context is not None and is_local_runtime(context):
            policy = get_local_permission_policy(context)
            if policy.filesystem_scope == "host":
                return roots, True, None
            if policy.filesystem_scope != "none":
                ws_dir = (await workspace_root_for_context(context)).resolve(
                    strict=False
                )
                roots.append(ws_dir)
        return roots, False, ws_dir

    async def _read_and_encode_local_path(
        self,
        path_str: str,
        kind: str,
        *,
        umo: str,
        context: ContextWrapper[AstrAgentContext] | None,
        budget: list[int],
        max_bytes: int | None = None,
    ) -> tuple[str, str]:
        """Authorize, open race-safely via fd, size-check, and base64-encode a local media file."""
        roots, allow_host, ws_dir = await self._allowed_local_roots(context, umo)
        raw = Path(path_str).expanduser()
        if not raw.is_absolute() and ws_dir is not None:
            raw = ws_dir / raw
        try:
            resolved = raw.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Local {kind} file not found: {path_str}") from exc
        if not resolved.is_file():
            raise ValueError(f"Local {kind} path is not a file: {path_str}")

        limit = max_bytes if max_bytes is not None else _MAX_SINGLE_FILE_BYTES[kind]
        if allow_host:
            file_obj = resolved.open("rb")
        else:
            try:
                fd = open_file_in_allowed_roots(
                    str(resolved), tuple(roots), access="read"
                )
            except (PermissionError, OSError) as exc:
                raise ValueError(
                    f"Access denied for local {kind} path '{path_str}'. "
                    "Pass 'current_message', a public URL, or a file inside your authorized session directory."
                ) from exc
            file_obj = os.fdopen(fd, "rb")

        with file_obj as fh:
            mime = _KIND_EXTS[kind].get(resolved.suffix.lower())
            if mime is None:
                allowed_exts = ", ".join(sorted(_KIND_EXTS[kind]))
                raise ValueError(
                    f"Unsupported {kind} file type for '{resolved.name}'. Allowed extensions: {allowed_exts}."
                )
            size = os.fstat(fh.fileno()).st_size
            if size > limit:
                raise ValueError(
                    f"Local {kind} file '{resolved.name}' ({size / (1024 * 1024):.1f} MiB) "
                    f"exceeds MiniMax single-file limit ({limit // (1024 * 1024)} MiB)."
                )
            encoded_len = ((size + 2) // 3) * 4 + len(f"data:{mime};base64,")
            if budget[0] + encoded_len > _MAX_TOTAL_ENCODED_BYTES:
                raise ValueError(
                    "Total encoded media size exceeds MiniMax's 64 MiB request body limit. "
                    "Use public URLs or mm_file://{file_id} for large/multiple files."
                )
            raw_bytes = fh.read(limit + 1)
            if len(raw_bytes) > limit:
                raise ValueError(
                    f"Local {kind} file '{resolved.name}' exceeds MiniMax single-file limit."
                )
            budget[0] += encoded_len
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:{mime};base64,{b64}", str(resolved)

    async def _extract_from_chain(
        self, chain: Sequence[Any], kind: str, umo: str
    ) -> list[str]:
        found: list[str] = []
        for comp in chain:
            if isinstance(comp, Comp.Reply) and getattr(comp, "chain", None):
                found.extend(await self._extract_from_chain(comp.chain, kind, umo))
                continue
            if kind == "image" and isinstance(comp, Comp.Image):
                path = await comp.convert_to_file_path()
                found.append(self._persist_copy(path, "image", umo))
            elif kind == "video" and isinstance(comp, Comp.Video):
                path = await comp.convert_to_file_path()
                found.append(self._persist_copy(path, "video", umo))
            elif kind == "audio" and isinstance(comp, Comp.Record):
                path = await comp.convert_to_file_path()
                found.append(self._persist_copy(path, "audio", umo))
            elif isinstance(comp, Comp.File):
                # Screen filename/file hint BEFORE downloading via get_file().
                name_hint = str(
                    getattr(comp, "name", "") or getattr(comp, "file", "") or ""
                )
                if Path(name_hint).suffix.lower() not in _KIND_EXTS[kind]:
                    continue
                get_file = getattr(comp, "get_file", None)
                if callable(get_file):
                    local = await get_file()
                    if local and Path(local).suffix.lower() in _KIND_EXTS[kind]:
                        found.append(self._persist_copy(local, kind, umo))
        return found

    async def extract_current_message_media(self, event: Any, kind: str) -> list[str]:
        """Extract media of ``kind`` from current/replied message, falling back to latest session batch."""
        umo = getattr(event, "unified_msg_origin", "")
        msg_obj = getattr(event, "message_obj", None)
        chain = getattr(msg_obj, "message", None) or []
        paths = await self._extract_from_chain(chain, kind, umo)
        if paths:
            if umo:
                self._recent_media.setdefault(umo, {})[kind] = paths[-16:]
            return paths
        cached = [
            p
            for p in self._recent_media.get(umo, {}).get(kind, [])
            if Path(p).is_file()
        ]
        if cached:
            return cached
        raise ValueError(
            f"No {kind} attachments found in the current message, replied message, or recent session media."
        )

    async def resolve_many(
        self,
        refs: Sequence[str] | None,
        kind: str,
        event: Any,
        *,
        context: ContextWrapper[AstrAgentContext] | None = None,
        budget: list[int] | None = None,
        max_bytes: int | None = None,
    ) -> tuple[list[str], list[str]]:
        """Resolve media refs into (api_urls, reusable_handles) enforcing path policy and total byte budget."""
        if not refs:
            return [], []
        umo = getattr(event, "unified_msg_origin", "")
        active_budget = budget if budget is not None else [0]
        api_urls: list[str] = []
        reusable: list[str] = []
        for raw in refs:
            ref = raw.strip()
            if not ref:
                continue
            if ref == "current_message":
                paths = await self.extract_current_message_media(event, kind)
                for p in paths:
                    data_uri, resolved_str = await self._read_and_encode_local_path(
                        p,
                        kind,
                        umo=umo,
                        context=context,
                        budget=active_budget,
                        max_bytes=max_bytes,
                    )
                    api_urls.append(data_uri)
                    reusable.append(resolved_str)
            elif ref.startswith(("http://", "https://")):
                api_urls.append(ref)
                reusable.append(ref)
            elif ref.startswith("mm_file://"):
                if context is not None and not get_agent_permissions(context).is_admin:
                    raise ValueError(
                        "Permission denied: mm_file:// account file references require admin privileges."
                    )
                api_urls.append(ref)
                reusable.append(ref)
            elif ref.startswith("data:"):
                if active_budget[0] + len(ref) > _MAX_TOTAL_ENCODED_BYTES:
                    raise ValueError(
                        "Total data URI payload exceeds MiniMax's 64 MiB request body limit."
                    )
                active_budget[0] += len(ref)
                api_urls.append(ref)
            else:
                data_uri, resolved_str = await self._read_and_encode_local_path(
                    ref,
                    kind,
                    umo=umo,
                    context=context,
                    budget=active_budget,
                    max_bytes=max_bytes,
                )
                api_urls.append(data_uri)
                reusable.append(resolved_str)
        return api_urls, reusable

    async def resolve_one(
        self,
        ref: str | None,
        kind: str,
        event: Any,
        *,
        context: ContextWrapper[AstrAgentContext] | None = None,
        budget: list[int] | None = None,
        max_bytes: int | None = None,
    ) -> tuple[str | None, str | None]:
        """Resolve a single optional media ref (selects latest item before encoding if current_message)."""
        if not ref or not ref.strip():
            return None, None
        cleaned = ref.strip()
        if cleaned == "current_message":
            paths = await self.extract_current_message_media(event, kind)
            cleaned = paths[-1]
        urls, reusable = await self.resolve_many(
            [cleaned], kind, event, context=context, budget=budget, max_bytes=max_bytes
        )
        if not urls:
            return None, None
        return urls[-1], (reusable[-1] if reusable else None)


def _extract_error(status: int, body_text: str) -> MiniMaxAPIError:
    try:
        data = json.loads(body_text)
    except ValueError:
        return MiniMaxAPIError(body_text[:500] or f"HTTP {status}", status=status)
    if isinstance(data, dict):
        items = data.get("data") if isinstance(data.get("data"), list) else None
        err = data.get("error")
        if isinstance(err, dict):
            return MiniMaxAPIError(
                str(err.get("message") or body_text[:500]),
                status=status,
                error_type=err.get("type"),
                request_id=data.get("request_id"),
                data=items,
            )
        if data.get("message"):
            return MiniMaxAPIError(
                str(data["message"]),
                status=status,
                request_id=data.get("request_id"),
                data=items,
            )
    return MiniMaxAPIError(body_text[:500] or f"HTTP {status}", status=status)


class MiniMaxClient:
    """Thin aiohttp client for MiniMax H3 Image & Video V2 APIs (no automatic POST retries)."""

    def __init__(self, api_key: str, base_url: str = "https://api.minimax.cn") -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self._session: aiohttp.ClientSession | None = None

    def _require_key(self) -> str:
        key = self.api_key or os.environ.get("MINIMAX_API_KEY", "").strip()
        if not key:
            raise ValueError(
                "MiniMax API Key is not configured. Set `api_key` in plugin config "
                "(WebUI -> Plugins -> astrbot_plugin_minimax_media) or MINIMAX_API_KEY env var."
            )
        return key

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_key()}",
            "Content-Type": "application/json",
        }

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        params: Sequence[tuple[str, str]] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        client_timeout = aiohttp.ClientTimeout(total=timeout)
        async with self._get_session().request(
            method,
            url,
            json=payload,
            params=params,
            headers=self._headers(),
            timeout=client_timeout,
        ) as resp:
            text = await resp.text()
            if resp.status >= 400:
                raise _extract_error(resp.status, text)
            try:
                data = json.loads(text)
            except ValueError as exc:
                raise MiniMaxAPIError(
                    f"Non-JSON response from {path}: {text[:300]}", status=resp.status
                ) from exc
            return data

    async def generate_image(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request_json(
            "POST", "/v1/images/generations", payload=payload, timeout=610.0
        )

    async def edit_image(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request_json(
            "POST", "/v1/images/edits", payload=payload, timeout=610.0
        )

    async def create_video_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request_json("POST", "/v2/video_generation", payload=payload)

    async def create_context_ir_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request_json("POST", "/v2/h3_context_ir", payload=payload)

    async def create_regeneration_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request_json(
            "POST", "/v2/video_regeneration", payload=payload
        )

    async def query_video_task(self, task_id: str) -> dict[str, Any]:
        tid = validate_task_id(task_id)
        data = await self._request_json("GET", f"/v2/query/video_generation/{tid}")
        return data.get("task", data)

    async def list_video_tasks(
        self,
        *,
        page_num: int = 1,
        page_size: int = 20,
        status: str | None = None,
        task_ids: Sequence[str] | None = None,
        model: str | None = None,
        task_type: str | None = None,
    ) -> dict[str, Any]:
        params: list[tuple[str, str]] = [
            ("page_num", str(page_num)),
            ("page_size", str(page_size)),
        ]
        if status:
            params.append(("filter.status", status))
        for tid in task_ids or ():
            params.append(("filter.task_ids", validate_task_id(tid)))
        if model:
            params.append(("filter.model", model))
        if task_type:
            params.append(("filter.task_type", task_type))
        return await self._request_json(
            "GET", "/v2/query/video_generation", params=params
        )

    async def delete_video_task(self, task_id: str) -> dict[str, Any]:
        tid = validate_task_id(task_id)
        return await self._request_json("DELETE", f"/v2/video_generation/{tid}")

    async def download_image(
        self, url: str, timeout: float = 60.0
    ) -> tuple[bytes, str]:
        """Download a generated image URL (bounded to 25 MiB) for multimodal ImageContent inspection."""
        async with self._get_session().get(
            url, timeout=aiohttp.ClientTimeout(total=timeout)
        ) as resp:
            if resp.status >= 400:
                raise MiniMaxAPIError(
                    f"Failed to download generated image: HTTP {resp.status}",
                    status=resp.status,
                )
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.content.iter_chunked(64 * 1024):
                total += len(chunk)
                if total > _MAX_PREVIEW_DOWNLOAD_BYTES:
                    raise MiniMaxAPIError(
                        f"Generated image exceeds preview download limit ({_MAX_PREVIEW_DOWNLOAD_BYTES // (1024 * 1024)} MiB)."
                    )
                chunks.append(chunk)
            mime = (resp.content_type or "image/jpeg").split(";")[0].strip().lower()
            if not mime.startswith("image/"):
                mime = "image/jpeg"
            if mime == "image/jpg":
                mime = "image/jpeg"
            return b"".join(chunks), mime
