# astrbot_plugin_minimax_media

Agent-driven AstrBot plugin for **MiniMax H3 Image** (`/v1/images/generations`, `/v1/images/edits`) and **MiniMax Hailuo-03 / Video V2** (`/v2/video_generation`, `/v2/h3_context_ir`, `/v2/video_regeneration`, query/list/delete), shipped with a bundled companion skill (`skills/minimax-media/SKILL.md`).

## Features

- **100% Agent-controlled workflow**: Exposes 6 JSON-Schema `FunctionTool`s with zero slash commands and zero auto-sending to users. The agent inspects outputs and decides when to deliver via `send_message_to_user` or chain into the next step.
- **Multimodal visual review**: Generated and edited images are returned as `CallToolResult` with both structured JSON (`url`, `size`, `revised_prompt`, `usage`) and `ImageContent`, so multimodal agents automatically inspect results before sending or feeding them into video generation.
- **Smart sync/async workflow**:
  - **Images (`background=false` default)** return JSON metadata + `ImageContent` directly in the same turn (~5–15s) for single-turn visual review and delivery, with optional `background=true` for parallel multi-job fan-out.
  - **Videos / Context-IR / 2K Regeneration** validate and submit in <0.5s, returning the real MiniMax `task_id` immediately; default `auto_wake=true` wakes the main agent on completion, while `auto_wake=false` + `minimax_tasks(action="wait", ids=[...], mode="all" | "any")` merges multi-task fan-out into a single wakeup.
  - Supports mid-flight `query`, `list`, and `cancel` (`DELETE /v2/video_generation/{task_id}` for video or task cancellation for image jobs), plus `/stop` cancellation via `active_event_registry`.
- **Seamless chat media extraction**: Pass `"current_message"` for image/video/audio inputs to automatically extract attachments from the current message, replied message, or recent media cache in the same session across wakeup turns.
- **Bundled skill**: Includes `skills/minimax-media/SKILL.md` with model selection matrices, H3 prompt craft, Full 2K-Workflow, and async orchestration playbooks.

## Tools

1. `minimax_generate_image` — Text-to-image (`POST /v1/images/generations`)
2. `minimax_edit_image` — Multi-image editing (`POST /v1/images/edits`, 1–16 images)
3. `minimax_generate_video` — Video generation (`POST /v2/video_generation`, t2va / i2va / r2va)
4. `minimax_video_context_ir` — Multimodal structured prompt expansion (`POST /v2/h3_context_ir`)
5. `minimax_regenerate_video` — 768P → 2K video regeneration (`POST /v2/video_regeneration`)
6. `minimax_tasks` — Unified queue management (`wait` / `query` / `list` / `cancel`)
