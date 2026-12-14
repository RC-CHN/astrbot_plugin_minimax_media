---
name: minimax-media
description: Orchestrate MiniMax H3 image generation/editing and Hailuo-03 (Video V2) video generation, H3-Context-IR prompt enhancement, 2K regeneration, and async batch workflows using the minimax_* plugin tools. Use whenever the user asks to generate, edit, upscale, or animate images or videos with MiniMax.
---

# MiniMax H3 Media Workflow

Use the plugin's `minimax_*` tools directly — do **not** run curl/shell scripts or handle API keys manually. No tool auto-sends media to the user; **you** own quality review, multi-step chaining, and delivery via `send_message_to_user`.

## 1. Choose the Right Model

### Images (`minimax_generate_image`, `minimax_edit_image`)
- `MiniMax-H3-Image`: highest quality, best for typography, complex compositions, 2K/4K hero visuals, and multi-image editing.
- `MiniMax-H3-Image-Highspeed`: fast (~5–10s), best for quick drafts, iterations, or rapid keyframes.
- Sizing rules:
  - Prefer `size="auto"` + `aspect_ratio="16:9"` (or `"1:1"`, `"9:16"`, etc.) + `area="1K"|"2K"|"4K"`.
  - Never pass `aspect_ratio` or `area` together with explicit `size="WxH"`.
  - If `disable_prompt_enhanced=true` (text-to-image only), always set an explicit `size="WxH"` or `aspect_ratio="X:Y"`.

### Videos (`minimax_generate_video`)
China endpoint (`api.minimax.cn`) matrix (international `api.minimax.io` may expose additional models/480P tiers):
| Model | Resolutions | Duration | When to pick |
|---|---|---|---|
| `MiniMax-H3` | `768P`, `2K` (no 480P) | `4–15s` | Flagship quality, native 2K, or 768P→2K regeneration workflow |
| `MiniMax-H3-Highspeed` | `480P`, `768P` | `4–15s` | Fast turnaround with strong motion quality |
| `MiniMax-H3-Lite` | `480P`, `768P` | `4–15s` | Lowest cost / quick previews (note: r2va requires explicit `ratio`, not `adaptive`) |
| `MiniMax-H3-Max` | `480P`, `768P` | `5–15s` (no 4s) | Only model supporting `prompt_expansion_mode` (`disabled` / `balanced` / `quality`) |

Hard video constraints:
- **Text-to-video (`t2va`)**: `ratio` is required and cannot be `"adaptive"`.
- **Mutual exclusion**: `first_frame` / `last_frame` cannot be combined with `reference_images` / `reference_videos` / `reference_audios`.
- **Limits**: `reference_images <= 9`, `reference_videos <= 3` (2–15s each, total <=15s), `reference_audios <= 3` (2–15s each, total <=15s), total media <= 12.

## 2. Sync vs Async Workflow & Delivery Rules

- **Images (`minimax_generate_image`, `minimax_edit_image`) — synchronous by default (`background=false`)**:
  1. Call the tool directly; it returns JSON (`url`, `size`, `revised_prompt`) **plus visual `ImageContent` and cached local `path`** in the **same turn** (~5–15s).
  2. Visually inspect the returned `ImageContent` right away. Never run `curl` or shell commands to download/inspect generated images.
  3. If defective (wrong text, extra limbs, off-prompt), retry directly; once satisfied, deliver via `send_message_to_user(messages=[{"type": "image", "path": "<cached_path>"}])` or pass `url` into the next edit/video tool.
  4. Only set `background=true, auto_wake=false` when intentionally firing multiple separate image prompts in parallel before `minimax_tasks(action="wait", ids=[...], mode="all")`.

- **Videos, Context-IR, and 2K Regeneration — asynchronous**:
  1. Call `minimax_generate_video`, `minimax_video_context_ir`, or `minimax_regenerate_video` (returns real MiniMax `task_id` in <0.5s).
  2. **Do NOT call `minimax_tasks(action="query")` to poll in the same turn.** Briefly tell the user it is generating and **end your turn** — automatic wakeup (`auto_wake=true`) will notify you as soon as it finishes.
  3. On wakeup, deliver finished videos via `send_message_to_user(messages=[{"type": "video", "url": "<mp4_url>"}])` (or chain Context-IR `content.prompt` / 768P `task_id` into the next step).
  4. For multi-video fan-out: submit each task with `auto_wake=false`, call `minimax_tasks(action="wait", ids=[...], mode="all"|"any")` once, then **end your turn**.

- **Mid-flight control (only when user asks or a URL expires)**:
  - Check status or refresh expired video URL: `minimax_tasks(action="query", id=...)`.
  - List recent tasks: `minimax_tasks(action="list")`.
  - Cancel on user request: `minimax_tasks(action="cancel", id=...)`.

## 3. Handling Chat Attachments Across Turns

- Pass `"current_message"` for `images`, `first_frame`, `last_frame`, `reference_images`, `reference_videos`, or `reference_audios` to extract attachments from the user's current message, replied message, or recent session media cache.
- When chaining across wakeup turns (e.g. `minimax_video_context_ir` → `minimax_generate_video`), reuse the `resolved_inputs` local paths returned by the first tool call so references stay exact.

## 4. High-Quality Prompt & Creative Playbooks

- **Multi-image editing (`minimax_edit_image`)**: explicitly anchor inputs as `<Picture 1>`, `<Picture 2>`, etc., stating what to preserve and what to change (lighting, pose, background, text).
- **Camera & audio control in video**: include explicit shot/camera directives (e.g. `[Slow push in]`, `[Tracking shot]`, `[Handheld pan left]`), describe ambient sound/dialogue/music when `generate_audio=true`, or set `generate_audio=false` for silent B-roll.
- **Full 2K-Workflow (best quality for cinematic requests)**:
  1. Call `minimax_video_context_ir` with the user's idea + any visual/audio references → receive structured multi-shot `content.prompt`.
  2. Call `minimax_generate_video(model="MiniMax-H3", resolution="768P", prompt=<enhanced_prompt>, generate_audio=true, ...)` for faster draft verification.
  3. Once approved, call `minimax_regenerate_video(source_task_id=<768p_task_id>)` (or `base_video=<768p_url>` + the **exact** enhanced prompt and original media inputs) to produce the 2K master.
