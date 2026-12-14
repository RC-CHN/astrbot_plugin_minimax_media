"""AstrBot plugin entry point for MiniMax H3 Image & Video V2."""

from __future__ import annotations

from astrbot.api import AstrBotConfig, logger
from astrbot.api.star import Context, Star

from .client import MediaInputResolver, MiniMaxClient
from .jobs import MediaJobManager
from .tools import (
    MinimaxEditImageTool,
    MinimaxGenerateImageTool,
    MinimaxGenerateVideoTool,
    MinimaxRegenerateVideoTool,
    MinimaxTasksTool,
    MinimaxVideoContextIRTool,
)


class MinimaxMediaPlugin(Star):
    """Register MiniMax H3 image and Video V2 FunctionTools for Agent orchestration."""

    def __init__(self, context: Context, config: AstrBotConfig) -> None:
        super().__init__(context, config)
        self.client = MiniMaxClient(
            api_key=str(config.get("api_key", "")),
            base_url=str(config.get("base_url", "https://api.minimax.cn")),
        )
        self.resolver = MediaInputResolver()
        self.manager = MediaJobManager(
            client=self.client,
            resolver=self.resolver,
            default_image_model=str(
                config.get("default_image_model", "MiniMax-H3-Image")
            ),
            default_video_model=str(config.get("default_video_model", "MiniMax-H3")),
            default_aigc_watermark=bool(config.get("default_aigc_watermark", False)),
            video_poll_interval=int(config.get("video_poll_interval", 10)),
        )
        self.context.add_llm_tools(
            MinimaxGenerateImageTool(manager=self.manager),
            MinimaxEditImageTool(manager=self.manager),
            MinimaxGenerateVideoTool(manager=self.manager),
            MinimaxVideoContextIRTool(manager=self.manager),
            MinimaxRegenerateVideoTool(manager=self.manager),
            MinimaxTasksTool(manager=self.manager),
        )
        logger.info("astrbot_plugin_minimax_media: registered 6 MiniMax H3 tools.")

    async def terminate(self) -> None:
        """Cancel in-flight background jobs and close the HTTP session on unload."""
        await self.manager.shutdown()
