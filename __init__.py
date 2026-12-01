"""ComfyUI-UnlimitedSVG: native ComfyUI implementation of Baidu Unlimited-SVG.

Zero-dependency image-to-SVG vectorization built directly on ComfyUI's native CLIP/TextEncoder
stack, ModelPatcher memory management, comfy.ops / MoEExperts banks, and native SVG type.
"""

from comfy_api.latest import ComfyExtension
from typing_extensions import override

from .unlimited_svg.integration import register
from .unlimited_svg.nodes import NODES

register()

WEB_DIRECTORY = "./web"  # live SVG preview on the nodes while generating


class UnlimitedSVGExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return list(NODES)


async def comfy_entrypoint() -> UnlimitedSVGExtension:
    return UnlimitedSVGExtension()


__all__ = ["UnlimitedSVGExtension", "comfy_entrypoint", "WEB_DIRECTORY"]
