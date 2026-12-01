from pathlib import Path

import folder_paths
from comfy_api.latest import ComfyExtension


folder_paths.add_model_folder_path(
    "kandinsky_sr",
    str(Path(folder_paths.models_dir) / "kandinsky_sr"),
    is_default=True,
)

from .kandinsky6_vsr.register import register


register()

from .nodes import (
    ElementKandinskySRModelLoader,
    ElementKandinskySRUpscale,
    ElementKandinskyVSRModelLoader,
    ElementKandinskyVSRUpscale,
)


class ElementKandinskySRExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            ElementKandinskySRModelLoader,
            ElementKandinskySRUpscale,
            ElementKandinskyVSRModelLoader,
            ElementKandinskyVSRUpscale,
        ]


async def comfy_entrypoint():
    return ElementKandinskySRExtension()


__all__ = ["comfy_entrypoint", "ElementKandinskySRExtension"]
