"""Only the in-memory component registry and progress API used by LatentSync."""
from tqdm.auto import tqdm


class DiffusionPipeline:
    def register_modules(self, **modules):
        for name, component in modules.items():
            setattr(self, name, component)

    @property
    def device(self):
        return next(self.unet.parameters()).device

    def progress_bar(self, iterable=None, total=None):
        return tqdm(iterable, total=total, **getattr(self, "_progress_bar_config", {}))
