"""Local configuration subset. No remote identifiers, custom code, cache or Hub."""
import functools
import inspect
from collections import OrderedDict


class FrozenDict(OrderedDict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class ConfigMixin:
    @property
    def config(self):
        return self._internal_dict

    def register_to_config(self, **values):
        self._internal_dict = FrozenDict({**getattr(self, "_internal_dict", {}), **values})

    @classmethod
    def from_config(cls, config, **kwargs):
        if not isinstance(config, dict):
            raise TypeError("Expected a local configuration dictionary")
        return cls(**{**{k: v for k, v in config.items() if not k.startswith("_")}, **kwargs})


def register_to_config(init):
    sig = inspect.signature(init)

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        call = sig.bind(self, *args, **kwargs)
        call.apply_defaults()
        self.register_to_config(**{k: v for k, v in call.arguments.items() if k != "self"})
        return init(self, *args, **kwargs)
    return wrapper
