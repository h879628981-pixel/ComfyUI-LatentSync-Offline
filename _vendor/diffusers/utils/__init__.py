from collections import OrderedDict
from dataclasses import fields
import logging as _logging
import warnings


class logging:
    get_logger = staticmethod(_logging.getLogger)


def deprecate(name, version, message, **kwargs):
    warnings.warn(message, FutureWarning, stacklevel=2)


class BaseOutput(OrderedDict):
    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if value is not None:
                self[item.name] = value

    def to_tuple(self):
        return tuple(self.values())

    def __getitem__(self, key):
        return super().__getitem__(key) if isinstance(key, str) else self.to_tuple()[key]
