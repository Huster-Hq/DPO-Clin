"""Model adapters and joint M²DPO training for DPO-Clin."""

from importlib import import_module

DEFAULT_ADAPTER = "dpo_clin.training.r2gengpt:R2GenGPTAdapter"


def adapter_factory(path: str):
    module, sep, name = path.partition(":")
    if not sep or not module or not name:
        raise ValueError("adapter must have the form package.module:factory.")
    return getattr(import_module(module), name)
