"""vLLM plugin: serve Ergo with a LoRA adapter trained by train.py.

vLLM's Ergo model has no LoRA support, so the adapter is folded into the
attention weights while the checkpoint loads: W += (alpha / rank) * B @ A,
rounded back to BF16. Nothing is written to disk.

serve_lora.sh turns it on with
    PYTHONPATH=<this folder>     vLLM then finds the entry point declared in
                                 ergo_lora_plugin-0.1.dist-info and calls
                                 `register()` in each of its processes
    ERGO_LORA_ADAPTER=<folder holding adapter.safetensors and adapter_config.json>
"""

import importlib.abc
import importlib.util
import json
import logging
import os
import sys

MODEL_MODULE = "vllm.models.ergo.model"
logger = logging.getLogger("vllm.ergo_lora_plugin")


def merge_into(weights, adapter_dir):
    """The checkpoint's `(name, tensor)` pairs, with the adapter added."""
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        config = json.load(f)
    scaling = config["alpha"] / config["rank"]
    adapter = load_file(os.path.join(adapter_dir, "adapter.safetensors"))
    pending = {key.removesuffix(".A") for key in adapter if key.endswith(".A")}
    merged = 0
    for name, weight in weights:
        key = name.removesuffix(".weight")
        if key in pending:
            delta = adapter[key + ".B"].float() @ adapter[key + ".A"].float() * scaling
            weight = (weight.float() + delta.to(weight.device)).to(weight.dtype)
            pending.remove(key)
            merged += 1
        yield name, weight
    if pending:
        # Never serve the plain base model under an adapter's name.
        raise RuntimeError(f"LoRA adapter {adapter_dir}: the checkpoint has no weight for {sorted(pending)}")
    logger.info("Merged LoRA adapter %s into %d Ergo weights (scaling %g)", adapter_dir, merged, scaling)


def _patch(module):
    cls = module.ErgoForCausalLM
    original = cls.load_weights
    if getattr(original, "merges_lora", False):
        return

    def load_weights(self, weights):
        return original(self, merge_into(weights, os.environ["ERGO_LORA_ADAPTER"]))

    load_weights.merges_lora = True
    cls.load_weights = load_weights


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Patches the Ergo model right after vLLM imports it, so the plugin itself
    imports nothing heavy in the processes that never load the model."""

    def find_spec(self, fullname, path, target=None):
        if fullname != MODEL_MODULE:
            return None
        sys.meta_path.remove(self)  # the real finders resolve the module
        spec = importlib.util.find_spec(fullname)
        if spec is not None and spec.loader is not None:
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                _patch(module)

            spec.loader.exec_module = exec_and_patch
        return spec


def register():
    """Entry point of the `vllm.general_plugins` group."""
    if not os.environ.get("ERGO_LORA_ADAPTER"):
        return
    if MODEL_MODULE in sys.modules:
        _patch(sys.modules[MODEL_MODULE])
    elif not any(isinstance(finder, _PatchOnImport) for finder in sys.meta_path):
        sys.meta_path.insert(0, _PatchOnImport())
