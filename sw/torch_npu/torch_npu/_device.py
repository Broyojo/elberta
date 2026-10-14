"""`torch.npu` device module (registered with torch._register_device_module)."""
import contextlib

import torch

_initialized = True


def is_available() -> bool:
    return True


def device_count() -> int:
    return 1


def current_device() -> int:
    return 0


def set_device(device) -> None:
    idx = device.index if isinstance(device, torch.device) else device
    if idx not in (None, 0, -1):
        raise RuntimeError("npu: only device npu:0 exists")


def is_initialized() -> bool:
    return _initialized


def _is_in_bad_fork() -> bool:
    return False


def _lazy_init() -> None:
    pass


def synchronize(device=None) -> None:
    """Every NPU kernel ends with npu.fence, so there is never outstanding work."""


def get_device_name(device=None) -> str:
    from . import _C
    return "edge-llm-npu (host emulation)" if _C._is_emulated() else "edge-llm-npu"


def get_device_capability(device=None):
    return (1, 0)


def get_amp_supported_dtype():
    return [torch.float16, torch.bfloat16]


# random numbers come from the CPU generator (random ops run in the CPU fallback)
# (torch.manual_seed calls manual_seed_all of the custom device module, so these
# must seed the CPU generator directly instead of calling torch.manual_seed)
def manual_seed(seed: int) -> None:
    torch.default_generator.manual_seed(int(seed))


def manual_seed_all(seed: int) -> None:
    torch.default_generator.manual_seed(int(seed))


def seed() -> None:
    torch.default_generator.seed()


def seed_all() -> None:
    torch.default_generator.seed()


def initial_seed() -> int:
    return torch.initial_seed()


def get_rng_state(device="npu"):
    return torch.get_rng_state()


def set_rng_state(new_state, device="npu") -> None:
    torch.set_rng_state(new_state)


def get_rng_state_all():
    return [torch.get_rng_state()]


def set_rng_state_all(states) -> None:
    torch.set_rng_state(states[0])


# memory: npu tensors live in ordinary (shared) host memory
def empty_cache() -> None:
    pass


def memory_allocated(device=None) -> int:
    return 0


def max_memory_allocated(device=None) -> int:
    return 0


def reset_peak_memory_stats(device=None) -> None:
    pass


class device(contextlib.ContextDecorator):
    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def current_stream(device=None):
    return torch.Stream(device="npu")


def default_stream(device=None):
    return torch.Stream(device="npu")
