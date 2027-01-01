import ctypes
import os
import sys


def _prepend_if_dir(path):
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)


def _preload_torch_shared_libs():
    try:
        import torch
    except Exception:
        return

    torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    if not os.path.isdir(torch_lib_dir):
        return

    for lib_name in (
        "libc10.so",
        "libtorch.so",
        "libtorch_cpu.so",
        "libtorch_cuda.so",
        "libtorch_python.so",
    ):
        lib_path = os.path.join(torch_lib_dir, lib_name)
        if not os.path.exists(lib_path):
            continue
        try:
            ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_LIBS_DIR = os.path.join(_PKG_DIR, "libs")

for _rel_path in (
    "YARR",
    "PyRep",
    "peract_colab",
):
    _prepend_if_dir(os.path.join(_LIBS_DIR, _rel_path))

_point_renderer_override = os.environ.get("BRIDGEVLA_POINT_RENDERER_SRC", "").strip()
_skip_bundled_point_renderer = os.environ.get(
    "BRIDGEVLA_SKIP_BUNDLED_POINT_RENDERER", "0"
).strip().lower() in {"1", "true", "yes", "on"}

if _point_renderer_override:
    _prepend_if_dir(_point_renderer_override)
elif not _skip_bundled_point_renderer:
    _prepend_if_dir(os.path.join(_LIBS_DIR, "point-renderer"))

_preload_torch_shared_libs()
