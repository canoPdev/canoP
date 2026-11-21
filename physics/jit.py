# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Compilation of the kernels by pykokkos, made faster (OpenMP, Serial, Cuda).

pykokkos builds each kernel as a CMake project: configure, build, install. On a shared file system
(GPFS) most of this time is spent reading files, not compiling: measured on Ruche for one kernel,
configure 55 s, g++ 52 s for 10 s of CPU (about 700 headers of pybind11, Kokkos and the C++
library read one by one), install 34 s: 3 min per kernel, about 30 min for a model.

Here CMake configures once per compiler and options of pykokkos (the key of <cache>/jit/<key>/):
its compile and link lines are kept with a precompiled header of the headers that every kernel
includes first. Each kernel is then compiled by the compiler directly with this header (about
10 s). Any failure falls back to the CMake build of pykokkos; CANOP_PYKOKKOS_CMAKE=1 always uses
it. With Cuda (nvcc_wrapper) there is no precompiled header: the compiler is called directly,
without the configure and install of each kernel.

pykokkos reads the compute capability of the GPU with cupy (for nothing: it is not given to CMake);
here it is that of the Kokkos install (KOKKOS_ARCH_AMPERE80: 80), without cupy and without GPU, so
that the kernels can be compiled on a login node.

pykokkos also takes a kernel as compiled as soon as its directory exists: a run stopped while a
kernel was compiled left a directory without module, and the next runs failed to load it. Here a
kernel is compiled when its module exists, and the module is moved in place once complete.

The launch of a kernel is made cheaper too (Python time between the kernels, which matters on a
GPU where a step takes a few ms):
- pykokkos tries `import cupy` and `import torch` at each launch. Python does not keep a failed
  import: each one looked again in every directory of sys.path (a stat of each, about 0.3 ms on
  GPFS, 60 per step). They are marked absent once when they are not installed.
- the arguments of a launch are converted to views (numpy arrays, lists) after reading the
  signature of the kernel; with only views and numbers there is nothing to convert (the views of
  canoP are made with the type of the kernels by common.view, and the module of a kernel refuses
  a view of another type).
"""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOST_SPACES = ("OpenMP", "Serial", "Threads")  # compiled with a precompiled header
DIRECT_SPACES = HOST_SPACES + ("Cuda",)  # compiled without CMake for each kernel
HEADER = "kernels.hpp"  # the precompiled header: HEADER.gch next to it
NVIDIA_ARCHS = ("KEPLER", "MAXWELL", "PASCAL", "VOLTA", "TURING", "AMPERE", "ADA", "HOPPER", "BLACKWELL")

_original = {}


def install():
    """replace the compilation of pykokkos (once; nothing with the stand-ins of pykokkos used to scan
    the parameters)"""
    try:
        from pykokkos.core import cpp_setup
    except Exception:  # noqa: BLE001
        return
    cls = getattr(cpp_setup, "CppSetup", None)
    if not isinstance(cls, type) or _original:
        return
    _original["invoke_cmake"] = cls.invoke_cmake
    cls.invoke_cmake = _invoke_cmake
    cls.is_compiled = staticmethod(_is_compiled)
    cls.get_cuda_compute_capability = _compute_capability
    _faster_launch()


def _faster_launch():
    """the cost of a launch in Python (see the docstring of the module)"""
    import importlib.util

    for name in ("cupy", "torch"):
        if name not in sys.modules and importlib.util.find_spec(name) is None:
            sys.modules[name] = None  # import name: ImportError at once
    try:
        import numpy as np
        from pykokkos.interface import parallel_dispatch
    except Exception:  # noqa: BLE001
        return
    convert = parallel_dispatch.convert_arrays
    ready = (parallel_dispatch.ViewType, np.generic, int, float)

    def convert_arrays(kwargs, workunit, execution_space):
        if all(isinstance(v, ready) for v in kwargs.values()):
            return None
        return convert(kwargs, workunit, execution_space)

    parallel_dispatch.convert_arrays = convert_arrays


def _compute_capability(self, compiler):
    """CppSetup.get_cuda_compute_capability without cupy: the architecture of the Kokkos install
    (KokkosCore_config.h next to PK_KOKKOS_LIB_PATH), '' if unknown (not used by the build)"""
    if compiler != "nvcc":
        return ""
    lib = os.environ.get("PK_KOKKOS_LIB_PATH")
    header = Path(lib).parent / "include" / "KokkosCore_config.h" if lib else None
    if header is not None and header.is_file():
        m = re.search(r"^#define KOKKOS_ARCH_(?:%s)(\d+)\s*$" % "|".join(NVIDIA_ARCHS), header.read_text(), re.M)
        if m:
            return m.group(1)
    return ""


def _is_compiled(output_dir):
    """a kernel is compiled when its module (kernel<suffix>.so) exists"""
    directory = Path(output_dir)
    return directory.is_dir() and any(directory.glob("kernel*.so"))


def _log(message):
    print("pykokkos: " + message, flush=True)


@contextlib.contextmanager
def _file_lock(path):
    """exclusive lock of a file, shared by the processes (POSIX lock: shared by the nodes on GPFS)"""
    with open(path, "w") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)


def _arg(cmake_args, name):
    prefix = "-D%s=" % name
    return next((a[len(prefix):] for a in cmake_args if a.startswith(prefix)), None)


def _with_python(cmake_args):
    """the Python of this process for pybind11: pykokkos gives only Python3_EXECUTABLE, and the
    search of pybind11 (FindPythonInterp) prefers $CONDA_PREFIX, the base environment of conda when
    the environment of pykokkos is only in PATH (no conda activate)"""
    python = sys.executable
    if not python or not os.path.basename(python).startswith("python"):
        python = os.path.join(sys.prefix, "bin", "python3")
    return list(cmake_args) + ["-D%s=%s" % (name, python) for name in ("PYTHON_EXECUTABLE", "Python_EXECUTABLE")
                               if _arg(cmake_args, name) is None]


def _kernel_name(output_dir):
    """<model>/<kernel> from <cache>/sources/<model>/<kernel>_<hash>/..., else the directory"""
    parts = Path(output_dir).parts
    if "sources" in parts:
        i = len(parts) - 1 - parts[::-1].index("sources")
        if i + 2 < len(parts):
            return "%s/%s" % (parts[i + 1], re.sub(r"_[0-9a-f]{16}$", "", parts[i + 2]))
    return str(output_dir)


def _run(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        lines = (res.stderr or res.stdout).strip().splitlines()
        raise RuntimeError("%s failed: %s" % (os.path.basename(cmd[0]), " | ".join(lines[-3:])))
    return res


def _invoke_cmake(self, output_dir, cmake_args, module_name):
    """CppSetup.invoke_cmake: build the module of a kernel in output_dir"""
    output_dir = Path(output_dir)
    cmake_args = _with_python(cmake_args)
    name = _kernel_name(output_dir)
    start = time.time()
    if _arg(cmake_args, "PK_EXEC_SPACE") not in HOST_SPACES:
        _layout_right(output_dir)
    direct = (_arg(cmake_args, "PK_EXEC_SPACE") in DIRECT_SPACES
              and [p.name for p in output_dir.glob("*.cpp")] == ["bindings.cpp"]
              and not os.environ.get("CANOP_PYKOKKOS_CMAKE"))
    if direct:
        try:
            recipe, directory = _recipe(self, output_dir, cmake_args, module_name)
            _compile(self, output_dir, recipe, directory)
            _log("%s compiled in %.1f s" % (name, time.time() - start))
            return
        except Exception as err:  # noqa: BLE001 (the CMake build of pykokkos reports the errors)
            _log("%s: direct compilation failed (%s), build with CMake" % (name, err))
    _log("%s: compiling with CMake (a few minutes)" % name)
    _original["invoke_cmake"](self, output_dir, cmake_args, module_name)
    _log("%s compiled in %.0f s (CMake)" % (name, time.time() - start))


def _layout_right(output_dir):
    """the arrays of canoP are [octant][variable][cell] in C order (LayoutRight). pykokkos types the
    view parameters of the @pk.function with the layout of the execution space, LayoutLeft on a
    GPU, and has no annotation to change it (only the arguments of the kernels get the layout of
    the views passed): LayoutRight is written in the generated sources of a GPU kernel"""
    for path in (output_dir.parent / "functor.hpp", output_dir / "bindings.cpp"):
        if path.is_file():
            text = path.read_text()
            new = text.replace("typename ExecSpace::array_layout", "Kokkos::LayoutRight").replace(
                "pk_exec_space::array_layout", "Kokkos::LayoutRight")
            if new != text:
                path.write_text(new)


# -------------------------------------------------------------------------------------------------
# compile and link lines (CMake configure once), precompiled header
# -------------------------------------------------------------------------------------------------
def _key(self, cmake_args):
    """the compiler found now, the options of pykokkos and its CMakeLists.txt"""
    compiler = _arg(cmake_args, "CMAKE_CXX_COMPILER") or "c++"
    found = shutil.which(compiler)
    template = Path(self.cmake_template_path).read_bytes()
    text = json.dumps([sorted(cmake_args), os.path.realpath(found) if found else compiler,
                       hashlib.sha1(template).hexdigest(), sys.version])
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _recipe(self, output_dir, cmake_args, module_name):
    from pykokkos.core import module_setup
    directory = Path(module_setup.BASE_DIR) / "jit" / _key(self, cmake_args)
    path = directory / "recipe.json"
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        with _file_lock(str(directory) + ".lock"):
            if not path.is_file():
                start = time.time()
                _log("setting up the compilation of the kernels (CMake configure and precompiled "
                     "header, once for this compiler and Kokkos)")
                if os.environ.get("CANOP_SIGCHLD_UNBLOCKED"):
                    _log("SIGCHLD was blocked in this process and has been unblocked for CMake")
                recipe = _configure(output_dir, cmake_args, module_name)
                host = _arg(cmake_args, "PK_EXEC_SPACE") in HOST_SPACES
                recipe["pch"] = _precompiled_header(recipe, directory) if host else False
                tmp = directory / ("recipe.json.%d" % os.getpid())
                tmp.write_text(json.dumps(recipe, indent=1))
                os.replace(tmp, path)
                _log("compilation set up in %.0f s (precompiled header: %s)"
                     % (time.time() - start, "yes" if recipe["pch"] else "no"))
    return json.loads(path.read_text()), directory


def _read_variables(path):
    """KEY = value lines of a file written by CMake (flags.make)"""
    values = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def _configure(output_dir, cmake_args, module_name):
    """compile and link lines of the kernels from a CMake configure of this kernel"""
    build = output_dir / "build"
    _run(["cmake", "-B", str(build), "-S", str(output_dir)] + list(cmake_args))
    target = build / "CMakeFiles" / (module_name + ".dir")
    flags = _read_variables(target / "flags.make")
    link = shlex.split((target / "link.txt").read_text().strip().splitlines()[0])

    # the directory of the kernel (-I<output_dir>/..) is added per kernel
    kernel_dir = os.path.realpath(output_dir.parent)
    includes = [t for t in shlex.split(flags.get("CXX_INCLUDES", ""))
                if not (t.startswith("-I") and os.path.realpath(t[2:]) == kernel_dir)]

    # the headers included first by the kernel (#include <...> not of the kernel), in their order
    headers = []
    for line in (output_dir / "bindings.cpp").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        m = re.match(r"#\s*include\s*<([^>]+)>$", line)
        if not m or (output_dir / m.group(1)).exists() or (output_dir.parent / m.group(1)).exists():
            break
        headers.append(m.group(1))

    return {
        "compiler": link[0],
        "compile": shlex.split(flags.get("CXX_DEFINES", "")) + includes + shlex.split(flags.get("CXX_FLAGS", "")),
        "link": link,
        "object_index": next(i for i, t in enumerate(link) if t.endswith(".o")),
        "output_index": link.index("-o") + 1,
        "headers": headers,
    }


def _precompiled_header(recipe, directory):
    """HEADER.gch with the compile line of the kernels; False if it cannot be made"""
    if not recipe["headers"]:
        return False
    header = directory / HEADER
    header.write_text("".join("#include <%s>\n" % h for h in recipe["headers"]))
    tmp = directory / ("%s.gch.%d" % (HEADER, os.getpid()))
    try:
        _run([recipe["compiler"]] + recipe["compile"] + ["-x", "c++-header", str(header), "-o", str(tmp)])
    except RuntimeError as err:
        _log("no precompiled header (%s)" % err)
        return False
    os.replace(tmp, directory / (HEADER + ".gch"))
    return True


def _compile(self, output_dir, recipe, directory):
    """compile bindings.cpp of a kernel and link its module, moved in place once complete"""
    build = output_dir / "build"
    build.mkdir(exist_ok=True)
    obj = build / "bindings.o"
    cmd = [recipe["compiler"], "-I" + str(output_dir.parent)] + recipe["compile"]
    if recipe["pch"]:
        cmd += ["-Winvalid-pch", "-include", str(directory / HEADER)]
    res = _run(cmd + ["-o", str(obj), "-c", str(output_dir / "bindings.cpp")])
    if "gch" in res.stderr:  # precompiled header not used (-Winvalid-pch): slower, still correct
        _log("precompiled header not used: %s" % res.stderr.strip().splitlines()[0])
    module = build / self.module_file
    link = list(recipe["link"])
    link[recipe["object_index"]] = str(obj)
    link[recipe["output_index"]] = str(module)
    _run(link, cwd=build)
    os.replace(module, output_dir / self.module_file)
