# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Compilation of the kernels by pykokkos, made faster for the host backends (OpenMP, Serial).

pykokkos builds each kernel as a CMake project: configure, build, install. On a shared file system
(GPFS) most of this time is spent reading files, not compiling: measured on Ruche for one kernel,
configure 55 s, g++ 52 s for 10 s of CPU (about 700 headers of pybind11, Kokkos and the C++
library read one by one), install 34 s: 3 min per kernel, about 30 min for a model.

Here CMake configures once per compiler and options of pykokkos (the key of <cache>/jit/<key>/):
its compile and link lines are kept with a precompiled header of the headers that every kernel
includes first. Each kernel is then compiled by the compiler directly with this header (about
10 s). Any failure falls back to the CMake build of pykokkos; CANOP_PYKOKKOS_CMAKE=1 always uses
it.

pykokkos also takes a kernel as compiled as soon as its directory exists: a run stopped while a
kernel was compiled left a directory without module, and the next runs failed to load it. Here a
kernel is compiled when its module exists, and the module is moved in place once complete.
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

HOST_SPACES = ("OpenMP", "Serial", "Threads")
HEADER = "kernels.hpp"  # the precompiled header: HEADER.gch next to it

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
    direct = (_arg(cmake_args, "PK_EXEC_SPACE") in HOST_SPACES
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
                recipe["pch"] = _precompiled_header(recipe, directory)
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
