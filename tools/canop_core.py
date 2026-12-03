# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Edit canoP parameter files, build canoP and launch runs: the core logic of canoP studio.

Independent of the user interface (tools/trame) and of any package outside the standard library.
"""

import copy
import functools
import glob
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields

from canop_i18n import DEFAULT_LANGUAGE, LANGUAGES, tr

# this file lives in <canoP>/tools
DEFAULT_SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# one executable per dimension (<build>/src/canoP_2d, canoP_3d); the model of the physics
# (physics/<model>/, written in Python with pykokkos) is chosen in the ini: simulation.model
DIMS = [2, 3]
LAUNCHERS = ["direct", "mpirun", "srun", "sbatch"]
# the build: on this node (direct), or as a Slurm job on a compute node (sbatch)
BUILD_LAUNCHERS = ["direct", "sbatch"]
GPU_BACKENDS = ("Cuda", "HIP", "SYCL")
# backends of the shared Kokkos that canoP builds with pykokkos-base (Cuda and HIP use OpenMP on the host)
PYKOKKOS_BACKENDS = ("OpenMP", "Cuda", "HIP")
# Slurm: --gpus-per-task=G, or per node --gres=gpu:G or --gpus-per-node=G (e.g. Adastra)
GPU_REQUESTS = ("gpus-per-task", "gres", "gpus-per-node")

# --------------------------------------------------------------------------
# pre-filled values of the settings (all editable; the code depends on none of them). The Slurm
# partitions are found with sinfo (prefill_slurm). The modules and the GPU architecture cannot be
# detected: on Adastra (CINES, found by the name of the host) its modules; with another module
# system, those of the Ruche cluster (mesocentre Paris-Saclay); otherwise comments.
# --------------------------------------------------------------------------
_MODULES = bool(os.environ.get("LMOD_CMD") or os.environ.get("MODULESHOME"))
_ADASTRA = socket.getfqdn().endswith(".adastra.cines.fr")
# the whole environment of a backend, when it is not derived from that of another one (default_profile)
PREFILL_ENVS = {}

# shell lines run before cmake and before the solver (environment of the OpenMP backend): the
# compilers, CMake, MPI, HDF5 and a python3 >= 3.11 (the first in the PATH, given to cmake; canoP makes
# its venv <sources>/.local/python<version> from it when it lacks numpy or pybind11 3.1.0: Readme.md)
if _ADASTRA:
    # the CINES environments: GCC-CPU (genoa nodes) for OpenMP; GCC-GPU (MI250X nodes: trento CPU,
    # gfx90a, ROCm) for HIP, with hipcc for C++ (Settings.compiler_args) and the GPU support of
    # cray-mpich (its GTL library, linked by LDFLAGS; MPICH_GPU_SUPPORT_ENABLED for the runs): canoP
    # gives device buffers to MPI
    _ADASTRA_COMMON = "module load cray-hdf5-parallel/1.14.3.7 cmake/3.27.9 cray-python/3.11.7"
    PREFILL_ENVS = {
        "OpenMP": ["module purge", "module load GCC-CPU-6.0.0", _ADASTRA_COMMON, "export CC=cc CXX=CC"],
        "HIP": ["module purge", "module load GCC-GPU-6.0.0", _ADASTRA_COMMON, "export CC=gcc",
                'export LDFLAGS="$PE_MPICH_GTL_DIR_amd_gfx90a $PE_MPICH_GTL_LIBS_amd_gfx90a"',
                "export MPICH_GPU_SUPPORT_ENABLED=1"],
    }
    PREFILL_ENV_LINES = PREFILL_ENVS["OpenMP"]
    PREFILL_GPU_LINES = {"Cuda": ["# no NVIDIA GPU on Adastra"]}
    PREFILL_ARCH_GPUS = {"HIP": "AMD_GFX90A"}  # MI250X (partition mi250); AMD_GFX942_APU: MI300A (mi300)
elif _MODULES:
    # gcc 15 has no cc: CC=gcc, or CMake takes /usr/bin/cc for the C code (p4est)
    PREFILL_ENV_LINES = [
        "module load gcc/15.1.0/gcc-15.1.0 cmake/3.31.9/gcc-15.1.0 openmpi/4.1.8/gcc-15.1.0-cuda "
        "hdf5/1.12.1/gcc-15.1.0-openmpi-cuda python/3.14.0/gcc-15.1.0",
        "export CC=gcc CXX=g++",
    ]
    # the CUDA toolkit of the Cuda backend: CUDA 13 accepts gcc 15
    PREFILL_GPU_LINES = {"Cuda": ["module load cuda/13.0.2/none-none"],
                         "HIP": ["# the ROCm toolkit (hipcc) of the HIP backend, e.g. module load rocm"]}
    PREFILL_ARCH_GPUS = {"Cuda": "AMPERE80"}  # A100 (the GPUs of gpua100)
else:
    PREFILL_ENV_LINES = ["# compilers, CMake, MPI, HDF5 and python3 (>= 3.11) of the PATH; export CC=gcc CXX=g++ "
                         "to choose other compilers"]
    PREFILL_GPU_LINES = {"Cuda": ["# the CUDA toolkit (nvcc) of the Cuda backend, e.g. module load cuda"],
                         "HIP": ["# the ROCm toolkit (hipcc) of the HIP backend, e.g. module load rocm"]}
    PREFILL_ARCH_GPUS = {}
# the GPU architecture pre-filled for each GPU backend ("" for none)
PREFILL_ARCH_GPU = PREFILL_ARCH_GPUS.get("Cuda", "")
# every pre-filled GPU line, removed from the environment of a backend made from that of another one
_ALL_GPU_LINES = {line for lines in PREFILL_GPU_LINES.values() for line in lines}
DEFAULT_ENV = "\n".join(PREFILL_ENV_LINES)
DEFAULT_CMAKE = "\n".join(
    [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCANOP_KALYPSSO_CORE_BUILD=ON",
        "-DKALYPSSO_CORE_BUILD_P4EST=ON",
        "-DKALYPSSO_CORE_BUILD_SPDLOG=ON",
    ]
)
# fields with one value per backend, swapped when the backend changes (Settings.switch_backend)
BACKEND_FIELDS = ("env_setup", "cmake_options", "slurm_options")
# also kept per backend, but editable by the agents too: the GPU architecture (Cuda and HIP differ)
PROFILE_FIELDS = BACKEND_FIELDS + ("kokkos_arch_gpu",)
# CMake options that the studio sets from the settings (the backend and architectures of Kokkos; canoP
# never uses the Kokkos built by kalypsso-core): removed from the CMake options of the panel
MANAGED_CMAKE_OPTIONS = ("-DKALYPSSO_CORE_KOKKOS_BACKEND=", "-DKokkos_ARCH_", "-DKALYPSSO_CORE_KOKKOS_BUILD=")


def cmake_words(text):
    """Split a field of CMake options into shell words; a line may be continued with a backslash."""
    return shlex.split(text.replace("\\\n", " "))


def clean_cmake_options(text):
    """Remove the CMake options that the studio sets (MANAGED_CMAKE_OPTIONS) from `text`, line by line.

    The layout is kept; the text is returned unchanged when it has none of them or cannot be split.
    """
    lines = []
    for line in text.replace("\\\n", " ").splitlines():
        try:
            words = shlex.split(line)
        except ValueError:
            return text
        kept = [w for w in words if not w.startswith(MANAGED_CMAKE_OPTIONS)]
        if len(kept) == len(words):
            lines.append(line)
        elif kept:
            lines.append(" ".join(shlex.quote(w) for w in kept))
    cleaned = "\n".join(lines)
    return text if cleaned == text.replace("\\\n", " ") else cleaned


# names that the GPU of a Kokkos architecture can have in the name of a Slurm partition
_GPU_NAMES = {"KEPLER": ("k80", "k40", "k20"), "MAXWELL": ("m40", "m60"), "PASCAL": ("p100", "p40"),
              "VOLTA": ("v100",), "TURING": ("t4", "rtx"), "AMPERE80": ("a100",), "AMPERE86": ("a40", "a10", "a6000"),
              "AMPERE87": ("orin",), "ADA": ("l40", "l4"), "HOPPER": ("h100", "h200", "gh200"),
              "BLACKWELL": ("b200", "gb200", "b100", "b300"),
              "AMD_GFX90A": ("mi250", "mi210"), "VEGA90A": ("mi250", "mi210"), "AMD_GFX908": ("mi100",),
              "VEGA908": ("mi100",), "AMD_GFX942_APU": ("mi300a", "mi300"), "AMD_GFX942": ("mi300", "mi325"),
              "AMD_GFX940": ("mi300",), "AMD_GFX1100": ("w7900", "7900"), "AMD_GFX1030": ("w6800", "6800")}


def _seconds(limit):
    """Seconds of a sinfo time limit ([days-]hours:minutes:seconds, minutes:seconds, infinite)."""
    if not limit or limit in ("infinite", "UNLIMITED"):
        return float("inf")
    days, _, rest = limit.rpartition("-")
    parts = [int(x) for x in rest.split(":") if x.isdigit()]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(days or 0) * 86400 + parts[-3] * 3600 + parts[-2] * 60 + parts[-1]


def prefill_slurm(kind, arch_gpu=PREFILL_ARCH_GPU):
    """Pre-filled Slurm lines of a kind: 'cpu' (runs of a CPU backend), 'gpu' or 'build' (a build job).

    The partition is found with sinfo: for 'cpu' and 'build', the default partition when it has no
    GPU, else the CPU partition with the shortest time limit; for 'gpu', the partition whose name
    tells the GPU of arch_gpu (a100 for AMPERE80), else the first one with GPUs. When none fits, the
    partition line is a commented placeholder (omitted without Slurm, except for 'gpu'). The time is
    one hour, or the time limit of the partition when it is shorter.

    On Adastra, where a job may not name a partition, the kind of node is a constraint: GENOA for
    the CPUs, MI250 or MI300 (AMD_GFX942*) for the GPUs.
    """
    if _ADASTRA:
        if kind == "gpu":
            node = "MI300" if arch_gpu.startswith("AMD_GFX94") else "MI250"
        else:
            node = "GENOA"
        lines = ["#SBATCH --constraint=%s" % node, "#SBATCH --time=01:00:00"]
        if kind != "build":
            lines.append("#SBATCH --nodes=1")
        return "\n".join(lines)
    parts = slurm_partitions_info()
    cpu = [p for p in parts if not p["gpus"]]
    if kind == "gpu":
        gpu = [p for p in parts if p["gpus"]]
        names = next((v for k, v in _GPU_NAMES.items() if arch_gpu.startswith(k)), ())
        chosen = next((p for p in gpu if any(n in p["name"].lower() for n in names)), gpu[0] if gpu else None)
    else:
        chosen = next((p for p in cpu if p["default"]), min(cpu, key=lambda p: p["seconds"]) if cpu else None)
    lines = []
    if chosen:
        lines.append("#SBATCH --partition=%s" % chosen["name"])
    elif parts or kind == "gpu":
        lines.append("# #SBATCH --partition=<%s partition>" % ("GPU" if kind == "gpu" else "CPU"))
    lines.append("#SBATCH --time=%s" % ("01:00:00" if not chosen or chosen["seconds"] >= 3600 else chosen["limit"]))
    if kind != "build":
        lines.append("#SBATCH --nodes=1")
    return "\n".join(lines)


def default_profile(backend, env_setup=DEFAULT_ENV, cmake_options=DEFAULT_CMAKE, arch_gpu=None):
    """Pre-filled fields of a backend, {field: value}, derived from those of another backend.

    The environment loses the pre-filled lines of the GPU toolkits and gets those of the backend (the
    CUDA toolkit for Cuda, ROCm for HIP); a pre-filled environment not changed becomes that
    pre-filled for the backend when there is one (PREFILL_ENVS). The CMake options stay the same,
    the GPU architecture is arch_gpu (default: the pre-filled one of the backend), and the Slurm
    lines are those of a CPU or GPU partition (that of the architecture).
    """
    gpu = backend in GPU_BACKENDS
    if arch_gpu is None:
        arch_gpu = PREFILL_ARCH_GPUS.get(backend, "")
    if backend in PREFILL_ENVS and env_setup in ["\n".join(v) for v in PREFILL_ENVS.values()]:
        # a pre-filled environment, not changed: that pre-filled for the backend
        env = "\n".join(PREFILL_ENVS[backend])
    else:
        lines = [line for line in env_setup.splitlines() if line not in _ALL_GPU_LINES]
        env = "\n".join(lines + PREFILL_GPU_LINES.get(backend, []))
    return {"env_setup": env, "cmake_options": clean_cmake_options(cmake_options),
            "slurm_options": prefill_slurm("gpu" if gpu else "cpu", arch_gpu),
            "kokkos_arch_gpu": arch_gpu if gpu else ""}


# the python of the environment, its shared library and its headers, for cmake (Settings.python_args;
# conda gives LDLIBRARY = libpython3.x.a without installing it)
_PYTHON_CMAKE_ARGS = """\
import os, sys, sysconfig as s
d, v, a = s.get_config_var("LIBDIR") or "", s.get_config_var("VERSION"), getattr(sys, "abiflags", "")
names = ["libpython%s%s.so" % (v, a), "libpython%s%s.dylib" % (v, a), s.get_config_var("INSTSONAME"),
         s.get_config_var("LDLIBRARY")]
lib = next((os.path.join(d, n) for n in names if n and os.path.isfile(os.path.join(d, n))), None)
print("-DPython3_EXECUTABLE=" + sys.executable)
if lib:
    print("-DPython3_LIBRARY=" + lib)
print("-DPython3_INCLUDE_DIR=" + s.get_path("include"))"""
PYTHON_SETUP = [
    'CANOP_PYTHON=$(command -v python3) || { echo "canoP needs a python3 (>= 3.11) in the PATH"; exit 1; }',
    # one argument per line (no mapfile: macOS has bash 3.2)
    'CANOP_PYTHON_ARGS=()',
    'while IFS= read -r CANOP_ARG; do CANOP_PYTHON_ARGS+=("$CANOP_ARG"); done < <("$CANOP_PYTHON" -c %s)'
    % shlex.quote(_PYTHON_CMAKE_ARGS),
]
PYTHON_ARGS = '"${CANOP_PYTHON_ARGS[@]}"'

BUILD_LOG = "canoP_build.log"
RUN_LOG = "canoP.log"

# --------------------------------------------------------------------------
# ini files (comments and layout are preserved when editing)
# --------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]")
_KEY_RE = re.compile(r"^\s*([^#;=\s\[][^=]*?)\s*[=:]\s*(.*?)\s*$")


def parse_ini(text):
    """Ordered list of (section, key, value) of an ini text.

    Sections and keys are lowercased, as in the kalypsso ConfigMap; inline ' ;' comments are stripped.
    """
    out = []
    section = ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] in "#;":
            continue
        m = _SECTION_RE.match(line)
        if m:
            section = m.group(1).strip().lower()
            continue
        m = _KEY_RE.match(line)
        if m:
            value = re.split(r"\s;", m.group(2))[0].strip()
            out.append((section, m.group(1).strip().lower(), value))
    return out


def ini_sections(text):
    """Section names in file order (lowercase), including empty sections."""
    out = []
    for line in text.splitlines():
        m = _SECTION_RE.match(line)
        if m:
            name = m.group(1).strip().lower()
            if name not in out:
                out.append(name)
    return out


def ini_get(text, section, key, default=None):
    """Value of section.key in an ini text (the last one if repeated), or `default`."""
    section, key = section.lower(), key.lower()
    value = default
    for s, k, v in parse_ini(text):
        if s == section and k == key:
            value = v
    return value


def _locate(lines, section, key):
    """Return (index of the key line or None, index after which to insert the key, section found)."""
    sec_l, key_l = section.lower(), key.lower()
    current = None
    found_sec = False
    insert_at = None
    key_at = None
    for i, line in enumerate(lines):
        m = _SECTION_RE.match(line)
        if m:
            current = m.group(1).strip().lower()
            if current == sec_l and not found_sec:
                found_sec = True
                insert_at = i
            continue
        if current != sec_l:
            continue
        s = line.strip()
        if s and s[0] not in "#;":
            insert_at = i
            m = _KEY_RE.match(line)
            if m and m.group(1).strip().lower() == key_l:
                key_at = i
    return key_at, insert_at, found_sec


def ini_set(text, section, key, value):
    """Set section.key = value, keeping comments and layout."""
    lines = text.splitlines()
    key_at, insert_at, found_sec = _locate(lines, section, key)
    if key_at is not None:
        m = _KEY_RE.match(lines[key_at])
        lines[key_at] = "%s=%s" % (m.group(1).strip(), value)
    elif found_sec:
        lines.insert(insert_at + 1, "%s=%s" % (key, value))
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines += ["[%s]" % section, "%s=%s" % (key, value)]
    return "\n".join(lines) + "\n"


def ini_remove(text, section, key):
    """Remove the line of section.key, keeping comments and layout."""
    lines = text.splitlines()
    key_at, _, _ = _locate(lines, section, key)
    if key_at is not None:
        del lines[key_at]
    return "\n".join(lines) + "\n"


def ini_add_section(text, section):
    """Append an empty [section] unless the ini already has it."""
    if section.lower() in ini_sections(text):
        return text
    lines = text.splitlines()
    if lines and lines[-1].strip():
        lines.append("")
    lines.append("[%s]" % section)
    return "\n".join(lines) + "\n"


def ini_model(text):
    """Model of the physics of an ini (simulation.model, onephase by default as in canoP)."""
    return ini_get(text, "simulation", "model", "onephase") or "onephase"


def physics_models(source_dir):
    """Models of the physics: the directories of <source>/physics that hold a model.py."""
    root = os.path.join(source_dir, "physics")
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return sorted(m for m in names if os.path.isfile(os.path.join(root, m, "model.py")))


def example_inis(source_dir, model=None):
    """Parameter files shipped with the code (settings/**/*.ini), relative to source_dir.

    With `model`, only those of this model of the physics (simulation.model).
    """
    out = []
    for path in sorted(glob.glob(os.path.join(glob.escape(source_dir), "settings", "**", "*.ini"), recursive=True)):
        if model:
            try:
                with open(path, encoding="utf-8", errors="replace") as fd:
                    if ini_model(fd.read()) != model:
                        continue
            except OSError:
                continue
        out.append(os.path.relpath(path, source_dir))
    return out


# --------------------------------------------------------------------------
# parameters read by the code
# --------------------------------------------------------------------------

_GETTER_RE = re.compile(
    r"\b(getInteger64|getInteger|getReal|getFloat|getBool|getString|ignore)(Vector)?\s*\(\s*"
)
_TYPES = {
    "getInteger64": "int",
    "getInteger": "int",
    "getReal": "real",
    "getFloat": "real",
    "getBool": "bool",
    "getString": "string",
    "ignore": "ignored",  # keys that canoP accepts and does not use (Settings::ignore)
}
# a key per axis: "periodic_" + comp[d], std::string(AXES[d]) + "_c", std::string("V") + AXES[d] + "_left"
_LITERAL_RE = re.compile(r'(?:std::string\s*\(\s*)?"([^"]*)"\s*\)?')
_AXIS_RE = re.compile(r'(?:std::string\s*\(\s*)?(?:AXES|comp)\s*\[\s*\w+\s*\]\s*\)?')
# tables of the names of an option (Named<E> TABLE[] = { { "name", E::VALUE }, ... }) and the key they
# are read from: from_name(TABLE, cm.getString(...), "section.key")
_NAMED_TABLE_RE = re.compile(r'Named<\w+>\s+(\w+)\s*\[\s*\]\s*=\s*\{(.*?)\};', re.S)
_FROM_NAME_RE = re.compile(r'\bfrom_name\(\s*([A-Z_][A-Z0-9_]*)\s*,[^;]*?"(\w+)\.(\w+)"\s*\)', re.S)


def _axis_keys(expr):
    """Keys of an expression made of string literals and one axis name (AXES[d], comp[d]).

    Return one key per axis (x, y, z), or None.
    """
    parts = [p.strip() for p in expr.split("+")]
    keys = [""]
    axes = 0
    for part in parts:
        lm = _LITERAL_RE.fullmatch(part)
        if lm:
            keys = [k + lm.group(1) for k in keys]
        elif _AXIS_RE.fullmatch(part):
            axes += 1
            keys = [k + a for k in keys for a in "xyz"]
        else:
            return None
    return keys if axes == 1 else None
# for (const char * key : { "a", "b" }) cm.ignore("io", key);
_LOOP_RE = re.compile(r'for\s*\(\s*const\s+char\s*\*\s*(\w+)\s*:\s*\{([^}]*)\}\s*\)\s*\w+\s*\.\s*'
                      r'(getInteger64|getInteger|getReal|getFloat|getBool|getString|ignore)'
                      r'\s*\(\s*"([^"]*)"\s*,\s*(\w+)\s*[,)]')


def _call_args(src, pos):
    """Split the arguments of a call whose '(' is just before pos; None if the call is not closed."""
    depth, args, start, i = 0, [], pos, pos
    in_str = False
    while i < len(src):
        c = src[i]
        if in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                args.append(src[start:i].strip())
                return args
            depth -= 1
        elif c == "," and depth == 0:
            args.append(src[start:i].strip())
            start = i + 1
        i += 1
    return None


def scan_code_parameters(source_dir, physics_root=None):
    """Parameters of canoP: those of its C++ sources and those of the physics in physics_root/physics.

    A campaign of the studio has its own physics; physics_root defaults to the sources.
    """
    physics, _ = scan_physics_parameters(physics_root or source_dir)
    return merge_physics_parameters(scan_cpp_parameters(source_dir), physics)


def scan_cpp_parameters(source_dir):
    """Find the ConfigMap getters with a literal key in the C++ sources.

    Return {(section, key): {"type", "default", "files"}}, with "choices" ({"*": [values]}) for the
    options read with a table of names (from_name). A section that is not a string literal (e.g.
    "material" + std::to_string(i)) is stored as '*'.
    """
    params = {}
    tables, links = {}, []  # names of the options (C++ tables) and the keys read with them

    def add(rel, section, key, typ, default):
        entry = params.setdefault((section, key), {"type": typ, "default": default, "files": set()})
        if entry["type"] == "ignored" and typ != "ignored":
            entry["type"] = typ  # read as well
        entry["files"].add(rel)
        if not entry["default"] and default:
            entry["default"] = default

    roots = [
        os.path.join(source_dir, "src"),
        os.path.join(source_dir, "external", "kalypsso-core", "src"),
    ]
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if not f.endswith((".h", ".hpp", ".cpp", ".cc")):
                    continue
                path = os.path.join(dirpath, f)
                try:
                    with open(path, encoding="utf-8", errors="replace") as fd:
                        src = fd.read()
                except OSError:
                    continue
                rel = os.path.relpath(path, source_dir)
                for m in _GETTER_RE.finditer(src):
                    args = _call_args(src, m.end())
                    if not args or len(args) < 2:
                        continue
                    km = re.fullmatch(r'"([^"]+)"', args[1])
                    if km:
                        keys = [km.group(1).lower()]
                    else:
                        keys = [k.lower() for k in (_axis_keys(args[1]) or [])]
                        if not keys:
                            continue
                    sm = re.fullmatch(r'"([^"]*)"', args[0])
                    section = sm.group(1).lower() if sm else "*"
                    default = " ".join(args[2].split()) if len(args) > 2 else ""
                    default = re.sub(r"^KALYPSSO_NUM\((.*)\)$", r"\1", default)
                    typ = _TYPES[m.group(1)] + ("[]" if m.group(2) else "")
                    for key in keys:
                        add(rel, section, key, typ, default)
                for m in _LOOP_RE.finditer(src):
                    if m.group(1) != m.group(5):
                        continue
                    for key in re.findall(r'"([^"]+)"', m.group(2)):
                        add(rel, m.group(4).lower(), key.lower(), _TYPES[m.group(3)], "")
                for m in _NAMED_TABLE_RE.finditer(src):
                    tables[m.group(1)] = re.findall(r'\{\s*"([^"]+)"\s*,', m.group(2))
                for m in _FROM_NAME_RE.finditer(src):
                    links.append((m.group(1), m.group(2).lower(), m.group(3).lower()))
    # the values of the options read with a table of names
    for table, section, key in links:
        if tables.get(table) and (section, key) in params:
            params[(section, key)]["choices"] = {"*": tables[table]}
    return params


def merge_physics_parameters(cpp, physics):
    """Merge the parameters of the physics (scan_physics_parameters) into a copy of the C++ ones.

    The defaults and types of the physics take precedence over those of the examples of kalypsso-core,
    whose problems read keys of the same names (blast.radius, ...).
    """
    params = copy.deepcopy(cpp)
    for (section, key), p in physics.items():
        entry = params.setdefault((section, key), {"type": p["type"], "default": "", "files": set()})
        entry["files"] = {f for f in entry["files"] if not f.startswith("external" + os.sep)} | p["files"]
        if p["default"]:
            entry["default"] = p["default"]
            entry["type"] = p["type"]
        if p["choices"]:
            entry["choices"] = p["choices"]
        for name in ("descriptions", "choice_docs"):
            if p.get(name):
                entry[name] = p[name]
    return params


def scan_physics_parameters(source_dir, timeout=180):
    """Parameters read by the Python physics in <source_dir>/physics (canoP sources or a campaign).

    Return ({(section, key): {"type", "default", "files", "choices"}}, errors), where "choices" is
    {model or "*": [values]} for the options. Many keys are computed, so the params(dim) functions of
    the physics are run by canop_physics.py, in a subprocess.
    """
    if not os.path.isfile(os.path.join(source_dir, "physics", "__init__.py")):
        return {}, []
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "canop_physics.py")
    try:
        res = subprocess.run([sys.executable, "-I", script, source_dir], capture_output=True, text=True,
                             timeout=timeout, stdin=subprocess.DEVNULL, check=False)
        data = json.loads(res.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as err:
        return {}, ["physics: %s" % (getattr(err, "stderr", None) or err)]
    out = {}
    for p in data.get("parameters", []):
        out[(p["section"], p["key"])] = {"type": p["type"], "default": p["default"], "files": set(p["files"]),
                                         "choices": p["choices"], "descriptions": p.get("descriptions") or {},
                                         "choice_docs": p.get("choice_docs") or {}}
    return out, data.get("errors", [])


def fill_descriptions(physics, reference):
    """Parameters of a physics (scan_physics_parameters) with the descriptions of a reference physics.

    The keys that the physics does not describe take the descriptions of the reference (the physics of
    the sources): the copy of a campaign may predate them.
    """
    out = dict(physics)
    for k, entry in physics.items():
        ref = reference.get(k) or {}
        if not entry.get("descriptions") and ref.get("descriptions"):
            out[k] = dict(entry, descriptions=ref["descriptions"])
    return out


def choices_for(entry, model):
    """Values of an option of the ini (entry of scan_code_parameters) for a model of the physics."""
    choices = (entry or {}).get("choices") or {}
    return choices.get(model) or choices.get("*") or []


#: descriptions of the parameters of the solver (src/, kalypsso-core) and of those read by
#: physics/common.py, in reStructuredText (also used by docs/_ext/canop_reference.py). The parameters of
#: the models and of their options are described in the docstrings of the physics (canop_physics.py).
PARAMETER_DESCRIPTIONS = {
    ("simulation", "model"): "Model: a directory of ``physics/``.",
    ("simulation", "tcurrent"): "Initial time.",
    ("simulation", "tmax"): "Final time.",
    ("simulation", "nstepmax"): "Maximum number of time steps (0: the initial condition only).",
    ("simulation", "cfl"): "CFL number.",
    ("simulation", "space_order"): "1: first order; 2: MUSCL reconstruction of the primitive variables.",
    ("simulation", "time_order"): "1: forward Euler; 2: Runge-Kutta 2 (SSP). Use 2 with ``space_order = 2``.",
    ("simulation", "scalar_limiter"): "Slope limiter of the MUSCL reconstruction.",
    ("amr", "bx"): "Cells of a block per direction (power of 2, at least 4).",
    ("amr", "by"): "Cells of a block along y: equal to ``bx`` (the cells are cubic).",
    ("amr", "bz"): "Cells of a block along z (3D): equal to ``bx``.",
    ("amr", "min_refine"): "Minimum level of the cells (at least log2(bx)).",
    ("amr", "max_refine"): "Maximum level of the cells; ``min_refine = max_refine`` gives a uniform mesh.",
    ("amr", "epsilon_refine"): "A cell is refined when its refinement criterion exceeds this threshold.",
    ("amr", "epsilon_coarsen"): "A cell is coarsened when its refinement criterion is below this threshold.",
    ("amr", "ntree_x"): "Number of trees of the brick along x (also ``ntree_y``, ``ntree_z``).",
    ("amr", "ntree_y"): "Number of trees of the brick along y.",
    ("amr", "ntree_z"): "Number of trees of the brick along z.",
    ("amr", "ltree"): "Length of a tree.",
    ("amr", "periodic_x"): "1: periodic along x (overrides the boundary condition).",
    ("amr", "periodic_y"): "1: periodic along y.",
    ("amr", "periodic_z"): "1: periodic along z.",
    ("amr", "cycle_frequency"): "Time steps between two adaptations of the mesh.",
    ("amr", "load_balancing_frequency"): "Time steps between two load balancings (MPI).",
    ("io", "output_prefix"): "Prefix of the output files (``<prefix>_main.xmf``, ``<prefix>_iter*.h5``).",
    ("io", "save_count"): "Number of outputs over [tcurrent, tmax] (0: none, -1: every step).",
    ("io", "write_variables"): "Derived fields written with the conservative variables (comma separated).",
    ("io", "restart_enabled"): "1: restart from ``restart_filename``.",
    ("io", "restart_filename"): "Output file to restart from.",
    ("physics", "initial_condition"): "Initial condition: a file of ``physics/<model>/initial_conditions/``.",
    ("physics", "boundary_condition"): "Boundary condition: a file of ``physics/<model>/boundary_conditions/``.",
    ("physics", "refine_condition"): "Refinement criterion: a file of ``physics/<model>/refine_conditions/``.",
    ("physics", "hyperbolic_flux"): "Hyperbolic flux: a file of ``physics/<model>/hyperbolic_fluxes/``, or "
                                    "``none``.",
    ("physics", "diffusion_flux"): "Diffusion flux (viscosity, heat conduction): a file of "
                                   "``physics/<model>/diffusion_fluxes/``, or ``none``.",
    ("physics", "relaxation"): "Relaxation after the time step (projection on an equilibrium, or stiff source "
                               "solved exactly): a file of ``physics/<model>/relaxations/``, or ``none``.",
    ("physics", "source"): "Source term: a file of ``physics/<model>/sources/``, or ``none``.",
    ("diagnostic", "conservativity_checks"): "Print the volume integrals of the conservative variables at the "
                                             "beginning and at the end of the run.",
}


def _plain(text):
    """Text without the marks of reStructuredText (``literal``), on one line, capitalized."""
    text = " ".join(str(text).replace("``", "").split())
    return text[:1].upper() + text[1:]


def describe(entry, section, key, model):
    """Description of the key section.key (code entry of scan_code_parameters) for a model, as plain text.

    That of the physics of the model comes first, then those of physics/common.py and of the solver,
    then that of another model.
    """
    docs = (entry or {}).get("descriptions") or {}
    text = (docs.get(model) or docs.get("*") or PARAMETER_DESCRIPTIONS.get((section, key))
            or next(iter(docs.values()), ""))
    return _plain(text)


def value_summary(entry, model, value):
    """Summary of the file of a value of an option (physics.initial_condition = blast, ...), or ''."""
    docs = ((entry or {}).get("choice_docs") or {}).get(model) or {}
    return _plain(docs.get(str(value or "").strip().strip('"'), ""))


STATUS_READ = "read by code"
STATUS_IGNORED = "known, without effect"
STATUS_MAYBE = "maybe (computed section name)"
STATUS_UNKNOWN = "UNKNOWN to the code"
STATUS_DEFAULT = "default"


def classify(code, section, key):
    """Return (code entry or None, status) of an ini key."""
    if (section, key) in code:
        entry = code[(section, key)]
        return entry, STATUS_IGNORED if entry["type"] == "ignored" else STATUS_READ
    wild = code.get(("*", key))
    if wild is not None:
        generic = re.sub(r"\d+$", "", section)
        return wild, STATUS_READ if generic != section else STATUS_MAYBE
    return None, STATUS_UNKNOWN


def parameter_rows(ini_text, code, show_all=False):
    """Rows (section, key, value, entry, status) of the parameter table.

    The keys of the ini come first, then the code parameters of the ini sections (of all sections if
    show_all).
    """
    ini = parse_ini(ini_text)
    sections = set(ini_sections(ini_text))
    rows, seen = [], set()
    for section, key, value in ini:
        if (section, key) in seen:
            continue
        seen.add((section, key))
        entry, status = classify(code, section, key)
        rows.append((section, key, value, entry, status))
    for (section, key), entry in sorted(code.items()):
        if (section, key) in seen or section == "*" or entry["type"] == "ignored":
            continue
        if show_all or section in sections:
            rows.append((section, key, "", entry, STATUS_DEFAULT))
    return rows


# --------------------------------------------------------------------------
# settings, build and run
# --------------------------------------------------------------------------


@dataclass
class Settings:
    """Settings of the studio: sources, build, environment, launchers and campaign limits."""

    source_dir: str = DEFAULT_SOURCE_DIR
    build_dir: str = ""  # empty: <source>/_build
    dim: int = DIMS[0]  # executable canoP_2d or canoP_3d
    # environment, CMake options and Slurm lines of the runs: those of the current backend (BACKEND_FIELDS);
    # backend_profiles keeps those of the other backends, switched with the backend (switch_backend)
    env_setup: str = DEFAULT_ENV
    cmake_options: str = DEFAULT_CMAKE
    build_jobs: int = 8
    build_launcher: str = BUILD_LAUNCHERS[0]  # direct: on this node; sbatch: a Slurm job on a compute node
    # Slurm lines of a build job (one task, build_jobs cores), editable by the user only
    build_slurm_options: str = field(default_factory=lambda: prefill_slurm("build"))
    run_dir: str = ""  # empty: <build>/runs/<ini name>
    launcher: str = LAUNCHERS[0]
    nprocs: int = 1
    omp_threads: int = 0  # 0: OMP_NUM_THREADS left unset
    extra_args: str = ""
    slurm_options: str = field(default_factory=lambda: prefill_slurm("cpu"))
    # Kokkos backend and architectures: each combination has its own build directory
    kokkos_backend: str = "OpenMP"
    kokkos_arch_host: str = ""  # Kokkos_ARCH_<name>, empty: none (compiler default)
    kokkos_arch_gpu: str = PREFILL_ARCH_GPU  # GPU backends only (required to build)
    backend_profiles: dict = field(default_factory=lambda: {b: default_profile(b) for b in PYKOKKOS_BACKENDS[1:]})
    gpus_per_task: int = 1  # GPU backends: GPUs per MPI process (gres: per node)
    gpu_request: str = "gpus-per-node" if _ADASTRA else GPU_REQUESTS[0]
    # limits of the campaigns driven by an agent (MCP tools), editable by the user only
    camp_max_submit: int = 20  # runs submitted at once
    camp_max_runs: int = 30  # runs in a campaign
    camp_max_nodes: int = 1  # nodes of a run
    camp_max_cores: int = 64  # cores of a run (processes x threads)
    camp_max_core_hours: int = 100  # core-hours requested by a submission (cores x Slurm time)
    camp_max_gpus: int = 4  # GPUs of a run
    camp_max_gpu_hours: int = 50  # GPU-hours requested by a submission
    # language of the studio, 'en' or 'fr' (canop_i18n); settings saved without it are in French
    language: str = DEFAULT_LANGUAGE

    def __post_init__(self):
        """Replace invalid values by defaults and keep the profiles of the pykokkos backends only."""
        if self.language not in LANGUAGES:
            self.language = DEFAULT_LANGUAGE
        try:
            self.dim = int(self.dim)
        except (TypeError, ValueError):
            self.dim = DIMS[0]
        if self.dim not in DIMS:
            self.dim = DIMS[0]
        if self.build_launcher not in BUILD_LAUNCHERS:
            self.build_launcher = BUILD_LAUNCHERS[0]
        # the shared Kokkos built by canoP for pykokkos: OpenMP, Cuda or HIP
        if self.kokkos_backend not in PYKOKKOS_BACKENDS:
            self.kokkos_backend = PYKOKKOS_BACKENDS[0]
        profiles = self.backend_profiles if isinstance(self.backend_profiles, dict) else {}
        # profiles saved before the GPU architecture was kept per backend: that of the settings was the
        # one of Cuda (the only GPU backend then)
        self.backend_profiles = {
            b: {k: str(p.get(k, self.kokkos_arch_gpu if (k == "kokkos_arch_gpu" and b == "Cuda") else ""))
                for k in PROFILE_FIELDS}
            for b, p in profiles.items()
            if b in PYKOKKOS_BACKENDS and isinstance(p, dict)
        }
        # the backend and architectures come from the settings, not from the CMake options
        self.cmake_options = clean_cmake_options(self.cmake_options)
        for p in self.backend_profiles.values():
            p["cmake_options"] = clean_cmake_options(p["cmake_options"])

    @classmethod
    def from_dict(cls, data):
        """Settings from a dict, e.g. read from settings.json; unknown keys are ignored."""
        data = dict(data or {})
        names = {f.name for f in fields(cls)}
        settings = cls(**{k: v for k, v in data.items() if k in names})
        # settings saved without backend profiles (one environment plus optional GPU lines, one set of
        # Slurm lines): the environment of a GPU backend is that environment plus the GPU lines (the
        # pre-filled ones when there are none); Slurm lines pre-filled for the other kind of partition
        # are replaced by those of the backend
        if "backend_profiles" not in data:
            env = settings.env_setup
            gpu_lines = str(data.get("gpu_env_setup") or "").strip()
            slurm = settings.slurm_options

            def profile(b):
                gpu = b in GPU_BACKENDS
                arch = settings.kokkos_arch_gpu if b == "Cuda" else None
                p = default_profile(b, env, settings.cmake_options, arch)
                if b == "Cuda":
                    p["env_setup"] = env.rstrip("\n") + "\n" + (gpu_lines or "\n".join(PREFILL_GPU_LINES["Cuda"]))
                if slurm.strip() != prefill_slurm("cpu" if gpu else "gpu", settings.kokkos_arch_gpu):
                    p["slurm_options"] = slurm
                return p

            current = profile(settings.kokkos_backend)
            settings.env_setup, settings.slurm_options = current["env_setup"], current["slurm_options"]
            settings.backend_profiles = {b: profile(b) for b in PYKOKKOS_BACKENDS if b != settings.kokkos_backend}
        return settings

    def to_dict(self):
        """Settings as a dict, as saved in settings.json."""
        return asdict(self)

    @property
    def source(self):
        """Absolute path of the canoP sources."""
        return os.path.abspath(os.path.expanduser(self.source_dir or DEFAULT_SOURCE_DIR))

    @property
    def gpu(self):
        """Whether the current backend is a GPU backend."""
        return self.kokkos_backend in GPU_BACKENDS

    def switch_backend(self, backend):
        """Make `backend` the current backend.

        The environment, CMake options and Slurm lines of the current backend are saved in
        backend_profiles; those of `backend` (saved, or pre-filled from the current ones) become the
        current fields.
        """
        if backend == self.kokkos_backend or backend not in PYKOKKOS_BACKENDS:
            return
        profiles = dict(self.backend_profiles)
        profiles[self.kokkos_backend] = {k: getattr(self, k) for k in PROFILE_FIELDS}
        new = profiles.pop(backend, None) or default_profile(backend, self.env_setup, self.cmake_options)
        for k in PROFILE_FIELDS:
            setattr(self, k, new.get(k, ""))
        self.kokkos_backend = backend
        self.backend_profiles = profiles

    @property
    def variant(self):
        """Name of the build variant: backend and architectures (e.g. openmp, cuda_ampere80)."""
        parts = [self.kokkos_backend.lower()]
        if self.kokkos_arch_host:
            parts.append(self.kokkos_arch_host.lower())
        if self.gpu and self.kokkos_arch_gpu:
            parts.append(self.kokkos_arch_gpu.lower())
        return "_".join(parts)

    @property
    def build(self):
        """Build directory of the variant: <base> for plain OpenMP, <base>_<variant> otherwise."""
        base = os.path.abspath(os.path.expanduser(self.build_dir)) if self.build_dir else \
            os.path.join(self.source, "_build")
        return base if self.variant == "openmp" else base + "_" + self.variant

    def cmake_args(self):
        """CMake options of the current backend, with the Kokkos backend and architectures of the settings.

        These configure the shared Kokkos that canoP builds for pykokkos, and replace any written in the
        CMake options field.
        """
        args = [a for a in cmake_words(self.cmake_options) if not a.startswith(MANAGED_CMAKE_OPTIONS)]
        args.append("-DKALYPSSO_CORE_KOKKOS_BACKEND=%s" % self.kokkos_backend)
        if self.kokkos_arch_host:
            args.append("-DKokkos_ARCH_%s=ON" % self.kokkos_arch_host)
        if self.gpu and self.kokkos_arch_gpu:
            args.append("-DKokkos_ARCH_%s=ON" % self.kokkos_arch_gpu)
        return " ".join(shlex.quote(a) for a in args)

    def python_args(self):
        """Shell words giving cmake the Python of the environment, with its library and headers.

        This is the Python of pykokkos, embedded by canoP; PYTHON_SETUP must run before. The library is
        given explicitly because CMake alone may find that of another installation of the same version.
        Empty when the CMake options name a Python.
        """
        if "-DPython3_EXECUTABLE=" in self.cmake_options:
            return ""
        return PYTHON_ARGS

    def nvcc_wrapper(self):
        """Path of the nvcc_wrapper of the Kokkos sources (those of kalypsso-core, built by canoP)."""
        return os.path.join(self.source, "external", "kalypsso-core", "external", "kokkos", "bin", "nvcc_wrapper")

    def compiler_args(self):
        """Shell words giving cmake the compiler of a GPU build, as Kokkos requires.

        Cuda: the nvcc_wrapper of the Kokkos sources; HIP: hipcc (of ROCm, in the PATH). None when the
        CMake options name a compiler.
        """
        if "-DCMAKE_CXX_COMPILER=" in self.cmake_options:
            return ""
        if self.kokkos_backend == "Cuda":
            return shlex.quote("-DCMAKE_CXX_COMPILER=" + self.nvcc_wrapper())
        if self.kokkos_backend == "HIP":
            return "-DCMAKE_CXX_COMPILER=hipcc"
        return ""

    def environment(self):
        """Shell lines run before cmake and the solver: the environment of the current backend."""
        return self.env_setup

    def environment_problem(self):
        """Return why the environment cannot be used as is, or None.

        A problem is a line (not a comment) that still has a <...> to replace, e.g. <venv> copied from
        an example, which bash would read as a redirection.
        """
        for line in self.env_setup.splitlines():
            code = line.split("#", 1)[0]
            m = re.search(r"<[A-Za-z][\w .-]*>", code)
            if m:
                return "the %s environment has %s to replace: %s" % (self.kokkos_backend, m.group(0), line.strip())
        return None

    def run_directory(self, name):
        """Run directory of the ini `name`: run_dir if set, else <build>/runs/<name>."""
        if self.run_dir:
            return os.path.abspath(os.path.expanduser(self.run_dir))
        return os.path.join(self.build, "runs", name or "canoP_run")

    @property
    def exe_name(self):
        """Name of the executable of the dimension: canoP_2d or canoP_3d."""
        return "canoP_%dd" % self.dim

    def executable(self):
        """Path of the built executable, or None if it is not built."""
        path = os.path.join(self.build, "src", self.exe_name)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
        return None


def clean_env():
    """Environment for child processes, without the paths of the Python that runs this code.

    The MPI, HDF5 or Python of a virtual environment (or of an application such as ParaView) would
    otherwise be picked up by cmake and by the solver.
    """
    markers = {os.path.abspath(sys.prefix), os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))}
    markers = [m for m in markers if m not in ("/", "/usr", "/usr/local", "/opt")]
    drop = {
        "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "ParaView_DIR", "PARAVIEW_VTK_DIR",
        "QT_PLUGIN_PATH", "VTK_MODULE_NAME",
    }
    env = {}
    for k, v in os.environ.items():
        if k in drop:
            continue
        if k.endswith("PATH"):
            v = ":".join(p for p in v.split(":") if p and not any(p.startswith(m) for m in markers))
        env[k] = v
    return env


def tail(path, n=40):
    """Return the last `n` lines of a text file, or "" if it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fd:
            return "".join(fd.readlines()[-n:])
    except OSError:
        return ""


def _write_script(path, lines):
    """Write an executable shell script."""
    with open(path, "w", encoding="utf-8") as fd:
        fd.write("\n".join(lines) + "\n")
    os.chmod(path, 0o755)


class Job:
    """A build or a run: a local process group or a Slurm job."""

    def __init__(self, kind, log, cwd, proc=None, job_id=None):
        self.kind = kind
        self.log = log
        self.cwd = cwd
        self.proc = proc
        self.job_id = job_id
        self.started = time.time()
        self._slurm_state = "PENDING" if job_id else None
        self._slurm_checked = 0.0

    def _query_slurm(self):
        """Update the Slurm state of the job (squeue, else sacct), at most every 10 s."""
        if time.time() - self._slurm_checked < 10:
            return
        self._slurm_checked = time.time()
        try:
            q = subprocess.run(
                ["squeue", "-h", "-j", self.job_id, "-o", "%T"],
                env=clean_env(), capture_output=True, text=True, timeout=30, check=False)
            state = q.stdout.strip()
            if not state:
                a = subprocess.run(
                    ["sacct", "-n", "-X", "-P", "-j", self.job_id, "-o", "State"],
                    env=clean_env(), capture_output=True, text=True, timeout=30, check=False)
                state = (a.stdout.strip().split() or ["FINISHED"])[0]
            self._slurm_state = state
        except (OSError, subprocess.TimeoutExpired):
            pass

    @property
    def state(self):
        """State of the job: 'running', 'pending', 'finished', 'failed' or 'cancelled'."""
        if self.job_id:
            self._query_slurm()
            s = (self._slurm_state or "").upper()
            if s in ("PENDING", "CONFIGURING", "REQUEUED"):
                return "pending"
            if s in ("RUNNING", "COMPLETING"):
                return "running"
            if s.startswith("CANCELLED"):
                return "cancelled"
            if s in ("COMPLETED", "FINISHED"):
                return "finished"
            return "failed"
        code = self.proc.poll()
        if code is None:
            return "running"
        if code == 0:
            return "finished"
        if code < 0:
            return "cancelled"
        return "failed"

    @property
    def active(self):
        """Whether the job is running or pending."""
        return self.state in ("running", "pending")

    @property
    def description(self):
        """One-line description: kind, state, Slurm job id or pid, exit code."""
        what = "slurm job %s" % self.job_id if self.job_id else "pid %d" % self.proc.pid
        code = ""
        if self.proc is not None and self.proc.poll() not in (None, 0):
            code = ", exit code %d" % self.proc.returncode
        return "%s %s (%s%s)" % (self.kind, self.state, what, code)

    def stop(self):
        """Cancel the Slurm job, or stop the process group (SIGTERM, then SIGKILL after 5 s)."""
        if self.job_id:
            subprocess.run(["scancel", self.job_id], env=clean_env(), check=False)
            self._slurm_checked = 0.0
            return
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=5)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)


class Driver:
    """Starts and tracks one build and one run at a time."""

    def __init__(self):
        self.jobs = {}

    def busy(self, kind):
        """Whether a job of this kind ("build" or "run") is running or pending."""
        job = self.jobs.get(kind)
        return job is not None and job.active

    @staticmethod
    def _launch(kind, script, log, cwd):
        """Run a shell script in a new process group, with its output in `log`."""
        with open(log, "w", encoding="utf-8") as out:
            # the job outlives this call
            proc = subprocess.Popen(  # pylint: disable=consider-using-with
                ["bash", script], cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=clean_env(), start_new_session=True,
            )
        return Job(kind, log, cwd, proc=proc)

    def start_build(self, s, configure=False, build=True):
        """Configure and/or build, on this node or as a Slurm job on a compute node (build_launcher).

        Return (ok, message).
        """
        if self.busy("build"):
            return False, "a build is already running"
        if not os.path.isfile(os.path.join(s.source, "CMakeLists.txt")):
            return False, "no CMakeLists.txt in %s" % s.source
        os.makedirs(s.build, exist_ok=True)
        if not os.path.isfile(os.path.join(s.build, "CMakeCache.txt")):
            configure = True
        if s.environment_problem():
            return False, s.environment_problem()
        if configure and s.gpu and not s.kokkos_arch_gpu:
            return False, ("choose the GPU architecture (Kokkos_ARCH, e.g. AMPERE80 for an A100, AMD_GFX90A for "
                           "an MI250X): the Kokkos built by canoP is compiled for it, and a build node has no GPU "
                           "to find it")
        jobs = max(1, int(s.build_jobs))
        # CMAKE_BUILD_PARALLEL_LEVEL: also the jobs of the Kokkos that canoP builds when it configures
        lines = [s.environment(), "export CMAKE_BUILD_PARALLEL_LEVEL=%d" % jobs, "set -x"]
        if configure:
            if s.python_args():
                lines += PYTHON_SETUP
            lines.append("cmake -B %s -S %s %s %s %s" % (shlex.quote(s.build), shlex.quote(s.source), s.cmake_args(),
                                                         s.python_args(), s.compiler_args()))
        if build:
            lines.append(
                "cmake --build %s --parallel %d --target %s" % (shlex.quote(s.build), jobs, shlex.quote(s.exe_name))
            )
        lines.append('echo "=== canoP build finished ==="')
        what = "configure + build" if configure and build else "configure" if configure else "build"
        log = os.path.join(s.build, BUILD_LOG)

        if s.build_launcher == "sbatch":
            header = [
                "#!/bin/bash",
                "#SBATCH --job-name=canoP_build",
                "#SBATCH --output=%s" % BUILD_LOG,
                "#SBATCH --ntasks=1",
                "#SBATCH --cpus-per-task=%d" % jobs,
            ]
            script = os.path.join(s.build, "canoP_build.slurm")
            _write_script(script, header + s.build_slurm_options.splitlines() + ["set -e"] + lines)
            # the previous log would be shown until the job starts
            if os.path.exists(log):
                os.remove(log)
            try:
                res = subprocess.run(["sbatch", script], cwd=s.build, env=clean_env(), capture_output=True,
                                     text=True, timeout=60, check=False)
            except (OSError, subprocess.TimeoutExpired) as err:
                return False, "sbatch failed: %s" % err
            if res.returncode != 0:
                return False, "sbatch failed: %s%s" % (res.stdout, res.stderr)
            m = re.search(r"(\d+)", res.stdout)
            if not m:
                return False, "cannot read the job id from sbatch: %s" % res.stdout
            self.jobs["build"] = Job("build", log, s.build, job_id=m.group(1))
            return True, "%s submitted (slurm job %s, %d cores), log %s" % (what, m.group(1), jobs, log)

        script = os.path.join(s.build, "canoP_build.sh")
        _write_script(script, ["#!/bin/bash", "set -e"] + lines)
        job = self._launch("build", script, log, s.build)
        self.jobs["build"] = job
        return True, "%s started (pid %d), log %s" % (what, job.proc.pid, job.log)

    @staticmethod
    def run_command(s, exe, ini_name):
        """Command line of the solver for the launcher of the settings."""
        cmd = "%s --ini %s %s" % (shlex.quote(exe), shlex.quote(ini_name), s.extra_args)
        if s.launcher == "mpirun":
            cmd = "mpirun -np %d %s" % (s.nprocs, cmd)
        elif s.launcher in ("srun", "sbatch"):
            cpus = " -c %d" % s.omp_threads if s.omp_threads > 0 else ""
            if s.gpu and s.gpu_request == "gpus-per-task":
                cpus += " --gpus-per-task=%d --gpu-bind=closest" % max(1, s.gpus_per_task)
            cmd = "srun -n %d%s %s" % (s.nprocs, cpus, cmd)
        return cmd.strip()

    def start_run(self, s, ini_text, name):
        """Write <run dir>/<name>.ini and start the solver; return (ok, message)."""
        if self.busy("run"):
            return False, "a run is already going on, stop it first"
        if self.busy("build"):
            return False, "a build is running, wait for it to finish"
        exe = s.executable()
        if exe is None:
            return False, "no %s executable in %s, build first" % (s.exe_name, os.path.join(s.build, "src"))
        if not ini_text.strip():
            return False, "the parameter file is empty"
        if s.environment_problem():
            return False, s.environment_problem()
        run_dir = s.run_directory(name)
        os.makedirs(run_dir, exist_ok=True)
        ini_name = name + ".ini"
        with open(os.path.join(run_dir, ini_name), "w", encoding="utf-8") as fd:
            fd.write(ini_text if ini_text.endswith("\n") else ini_text + "\n")
        out_dir = ini_get(ini_text, "output", "outputDir", "./") or "./"
        os.makedirs(os.path.join(run_dir, out_dir), exist_ok=True)

        body = [s.environment()]
        if s.omp_threads > 0:
            body += [
                "export OMP_NUM_THREADS=%d" % s.omp_threads,
                "export OMP_PROC_BIND=spread OMP_PLACES=threads",
            ]
        body += ["cd %s" % shlex.quote(run_dir), "set -x", self.run_command(s, exe, ini_name)]
        log = os.path.join(run_dir, RUN_LOG)

        if s.launcher == "sbatch":
            header = [
                "#!/bin/bash",
                "#SBATCH --job-name=%s" % name,
                "#SBATCH --output=%s" % RUN_LOG,
                "#SBATCH --ntasks=%d" % s.nprocs,
            ]
            if s.omp_threads > 0:
                header.append("#SBATCH --cpus-per-task=%d" % s.omp_threads)
            if s.gpu:
                ngpus = max(1, s.gpus_per_task)
                header.append({"gres": "#SBATCH --gres=gpu:%d",
                               "gpus-per-node": "#SBATCH --gpus-per-node=%d"}.get(s.gpu_request,
                                                                                  "#SBATCH --gpus-per-task=%d")
                              % ngpus)
            script = os.path.join(run_dir, "canoP_job.slurm")
            _write_script(script, header + s.slurm_options.splitlines() + body)
            # the previous log would be shown until the job starts
            if os.path.exists(log):
                os.remove(log)
            try:
                res = subprocess.run(
                    ["sbatch", script], cwd=run_dir, env=clean_env(),
                    capture_output=True, text=True, timeout=60, check=False)
            except (OSError, subprocess.TimeoutExpired) as err:
                return False, "sbatch failed: %s" % err
            if res.returncode != 0:
                return False, "sbatch failed: %s%s" % (res.stdout, res.stderr)
            m = re.search(r"(\d+)", res.stdout)
            if not m:
                return False, "cannot read the job id from sbatch: %s" % res.stdout
            with open(os.path.join(run_dir, "canoP_job.id"), "w", encoding="utf-8") as fd:
                fd.write(m.group(1) + "\n")
            self.jobs["run"] = Job("run", log, run_dir, job_id=m.group(1))
            return True, "%s, run directory %s" % (res.stdout.strip(), run_dir)

        script = os.path.join(run_dir, "canoP_run.sh")
        _write_script(script, ["#!/bin/bash", "set -e"] + body)
        job = self._launch("run", script, log, run_dir)
        self.jobs["run"] = job
        return True, "run started (pid %d) in %s" % (job.proc.pid, run_dir)

    def stop(self):
        """Stop the active run and build; return a message."""
        stopped = []
        for kind in ("run", "build"):
            job = self.jobs.get(kind)
            if job is not None and job.active:
                job.stop()
                stopped.append(kind)
        return "stopped: " + ", ".join(stopped) if stopped else "nothing to stop"


def kokkos_options(source):
    """Backends and architectures that canoP can be built with.

    Return {"backends": [...], "host": [(name, label)], "Cuda": [...], "HIP": [...], "SYCL": [...]}:
    the backends of the shared Kokkos that canoP builds for pykokkos (OpenMP, Cuda or HIP), with the
    architectures found in the Kokkos sources.
    """
    out = {"backends": list(PYKOKKOS_BACKENDS), "host": [], "Cuda": [], "HIP": [], "SYCL": []}
    o = kalypsso_kokkos_options(source)
    out["host"], out["Cuda"], out["HIP"] = o["host"], o["Cuda"], o["HIP"]
    return out


def kalypsso_kokkos_options(source):
    """Backends and architectures of the Kokkos shipped with kalypsso-core, read in its CMake files.

    Same form as kokkos_options.
    """
    out = {"backends": [], "host": [], "Cuda": [], "HIP": [], "SYCL": []}
    for path in glob.glob(os.path.join(glob.escape(source), "external", "*", "cmake", "build_or_find_kokkos.cmake")):
        with open(path, encoding="utf-8", errors="replace") as fd:
            m = re.search(r"KOKKOS_BACKEND\s+PROPERTY\s+STRINGS\s+([^)]*)\)", fd.read())
        if m:
            out["backends"] = [b for b in re.findall(r'"([^"]+)"', m.group(1)) if b != "Undefined"]
    arch = glob.glob(os.path.join(glob.escape(source), "external", "*", "external", "kokkos", "cmake",
                                  "kokkos_arch.cmake")) + \
        glob.glob(os.path.join(glob.escape(source), "external", "kokkos", "cmake", "kokkos_arch.cmake"))
    if arch:
        with open(arch[0], encoding="utf-8", errors="replace") as fd:
            text = fd.read()
        out["host"] = re.findall(r'^declare_and_check_host_arch\((\w+)\s+"([^"]*)"\)', text, re.M)
        for name, label, show in re.findall(r'^kokkos_arch_option\((\w+)\s+GPU\s+"([^"]*)"\s+"(\w+)"\)', text,
                                            re.M):
            key = {"KOKKOS_SHOW_CUDA_ARCHS": "Cuda", "KOKKOS_SHOW_SYCL_ARCHS": "SYCL"}.get(show)
            if key:
                out[key].append((name, label))
        lists = {k: [] for k in ("SUPPORTED_AMD_GPUS", "SUPPORTED_AMD_ARCHS")}
        for key, values in re.findall(r"list\(APPEND\s+(SUPPORTED_AMD_GPUS|SUPPORTED_AMD_ARCHS)\s+([^)]*)\)", text):
            lists[key] += values.split()
        out["HIP"] = [(a, "AMD GPU %s" % g) for a, g in zip(lists["SUPPORTED_AMD_ARCHS"], lists["SUPPORTED_AMD_GPUS"])]
    if not out["backends"]:
        out["backends"] = ["OpenMP"]
    return out


@functools.lru_cache(maxsize=1)
def slurm_partitions_info():
    """Slurm partitions, read once with sinfo, or [] without Slurm.

    Each is {"name", "default", "gpus" (per node), "limit" (time limit), "seconds", "cpus" (per node),
    "nodes", "gres"}.
    """
    try:
        q = subprocess.run(["sinfo", "-h", "-o", "%P|%G|%l|%c|%D"], env=clean_env(), capture_output=True,
                           text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    parts = []
    for line in q.stdout.splitlines():
        name, gres, limit, cpus, nodes = (line.split("|") + [""] * 4)[:5]
        default = name.endswith("*")
        name = name.rstrip("*")
        if name and name not in [p["name"] for p in parts]:
            m = re.search(r"gpu(?::[\w.-]+)?:(\d+)", gres)
            parts.append({"name": name, "default": default, "gpus": int(m.group(1)) if m else 0, "limit": limit,
                          "seconds": _seconds(limit), "cpus": cpus.rstrip("+"), "nodes": nodes,
                          "gres": "" if gres == "(null)" else gres})
    return parts


def _duration(seconds):
    """A time limit as shown to the user, in the language of the studio: 30 min, 1 h, 1 j 12 h, sans limite."""
    if seconds == float("inf"):
        return tr("sans limite")
    d, r = divmod(int(seconds), 86400)
    h, r = divmod(r, 3600)
    m = r // 60
    return " ".join(x for x in (tr("%d j") % d if d else "", "%d h" % h if h else "", "%d min" % m if m else "")
                    if x) or "0 min"


def slurm_partitions():
    """Slurm partitions as [(name, gres)], or [] without Slurm."""
    return [(p["name"], p["gres"]) for p in slurm_partitions_info()]


def slurm_partitions_text():
    """One line per Slurm partition with its limits, in the language of the studio, or [] without Slurm.

    E.g. 'gpua100 : 1 j max, 9 nœuds de 32 cœurs, 4 GPU par nœud'; the default partition is marked by *.
    """
    out = []
    for p in slurm_partitions_info():
        words = ["%s max" % _duration(p["seconds"])]
        if p["nodes"] and p["cpus"]:
            words.append(tr("%s nœuds de %s cœurs") % (p["nodes"], p["cpus"]))
        if p["gpus"]:
            words.append(tr("%d GPU par nœud") % p["gpus"])
        out.append(tr("%s%s : %s") % (p["name"], " *" if p["default"] else "", ", ".join(words)))
    return out


def slurm_jobs_alive(root):
    """Ids of the Slurm jobs recorded under `root` (canoP_job.id files) that are pending or running."""
    ids = []
    for path in glob.glob(os.path.join(glob.escape(root), "**", "canoP_job.id"), recursive=True):
        try:
            with open(path, encoding="utf-8") as fd:
                ids.append(fd.read().strip())
        except OSError:
            pass
    ids = [i for i in ids if i.isdigit()]
    if not ids:
        return []
    try:
        q = subprocess.run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i"],
                           env=clean_env(), capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return q.stdout.split()


def clear_directory(path, source):
    """Delete everything inside `path`, keeping the directory itself; return (ok, message in the studio's language).

    Refused for /, the home directory, a directory that holds the sources, and a directory with
    active Slurm jobs.
    """
    path = os.path.realpath(path)
    source = os.path.realpath(source)
    home = os.path.realpath(os.path.expanduser("~"))
    if not os.path.isdir(path):
        return True, tr("%s n'existe pas, rien à supprimer") % path
    if path in ("/", home) or path == source or source.startswith(path + os.sep):
        return False, tr("refusé : %s contient les sources ou est un répertoire système") % path
    jobs = slurm_jobs_alive(path)
    if jobs:
        return False, tr("refusé : job(s) Slurm encore actif(s) dans %s : %s") % (path, ", ".join(jobs))
    errors = []
    for name in os.listdir(path):
        entry = os.path.join(path, name)
        try:
            if os.path.isdir(entry) and not os.path.islink(entry):
                shutil.rmtree(entry)
            else:
                os.remove(entry)
        except OSError as err:
            errors.append(str(err))
    if errors:
        return False, tr("suppression incomplète dans %s : %s") % (path, errors[0])
    return True, tr("%s vidé") % path


def xdmf_complete(path):
    """True if an xmf file has been fully written (closing </Xdmf> tag present)."""
    try:
        with open(path, "rb") as fd:
            fd.seek(0, os.SEEK_END)
            fd.seek(max(0, fd.tell() - 256))
            return b"</Xdmf>" in fd.read()
    except OSError:
        return False


def live_xdmf_main(main):
    """Build a temporal collection of the outputs already complete while the run is going.

    canoP writes the closing tags of <prefix>_main.xmf only at the end of the run, and its includes
    stay in a stdio buffer until then. The hidden collection, next to it, includes the per-iteration
    xmf files that are complete. Return its path, or None if there is none.
    """
    prefix = main[: -len("_main.xmf")]
    live = os.path.join(os.path.dirname(main), "." + os.path.basename(prefix) + "_studio_live.xmf")
    steps = [f for f in sorted(glob.glob(glob.escape(prefix) + "_iter*.xmf")) if xdmf_complete(f)]
    if not steps:
        return None
    text = "".join(
        ['<?xml version="1.0" ?>\n<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>\n',
         '<Xdmf xmlns:xi="http://www.w3.org/2001/XInclude" Version="2.0">\n',
         '  <Domain Name="MainTimeSeries">\n',
         '    <Grid Name="MainTimeSeries" GridType="Collection" CollectionType="Temporal">\n']
        + ['      <xi:include href="%s" xpointer="xpointer(//Xdmf/Domain/Grid)" />\n'
           % os.path.basename(f) for f in steps]
        + ["    </Grid>\n  </Domain>\n</Xdmf>\n"])
    try:
        with open(live, encoding="utf-8") as fd:
            if fd.read() == text:
                return live  # unchanged: keep the mtime so the reader is not reopened
    except OSError:
        pass
    try:
        tmp = live + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fd:
            fd.write(text)
        os.replace(tmp, live)
    except OSError:
        return None
    return live


def output_prefix(ini_text, directory=None):
    """Prefix of the outputs of an ini.

    canoP writes io.output_prefix ("output" by default) into output.outputPrefix; runs of earlier
    canoP versions set output.outputPrefix directly. With the output directory, return the first of
    these prefixes whose files are there (else the first one).
    """
    names = []
    for name in (ini_get(ini_text, "io", "output_prefix", ""), ini_get(ini_text, "output", "outputPrefix", ""),
                 "output"):
        if name and name not in names:
            names.append(name)
    if directory:
        for name in names:
            if glob.glob(os.path.join(glob.escape(directory), glob.escape(name) + "_*.xmf")):
                return name
    return names[0]


def result_files(run_dir, ini_text, name):
    """Return ('xdmf', [main xmf]), ('vtu', [files]) or (None, []) for the outputs of a run.

    While a run is writing, the xdmf entry is a temporary collection of the outputs already complete
    (see live_xdmf_main).
    """
    out_dir = ini_get(ini_text, "output", "outputDir", "./") or "./"
    base = os.path.normpath(os.path.join(run_dir, out_dir))
    prefix = output_prefix(ini_text, base)
    main = os.path.join(base, prefix + "_main.xmf")
    if os.path.isfile(main) and xdmf_complete(main):
        try:  # run over: drop the temporary collection
            os.remove(os.path.join(base, "." + os.path.basename(prefix) + "_studio_live.xmf"))
        except OSError:
            pass
        return "xdmf", [main]
    live = live_xdmf_main(main)
    if live:
        return "xdmf", [live]
    vtus = sorted(glob.glob(os.path.join(base, prefix + "_time*.pvtu")))
    if not vtus:
        vtus = sorted(glob.glob(os.path.join(base, prefix + "_time*_mpi*.vtu")))
    if vtus:
        return "vtu", vtus
    xmfs = sorted(x for x in glob.glob(os.path.join(base, prefix + "*.xmf")) if x != main)
    if xmfs:
        return "xdmf", [xmfs[-1]]
    return None, []
