# SPDX-FileCopyrightText: 2025 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Host side of the physics written with pykokkos: parameters of the run, options of a model (the
files of <model>/<category>/), files of the kernels and launch of the kernels.

An option of the input file names a file: callback.initial_condition = blast is
<model>/initial_conditions/blast.py, callback.hydrodynamics_flux = hllc_enabled is
<model>/hyperbolic_fluxes/hllc_enabled.py or hllc.py. A new file is a new option, nothing
else to change.

pykokkos compiles a kernel with the functions and classes of its file only: the file of each kernel
of a model is assembled from <model>/model.py, every file of the categories of options it
uses and its loop (loops.py), in <cache>/sources/<model>/<kernel>_<hash of the file>.py. The
functions of each file of option are renamed (initial_state of blast.py: initial_state_ic_blast),
and functions written here call the file of the option of the run, given to the kernel by its
index. A kernel is compiled once per model (at its first launch, in the cache, kept for the next
runs), again when a file of its categories changes.

Parameters: params(dim) of <model>/__init__.py and of the files of the initial and boundary
conditions return a dictionary {name: value}; the kernels read them with their names, in the
classes ModelParameters, ICParameters (ICParameters_<name> in the file of a kernel) and BCParameters
written from these names (parameters_class): mp.gravity_x, ip.radius, bp.P0, ... The names must
not depend on the input file (the classes of every option are in the kernels).
"""
import ast
import contextlib
import fcntl
import hashlib
import importlib
import importlib.util
import os
import re
import sys
import traceback

import numpy as np
import pykokkos as pk
import pykokkos.core.module_setup as _module_setup

from physics import jit as _jit

try:
    import canop_cpp as _settings  # embedded in canoP: the parameters are recorded by Settings
except ImportError:  # outside canoP (tests): defaults only
    _settings = None

AXES = "xyz"
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = HERE  # one directory per model, with its model.py


def get_real(section, key, default):
    return _settings.get_real(section, key, default) if _settings else default


def get_int(section, key, default):
    return _settings.get_int(section, key, default) if _settings else default


def get_string(section, key, default):
    return _settings.get_string(section, key, default) if _settings else default


# =============================================================================
# models and their options: the files of <model>/<category>/
# =============================================================================
def models():
    """the models: the directories of physics with a model.py"""
    return sorted(m for m in os.listdir(MODELS_DIR) if os.path.isfile(os.path.join(MODELS_DIR, m, "model.py")))


def options(model, category):
    """the names of the options of a category: the files of <model>/<category>/"""
    directory = os.path.join(MODELS_DIR, model, category)
    if not os.path.isdir(directory):
        return []
    return sorted(f[:-3] for f in os.listdir(directory) if f.endswith(".py") and not f.startswith("_"))


def find_option(model, category, name):
    """the file of the option name of a category: <name>.py, or <name without _enabled>.py (names of
    canoP-legacy); None if there is none"""
    available = options(model, category)
    for candidate in (name, name[:-len("_enabled")] if name.endswith("_enabled") else None):
        if candidate in available:
            return candidate
    return None


def select(model, categories, key, default, optional):
    """the option callback.<key>: (category, file name), None for "none" when optional"""
    name = get_string("callback", key, default)
    if optional and name == "none":
        return None
    for category in categories:
        found = find_option(model, category, name)
        if found:
            return category, found
    valid = (["none"] if optional else []) + [o for c in categories for o in options(model, c)]
    raise ValueError("callback.%s = %s is not available for the model %s (valid values: %s; a new value is a file "
                     "physics/%s/%s/<name>.py)" % (key, name, model, ", ".join(valid), model, categories[0]))


def variables(model, dim):
    """the variables of a model (variables of its __init__.py), with its output fields: the
    conservative variables, the primitive ones of another name, the derived ones (fields:
    [(name, kind 0 conservative / 1 primitive / 2 derived, index)])"""
    v = dict(importlib.import_module("physics." + model).variables(dim))
    fields = [(n, 0, i) for i, n in enumerate(v["conservative"])]
    fields += [(n, 1, i) for i, n in enumerate(v["primitive"]) if n not in v["conservative"]]
    fields += [(n, 2, i) for i, n in enumerate(v.get("derived", []))]
    v["fields"] = fields
    return v


def list_options(model, dim):
    """the options of a model and their valid values (canoP --list)"""
    def names(*categories, none=False):
        return ", ".join((["none"] if none else []) + [o for c in categories for o in options(model, c)])
    return [("callback.hydrodynamics_flux", names("hyperbolic_fluxes", none=True)),
            ("callback.viscosity_flux, callback.conductivity_flux", names("diffusion_fluxes", none=True)),
            ("callback.gravity_term, callback.pressure_relaxation_term, callback.velocity_relaxation_term",
             names("sources", "relaxations", none=True)),
            ("callback.initial_condition", names("initial_conditions")),
            ("callback.boundary_condition", names("boundary_conditions")),
            ("callback.refine_condition", names("refine_conditions")),
            ("io.write_variables", ", ".join(f[0] for f in variables(model, dim)["fields"]))]


def _is_pk(node, text):
    return isinstance(node, (ast.FunctionDef, ast.ClassDef)) and any(
        ast.get_source_segment(text, d).startswith("pk.") for d in node.decorator_list)


def option_host(model, category, name):
    """the host side of an option (params, NEEDS_PRIMITIVE): its file without its functions written
    with pykokkos and without the import of the model (the classes of its kernels exist in the
    file of a kernel only)"""
    path = option_path(model, category, name)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    tree = ast.parse(text, filename=path)
    tree.body = [n for n in tree.body if not _is_pk(n, text) and not (isinstance(n, ast.ImportFrom) and n.level > 0)]
    namespace = {"__name__": "physics_option_%s_%s_%s" % (model, category, name), "__file__": path}
    # the host side of the file: what remains without its functions of pykokkos and relative imports
    exec(compile(tree, path, "exec"), namespace)  # pylint: disable=exec-used
    return namespace


@contextlib.contextmanager
def _defaults():
    """the parameters read with their default values, not recorded in the parameters of the run"""
    global _settings
    saved, _settings = _settings, None
    try:
        yield
    finally:
        _settings = saved


def parameter_names(model, category, name, dim):
    """the parameters of an option, with their default values (their names, for its class)"""
    host = option_host(model, category, name)
    if "params" not in host:
        return {}
    with _defaults():
        return host["params"](dim)


def option_path(model, category, name):
    return os.path.join(MODELS_DIR, model, category, name + ".py")


# =============================================================================
# views
# =============================================================================
_memory_space = []


def memory_space():
    """memory space of the arrays of canoP (canop_cpp.memory_space()): pk.HostSpace, pk.CudaSpace
    on a GPU. pykokkos takes the views in this space as they are in the kernels (no copy)."""
    if not _memory_space:
        name = getattr(_settings, "memory_space", lambda: "HostSpace")()
        _memory_space.append(getattr(pk, name))
    return _memory_space[0]


_views = {}


def view(a, dtype=np.float64):
    """pykokkos view on an array of canoP, given as a numpy array on its memory (no copy; device
    memory on a GPU, never read here). canoP gives a new numpy array at each call, on the same
    memory until the mesh changes: the view of the same memory (address, shape, type) is reused.
    Neither the numpy array nor the view owns the memory, so a view kept here keeps nothing alive."""
    assert a.dtype == dtype, (a.dtype, dtype)
    key = (a.__array_interface__["data"][0], a.shape, a.dtype.char)
    v = _views.get(key)
    if v is None:
        assert a.flags["C_CONTIGUOUS"], a.flags
        if len(_views) >= 64:  # views of previous meshes
            _views.clear()
        v = _views[key] = pk.array(a, space=memory_space(), layout=pk.LayoutRight)
    return v


def device_array(values, dtype):
    """a small array of the host object (parameters, options) in the memory of the arrays of canoP,
    where the kernels read it (copied once, kept by the view)"""
    a = np.ascontiguousarray(values, dtype=dtype)
    if memory_space() is not pk.HostSpace:
        a = _settings.device_copy(a)
    return pk.array(a, space=memory_space(), layout=pk.LayoutRight)


def params_view(values):
    """a small array of parameters (copied once, kept by the host object)"""
    return device_array([float(v) for v in values] or [0.0], np.float64)


def parameters_class(cls, function, view_name, params):
    """the class of named parameters cls of the kernels and the function that reads it in the view
    of the values view_name, from the dictionary params {name: value} (int values, not bool: int
    fields)"""
    fields = ([(k, "int" if isinstance(v, int) and not isinstance(v, bool) else "float") for k, v in params.items()]
              or [("unused", "float")])
    init = ", ".join("%s: %s" % f for f in fields)
    body = "\n".join("        self.%s: %s = %s" % (k, t, k) for k, t in fields)
    reads = ", ".join(("int(%s[%d])" if t == "int" else "%s[%d]") % (view_name, i) for i, (_, t) in enumerate(fields))
    return ["@pk.classtype\nclass %s:\n    def __init__(self, %s):\n%s" % (cls, init, body),
            "@pk.function\ndef %s(%s: pk.View1D[pk.double]) -> %s:\n    return %s(%s)"
            % (function, view_name, cls, cls, reads)]


# =============================================================================
# files of the kernels
# =============================================================================
class Piece(str):
    """the source of a function or class of pykokkos with its origin (file, first line): the errors of
    pykokkos in the file of a kernel are given at the lines of the files of the physics (jit.py)"""
    origin = None


def _piece(src, origin):
    piece = Piece(src)
    piece.origin = origin
    return piece


def entities(path, rename=None):
    """the functions and classes of pykokkos of a file (without its imports and its host side), the
    functions of rename renamed"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    res = []
    for node in ast.parse(text, filename=path).body:
        if _is_pk(node, text):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            src = "\n".join(lines[start:node.end_lineno])
            for old, new in (rename or {}).items():
                src = re.sub(r"\bdef %s\(" % old, "def %s(" % new, src)
            res.append(_piece(src, (path, start + 1)))
    return res


def option_entities(path, suffix, classes=None):
    """the functions and classes of pykokkos of the file of an option, its functions renamed
    <function>_<suffix> (definitions and calls), its classes renamed by classes {old: new}"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    functions = [n.name for n in ast.parse(text, filename=path).body
                 if _is_pk(n, text) and isinstance(n, ast.FunctionDef)]
    res = []
    for piece in entities(path):
        src = piece
        for name in functions:
            src = re.sub(r"\b%s(?=\()" % name, "%s_%s" % (name, suffix), src)
        for old, new in (classes or {}).items():
            src = re.sub(r"\b%s\b" % old, new, src)
        res.append(_piece(src, piece.origin))
    return res


def loop(names):
    """functions of loops.py"""
    path = os.path.join(HERE, "loops.py")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    found = {}
    for node in ast.parse(text, filename=path).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            found[node.name] = _piece("\n".join(lines[start:node.end_lineno]), (path, start + 1))
    return [found[n] for n in names]


def kernel_source(model, kernel, classes, parts, glue):
    """the file of a kernel: the classes of named parameters, model.py, the files of the options
    (parts: (title, functions and classes)), the functions glue, the loop of the kernel; and the
    segments of its lines that come from the files of the physics (first line, last line, file, its
    line for the first one)"""
    blocks = [("named parameters (common.parameters_class)", list(classes)),
              ("%s/model.py" % model, entities(os.path.join(MODELS_DIR, model, "model.py")))]
    for title, pieces in parts:
        blocks.append(("%s/%s" % (model, title), pieces))
    if glue:
        blocks.append(("calls of the options of the run (common.Physics)", list(glue)))
    blocks.append(("loops.py", loop(["cell_index", "bit", kernel])))
    text = ('"""The kernel %s of the model %s, assembled by physics.common.kernel_module (generated:\n'
            'edit the files of the model and loops.py)."""\nimport math\n\nimport pykokkos as pk\n\n\n'
            % (kernel, model))
    segments = []
    for title, pieces in blocks:
        text += "# %s\n# %s\n# %s\n" % ("=" * 77, title, "=" * 77)
        for k, piece in enumerate(pieces):
            if k:
                text += "\n\n\n"
            origin = getattr(piece, "origin", None)
            if origin:
                first = text.count("\n") + 1
                segments.append((first, first + piece.count("\n"), origin[0], origin[1]))
            text += piece
        text += "\n\n\n"
    return text.rstrip("\n") + "\n", segments


def kernel_module(model, kernel, classes, parts=(), glue=()):
    """the workunit of a kernel, assembled in <cache>/sources/<model>/<kernel>_<hash>.py (a file per
    content: the runs with other options never change it)"""
    text, segments = kernel_source(model, kernel, classes, parts, glue)
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    directory = os.path.join(_module_setup.BASE_DIR, "sources", model)
    path = os.path.join(directory, "%s_%s.py" % (kernel, digest))
    _jit.register_source(path, segments)
    if not os.path.exists(path):
        os.makedirs(directory, exist_ok=True)
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    name = "physics_kernel_%s_%s_%s" % (model, kernel, digest)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:  # noqa: BLE001  (at the lines of the files of the physics)
            del sys.modules[name]
            raise _jit.PhysicsSourceError(_jit.translate_locations(traceback.format_exc())) from None
    return getattr(sys.modules[name], kernel)


# =============================================================================
# launch of the kernels
# =============================================================================
@contextlib.contextmanager
def _file_lock(path):
    """exclusive lock of a file, shared by the processes of a run (MPI) and of the tests (POSIX
    lock: shared by the nodes on GPFS)"""
    with open(path, "w", encoding="utf-8") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)


_launched = set()


def _first_launch(workunit, launch):
    """pykokkos compiles a kernel at its first launch, in the cache directory, and takes a kernel as
    compiled as soon as its directory exists: the first launch of each kernel in a process holds the
    lock of its file, so that the processes compile it once and never load a kernel being compiled.
    The next launches only use the kernel loaded in memory."""
    if workunit in _launched:
        return launch()
    with _file_lock(workunit.__code__.co_filename + ".lock"):
        try:
            res = launch()
        except _jit.PhysicsSourceError as error:  # its message only, without the calls in pykokkos
            raise _jit.PhysicsSourceError(str(error)) from None
        except _jit.TRANSLATION_ERRORS as error:
            raise _jit.PhysicsSourceError("pykokkos cannot translate the physics:\n" + str(error)) from None
        except SystemExit:  # pykokkos stops without message after printing its errors
            raise RuntimeError("pykokkos stopped at the compilation of %s (see the messages above)"
                               % workunit.__name__) from None
    _launched.add(workunit)
    return res


def run(n, workunit, **kwargs):
    """pk.parallel_for over n work items"""
    return _first_launch(workunit, lambda: pk.parallel_for(n, workunit, **kwargs))


def run_teams(league, team_size, workunit, **kwargs):
    """pk.parallel_for over league teams of team_size threads (pk.AUTO: chosen by Kokkos)"""
    return _first_launch(workunit, lambda: pk.parallel_for(pk.TeamPolicy(league, team_size), workunit, **kwargs))


def reduce_max(n, workunit, **kwargs):
    """pk.parallel_reduce (max) over n work items"""
    return _first_launch(workunit, lambda: pk.parallel_reduce(n, workunit, reducer=pk.Max, **kwargs))


# functions written for the options of the input file
def _function(signature, body):
    return "@pk.function\ndef %s:\n%s" % (signature, "\n".join("    " + line for line in (body or ["pass"])))


def _switch(index, cases, indent="    "):
    """if index == k: <lines of case k> for the cases {k: lines}"""
    lines = []
    for i, (k, body) in enumerate(cases.items()):
        lines.append("%s %s == %d:" % ("if" if i == 0 else "elif", index, k))
        lines += [indent + line for line in body]
    return lines


# categories of options: (directory, short name of the renamed functions, the option may be none)
CATEGORIES = {"initial_conditions": "ic", "boundary_conditions": "bc", "refine_conditions": "refine",
              "hyperbolic_fluxes": "hyp", "diffusion_fluxes": "diff", "sources": "src", "relaxations": "relax"}
_GRADIENTS = "ql: Prim, qr: Prim, gl0: Prim, gl1: Prim, gl2: Prim, gr0: Prim, gr1: Prim, gr2: Prim"
_GRADIENT_NAMES = "ql, qr, gl0, gl1, gl2, gr0, gr1, gr2"


class Physics:
    """the physics of a model for a run: options of the input file, parameters, kernels"""

    def __init__(self, model, dim, bx, xmin, length, periodic, scaling):
        self.model = model
        self.dim = dim
        self.bx = bx
        self.xmin = xmin
        self.length = length
        self.scaling = scaling
        self.ncells = bx**dim
        # the mesh, given by canoP after each change (update_mesh)
        self.num_owned = self.num_all = self.first_outside = self.num_outside = 0
        self.centers = self.dx = self.level = self.border = self.bc_in = self.bc_faces = None
        self.domain = params_view(list(xmin) + list(length))
        self.periodic = device_array([1 if periodic[d] else 0 for d in range(3)], np.int32)
        self.space_order = get_int("simulation", "space_order", 1)
        # variables and named parameters of the model: {name: value}
        self.vars = variables(model, dim)
        self.model_params = importlib.import_module("physics." + model).params(dim)
        self.options = {c: options(model, c) for c in CATEGORIES}

        # options of the run: index of the file in its category (from 1 for the options which may be
        # none, 0 for none)
        def index(selection, category, first):
            if selection is None or selection[0] != category:
                return 0
            return self.options[category].index(selection[1]) + first

        hyperbolic = select(model, ["hyperbolic_fluxes"], "hydrodynamics_flux", "none", True)
        self.hyperbolic = index(hyperbolic, "hyperbolic_fluxes", 1)
        # (order of canoP-legacy update_flux: the conductivity option, then the viscosity one)
        self.diffusion = [index(select(model, ["diffusion_fluxes"], key, "none", True), "diffusion_fluxes", 1)
                          for key in ("conductivity_flux", "viscosity_flux")]
        slots = [select(model, ["sources", "relaxations"], key, "none", True)
                 for key in ("gravity_term", "pressure_relaxation_term", "velocity_relaxation_term")]
        self.source_slots = [index(s, "sources", 1) for s in slots]
        self.relaxation_slots = [index(s, "relaxations", 1) for s in slots]
        initial = select(model, ["initial_conditions"], "initial_condition", "none", False)
        boundary = select(model, ["boundary_conditions"], "boundary_condition", "neuman", False)
        refine = select(model, ["refine_conditions"], "refine_condition", "any_gradient", False)
        self.initial = index(initial, "initial_conditions", 0)
        self.boundary = index(boundary, "boundary_conditions", 0)
        self.criterion = index(refine, "refine_conditions", 0)
        self.eps_refine = get_real("amr", "epsilon_refine", 0.01)
        self.eps_coarsen = get_real("amr", "epsilon_coarsen", 0.001)

        # named parameters of the options of the run: {name: value}
        ic = option_host(model, "initial_conditions", initial[1])
        self.ic_params = ic["params"](dim) if "params" in ic else {}
        bc = option_host(model, "boundary_conditions", boundary[1])
        self.bc_params = bc["params"](dim) if "params" in bc else {}
        self.refine_primitive = option_host(model, "refine_conditions", refine[1]).get("NEEDS_PRIMITIVE", True)

        # their values, given to the kernels (read by the classes of named parameters)
        self.par = params_view(self.model_params.values())
        self.ppar = params_view(self.ic_params.values())
        self.bpar = params_view(self.bc_params.values())

        # kernels: model.py, every file of the options of their categories, the loops
        self.K = self._kernels(initial[1], boundary[1])

    def _parts(self, category):
        """the files of a category: (title, functions and classes) of each, renamed"""
        short = CATEGORIES[category]
        classes = {"initial_conditions": "ICParameters", "boundary_conditions": "BCParameters"}.get(category)
        res = []
        for name in self.options[category]:
            renamed = {classes: "%s_%s" % (classes, name)} if classes else None
            res.append(("%s/%s.py" % (category, name),
                        option_entities(option_path(self.model, category, name), "%s_%s" % (short, name), renamed)))
        return res

    def _option_classes(self, category, cls, function, view_name, selected, values):
        """the classes of named parameters of every option of a category (the names of the parameters
        of the option of the run must be those of its defaults)"""
        res = []
        for name in self.options[category]:
            names = parameter_names(self.model, category, name, self.dim)
            if name == selected and list(names) != list(values):
                raise ValueError("physics/%s/%s/%s.py: the names of params depend on the input file (%s, %s)"
                                 % (self.model, category, name, list(names), list(values)))
            res += parameters_class("%s_%s" % (cls, name), "%s_%s" % (function, name), view_name, names)
        return res

    def _kernels(self, initial, boundary):
        m = self.model
        o = self.options
        model = parameters_class("ModelParameters", "model_parameters", "par", self.model_params)
        ic = self._option_classes("initial_conditions", "ICParameters", "ic_parameters", "ppar", initial,
                                  self.ic_params)
        bc = self._option_classes("boundary_conditions", "BCParameters", "bc_parameters", "bpar", boundary,
                                  self.bc_params)

        # calls of the option of the run, by its index
        initial_state = _function(
            "initial_state(initial: int, x: float, y: float, z: float, ppar: pk.View1D[pk.double], "
            "domain: pk.View1D[pk.double], dim: int) -> Prim",
            ["q: Prim = zero_prim()"] + _switch("initial", {
                k: ["ip%d: ICParameters_%s = ic_parameters_%s(ppar)" % (k, n, n),
                    "q = initial_state_ic_%s(x, y, z, ip%d, domain, dim)" % (n, k)]
                for k, n in enumerate(o["initial_conditions"])}) + ["return q"])
        ghost_state = _function(
            "ghost_state(boundary: int, face: int, xout: float, xa: float, ya: float, za: float, h: float, "
            "uadj: Cons, umirror: Cons, bpar: pk.View1D[pk.double], p: Params, dim: int) -> Cons",
            ["u: Cons = umirror"] + _switch("boundary", {
                k: ["bp%d: BCParameters_%s = bc_parameters_%s(bpar)" % (k, n, n),
                    "u = ghost_state_bc_%s(face, xout, xa, ya, za, h, uadj, umirror, bp%d, p, dim)" % (n, k)]
                for k, n in enumerate(o["boundary_conditions"])}) + ["return u"])
        wall_kind = _function(
            "wall_kind(boundary: int, face: int, x: float, y: float, z: float, h: float, bpar: pk.View1D[pk.double], "
            "dim: int) -> int",
            ["kind: int = 0"] + _switch("boundary", {
                k: ["bp%d: BCParameters_%s = bc_parameters_%s(bpar)" % (k, n, n),
                    "kind = wall_kind_bc_%s(face, x, y, z, h, bp%d, dim)" % (n, k)]
                for k, n in enumerate(o["boundary_conditions"])}) + ["return kind"])
        riemann = _function(
            "riemann(hyperbolic: int, qL: Prim, qR: Prim, uL: Cons, uR: Cons, p: Params, dim: int, GL: Cons, "
            "GR: Cons) -> None",
            _switch("hyperbolic", {k + 1: ["riemann_hyp_%s(qL, qR, uL, uR, p, dim, GL, GR)" % n]
                                   for k, n in enumerate(o["hyperbolic_fluxes"])}))
        diffusion_flux = _function(
            "diffusion_flux(diffusion: int, p: Params, %s, dim: int, F: Cons) -> None" % _GRADIENTS,
            _switch("diffusion", {k + 1: ["diffusion_flux_diff_%s(p, %s, dim, F)" % (n, _GRADIENT_NAMES)]
                                  for k, n in enumerate(o["diffusion_fluxes"])}))
        diffusion_inv_dt = _function(
            "diffusion_inv_dt(diffusion: int, q: Prim, p: Params, h: float, dim: int) -> float",
            ["res: float = -1.0"] + _switch("diffusion", {k + 1: ["res = inv_dt_diff_%s(q, p, h, dim)" % n]
                                                          for k, n in enumerate(o["diffusion_fluxes"])})
            + ["return res"])
        inv_dt = _function(
            "inv_dt(hyperbolic: int, diffusion0: int, diffusion1: int, q: Prim, p: Params, h: float, "
            "dim: int) -> float",
            ["invdt: float = -1.0",
             "if hyperbolic != 0:", "    invdt = pk.fmax(invdt, hyperbolic_inv_dt(q, p, h, dim))",
             "if diffusion0 != 0:", "    invdt = pk.fmax(invdt, diffusion_inv_dt(diffusion0, q, p, h, dim))",
             "if diffusion1 != 0:", "    invdt = pk.fmax(invdt, diffusion_inv_dt(diffusion1, q, p, h, dim))",
             "return invdt"])
        source = _function(
            "source(k: int, w: Cons, q: Prim, p: Params, dt: float, dim: int) -> None",
            _switch("k", {k + 1: ["source_src_%s(w, q, p, dt, dim)" % n] for k, n in enumerate(o["sources"])}))
        sources = _function(
            "sources(source0: int, source1: int, source2: int, w: Cons, q: Prim, p: Params, dt: float, "
            "dim: int) -> None",
            ["source(source%d, w, q, p, dt, dim)" % k for k in range(3)])
        relaxation = _function(
            "relaxation(k: int, w: Cons, qn: Prim, p: Params, dim: int) -> None",
            _switch("k", {k + 1: ["relaxation_relax_%s(w, qn, p, dim)" % n] for k, n in enumerate(o["relaxations"])}))
        relax = ["qn: Prim = cons_to_prim(w, p, dim)"]
        for k in range(3):
            relax += ["if relaxation%d != 0:" % k, "    relaxation(relaxation%d, w, qn, p, dim)" % k,
                      "    qn = cons_to_prim(w, p, dim)"]
        relaxations = _function(
            "relaxations(relaxation0: int, relaxation1: int, relaxation2: int, w: Cons, p: Params, dim: int) -> None",
            relax)
        indicator = _function(
            "indicator(criterion: int, Ug: pk.View3D[pk.double], Qg: pk.View3D[pk.double], iOct: int, ia: int, "
            "ib: int, dim: int) -> float",
            ["eps: float = 0.0"] + _switch("criterion", {
                k: ["eps = indicator_refine_%s(Ug, Qg, iOct, ia, ib, dim)" % n]
                for k, n in enumerate(o["refine_conditions"])}) + ["return eps"])

        nonconservative = _function("nonconservative() -> int",
                                    ['"""the left and right fluxes of a face differ (variables of __init__.py)"""',
                                     "return %d" % (1 if self.vars["nonconservative"] else 0)])
        diffusion = self._parts("diffusion_fluxes")
        boundaries = self._parts("boundary_conditions")
        return {
            "fields_kernel": kernel_module(m, "fields_kernel", model),
            "cons_to_prim_kernel": kernel_module(m, "cons_to_prim_kernel", model),
            "inv_dt_kernel": kernel_module(m, "inv_dt_kernel", model, diffusion, [diffusion_inv_dt, inv_dt]),
            "initial_condition_kernel": kernel_module(m, "initial_condition_kernel", model + ic,
                                                      self._parts("initial_conditions"), [initial_state]),
            "boundary_kernel": kernel_module(m, "boundary_kernel", model + bc, boundaries, [ghost_state]),
            "fluxes_kernel": kernel_module(m, "fluxes_kernel", model + bc,
                                           boundaries + self._parts("hyperbolic_fluxes") + diffusion,
                                           [nonconservative, wall_kind, riemann, diffusion_flux]),
            "refine_kernel": kernel_module(m, "refine_kernel", model, self._parts("refine_conditions"), [indicator]),
            "sources_kernel": kernel_module(m, "sources_kernel", model, self._parts("sources"), [source, sources]),
            "relaxations_kernel": kernel_module(m, "relaxations_kernel", model, self._parts("relaxations"),
                                                [relaxation, relaxations])}

    # ---- interface with canoP (src/python/Physics.h)
    def variables(self):
        """the variables of the model: names of the conservative and primitive variables, of the
        output fields, non-conservative products"""
        return {"conservative": list(self.vars["conservative"]), "primitive": list(self.vars["primitive"]),
                "fields": [f[0] for f in self.vars["fields"]], "nonconservative": bool(self.vars["nonconservative"])}

    def output_fields(self, U, Q, out, num_owned, fields):
        """the output fields of index fields (in variables()["fields"]) of the owned octants"""
        if num_owned > 0 and len(fields) > 0:
            kinds = device_array([self.vars["fields"][k][1] for k in fields], np.int32)
            indices = device_array([self.vars["fields"][k][2] for k in fields], np.int32)
            run(num_owned * self.ncells, self.K["fields_kernel"], U=view(U), Q=view(Q), out=view(out), kinds=kinds,
                indices=indices, par=self.par, nfields=len(fields), ncells=self.ncells, dim=self.dim)

    def needs_gradients(self):
        """the diffusion fluxes need the gradients of the primitive variables (slopes of canoP)"""
        return any(self.diffusion)

    def refine_needs_primitive(self):
        return bool(self.refine_primitive)

    def update_mesh(self, num_owned, num_all, first_outside, num_outside, centers, dx, level, border, bc_in, bc_faces):
        """after each change of the mesh: centers [octant][d][cell] (owned and MPI ghost octants),
        dx (every octant), level and faces at the border of the domain (bit f), the inside
        octant mirrored by each outside octant and the faces it borders"""
        self.num_owned = num_owned
        self.num_all = num_all
        self.first_outside = first_outside
        self.num_outside = num_outside
        self.centers = view(centers)
        self.dx = view(dx)
        self.level = view(level, np.int32)
        self.border = view(border, np.int32)
        self.bc_in = view(bc_in, np.int32)
        self.bc_faces = view(bc_faces, np.int32)

    def initial_condition(self, U, num_owned):
        run(num_owned * self.ncells, self.K["initial_condition_kernel"], U=view(U), centers=self.centers,
            par=self.par, ppar=self.ppar, domain=self.domain, initial=self.initial, ncells=self.ncells, dim=self.dim)

    def fill_boundaries(self, U):
        if self.num_outside > 0:
            run(self.num_outside * self.ncells, self.K["boundary_kernel"], U=view(U), centers=self.centers,
                dx=self.dx, bc_in=self.bc_in, bc_faces=self.bc_faces, par=self.par, bpar=self.bpar,
                domain=self.domain, boundary=self.boundary, first_out=self.first_outside, bx=self.bx, dim=self.dim)

    def cons_to_prim(self, U, Q, num):
        ncells = U.shape[2]
        if num > 0:
            run(num * ncells, self.K["cons_to_prim_kernel"], U=view(U), Q=view(Q), par=self.par, ncells=ncells,
                dim=self.dim)

    def max_inv_dt(self, U):
        res = -1.0
        for first, num in ((0, self.num_owned), (self.first_outside, self.num_outside)):
            if num > 0:
                res = max(res, reduce_max(num * self.ncells, self.K["inv_dt_kernel"], U=view(U), dx=self.dx,
                                          par=self.par, first=first, ncells=self.ncells, dim=self.dim,
                                          hyperbolic=self.hyperbolic, diffusion0=self.diffusion[0],
                                          diffusion1=self.diffusion[1]))
        return res

    def fluxes(self, dr, Ug, Qg, Sx, Sy, Sz, FL, FR, num_all, dt):
        nf = self.bx ** (self.dim - 1) * (self.bx + 1)
        run(num_all * nf, self.K["fluxes_kernel"], Ug=view(Ug), Qg=view(Qg), Sx=view(Sx), Sy=view(Sy), Sz=view(Sz),
            FL=view(FL), FR=view(FR), centers=self.centers, par=self.par, bpar=self.bpar, dx=self.dx,
            border=self.border, periodic=self.periodic, dr=dr, dim=self.dim, bx=self.bx, so2=self.space_order,
            boundary=self.boundary, hyperbolic=self.hyperbolic, diffusion0=self.diffusion[0],
            diffusion1=self.diffusion[1], dt=dt)

    def sources(self, Uin, Uout, num_owned, dt):
        if any(self.source_slots) and num_owned > 0:
            run(num_owned * self.ncells, self.K["sources_kernel"], Uin=view(Uin), Uout=view(Uout), par=self.par,
                ncells=self.ncells, dim=self.dim, dt=dt, source0=self.source_slots[0], source1=self.source_slots[1],
                source2=self.source_slots[2])

    def relaxations(self, Uold, Unew, num_owned, dt):
        if any(self.relaxation_slots) and num_owned > 0:
            run(num_owned * self.ncells, self.K["relaxations_kernel"], Unew=view(Unew), par=self.par,
                ncells=self.ncells, dim=self.dim, relaxation0=self.relaxation_slots[0],
                relaxation1=self.relaxation_slots[1], relaxation2=self.relaxation_slots[2])

    def refine_flags(self, Ug, Qg, flags, num_owned, level_min, level_max):
        """one team per octant: on a GPU a team is a block of threads, one per cell up to 128 (a team
        of the default size would leave most of its threads idle on small blocks); on the host the
        size chosen by Kokkos (one thread: the octant is one work item, as the other kernels)"""
        if num_owned <= 0:
            return
        size = pk.AUTO if memory_space() is pk.HostSpace else min(self.ncells, 128)
        run_teams(num_owned, size, self.K["refine_kernel"], Ug=view(Ug), Qg=view(Qg), flags=view(flags, np.int32),
                  level=self.level, level_min=level_min, level_max=level_max, eps_refine=self.eps_refine,
                  eps_coarsen=self.eps_coarsen, criterion=self.criterion, bx=self.bx, dim=self.dim)
