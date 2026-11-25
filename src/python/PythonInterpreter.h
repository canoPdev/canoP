// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file PythonInterpreter.h
 * \brief Embedded Python interpreter that runs the physics of the models (pykokkos).
 *
 * One interpreter per process, started by Physics (or by `--list`) and stopped by finalize() at
 * the end of main, before Kokkos is finalized: pykokkos uses the Kokkos runtime of canoP (the same
 * shared library) and must neither initialize nor finalize it.
 *
 * The Python code reads its parameters with the module `canop_cpp` (`get_real`, `get_int`,
 * `get_string`, `get_bool`), which records them in the Settings of the run like the parameters
 * read by the C++ code.
 */
#ifndef CANOP_PYTHON_PYTHON_INTERPRETER_H_
#define CANOP_PYTHON_PYTHON_INTERPRETER_H_

#include <string>
#include <utility>
#include <vector>

#include <settings/Settings.h>

namespace canop::python
{

//! Start the interpreter (once per process); the Python code reads its parameters in settings.
void
initialize(Settings const & settings);

//! Directory of the Python package `physics`: the environment variable `CANOP_PHYSICS_DIR` when
//! set (canoP studio sets it to the copy of the physics of each run), else `physics/` of the
//! sources of canoP.
std::string
physics_directory();

//! Names of the models: the directories of the package `physics`.
std::vector<std::string>
models();

//! Options of the physics of a model with their valid values (`--list`).
std::vector<std::pair<std::string, std::string>>
physics_options(std::string const & model, int dim);

//! Stop the interpreter if started (the Python objects must have been released).
void
finalize();

} // namespace canop::python

#endif // CANOP_PYTHON_PYTHON_INTERPRETER_H_
