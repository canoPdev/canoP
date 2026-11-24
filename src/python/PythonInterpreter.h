// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file PythonInterpreter.h
 * \brief The Python interpreter embedded in canoP for the models written with pykokkos
 *        (physics/ of the sources).
 *
 * One interpreter per process, started by Physics (or --list) and stopped by finalize(),
 * at the end of main, before Kokkos::finalize: pykokkos uses the Kokkos runtime of canoP (the
 * same shared library), it must neither initialize nor finalize it.
 *
 * The Python code reads its parameters with the module canop_cpp (get_real, get_int,
 * get_string, get_bool), which records them in the Settings of the run as the C++ code does.
 */
#ifndef CANOP_PYTHON_PYTHON_INTERPRETER_H_
#define CANOP_PYTHON_PYTHON_INTERPRETER_H_

#include <string>
#include <utility>
#include <vector>

#include <settings/Settings.h>

namespace canop::python
{

//! start the interpreter (once), the Python code reads its parameters in settings
void
initialize(Settings const & settings);

//! the directory of the package physics: CANOP_PHYSICS_DIR of the environment when set (the copy of
//! the physics of a campaign of canoP studio, at the commit of its launch), else physics/ of the
//! sources of canoP
std::string
physics_directory();

//! the models: the directories of physics
std::vector<std::string>
models();

//! the options of the physics of a model, with their valid values (--list)
std::vector<std::pair<std::string, std::string>>
physics_options(std::string const & model, int dim);

//! stop the interpreter, if started (the Python objects must have been released)
void
finalize();

} // namespace canop::python

#endif // CANOP_PYTHON_PYTHON_INTERPRETER_H_
