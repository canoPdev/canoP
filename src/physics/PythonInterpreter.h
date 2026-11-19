// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file PythonInterpreter.h
 * \brief The Python interpreter embedded in canoP for the physics written with pykokkos
 *        (CANOP_ENABLE_PYKOKKOS).
 *
 * One interpreter per process, started by the first PykokkosPhysics and stopped by finalize(),
 * at the end of main, before Kokkos::finalize: pykokkos uses the Kokkos runtime of canoP (the
 * same shared library), it must neither initialize nor finalize it.
 *
 * The Python code reads its parameters with the module canop_cpp (get_real, get_int,
 * get_string, get_bool), which records them in the Settings of the run as the C++ code does.
 */
#ifndef CANOP_PHYSICS_PYTHON_INTERPRETER_H_
#define CANOP_PHYSICS_PYTHON_INTERPRETER_H_

#include <settings/Settings.h>

namespace canop::python
{

//! start the interpreter (once), the Python code reads its parameters in settings
void
initialize(Settings const & settings);

//! stop the interpreter, if started (the Python objects must have been released)
void
finalize();

} // namespace canop::python

#endif // CANOP_PHYSICS_PYTHON_INTERPRETER_H_
