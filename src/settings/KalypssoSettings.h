// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file KalypssoSettings.h
 * \brief Parameters of kalypsso-core from the canoP input file.
 *
 * The canoP input file has the sections `simulation`, `amr`, `io`, `physics` and the sections of
 * the parameters of the physics; kalypsso-core reads the sections `run`, `amr`, `mesh`, `output`,
 * `hydro` and `p4est_connectivity`.
 *
 * Blocks: kalypsso-core refines blocks of `bx * by (* bz)` cells. The cells are cubic: `by` and,
 * in 3D, `bz` are equal to `bx`.
 *
 * Refinement levels: `amr.min_refine` and `amr.max_refine` are cell levels (a uniform mesh of
 * level l has \f$ 2^l \f$ cells per tree along each direction). The octree levels
 * `amr.level_min` and `amr.level_max` are therefore `min_refine - log2(bx)` and
 * `max_refine - log2(bx)`.
 */
#ifndef CANOP_SETTINGS_KALYPSSO_SETTINGS_H_
#define CANOP_SETTINGS_KALYPSSO_SETTINGS_H_

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <settings/Settings.h>

namespace canop
{

/**
 * \brief Set the parameters of kalypsso-core from the canoP input file.
 *
 * - `simulation.tcurrent`, `tmax`, `cfl`, `nstepmax` -> `run.tBegin`, `run.tEnd`, `hydro.cfl`,
 *   `run.nstepmax`;
 * - `amr.bx`, `by`, `bz`: cells of a block per direction, `bz = 1` in 2D;
 * - `amr.min_refine`, `amr.max_refine` (cell levels) -> `amr.level_min`, `amr.level_max` (octree
 *   levels); AMR is disabled when they are equal;
 * - `amr.ntree_x`, `periodic_x`, ... and `ltree`: a brick of trees of length `ltree` ->
 *   `p4est_connectivity.nbrick_x`, `periodic_x`, ... and `mesh.scaling_factor`;
 * - `io.save_count`, `output_prefix`, `write_variables`, `restart_enabled`, `restart_filename` ->
 *   `run.noutput`, `output.outputPrefix`, `output.write_variables`, `run.restart_enabled`,
 *   `run.restart_filename`.
 *
 * The mesh is adapted at every time step (`amr.cycle_frequency = 1`) and outputs are written in
 * HDF5 into the working directory, unless the input file sets these parameters of kalypsso-core.
 *
 * \param cm  parameters of the run; the derived parameters are added to them
 * \param dim dimension (2 or 3)
 * \throws std::runtime_error if `amr.bx` is not a power of 2, if `amr.by` or (3D) `amr.bz` differs
 *         from `amr.bx`, or if `amr.min_refine < log2(amr.bx)`
 */
inline void
to_kalypsso_settings(Settings & cm, int dim)
{
  // ---- time
  cm.setInteger("run", "dimension", dim);
  cm.setString("run", "solver_name", cm.getString("simulation", "model", "onephase"));
  cm.setReal("run", "tBegin", cm.getReal("simulation", "tcurrent", 0.0));
  cm.setReal("run", "tEnd", cm.getReal("simulation", "tmax", 1.0));
  cm.setReal("hydro", "cfl", cm.getReal("simulation", "cfl", 0.9));
  if (not cm.has("run", "nstepmax"))
    cm.setInteger("run", "nstepmax", cm.getInteger("simulation", "nstepmax", 1000000000));
  cm.setString("hydro", "problem", cm.getString("physics", "initial_condition", "none"));

  // ---- mesh: a brick of ntree_x * ntree_y * ntree_z trees of length ltree, blocks of bx^dim cells
  const int bx = cm.getInteger("amr", "bx", 4);
  const int log2_bx = static_cast<int>(std::lround(std::log2(bx)));
  if ((1 << log2_bx) != bx)
    throw std::runtime_error("amr.bx must be a power of 2");
  // cubic cells: the length of a cell is computed from bx alone
  if (cm.getInteger("amr", "by", bx) != bx)
    throw std::runtime_error("amr.by must be equal to amr.bx (cubic cells)");
  if (dim == 3 and cm.getInteger("amr", "bz", bx) != bx)
    throw std::runtime_error("amr.bz must be equal to amr.bx (cubic cells)");
  cm.setInteger("amr", "bx", bx);
  cm.setInteger("amr", "by", bx);
  cm.setInteger("amr", "bz", dim == 3 ? bx : 1);
  const int min_refine = cm.getInteger("amr", "min_refine", 4);
  const int max_refine = cm.getInteger("amr", "max_refine", min_refine);
  if (min_refine < log2_bx)
    throw std::runtime_error("amr.min_refine must be >= log2(amr.bx)");
  cm.setInteger("amr", "level_min", min_refine - log2_bx);
  cm.setInteger("amr", "level_max", max_refine - log2_bx);
  cm.setString("amr", "connectivity", "brick");
  cm.setBool("amr", "use_block_data", true);
  // the mesh is adapted at every time step
  if (not cm.has("amr", "cycle_frequency"))
    cm.setInteger("amr", "cycle_frequency", 1);
  if (not cm.has("amr", "disable_first_amr_cycle"))
    cm.setBool("amr", "disable_first_amr_cycle", true);
  if (min_refine == max_refine)
    cm.setBool("amr", "amr_cycle_enabled", false);

  const char * comp[3] = { "x", "y", "z" };
  for (int d = 0; d < dim; ++d)
  {
    cm.setInteger("p4est_connectivity",
                  std::string("nbrick_") + comp[d],
                  cm.getInteger("amr", std::string("ntree_") + comp[d], 1));
    cm.setInteger("p4est_connectivity",
                  std::string("periodic_") + comp[d],
                  cm.getInteger("amr", std::string("periodic_") + comp[d], 0));
  }
  cm.setReal("mesh", "scaling_factor", cm.getReal("amr", "ltree", 1.0));
  // the parameters of the missing direction are accepted (input files shared by 2D and 3D)
  for (int d = dim; d < 3; ++d)
  {
    cm.ignore("amr", std::string("ntree_") + comp[d]);
    cm.ignore("amr", std::string("periodic_") + comp[d]);
  }
  if (dim == 2)
    cm.ignore("amr", "bz");

  // ---- outputs
  cm.setInteger("run", "noutput", cm.getInteger("io", "save_count", 10));
  cm.setString("output", "outputPrefix", cm.getString("io", "output_prefix", "output"));
  if (cm.has("io", "write_variables"))
  {
    // "m, mV, P": trimmed names, each with its components (mV -> mV, mV_x, mV_y in 2D); the
    // names that are not output fields are ignored, so a vector writes its components
    std::vector<std::string> names;
    std::string              list = cm.getString("io", "write_variables", "") + ",";
    size_t                   start = 0, pos;
    while ((pos = list.find(',', start)) != std::string::npos)
    {
      std::string name = list.substr(start, pos - start);
      start = pos + 1;
      name.erase(0, name.find_first_not_of(" \t"));
      name.erase(name.find_last_not_of(" \t") + 1);
      if (name.empty())
        continue;
      names.push_back(name);
      for (int d = 0; d < dim; ++d)
        names.push_back(name + "_" + comp[d]);
    }
    cm.setStringVector("output", "write_variables", names);
  }
  if (not cm.has("output", "hdf5_enabled"))
    cm.setBool("output", "hdf5_enabled", true);
  if (not cm.has("output", "outputDir"))
    cm.setString("output", "outputDir", "./");

  // ---- restart
  cm.setInteger("run", "restart_enabled", cm.getInteger("io", "restart_enabled", 0));
  cm.setString("run", "restart_filename", cm.getString("io", "restart_filename", ""));
}

} // namespace canop

#endif // CANOP_SETTINGS_KALYPSSO_SETTINGS_H_
