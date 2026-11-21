// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file LegacySettings.h
 * \brief Translate the canoP-legacy settings (sections simulation, amr, io, callback, param)
 *        into the parameters read by kalypsso-core (sections run, amr, mesh, output, ...).
 *
 * canoP-legacy refines cells (one cell per octant) while kalypsso refines blocks of
 * bx^dim cells: amr.min_refine and amr.max_refine are cell levels, the octree levels are
 * min_refine - log2(bx) and max_refine - log2(bx).
 */
#ifndef CANOP_SETTINGS_LEGACY_SETTINGS_H_
#define CANOP_SETTINGS_LEGACY_SETTINGS_H_

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <settings/Settings.h>

namespace canop
{

inline void
translate_legacy_settings(Settings & cm, int dim)
{
  // ---- time
  cm.setInteger("run", "dimension", dim);
  cm.setString("run", "solver_name", cm.getString("simulation", "model", "monofluid"));
  cm.setReal("run", "tBegin", cm.getReal("simulation", "tcurrent", 0.0));
  cm.setReal("run", "tEnd", cm.getReal("simulation", "tmax", 1.0));
  cm.setReal("hydro", "cfl", cm.getReal("simulation", "cfl", 0.9));
  if (not cm.has("run", "nstepmax"))
    cm.setInteger("run", "nstepmax", cm.getInteger("simulation", "nstepmax", 1000000000));
  cm.setString("hydro", "problem", cm.getString("callback", "initial_condition", "none"));

  // ---- mesh: canoP-legacy brick of ntree_x * ntree_y * ntree_z trees of length ltree
  const int bx = cm.getInteger("amr", "bx", 4);
  cm.setInteger("amr", "bx", bx);
  cm.setInteger("amr", "by", cm.getInteger("amr", "by", bx));
  cm.setInteger("amr", "bz", cm.getInteger("amr", "bz", dim == 3 ? bx : 1));
  const int log2_bx = static_cast<int>(std::lround(std::log2(bx)));
  if ((1 << log2_bx) != bx)
    throw std::runtime_error("amr.bx must be a power of 2");
  const int min_refine = cm.getInteger("amr", "min_refine", 4);
  const int max_refine = cm.getInteger("amr", "max_refine", min_refine);
  if (min_refine < log2_bx)
    throw std::runtime_error("amr.min_refine must be >= log2(amr.bx)");
  cm.setInteger("amr", "level_min", min_refine - log2_bx);
  cm.setInteger("amr", "level_max", max_refine - log2_bx);
  cm.setString("amr", "connectivity", "brick");
  cm.setBool("amr", "use_block_data", true);
  // canoP-legacy adapts the mesh at every time step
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
  // the canoP-legacy settings files have the 3D parameters
  for (int d = dim; d < 3; ++d)
  {
    cm.ignore("amr", std::string("ntree_") + comp[d]);
    cm.ignore("amr", std::string("periodic_") + comp[d]);
  }

  // ---- outputs
  cm.setInteger("run", "noutput", cm.getInteger("io", "save_count", 10));
  cm.setString("output", "outputPrefix", cm.getString("io", "output_prefix", "output"));
  if (cm.has("io", "write_variables"))
  {
    // "m, mV, P": trim the names and expand the vectors (mV -> mV_x, mV_y, mV_z)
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

  // ---- parameters of canoP-legacy without effect in canoP
  for (const char * key : { "statistics_level", "mesh_info", "single_precision" })
    cm.ignore("io", key);
  cm.ignore("amr", "min_quadrants");
}

} // namespace canop

#endif // CANOP_SETTINGS_LEGACY_SETTINGS_H_
