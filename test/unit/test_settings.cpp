// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Translation of the canoP-legacy settings into the kalypsso parameters (LegacySettings.h).
 */
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "test_utils.h"

#include <settings/LegacySettings.h>

namespace canop
{
namespace test
{

//! parsed content of an ini file
inline kalypsso::ConfigMap
config(std::string const & content)
{
  const std::string filename = "canop_unit_test_settings.ini";
  {
    std::ofstream f(filename);
    f << content;
  }
  kalypsso::ConfigMap cm(filename);
  std::remove(filename.c_str());
  return cm;
}

TEST(LegacySettings, RefinementLevels)
{
  auto     c = config("[amr]\nmin_refine = 5\nmax_refine = 7\n");
  Settings cm(c);
  translate_legacy_settings(cm, 2);
  EXPECT_EQ(cm.getInteger("amr", "level_min", -1), 3);
  EXPECT_EQ(cm.getInteger("amr", "level_max", -1), 5);
  EXPECT_TRUE(cm.getBool("amr", "amr_cycle_enabled", true));

  auto     c2 = config("[amr]\nbx = 8\nmin_refine = 5\nmax_refine = 5\n");
  Settings cm2(c2);
  translate_legacy_settings(cm2, 3);
  EXPECT_EQ(cm2.getInteger("amr", "level_min", -1), 2);
  EXPECT_EQ(cm2.getInteger("amr", "bz", -1), 8);
  EXPECT_FALSE(cm2.getBool("amr", "amr_cycle_enabled", true));
}

TEST(LegacySettings, Errors)
{
  auto     c = config("[amr]\nbx = 6\n");
  Settings cm(c);
  EXPECT_THROW(translate_legacy_settings(cm, 2), std::runtime_error);
  auto     c2 = config("[amr]\nmin_refine = 1\n");
  Settings cm2(c2);
  EXPECT_THROW(translate_legacy_settings(cm2, 2), std::runtime_error);
  // unknown option values: the error lists the valid ones
  auto     c3 = config("[simulation]\nscalar_limiter = vanleer\n");
  Settings cm3(c3);
  try
  {
    SchemeOptions::read(cm3);
    FAIL() << "unknown limiter accepted";
  }
  catch (std::runtime_error const & e)
  {
    EXPECT_NE(std::string(e.what()).find("superbee"), std::string::npos) << e.what();
  }
}

TEST(LegacySettings, MeshAndTime)
{
  auto     c = config("[simulation]\ntmax = 0.3\ncfl = 0.4\n[amr]\nntree_x = 3\nperiodic_y = 1\nltree = 0.5\n");
  Settings cm(c);
  translate_legacy_settings(cm, 2);
  EXPECT_EQ(cm.getReal("run", "tEnd", 0.0), 0.3);
  EXPECT_EQ(cm.getReal("hydro", "cfl", 0.0), 0.4);
  EXPECT_EQ(cm.getInteger("p4est_connectivity", "nbrick_x", 0), 3);
  EXPECT_EQ(cm.getInteger("p4est_connectivity", "nbrick_y", 0), 1);
  EXPECT_EQ(cm.getInteger("p4est_connectivity", "periodic_y", 0), 1);
  EXPECT_EQ(cm.getReal("mesh", "scaling_factor", 0.0), 0.5);
}

TEST(LegacySettings, WriteVariables)
{
  auto     c = config("[io]\nwrite_variables = m , mV\n");
  Settings cm(c);
  translate_legacy_settings(cm, 2);
  const auto names = cm.config_map().getStringVector("output", "write_variables", std::vector<std::string>{});
  for (auto const & n : { "m", "mV", "mV_x", "mV_y" })
    EXPECT_TRUE(kalypsso::is_present(names, std::string(n))) << n;
}

//! record of the parameters read and parameters of the input file never read
TEST(Settings, Record)
{
  auto     c = config("[simulation]\ncfl = 0.4\nspace_ordre = 2\n[io]\nmesh_info = 1\n[output]\nhdf5_enabled = 0\n");
  Settings cm(c);
  translate_legacy_settings(cm, 2);
  SchemeOptions::read(cm);
  const auto unused = cm.unused();
  ASSERT_EQ(unused.size(), 1u);
  EXPECT_EQ(unused[0], "simulation.space_ordre");
  const auto str = cm.str();
  EXPECT_NE(str.find("cfl = 0.4\n"), std::string::npos) << str;
  EXPECT_NE(str.find("space_order = 1 ; default"), std::string::npos) << str;
  EXPECT_TRUE(cm.has("output", "hdf5_enabled"));
  EXPECT_FALSE(cm.has("output", "outputDir"));
}

} // namespace test
} // namespace canop
