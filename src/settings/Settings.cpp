// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Settings.cpp
 * \brief Implementation of Settings.
 */
#include <settings/Settings.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <sstream>

namespace canop
{

namespace
{

//! Lower case copy of s.
std::string
lower(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

//! section.key as stored by kalypsso::ConfigMap
std::string
full_key(std::string const & section, std::string const & key)
{
  return lower(section + "." + key);
}

//! v with 15 significant digits.
std::string
format(double v)
{
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.15g", v);
  return buf;
}

//! The key is read by kalypsso-core itself: whole sections, and some keys of the section amr.
bool
is_kalypsso_key(std::string const & k)
{
  static const char * sections[] = { "run.",      "output.",     "mesh.",   "hydro.", "p4est_connectivity.",
                                     "checkpoint.", "data_array.", "kokkos.", "mpi." };
  for (const char * s : sections)
    if (k.rfind(s, 0) == 0)
      return true;
  static const char * amr_keys[] = { "amr.alternating_direction_type",
                                     "amr.amr_cycle_enabled",
                                     "amr.amy_cycle_monitoring_enable",
                                     "amr.cell_centered_prolongation_type",
                                     "amr.connectivity",
                                     "amr.cycle_frequency",
                                     "amr.disable_first_amr_cycle",
                                     "amr.face_centered_prolongation_external_type",
                                     "amr.face_centered_prolongation_internal_type",
                                     "amr.geometry",
                                     "amr.level_max",
                                     "amr.level_min",
                                     "amr.load_balancing_frequency",
                                     "amr.num_amr_cycle_between_monitoring_print",
                                     "amr.use_block_data" };
  for (const char * a : amr_keys)
    if (k == a)
      return true;
  return false;
}

} // namespace

Settings::Settings(kalypsso::ConfigMap & cm)
  : m_cm(cm)
{
  // the keys of the input file: ConfigMap prints "section.key = value" lines
  std::ostringstream os;
  os << cm;
  std::istringstream is(os.str());
  std::string        line;
  while (std::getline(is, line))
  {
    const auto pos = line.find(" = ");
    if (pos != std::string::npos)
      m_input.insert(lower(line.substr(0, pos)));
  }
}

void
Settings::record(std::string const & section, std::string const & key, std::string const & value) const
{
  const auto k = full_key(section, key);
  const bool from_input = m_input.count(k) > 0 or m_derived.count(k) > 0;
  // keep the text of the input file
  m_read[k] = Entry{ from_input ? m_cm.getString(section, key, value) : value, from_input };
}

std::string
Settings::getString(std::string const & section, std::string const & key, std::string const & def) const
{
  const auto v = m_cm.getString(section, key, def);
  record(section, key, v);
  return v;
}

int
Settings::getInteger(std::string const & section, std::string const & key, int def) const
{
  const auto v = m_cm.getInteger(section, key, def);
  record(section, key, std::to_string(v));
  return v;
}

double
Settings::getReal(std::string const & section, std::string const & key, double def) const
{
  const double v = m_cm.getReal(section, key, def);
  record(section, key, format(v));
  return v;
}

bool
Settings::getBool(std::string const & section, std::string const & key, bool def) const
{
  const bool v = m_cm.getBool(section, key, def);
  record(section, key, v ? "true" : "false");
  return v;
}

bool
Settings::has(std::string const & section, std::string const & key) const
{
  const auto k = full_key(section, key);
  if (m_input.count(k) == 0)
    return false;
  record(section, key, m_cm.getString(section, key, ""));
  return true;
}

void
Settings::setString(std::string const & section, std::string const & key, std::string const & value)
{
  m_cm.setString(section, key, value);
  m_derived.insert(full_key(section, key));
}

void
Settings::setInteger(std::string const & section, std::string const & key, int value)
{
  m_cm.setInteger(section, key, value);
  m_derived.insert(full_key(section, key));
}

void
Settings::setReal(std::string const & section, std::string const & key, double value)
{
  m_cm.setDouble(section, key, value);
  m_derived.insert(full_key(section, key));
}

void
Settings::setBool(std::string const & section, std::string const & key, bool value)
{
  m_cm.setBool(section, key, value);
  m_derived.insert(full_key(section, key));
}

void
Settings::setStringVector(std::string const &              section,
                          std::string const &              key,
                          std::vector<std::string> const & value)
{
  m_cm.setStringVector(section, key, value);
  m_derived.insert(full_key(section, key));
}

void
Settings::ignore(std::string const & section, std::string const & key) const
{
  m_ignored.insert(full_key(section, key));
}

std::vector<std::string>
Settings::unused() const
{
  std::vector<std::string> res;
  for (auto const & k : m_input)
    if (m_read.count(k) == 0 and m_ignored.count(k) == 0 and not is_kalypsso_key(k))
      res.push_back(k);
  return res;
}

std::string
Settings::str() const
{
  std::ostringstream os;
  std::string        section;
  for (auto const & [k, e] : m_read)
  {
    const auto pos = k.find('.');
    const auto s = k.substr(0, pos);
    if (s != section)
    {
      os << (section.empty() ? "" : "\n") << "[" << s << "]\n";
      section = s;
    }
    os << k.substr(pos + 1) << " = " << e.value << (e.from_input ? "" : " ; default") << "\n";
  }
  return os.str();
}

} // namespace canop
