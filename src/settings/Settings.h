// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Settings.h
 * \brief Parameters of a run, with the record of the parameters read (as the SettingManager of
 *        canoP-legacy).
 */
#ifndef CANOP_SETTINGS_SETTINGS_H_
#define CANOP_SETTINGS_SETTINGS_H_

#include <map>
#include <set>
#include <string>
#include <vector>

#include <kalypsso/utils/config/ConfigMap.h>

namespace canop
{

/**
 * Parameters of a run: the input file parsed by kalypsso (ConfigMap), plus the record of every
 * parameter read by canoP with its value and its origin (input file or default value).
 *
 * The record is printed at the beginning of the run, written into the outputs and lets canoP
 * report the parameters of the input file that are never read (typos, options of canoP-legacy
 * that canoP does not have). The keys are case insensitive, as in kalypsso::ConfigMap.
 */
class Settings
{
public:
  //! cm: the parsed input file (before translate_legacy_settings)
  explicit Settings(kalypsso::ConfigMap & cm);

  std::string
  getString(std::string const & section, std::string const & key, std::string const & def) const;
  int
  getInteger(std::string const & section, std::string const & key, int def) const;
  double
  getReal(std::string const & section, std::string const & key, double def) const;
  bool
  getBool(std::string const & section, std::string const & key, bool def) const;

  //! true if the input file sets section.key (the key is then considered as used)
  bool
  has(std::string const & section, std::string const & key) const;

  //! parameters derived from the input file for kalypsso (translate_legacy_settings)
  void
  setString(std::string const & section, std::string const & key, std::string const & value);
  void
  setInteger(std::string const & section, std::string const & key, int value);
  void
  setReal(std::string const & section, std::string const & key, double value);
  void
  setBool(std::string const & section, std::string const & key, bool value);
  void
  setStringVector(std::string const & section, std::string const & key, std::vector<std::string> const & value);

  //! parameters of canoP-legacy that canoP knows but does not use (not reported as unused)
  void
  ignore(std::string const & section, std::string const & key) const;

  //! keys (section.key) of the input file that are never read, nor used by kalypsso
  std::vector<std::string>
  unused() const;

  //! the parameters read, as an ini file (the default values are commented as such)
  std::string
  str() const;

  kalypsso::ConfigMap &
  config_map()
  {
    return m_cm;
  }
  kalypsso::ConfigMap const &
  config_map() const
  {
    return m_cm;
  }

private:
  struct Entry
  {
    std::string value;
    bool        from_input;
  };

  void
  record(std::string const & section, std::string const & key, std::string const & value) const;

  kalypsso::ConfigMap &                m_cm;
  std::set<std::string>                m_input;   //!< section.key of the input file (lower case)
  std::set<std::string>                m_derived; //!< section.key set by canoP
  mutable std::map<std::string, Entry> m_read;    //!< parameters read
  mutable std::set<std::string>        m_ignored;
};

} // namespace canop

#endif // CANOP_SETTINGS_SETTINGS_H_
