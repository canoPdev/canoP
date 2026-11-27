// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Settings.h
 * \brief Parameters of a run, with a record of every parameter read.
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
 * \brief Parameters of a run: the input file parsed by kalypsso-core (kalypsso::ConfigMap) and a
 *        record of every parameter read, with its value and its origin (input file or default).
 *
 * The record is logged at the beginning of the run and written into the outputs. It lets canoP
 * report the keys of the input file that are never read (typos, options that canoP does not
 * have). The keys are case insensitive, as in kalypsso::ConfigMap.
 */
class Settings
{
public:
  //! \param cm the parsed input file, which must outlive this object (the derived parameters are
  //!           added to it)
  explicit Settings(kalypsso::ConfigMap & cm);

  //! Value of section.key, or def when unset; the parameter is recorded as read.
  std::string
  getString(std::string const & section, std::string const & key, std::string const & def) const;
  //! \copydoc getString
  int
  getInteger(std::string const & section, std::string const & key, int def) const;
  //! \copydoc getString
  double
  getReal(std::string const & section, std::string const & key, double def) const;
  //! \copydoc getString
  bool
  getBool(std::string const & section, std::string const & key, bool def) const;

  //! True if the input file sets section.key (the key is then recorded as read).
  bool
  has(std::string const & section, std::string const & key) const;

  //! Set a parameter derived from the input file (a parameter of kalypsso-core).
  void
  setString(std::string const & section, std::string const & key, std::string const & value);
  //! \copydoc setString
  void
  setInteger(std::string const & section, std::string const & key, int value);
  //! \copydoc setString
  void
  setReal(std::string const & section, std::string const & key, double value);
  //! \copydoc setString
  void
  setBool(std::string const & section, std::string const & key, bool value);
  //! \copydoc setString
  void
  setStringVector(std::string const & section, std::string const & key, std::vector<std::string> const & value);

  //! Accept section.key without using it: the key is not reported as unused.
  void
  ignore(std::string const & section, std::string const & key) const;

  //! Keys (section.key) of the input file read neither by canoP nor by kalypsso-core.
  std::vector<std::string>
  unused() const;

  //! The parameters read, as an ini file (default values marked `; default`).
  std::string
  str() const;

  //! The parsed input file, with the derived parameters.
  kalypsso::ConfigMap &
  config_map()
  {
    return m_cm;
  }
  //! The parsed input file, with the derived parameters (read only).
  kalypsso::ConfigMap const &
  config_map() const
  {
    return m_cm;
  }

private:
  //! A parameter read.
  struct Entry
  {
    std::string value;      //!< value as text
    bool        from_input; //!< set by the input file or derived from it, otherwise default
  };

  //! Record section.key as read, with its value.
  void
  record(std::string const & section, std::string const & key, std::string const & value) const;

  kalypsso::ConfigMap &                m_cm;
  std::set<std::string>                m_input;   //!< section.key of the input file (lower case)
  std::set<std::string>                m_derived; //!< section.key derived from the input file
  mutable std::map<std::string, Entry> m_read;    //!< parameters read
  mutable std::set<std::string>        m_ignored; //!< section.key accepted without effect
};

} // namespace canop

#endif // CANOP_SETTINGS_SETTINGS_H_
