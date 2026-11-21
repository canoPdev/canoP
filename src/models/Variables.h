// SPDX-FileCopyrightText: 2025 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file Variables.h
 * \brief Registry of the variables of a model: names, indices and vectors of the conservative and
 *        primitive states, from which the rotations, the output fields, the names of the
 *        checkpoint variables and the refinement criteria are generated.
 *
 * A model declares (see Monofluid.h):
 * - CONSERVATIVE and PRIMITIVE: std::array<Variable, N>, every component of the state once;
 * - EXTRA: derived output variables, computed by extra_field(k, u, q, params);
 * - NVEL vectors (velocities), first components velocity(k) in the primitive state and
 *   momentum(k) in the conservative state;
 * - the refinement criteria of canoP-legacy: refine_condition_names() and refine_indicator().
 */
#ifndef CANOP_MODELS_VARIABLES_H_
#define CANOP_MODELS_VARIABLES_H_

#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <models/common.h>

namespace canop
{

//! a scalar or vector (dim components) variable of a state
struct Variable
{
  const char * name;
  int          index;  //!< index of the (first) component
  bool         vector; //!< components index + d, d < dim
};

constexpr const char * AXES[3] = { "x", "y", "z" };

//! number of components of the variables
template <size_t dim, size_t N>
constexpr int
num_components(std::array<Variable, N> const & vars)
{
  int n = 0;
  for (auto const & v : vars)
    n += v.vector ? int(dim) : 1;
  return n;
}

//! true if the variables cover the components 0 .. n - 1 exactly once
template <size_t dim, size_t N>
constexpr bool
covers(std::array<Variable, N> const & vars, int n)
{
  if (num_components<dim>(vars) != n)
    return false;
  for (int i = 0; i < n; ++i)
  {
    int count = 0;
    for (auto const & v : vars)
      for (int d = 0; d < (v.vector ? int(dim) : 1); ++d)
        count += v.index + d == i ? 1 : 0;
    if (count != 1)
      return false;
  }
  return true;
}

//! true if the vector variables are the components first(0) .. first(nvec - 1)
template <size_t N, typename F>
constexpr bool
vectors_are(std::array<Variable, N> const & vars, int nvec, F first)
{
  int k = 0;
  for (auto const & v : vars)
    if (v.vector)
    {
      if (k >= nvec or v.index != first(k))
        return false;
      ++k;
    }
  return k == nvec;
}

/**
 * Compile time checks of the model interface: the registry covers the states, its vectors are
 * the velocities and momenta.
 */
template <typename Model>
constexpr bool
check_model()
{
  constexpr size_t dim = Model::dim;
  static_assert(std::is_same_v<typename Model::Cons, State<Model::NCONS>>, "Cons must be State<NCONS>");
  static_assert(std::is_same_v<typename Model::Prim, State<Model::NPRIM>>, "Prim must be State<NPRIM>");
  static_assert(covers<dim>(Model::CONSERVATIVE, Model::NCONS),
                "CONSERVATIVE must name every conservative component once");
  static_assert(covers<dim>(Model::PRIMITIVE, Model::NPRIM), "PRIMITIVE must name every primitive component once");
  static_assert(vectors_are(Model::PRIMITIVE, Model::NVEL, [](int k) { return Model::velocity(k); }),
                "the primitive vectors must be the velocities");
  static_assert(vectors_are(Model::CONSERVATIVE, Model::NVEL, [](int k) { return Model::momentum(k); }),
                "the conservative vectors must be the momenta");
  return true;
}

// =============================================================================
// rotations: swap the components IX and dir of the vectors (involution)
// =============================================================================
template <typename Model>
KOKKOS_INLINE_FUNCTION void
rotate_prim(typename Model::Prim & q, int dir)
{
  for (int k = 0; k < Model::NVEL; ++k)
  {
    const int    i = Model::velocity(k);
    const real_t tmp = q[i + IX];
    q[i + IX] = q[i + dir];
    q[i + dir] = tmp;
  }
}

template <typename Model>
KOKKOS_INLINE_FUNCTION void
rotate_cons(typename Model::Cons & u, int dir)
{
  for (int k = 0; k < Model::NVEL; ++k)
  {
    const int    i = Model::momentum(k);
    const real_t tmp = u[i + IX];
    u[i + IX] = u[i + dir];
    u[i + dir] = tmp;
  }
}

// =============================================================================
// names
// =============================================================================
//! name of each component of the variables, by index (vectors: name_x, name_y, name_z)
template <size_t dim, size_t N>
std::vector<std::string>
component_names(std::array<Variable, N> const & vars)
{
  std::vector<std::string> names(num_components<dim>(vars));
  for (auto const & v : vars)
    if (v.vector)
      for (size_t d = 0; d < dim; ++d)
        names[v.index + d] = std::string(v.name) + "_" + AXES[d];
    else
      names[v.index] = v.name;
  return names;
}

//! names of the conservative components, by index (output and checkpoint variables)
template <typename Model>
std::vector<std::string>
cons_names()
{
  return component_names<Model::dim>(Model::CONSERVATIVE);
}

//! where an output field or a refinement criterion is taken from
enum class VariableKind : int
{
  CONSERVATIVE,
  PRIMITIVE,
  EXTRA
};

//! an output field: one component of a state, or a derived variable
struct FieldRef
{
  VariableKind kind;
  int          index;
};

/**
 * Output fields of a model, in the order of canoP-legacy: the conservative components, the
 * primitive components with another name, the derived variables.
 */
template <typename Model>
std::vector<std::pair<std::string, FieldRef>>
fields()
{
  std::vector<std::pair<std::string, FieldRef>> res;
  const auto                                     cons = component_names<Model::dim>(Model::CONSERVATIVE);
  for (size_t i = 0; i < cons.size(); ++i)
    res.push_back({ cons[i], { VariableKind::CONSERVATIVE, int(i) } });
  const auto prim = component_names<Model::dim>(Model::PRIMITIVE);
  for (size_t i = 0; i < prim.size(); ++i)
  {
    bool known = false;
    for (auto const & f : res)
      known = known or f.first == prim[i];
    if (not known)
      res.push_back({ prim[i], { VariableKind::PRIMITIVE, int(i) } });
  }
  for (size_t k = 0; k < Model::EXTRA.size(); ++k)
    res.push_back({ Model::EXTRA[k].name, { VariableKind::EXTRA, int(k) } });
  return res;
}

template <typename Model>
std::vector<std::string>
field_names()
{
  std::vector<std::string> names;
  for (auto const & f : fields<Model>())
    names.push_back(f.first);
  return names;
}

//! value of an output field (q: primitive state of u)
template <typename Model>
KOKKOS_INLINE_FUNCTION real_t
field_value(FieldRef const &               f,
            typename Model::Cons const &   u,
            typename Model::Prim const &   q,
            typename Model::Params const & p)
{
  switch (f.kind)
  {
    case VariableKind::CONSERVATIVE:
      return u[f.index];
    case VariableKind::PRIMITIVE:
      return q[f.index];
    default:
      return Model::extra_field(f.index, u, q, p);
  }
}

// =============================================================================
// refinement criteria
// =============================================================================
/**
 * A refinement criterion: one of canoP-legacy (refine_indicator of the model, legacy >= 0), or
 * the relative jump of any variable of the registry, "<name>_gradient" (max over the components
 * of a vector).
 */
struct RefineCriterion
{
  int          legacy = -1;
  VariableKind kind = VariableKind::CONSERVATIVE;
  int          index = 0;
  int          ncomp = 1;

  KOKKOS_INLINE_FUNCTION bool
  needs_primitive() const
  {
    return legacy < 0 and kind != VariableKind::CONSERVATIVE;
  }
};

//! names of the refinement criteria: those of canoP-legacy, then one per other variable
template <typename Model>
std::vector<std::pair<std::string, RefineCriterion>>
refine_criteria()
{
  std::vector<std::pair<std::string, RefineCriterion>> res;
  const auto                                           legacy = Model::refine_condition_names();
  for (size_t i = 0; i < legacy.size(); ++i)
    res.push_back({ legacy[i], { int(i), VariableKind::CONSERVATIVE, 0, 1 } });
  auto add = [&](Variable const & v, VariableKind kind, int index) {
    const std::string name = std::string(v.name) + "_gradient";
    for (auto const & c : res)
      if (c.first == name)
        return;
    res.push_back({ name, { -1, kind, index, v.vector ? int(Model::dim) : 1 } });
  };
  for (auto const & v : Model::CONSERVATIVE)
    add(v, VariableKind::CONSERVATIVE, v.index);
  for (auto const & v : Model::PRIMITIVE)
    add(v, VariableKind::PRIMITIVE, v.index);
  for (size_t k = 0; k < Model::EXTRA.size(); ++k)
    add(Model::EXTRA[k], VariableKind::EXTRA, int(k));
  return res;
}

template <typename Model>
RefineCriterion
refine_criterion(std::string const & name)
{
  std::string valid;
  for (auto const & c : refine_criteria<Model>())
  {
    if (c.first == name)
      return c.second;
    valid += (valid.empty() ? "" : ", ") + c.first;
  }
  throw std::runtime_error("callback.refine_condition = " + name + " is not available for the model " +
                           Model::NAME + " (valid values: " + valid + ")");
}

//! relative jump of the criterion between the cells of states ua, qa and ub, qb
template <typename Model>
KOKKOS_INLINE_FUNCTION real_t
refine_indicator(RefineCriterion const &        c,
                 typename Model::Cons const &   ua,
                 typename Model::Prim const &   qa,
                 typename Model::Cons const &   ub,
                 typename Model::Prim const &   qb,
                 typename Model::Params const & p)
{
  if (c.legacy >= 0)
    return Model::refine_indicator(c.legacy, ua, ub);
  real_t eps = 0;
  for (int d = 0; d < c.ncomp; ++d)
  {
    real_t a, b;
    if (c.kind == VariableKind::CONSERVATIVE)
    {
      a = ua[c.index + d];
      b = ub[c.index + d];
    }
    else if (c.kind == VariableKind::PRIMITIVE)
    {
      a = qa[c.index + d];
      b = qb[c.index + d];
    }
    else
    {
      a = Model::extra_field(c.index, ua, qa, p);
      b = Model::extra_field(c.index, ub, qb, p);
    }
    eps = Kokkos::fmax(eps, scalar_gradient(a, b));
  }
  return eps;
}

} // namespace canop

#endif // CANOP_MODELS_VARIABLES_H_
