#ifndef P3_ICE_CATEGORY_DIAGS_IMPL_HPP
#define P3_ICE_CATEGORY_DIAGS_IMPL_HPP

#include "p3_functions.hpp" // for ETI only but harmless for GPU

namespace scream {
namespace p3 {

/*
 * Implementation of the output-only ice category diagnostics. Clients should NOT
 * #include this file, #include p3_functions.hpp instead.
 */

template <typename S, typename D>
KOKKOS_FUNCTION
void Functions<S,D>
::ice_category_diags(
  const view_ice_table& ice_table_vals,
  const Pack& qi, const Pack& ni, const Pack& qm, const Pack& bm,
  const Pack& cld_frac_i, const Pack& inv_rho, const Pack& rhofaci,
  Pack& fall_speed_qi, Pack& mean_diam_qi, Pack& qi_cloud, Pack& qi_precip,
  const P3Runtime& runtime_options,
  const Mask& context)
{
  constexpr Scalar qsmall = C::QSMALL;
  constexpr Scalar nsmall = C::NSMALL;

  fall_speed_qi = 0;
  mean_diam_qi  = 0;
  qi_cloud      = qi;
  qi_precip     = 0;

  const auto qi_gt_small = qi >= qsmall && context;
  if (qi_gt_small.any()) {
    // The table lookup uses the same in-cloud inputs as p3_main_part3, but here
    // everything is a local copy so the P3 state is not modified
    const Pack qi_incld = qi/cld_frac_i;
    Pack ni_incld = max(ni, nsmall)/cld_frac_i;
    Pack qm_incld = qm/cld_frac_i;
    Pack bm_incld = bm/cld_frac_i;

    const auto rhop = calc_bulk_rho_rime(qi_incld, qm_incld, bm_incld, runtime_options, qi_gt_small);
    impose_max_total_ni(ni_incld, runtime_options.max_total_ni, inv_rho, qi_gt_small);

    TableIce table_ice;
    lookup_ice(qi_incld, ni_incld, qm_incld, rhop, table_ice, qi_gt_small);

    // Mass-weighted fall speed, including the tuning factor used in ice_sedimentation
    fall_speed_qi.set(qi_gt_small, runtime_options.ice_sedimentation_factor * rhofaci *
                                   apply_table_ice(1, ice_table_vals, table_ice, qi_gt_small));

    // Mass-weighted mean diameter
    mean_diam_qi.set(qi_gt_small, apply_table_ice(10, ice_table_vals, table_ice, qi_gt_small));

    // Split by size only, all of the ice in a cell goes to one category or the other
    const auto is_precip = qi_gt_small && mean_diam_qi >= runtime_options.ice_precip_diam_threshold;
    qi_precip.set(is_precip, qi);
    qi_cloud.set(is_precip, 0);
  }
}

} // namespace p3
} // namespace scream

#endif // P3_ICE_CATEGORY_DIAGS_IMPL_HPP
