#ifndef ZM_ZM_CALC_OUTPUT_TEND_IMPL_HPP
#define ZM_ZM_CALC_OUTPUT_TEND_IMPL_HPP

#include "zm_functions.hpp" // for ETI only but harmless for GPU

namespace scream {
namespace zm {

/*
 * Implementation of zm zm_calc_output_tend. Clients should NOT
 * #include this file, but include zm_functions.hpp instead.
 */

template<typename S, typename D>
KOKKOS_FUNCTION
void Functions<S,D>::zm_calc_output_tend(
  // Inputs
  const MemberType& team,
  const Int& pver, // number of mid-point vertical levels
  const Int& pverp, // number of interface vertical levels
  const Int& msg, // number of levels to ignore at model top
  const Int& cldtop_klev, // level index of updraft top
  const Int& mx, // level index of updraft base
  const Int& ktm, // min cldtop_klev over all columns
  const Int& kbm, // min mx over all columns
  const Real& dsubcld, // sub-cloud layer thickness
  const uview_1d<const Real>& p_del, // pressure thickness
  const uview_1d<const Real>& s_int, // ambient interface dry energy
  const uview_1d<const Real>& q_int, // ambient interface specific humidity
  const uview_1d<const Real>& s_upd, // updraft dry energy
  const uview_1d<const Real>& q_upd, // updraft specific humidity
  const uview_1d<const Real>& mflx_up, // updraft mass flux
  const uview_1d<const Real>& detr_up, // updraft detrainment
  const uview_1d<const Real>& mflx_dn, // downdraft mass flux
  const uview_1d<const Real>& s_dnd, // downdraft dry energy
  const uview_1d<const Real>& q_dnd, // downdraft specific humidity
  const uview_1d<const Real>& ql, // cloud liquid water
  const uview_1d<const Real>& evp, // evaporation
  const uview_1d<const Real>& cu, // updraft condensation
  // Outputs
  const uview_1d<Real>& dsdt, // output tendency for dry energy
  const uview_1d<Real>& dqdt, // output tendency for specific humidity
  const uview_1d<Real>& dl, // output tendency for cloud liquid water
  // Optional (zm_microp only)
  const ZmMicropCol& mp, // zm_microp column arrays
  const uview_1d<Real>& dif, // detrainment of cloud ice
  const uview_1d<Real>& dsf, // detrainment of snow
  const uview_1d<Real>& dnlf, // detrainment of cloud liquid number
  const uview_1d<Real>& dnif, // detrainment of cloud ice number
  const uview_1d<Real>& dnsf) // detrainment of snow number
{
  const bool use_microp = (mp.frz.size() > 0);
  //----------------------------------------------------------------------------
  // initialize variables
  Kokkos::parallel_for(Kokkos::TeamVectorRange(team, msg, pver), [&] (const Int& k) {
    dsdt(k) = 0;
    dqdt(k) = 0;
    dl(k)   = 0;
    if (use_microp) {
      dif(k)  = 0;
      dsf(k)  = 0;
      dnlf(k) = 0;
      dnif(k) = 0;
      dnsf(k) = 0;
    }
  });

  team.team_barrier();

  //----------------------------------------------------------------------------
  // calculate large-scale tendencies
  Kokkos::parallel_for(Kokkos::TeamVectorRange(team, ktm, pver-1), [&] (const Int& k) {
    const Real emc = -cu(k) + evp(k); // condensation in updraft and evaporating rain in downdraft

    dsdt(k) = -PC::LatVap.value/PC::Cpair.value*emc +
              ( +mflx_up(k+1)*(s_upd(k+1)-s_int(k+1)) - mflx_up(k)*(s_upd(k)-s_int(k))
                +mflx_dn(k+1)*(s_dnd(k+1)-s_int(k+1)) - mflx_dn(k)*(s_dnd(k)-s_int(k))
              )/p_del(k);

    dqdt(k) = emc +
              ( +mflx_up(k+1)*(q_upd(k+1)-q_int(k+1)) - mflx_up(k)*(q_upd(k)-q_int(k))
                +mflx_dn(k+1)*(q_dnd(k+1)-q_int(k+1)) - mflx_dn(k)*(q_dnd(k)-q_int(k))
              )/p_del(k);

    if (use_microp) {
      // freezing heat of the updraft condensate, and detrainment of the
      // microphysics condensate species (cloud liquid, cloud ice, snow)
      dsdt(k) = dsdt(k) + PC::LatIce.value/PC::Cpair.value*mp.frz(k);
      dif (k) = detr_up(k)*mp.qide(k+1);
      dnlf(k) = detr_up(k)*mp.ncde(k+1);
      dnif(k) = detr_up(k)*mp.nide(k+1);
      dsf (k) = detr_up(k)*mp.qsde(k+1);
      dnsf(k) = detr_up(k)*mp.nsde(k+1);
      dl  (k) = detr_up(k)*mp.qcde(k+1);
    } else {
      dl(k) = detr_up(k)*ql(k+1);
    }
  });

  team.team_barrier();

  //----------------------------------------------------------------------------
  // calculate large-scale tendencies at and below cloud base
  Kokkos::single(Kokkos::PerTeam(team), [&] () {
    for (int k = kbm; k < pver; ++k) {
      if (k == mx) {
        dsdt(k) = (Real(1)/dsubcld)* ( -mflx_up(k)*(s_upd(k)-s_int(k))
                                       -mflx_dn(k)*(s_dnd(k)-s_int(k)) );
        dqdt(k) = (Real(1)/dsubcld)* ( -mflx_up(k)*(q_upd(k)-q_int(k))
                                       -mflx_dn(k)*(q_dnd(k)-q_int(k)) );
      } else if (k > mx) {
        dsdt(k) = dsdt(k-1);
        dqdt(k) = dqdt(k-1);
      }
    }
  });
}

} // namespace zm
} // namespace scream

#endif
