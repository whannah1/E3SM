#ifndef ZM_ENTROPY_IMPL_HPP
#define ZM_ENTROPY_IMPL_HPP

#include "zm_functions.hpp" // for ETI only but harmless for GPU

namespace scream {
namespace zm {

/*
 * Implementation of zm entropy. Clients should NOT
 * #include this file, but include zm_functions.hpp instead.
 */

template<typename S, typename D>
KOKKOS_FUNCTION
Real Functions<S,D>::entropy(
  // Inputs
  const Real& tk,
  const Real& p,
  const Real& qtot)
{
  //----------------------------------------------------------------------------
  // Purpose: function to calculate entropy following:
  //
  //    Raymond, D. J., and A. M. Blyth, 1992: Extension of the Stochastic Mixing
  //       Model to Cumulonimbus Clouds. J. Atmos. Sci., 49, 1968–1983
  //----------------------------------------------------------------------------

  //----------------------------------------------------------------------------
  // Local variables
  Real rtot;  // total water mixing ratio
  Real rv;    // water vapor mixing ratio
  Real qst;   // saturation specific humidity
  Real rst;   // saturation mixing ratio
  Real e;     // water vapor pressure
  Real est;   // saturated vapor pressure
  Real L;     // latent heat of vaporization
  //----------------------------------------------------------------------------

  // Calculate latent heat of vaporization - note T is converted to centigrade
  L = PC::LatVap.value - (PC::CpLiq.value - ZMC::cpwv)*(tk - PC::Tmelt.value);

  // The entropy below is per unit mass of dry air, so convert the incoming
  // specific humidities (moist-air basis) to mixing ratios
  rtot = qtot / (1 - qtot);
  qsat_hPa(tk, p, est, qst);
  constexpr Real small = ZMC::small; // local copy: Kokkos::max takes a reference
  rst = qst / Kokkos::max(1 - qst, small); // qsat_hPa caps qst at 1 when es >= p

  // Use saturation mixing ratio to partition rtot into vapor part only
  rv = Kokkos::min(rtot,rst);
  e = rv*p / (PC::ep_2.value + rv);

  // calculate entropy per unit mass of dry air - Eq. 1 (relative humidity = e/est).
  // The vapor term rv*log(e/est) goes to zero as rv -> 0, so skip it for rv <= 0
  // to avoid 0*log(0) = NaN (e.g. from unrepaired negative qv in the dCAPE state)
  const Real vap_term = (rv > 0) ? rv*PC::RH2O.value*std::log(e/est) : Real(0);
  return
    (PC::Cpair.value + Kokkos::max(rtot,Real(0))*PC::CpLiq.value)*std::log(tk/PC::Tmelt.value)
    - PC::Rair.value*std::log( (p-e)/ZMC::pref)
    + L*rv/tk - vap_term;
}

} // namespace zm
} // namespace scream

#endif
