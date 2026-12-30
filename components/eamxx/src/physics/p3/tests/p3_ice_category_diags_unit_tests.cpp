#include "catch2/catch.hpp"

#include "p3_functions.hpp"

#include "share/core/eamxx_types.hpp"

namespace scream {
namespace p3 {
namespace unit_test {

// Property tests for the output-only split of qi into cloud ice and precipitating ice
TEST_CASE("p3_ice_category_diags", "[p3_functions]")
{
  using P3F    = Functions<Real,DefaultDevice>;
  using C      = P3F::C;
  using Pack   = P3F::Pack;
  using KT     = KokkosTypes<DefaultDevice>;
  using Policy = Kokkos::RangePolicy<KT::ExeSpace>;

  const auto tables = P3F::p3_init();

  // Sweep the mean particle mass and rime fraction for a fixed qi, plus one entry without ice
  constexpr int  nmass = 40, nrime = 5;
  constexpr int  n     = nmass*nrime + 1;
  constexpr Real qi0   = 1e-4;

  KT::view_1d<Pack> fall_speed("",n), diam("",n), qi_cloud("",n), qi_precip("",n);

  auto run = [&](const P3F::P3Runtime& opts, const Real rhofaci) {
    Kokkos::parallel_for(Policy(0,n), KOKKOS_LAMBDA(const int i) {
      const bool has_ice = i<n-1;
      const Real rime    = (i%nrime)/Real(nrime-1);
      const Real ni      = 1e6*Kokkos::pow(Real(10),-Real(i/nrime)*6/(nmass-1));
      const Real qi      = has_ice ? qi0 : Real(0);
      P3F::ice_category_diags(tables.ice_table_vals,
                              Pack(qi), Pack(ni), Pack(rime*qi), Pack(rime*qi/400),
                              Pack(0.5), Pack(1), Pack(rhofaci),
                              fall_speed(i), diam(i), qi_cloud(i), qi_precip(i), opts);
    });
    Kokkos::fence();
  };
  auto host = [](const KT::view_1d<Pack>& v) {
    auto h = Kokkos::create_mirror_view(v);
    Kokkos::deep_copy(h,v);
    return h;
  };

  P3F::P3Runtime opts;
  REQUIRE (opts.ice_precip_diam_threshold==Real(2e-3));

  SECTION ("default_threshold") {
    run(opts,1);
    const auto vh = host(fall_speed), dh = host(diam), ch = host(qi_cloud), ph = host(qi_precip);
    int num_cloud = 0, num_precip = 0;
    for (int i=0; i<n-1; ++i) {
      for (int s=0; s<Pack::n; ++s) {
        REQUIRE (dh(i)[s]>0);
        REQUIRE (vh(i)[s]>0);
        // All of the ice is in one category or the other, based only on the diameter
        const bool precip = dh(i)[s]>=opts.ice_precip_diam_threshold;
        REQUIRE (ph(i)[s]==(precip ? Real(qi0) : Real(0)));
        REQUIRE (ch(i)[s]==(precip ? Real(0) : Real(qi0)));
      }
      if (ph(i)[0]>0) ++num_precip; else ++num_cloud;
    }
    // Make sure the sweep covers both categories
    REQUIRE (num_cloud>0);
    REQUIRE (num_precip>0);
    // No ice
    REQUIRE (vh(n-1)[0]==0);
    REQUIRE (dh(n-1)[0]==0);
    REQUIRE (ch(n-1)[0]==0);
    REQUIRE (ph(n-1)[0]==0);
  }

  SECTION ("threshold_limits") {
    opts.ice_precip_diam_threshold = 0;
    run(opts,1);
    auto ch = host(qi_cloud), ph = host(qi_precip);
    for (int i=0; i<n-1; ++i) {
      REQUIRE (ch(i)[0]==0);
      REQUIRE (ph(i)[0]==Real(qi0));
    }
    opts.ice_precip_diam_threshold = 1;
    run(opts,1);
    Kokkos::deep_copy(ch,qi_cloud);
    Kokkos::deep_copy(ph,qi_precip);
    for (int i=0; i<n-1; ++i) {
      REQUIRE (ch(i)[0]==Real(qi0));
      REQUIRE (ph(i)[0]==0);
    }
  }

  SECTION ("fall_speed_factors") {
    // The fall speed must include the density and sedimentation tuning factors
    run(opts,1);
    const auto ref = Kokkos::create_mirror(fall_speed); // always a new allocation
    Kokkos::deep_copy(ref,fall_speed);
    opts.ice_sedimentation_factor = 2;
    run(opts,2);
    const auto v2 = host(fall_speed);
    for (int i=0; i<n; ++i) {
      REQUIRE (v2(i)[0]==4*ref(i)[0]);
    }
  }
}

} // namespace unit_test
} // namespace p3
} // namespace scream
