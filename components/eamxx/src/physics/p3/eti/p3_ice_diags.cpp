#include "p3_ice_diags_impl.hpp"

namespace scream {
namespace p3 {

/*
 * Explicit instantiation for the ice diagnostics on Reals using the
 * default device.
 */

template struct Functions<Real,DefaultDevice>;

} // namespace p3
} // namespace scream
