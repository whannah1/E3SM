#include "p3_ice_category_diags_impl.hpp"

namespace scream {
namespace p3 {

/*
 * Explicit instantiation for the ice category diagnostics on Reals using the
 * default device.
 */

template struct Functions<Real,DefaultDevice>;

} // namespace p3
} // namespace scream
