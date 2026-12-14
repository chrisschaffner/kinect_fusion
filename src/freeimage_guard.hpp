#pragma once

#include <FreeImage.h>

namespace kf::detail {

/// Ensures FreeImage is initialized once across all translation units.
inline void ensureFreeImageInit() {
  struct FreeImageGuard {
    FreeImageGuard() { FreeImage_Initialise(FALSE); }
    ~FreeImageGuard() { FreeImage_DeInitialise(); }
  };
  static FreeImageGuard guard;
}

}  // namespace kf::detail
