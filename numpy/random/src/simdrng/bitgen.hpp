// bitgen_t callbacks shared by the BitGenerators built on simdrng.
#ifndef NUMPY_RANDOM_SRC_SIMDRNG_BITGEN_HPP_
#define NUMPY_RANDOM_SRC_SIMDRNG_BITGEN_HPP_

#include "numpy/npy_common.h"
#include "numpy/npy_endian.h"
#include "numpy/random/bitgen.h"

#include <cstdint>

namespace npy_simdrng {

// One stream plus numpy's 32-bit buffer: next_uint32 returns the low, then
// the high half of one 64-bit draw, as PCG64, SFC64 and Philox do.
template <class Stream> struct generator {
  Stream rng;
  int has_uint32 = 0;
  std::uint32_t uinteger = 0;

  static std::uint64_t next64(void *st) noexcept { return static_cast<generator *>(st)->rng(); }

  static std::uint32_t next32(void *st) noexcept {
    auto *g = static_cast<generator *>(st);
    if (g->has_uint32) {
      g->has_uint32 = 0;
      return g->uinteger;
    }
    const std::uint64_t next = g->rng();
    g->has_uint32 = 1;
    g->uinteger = static_cast<std::uint32_t>(next >> 32);
    return static_cast<std::uint32_t>(next);
  }

  static double next_double(void *st) noexcept {
    return static_cast<double>(next64(st) >> 11) * (1.0 / 9007199254740992.0);
  }

  void bitgen(bitgen_t *bg) noexcept {
    bg->state = this;
    bg->next_uint64 = &next64;
    bg->next_uint32 = &next32;
    bg->next_double = &next_double;
    bg->next_raw = &next64;
  }
};

// simdrng packs two 32-bit words into one result with a bit cast, so a
// big-endian host swaps the halves. Swap them back: one stream on all hosts.
inline std::uint64_t le_words(std::uint64_t v) noexcept {
#if NPY_BYTE_ORDER == NPY_BIG_ENDIAN
  return (v << 32) | (v >> 32);
#else
  return v;
#endif
}

}  // namespace npy_simdrng

#endif
