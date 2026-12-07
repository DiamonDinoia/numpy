#include "chacha.h"

#include <array>
#include <new>

#include "../simdrng/bitgen.hpp"
#if SIMDRNG_DISPATCH
#include <simdrng/chacha_simd.hpp>
#else
#include <simdrng/chacha.hpp>
#endif

struct npy_chacha {
  virtual ~npy_chacha() = default;
  virtual void bitgen(bitgen_t *bg) noexcept = 0;
  virtual void get_state(uint32_t *key, uint64_t *counter, uint64_t *nonce, int *block_pos, int *has_uint32,
                         uint32_t *uinteger) const noexcept = 0;
  virtual void set_state(const uint32_t *key, uint64_t counter, uint64_t nonce, int block_pos, int has_uint32,
                         uint32_t uinteger) noexcept = 0;
};

namespace {

template <std::uint8_t R> struct chacha_stream {
#if SIMDRNG_DISPATCH
  using rng_type = simdrng::ChaChaSIMD<R>;
#else
  using rng_type = simdrng::ChaCha<R>;
#endif
  static constexpr int BLOCK = 8;  // values in one block

  rng_type rng{std::array<std::uint32_t, 8>{}, 0, 0};

  std::uint64_t operator()() noexcept { return npy_simdrng::le_words(rng()); }
};

template <std::uint8_t R> struct chacha_impl final : npy_chacha {
  using stream = chacha_stream<R>;
  npy_simdrng::generator<stream> g;

  void bitgen(bitgen_t *bg) noexcept override { g.bitgen(bg); }

  void get_state(uint32_t *key, uint64_t *counter, uint64_t *nonce, int *block_pos, int *has_uint32,
                 uint32_t *uinteger) const noexcept override {
    // getState() holds the block of the next value, result_index() its position.
    const auto m = g.rng.rng.getState();
    for (int i = 0; i < 8; ++i)
      key[i] = m[4 + i];
    *counter = (std::uint64_t{m[13]} << 32) | m[12];
    *nonce = (std::uint64_t{m[15]} << 32) | m[14];
    *block_pos = g.rng.rng.result_index() % stream::BLOCK;
    *has_uint32 = g.has_uint32;
    *uinteger = g.uinteger;
  }

  void set_state(const uint32_t *key, uint64_t counter, uint64_t nonce, int block_pos, int has_uint32,
                 uint32_t uinteger) noexcept override {
    std::array<std::uint32_t, 8> k;
    for (int i = 0; i < 8; ++i)
      k[i] = key[i];
    g.rng.rng = typename stream::rng_type(k, counter, nonce);
    for (int i = 0; i < block_pos; ++i)  // the caller checks 0 <= block_pos < BLOCK
      g.rng();
    g.has_uint32 = has_uint32;
    g.uinteger = uinteger;
  }
};

}  // namespace

extern "C" {

npy_chacha *npy_chacha_new(int rounds) {
  switch (rounds) {
  case 8:
    return new (std::nothrow) chacha_impl<8>;
  case 12:
    return new (std::nothrow) chacha_impl<12>;
  case 20:
    return new (std::nothrow) chacha_impl<20>;
  default:
    return nullptr;
  }
}

void npy_chacha_free(npy_chacha *p) { delete p; }

void npy_chacha_bitgen(npy_chacha *p, bitgen_t *bitgen) { p->bitgen(bitgen); }

void npy_chacha_get_state(const npy_chacha *p, uint32_t *key, uint64_t *counter, uint64_t *nonce, int *block_pos,
                          int *has_uint32, uint32_t *uinteger) {
  p->get_state(key, counter, nonce, block_pos, has_uint32, uinteger);
}

void npy_chacha_set_state(npy_chacha *p, const uint32_t *key, uint64_t counter, uint64_t nonce, int block_pos,
                          int has_uint32, uint32_t uinteger) {
  p->set_state(key, counter, nonce, block_pos, has_uint32, uinteger);
}

}  // extern "C"
