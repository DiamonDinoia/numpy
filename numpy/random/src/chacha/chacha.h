#ifndef _RANDOMDGEN__CHACHA_H_
#define _RANDOMDGEN__CHACHA_H_

#include "numpy/npy_common.h"
#include "numpy/random/bitgen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ChaCha with 8, 12 or 20 rounds (Bernstein 2008) on simdrng: a 256-bit key
 * (8 words), a 64-bit block counter and a 64-bit nonce. One 64-byte block
 * gives 8 values. The stream continues at value block_pos of block counter. */
typedef struct npy_chacha npy_chacha;

/* NULL if rounds is not 8, 12 or 20, or if there is no memory. */
npy_chacha *npy_chacha_new(int rounds);
void npy_chacha_free(npy_chacha *p);
void npy_chacha_bitgen(npy_chacha *p, bitgen_t *bitgen);
void npy_chacha_get_state(const npy_chacha *p, uint32_t *key, uint64_t *counter,
                          uint64_t *nonce, int *block_pos, int *has_uint32,
                          uint32_t *uinteger);
void npy_chacha_set_state(npy_chacha *p, const uint32_t *key, uint64_t counter,
                          uint64_t nonce, int block_pos, int has_uint32,
                          uint32_t uinteger);

#ifdef __cplusplus
}
#endif

#endif
