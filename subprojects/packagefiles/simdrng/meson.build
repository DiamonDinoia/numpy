# simdrng (SIMD random number generators), fetched by subprojects/simdrng.wrap.
# This file replaces the upstream CMake build. It builds the same runtime-dispatch
# tiers as simdrng's CMakeLists.txt (SIMDRNG_DISPATCH=ON): one translation unit
# for each generator family and ISA tier, and xsimd selects a tier at run time.
# A CPU family with no tier gets only the scalar headers (SIMDRNG_DISPATCH=0);
# the scalar ChaCha and Philox streams equal the SIMD streams.
project('simdrng', 'cpp',
  license: 'BSD-3-Clause-Attribution',
  # The newest standard the compiler has, as simdrng's CMakeLists.txt; users of
  # the headers need C++17.
  default_options: ['cpp_std=c++20,c++17'],
)

cxx = meson.get_compiler('cpp')
inc = include_directories('include')
xsimd_dep = subproject('xsimd').get_variable('xsimd_dep')
poet_dep = subproject('poet').get_variable('poet_dep')

# Tier name: compiler flags. The order does not matter: xsimd::dispatch selects.
tiers = {}
cpu = host_machine.cpu_family()
if cpu == 'x86_64'
  if cxx.get_argument_syntax() == 'msvc'
    # MSVC does not define __SSE2__ on x64 although SSE2 is the baseline.
    tiers = {'sse2': ['/D__SSE2__'], 'avx2': ['/arch:AVX2'], 'avx512': ['/arch:AVX512']}
  else
    # The x86-64-v3 and x86-64-v4 feature sets as -m flags, because
    # -march=x86-64-v3 needs GCC 11 (as in simdrng's CMakeLists.txt).
    sse2 = ['-march=x86-64', '-mtune=generic']
    avx2 = sse2 + ['-mcx16', '-msahf', '-mpopcnt', '-msse3', '-mssse3', '-msse4.1',
      '-msse4.2', '-mavx', '-mavx2', '-mbmi', '-mbmi2', '-mf16c', '-mfma', '-mlzcnt',
      '-mmovbe', '-mxsave']
    avx512 = avx2 + ['-mavx512f', '-mavx512bw', '-mavx512cd', '-mavx512dq', '-mavx512vl']
    tiers = {'sse2': sse2, 'avx2': avx2, 'avx512': avx512}
  endif
elif cpu == 'aarch64'
  tiers = {'neon64': []}  # NEON is the aarch64 baseline
endif

# No implicit -I of the source root: on a case-insensitive file system <version>
# would open the repository's VERSION file.
tier_libs = []
foreach name, flags : tiers
  tier_libs += static_library('simdrng_' + name,
    ['src/xoshiro_simd_dispatch.cpp', 'src/chacha_simd_dispatch.cpp', 'src/philox_simd_dispatch.cpp'],
    cpp_args: flags,
    include_directories: inc,
    dependencies: [xsimd_dep, poet_dep],
    gnu_symbol_visibility: 'hidden',
    implicit_include_directories: false,
    pic: true,
  )
endforeach

if tiers.keys().length() > 0
  simdrng_lib = static_library('simdrng',
    'src/xoshiro_simd.cpp',
    include_directories: inc,
    dependencies: [xsimd_dep, poet_dep],
    link_whole: tier_libs,
    gnu_symbol_visibility: 'hidden',
    implicit_include_directories: false,
    pic: true,
  )
  simdrng_dep = declare_dependency(
    compile_args: ['-DSIMDRNG_DISPATCH=1'],
    include_directories: inc,
    dependencies: [xsimd_dep, poet_dep],
    link_with: simdrng_lib,
  )
else
  warning('simdrng: no SIMD dispatch tiers for cpu family ' + cpu + ', scalar generators only')
  simdrng_dep = declare_dependency(compile_args: ['-DSIMDRNG_DISPATCH=0'], include_directories: inc)
endif
