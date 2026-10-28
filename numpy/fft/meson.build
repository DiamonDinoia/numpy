largefile_define = []
if host_machine.system() == 'aix' or host_machine.system() == 'AIX'
  largefile_define += '-D_LARGE_FILES'
endif

# Admiral (C++17 FFT engine), fetched per subprojects/admiral.wrap. It is built
# with its own CMake: meson's cmake subproject bridge cannot reconstruct
# Admiral's object-only static archive as position-independent, because it
# reads PIC from per-source compile groups and the archive target has no
# sources of its own. Admiral builds PIC project-wide, so the produced
# archive links straight into the extension.
# Triggers the wrap download and applies admiral-stub.patch; the stub returns
# instantly and the custom_target below builds the real library with CMake.
subproject('admiral', required: true)
admiral_src = meson.project_source_root() / 'subprojects' / 'admiral'

# Admiral runtime dispatch needs the lowest ISA of the CPU family as its floor.
# If the host has no floor or no llvm tools, build Admiral without dispatch.
admiral_floors = {
  'x86_64': 'x86-64',
  'aarch64': 'armv8-a',
  'loongarch64': 'la64v1.0',
  'riscv64': 'rv64gc',
}
admiral_cpu = host_machine.cpu_family()
admiral_arch = admiral_floors.get(admiral_cpu, 'none')
admiral_why = ''
admiral_cxx_id = meson.get_compiler('cpp').get_id()
if admiral_arch == 'none'
  admiral_why = 'no dispatch tiers for cpu family ' + admiral_cpu
elif meson.is_cross_build()
  # Admiral's CMake gets no toolchain file and sees the build machine CPU.
  admiral_why = 'cross build'
elif admiral_cxx_id == 'msvc'
  # Admiral's CMake adds /arch:AVX2 for MSVC, above the x86-64 floor.
  admiral_why = 'MSVC'
elif admiral_cpu == 'aarch64' and host_machine.system() != 'linux'
  admiral_why = 'aarch64 dispatch needs Linux'
elif admiral_cpu == 'riscv64' and admiral_cxx_id != 'clang'
  admiral_why = 'riscv64 dispatch needs clang'
elif not find_program('llvm-nm', required: false).found() or \
    not find_program('llvm-objcopy', required: false).found()
  admiral_why = 'llvm-nm or llvm-objcopy not found'
endif
admiral_dispatch = 'ON'
if admiral_why != ''
  warning('Admiral dispatch is OFF: ' + admiral_why)
  admiral_dispatch = 'OFF'
  admiral_arch = 'none'
endif

admiral_cmake_build = meson.current_build_dir() / 'admiral'
admiral_lib = custom_target('libadmiral_static',
  output: 'libadmiral.a',
  console: true,
  command: [
    'sh', '-c',
    'cmake -S "$1" -B "$2" -G Ninja ' +
      '-DCMAKE_BUILD_TYPE=Release -DADM_CXX_STANDARD=17 ' +
      # ADM_DISPATCH builds the faster tiers and picks one at run time.
      # CMake fails unless ADM_TARGET_ARCH is the floor (default: native).
      '-DADM_DISPATCH=' + admiral_dispatch + ' -DADM_TARGET_ARCH=' + admiral_arch + ' ' +
      '-DADM_BUILD_TESTS=OFF -DADM_BUILD_BENCHMARKS=OFF ' +
      '-DADM_ENABLE_WARNINGS_AS_ERRORS=OFF && ' +
    'cmake --build "$2" --target admiral_static && ' +
    'cp "$2/src/libadmiral.a" "$3"',
    'sh', admiral_src, admiral_cmake_build, '@OUTPUT@',
  ],
)

py.extension_module('_admiral_umath',
  ['_admiral_umath.cpp'],
  c_args: largefile_define,
  include_directories: include_directories('../../subprojects/admiral/include'),
  dependencies: [np_core_dep, dependency('threads')],
  link_with: admiral_lib,
  install: true,
  subdir: 'numpy/fft',
  limited_api: py_limited_api,
)

py.install_sources(
  [
    '__init__.py',
    '__init__.pyi',
    '_admiral.py',
    '_admiral.pyi',
    '_helper.py',
    '_helper.pyi',
  ],
  subdir: 'numpy/fft'
)

py.install_sources(
  [
    'tests/__init__.py',
    'tests/test_helper.py',
    'tests/test_admiral.py',
  ],
  subdir: 'numpy/fft/tests',
  install_tag: 'tests'
)
