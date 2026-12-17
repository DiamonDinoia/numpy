# include/poet/version.hpp, as poet's cmake/GenerateVersion.cmake writes it for a
# release tag (the full version is the VERSION file).
v = meson.project_version().split('.')
configure_file(
  input: 'version.hpp.in',
  output: 'version.hpp',
  configuration: {
    'POET_VERSION_MAJOR': v[0],
    'POET_VERSION_MINOR': v[1],
    'POET_VERSION_PATCH': v[2],
    'POET_VERSION_STRING': meson.project_version(),
    'POET_VERSION_FULL': meson.project_version(),
  },
)
