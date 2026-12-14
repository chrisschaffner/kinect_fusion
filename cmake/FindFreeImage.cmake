# FindFreeImage.cmake
# Finds the FreeImage headers and library across macOS (Homebrew) and Linux.

find_path(FreeImage_INCLUDE_DIR
  NAMES FreeImage.h
  HINTS
    /opt/homebrew/include
    /opt/homebrew/opt/freeimage/include
    /usr/local/include
    /usr/include
)

find_library(FreeImage_LIBRARY
  NAMES freeimage FreeImage
  HINTS
    /opt/homebrew/lib
    /opt/homebrew/opt/freeimage/lib
    /usr/local/lib
    /usr/lib
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(FreeImage
  REQUIRED_VARS FreeImage_LIBRARY FreeImage_INCLUDE_DIR
)

if(FreeImage_FOUND AND NOT TARGET FreeImage::FreeImage)
  add_library(FreeImage::FreeImage UNKNOWN IMPORTED)
  set_target_properties(FreeImage::FreeImage PROPERTIES
    IMPORTED_LOCATION "${FreeImage_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${FreeImage_INCLUDE_DIR}"
  )
endif()

mark_as_advanced(FreeImage_INCLUDE_DIR FreeImage_LIBRARY)
