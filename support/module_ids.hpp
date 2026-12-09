#pragma once

#include "gtest/gtest.h"

/**
 * @def MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER
 * @brief Skips the test on Windows, where each module makes its own id for a FacetMember.
 *
 * For a test that hands a tree it built to a library function that matches by member id, or reads a tree
 * the library built by member id. A library-built tree explained through a view covers the same behaviour on
 * every platform. Elsewhere the dynamic linker merges the ids, and this expands to nothing.
 */
#if defined(MAYAFLUX_PLATFORM_WINDOWS)
#define MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER() GTEST_SKIP() << "a FacetMember id made in one module is not the id another module makes"
#else
#define MAYAFLUX_SKIP_WHERE_MEMBER_IDS_DIFFER() static_cast<void>(0)
#endif
