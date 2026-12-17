#pragma once

#if defined(MOLANG_SHARED)
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(MOLANG_BUILDING)
#define MOLANG_API __declspec(dllexport)
#else
#define MOLANG_API __declspec(dllimport)
#endif
#else
#define MOLANG_API __attribute__((visibility("default")))
#endif
#else
#define MOLANG_API
#endif
