#ifndef TICTOC_H
#define TICTOC_H

#ifdef _WIN32
#include <windows.h>

struct timespec {
  time_t tv_sec;
  long tv_nsec;
};
#else
#define _POSIX_C_SOURCE 199309L
#include <time.h>
#endif

static inline int tic(struct timespec* t0)
{
#ifdef _WIN32
  LARGE_INTEGER cnt, frq;

  if (!QueryPerformanceFrequency(&frq) || !QueryPerformanceCounter(&cnt)) return 0;
  t0->tv_sec = (time_t)(cnt.QuadPart / frq.QuadPart);
  t0->tv_nsec = (long)((cnt.QuadPart % frq.QuadPart) * 1000000000LL / frq.QuadPart);
  return 1;
#else
  return clock_gettime(CLOCK_MONOTONIC, t0) == 0;
#endif
}

static inline double toc(struct timespec* t0)
{
  struct timespec tf;

  if (!tic(&tf)) return -1.0;
  return (double)(tf.tv_sec - t0->tv_sec) + (double)(tf.tv_nsec - t0->tv_nsec) * 1e-9;
}

#endif
