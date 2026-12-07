#define TICKTOCK

#ifdef TICKTOCK
#include <time.h>
static inline int tick(struct timespec* t0) {
#ifdef _WIN32
  if (timespec_get(t0, TIME_UTC) == TIME_UTC) return 1;
#else
  if (clock_gettime(CLOCK_REALTIME, t0) == 0) return 1;
#endif
  return 0;
}
static inline double tock(struct timespec* t0) {
  struct timespec tf = { 0 }; tick(&tf);
  return ((tf.tv_sec - t0->tv_sec) + ((tf.tv_nsec - t0->tv_nsec) * 1e-9));
}
#endif

#include "detectum.h"
#include <stdlib.h>
#include <stdio.h>

#define m 2002
#define n 2001
#define p 2000

//#define PRINT
//#define TRANSPOSE

int main(void)
{
  int i, transA = 1, transB = 1;
  float alpha = 2, beta = 3;
  Matrixf A = matrixf_dyn(m, p), B = matrixf_dyn(p, n), C = matrixf_dyn(m, n);
#ifdef TICKTOCK
  struct timespec t0;
#endif

  for (i = 0; i < m * p; i++) A.data[i] = (float)rand()/(float)RAND_MAX;
  for (i = 0; i < p * n; i++) B.data[i] = (float)rand()/(float)RAND_MAX;
  for (i = 0; i < m * n; i++) C.data[i] = (float)rand()/(float)RAND_MAX;

  if (transA) matrixf_transpose(&A);
  if (transB) matrixf_transpose(&B);

#ifdef PRINT
  printf("A = [\n"); matrixf_print(&A, "%9.4f "); printf("];\n");
  printf("B = [\n"); matrixf_print(&B, "%9.4f "); printf("];\n");
  printf("C = [\n"); matrixf_print(&C, "%9.4f "); printf("];\n");
#endif
#ifdef TICKTOCK
  tick(&t0);
#endif
#ifndef TRANSPOSE
  if (!matrixf_multiply(&A, &B, &C, alpha, beta, transA, transB)) {
#ifdef TICKTOCK
    printf("Elapsed time: %f s\n\n", tock(&t0));
#endif
  }
#else
  if (transB) matrixf_transpose(&B);
  if (!matrixf_multiply(&A, &B, &C, alpha, beta, transA, 0)) {
    if (transB) matrixf_transpose(&B);
#ifdef TICKTOCK
    printf("Elapsed time: %f s\n\n", tock(&t0));
#endif
  }
#endif
  else {
    printf("ERROR: size mismatch\n\n");
  }
#ifdef PRINT
  printf("%g * A%s * B%s + %g * C = D = [\n", alpha,
    transA ? "'" : "", transB ? "'" : "", beta);
  matrixf_print(&C, "%9.4f "); printf("];\n");
#endif

  free(A.data);
  free(B.data);
  free(C.data);

  return 0;
}
