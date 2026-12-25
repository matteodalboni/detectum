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

#define at(A, i, j) matrixf_at(A, i, j)
// More accurate but slower version of matrixf_multiply()
int matrixf_multiply_accurate(Matrixf* A, Matrixf* B, Matrixf* C,
  float alpha, float beta, int transA, int transB)
{
  size_t i, j;
  const size_t m = C->rows;
  const size_t n = C->cols;
  const size_t p = transA ? A->rows : A->cols;
  const size_t q = transB ? B->cols : B->rows;
  const size_t r = transB ? B->rows : B->cols;

  if (m != (transA ? A->cols : A->rows) || p != q || r != n) {
    return -1;
  }
  if (!transA) {
    matrixf_transpose(A);
  }
  if (transB) {
    matrixf_transpose(B);
  }
  for (j = 0; j < n; j++) {
    for (i = 0; i < m; i++) {
      at(C, i, j) *= beta;
      at(C, i, j) += alpha * dotf(&at(A, 0, i), 1, &at(B, 0, j), 1, p);
    }
  }
  if (!transA) {
    matrixf_transpose(A);
  }
  if (transB) {
    matrixf_transpose(B);
  }
  return 0;
}

#define m 2002
#define n 2001
#define p 2000

//#define PRINT
//#define EXPORT
//#define TRANSPOSE
#define MATRIXF_MULTIPLY matrixf_multiply

int main(void)
{
  int i, transA = 1, transB = 1;
  float alpha = 2, beta = 3;
  Matrixf A = matrixf_dyn(m, p);
  Matrixf B = matrixf_dyn(p, n);
  Matrixf C = matrixf_dyn(m, n);
#ifdef TICKTOCK
  struct timespec t0;
#endif

  for (i = 0; i < m * p; i++) A.data[i] = (float)rand() / (float)RAND_MAX;
  for (i = 0; i < p * n; i++) B.data[i] = (float)rand() / (float)RAND_MAX;
  for (i = 0; i < m * n; i++) C.data[i] = (float)rand() / (float)RAND_MAX;
  if (transA) matrixf_transpose(&A);
  if (transB) matrixf_transpose(&B);
#ifdef PRINT
  printf("A = [\n"); matrixf_print(&A, "%9.4f "); printf("];\n");
  printf("B = [\n"); matrixf_print(&B, "%9.4f "); printf("];\n");
  printf("C = [\n"); matrixf_print(&C, "%9.4f "); printf("];\n");
#endif
#ifdef EXPORT
  FILE* A_file = fopen("../A_mul.bin", "wb");
  FILE* B_file = fopen("../B_mul.bin", "wb");
  FILE* C_file = fopen("../C_mul.bin", "wb");
  FILE* D_file = fopen("../D_mul.bin", "wb");
  fwrite(A.data, sizeof(float), A.rows * A.cols, A_file); fclose(A_file);
  fwrite(B.data, sizeof(float), B.rows * B.cols, B_file); fclose(B_file);
  fwrite(C.data, sizeof(float), C.rows * C.cols, C_file); fclose(C_file);
#endif
#ifdef TICKTOCK
  tick(&t0);
#endif
#ifndef TRANSPOSE
  if (!MATRIXF_MULTIPLY(&A, &B, &C, alpha, beta, transA, transB)) {
#ifdef TICKTOCK
    printf("Elapsed time: %f s\n\n", tock(&t0));
#endif
  }
#else
  if (transB) matrixf_transpose(&B);
  if (!MATRIXF_MULTIPLY(&A, &B, &C, alpha, beta, transA, 0)) {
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
#ifdef EXPORT
  fwrite(C.data, sizeof(float), C.rows * C.cols, D_file); fclose(D_file);
  FILE* script_file = freopen("../read_gemm.m", "w", stdout);
  char script[] = "\
clear\n\
close all\n\
clc\n\
\n\
m = %d;\n\
n = %d;\n\
p = %d;\n\
\n\
transA = %d;\n\
transB = %d;\n\
\n\
alpha = %f;\n\
beta = %f;\n\
\n\
fileID = fopen('A_mul.bin', 'rb');\n\
if transA; A_size = [p, m]; else; A_size = [m, p]; end\n\
A = single(fread(fileID, A_size, 'single'));\n\
fclose(fileID);\n\
fileID = fopen('B_mul.bin', 'rb');\n\
if transB; B_size = [n, p]; else; B_size = [p, n]; end\n\
B = single(fread(fileID, B_size, 'single'));\n\
fclose(fileID);\n\
fileID = fopen('C_mul.bin', 'rb');\n\
C = single(fread(fileID, [m, n], 'single'));\n\
fclose(fileID);\n\
fileID = fopen('D_mul.bin', 'rb');\n\
D = single(fread(fileID, [m, n], 'single'));\n\
fclose(fileID);\n\
\n\
if transA; A = A'; end\n\
if transB; B = B'; end\n\
\n\
E = alpha * A * B + beta * C;\n\
\n\
norm(D - E)";
  printf(script, m, n, p, transA, transB, alpha, beta);
  fclose(script_file);
#endif
  free(A.data);
  free(B.data);
  free(C.data);
  return 0;
}
