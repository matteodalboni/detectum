#include "detectum.h"
#include "utils/tictoc.h"
#include <stdlib.h>
#include <stdio.h>

#define at(A, i, j) dtm_matf_at(A, i, j)
// More accurate but slower version of dtm_matf_multiply()
int dtm_matf_multiply_accurate(Dtm_matf* A, Dtm_matf* B, Dtm_matf* C,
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
    dtm_matf_transpose(A);
  }
  if (transB) {
    dtm_matf_transpose(B);
  }
  for (j = 0; j < n; j++) {
    for (i = 0; i < m; i++) {
      at(C, i, j) = beta ? at(C, i, j) * beta : 0.0f;
      at(C, i, j) += alpha * dotf(&at(A, 0, i), 1, &at(B, 0, j), 1, p);
    }
  }
  if (!transA) {
    dtm_matf_transpose(A);
  }
  if (transB) {
    dtm_matf_transpose(B);
  }
  return 0;
}

#define m 2002
#define n 2001
#define p 2000

//#define PRINT
//#define EXPORT
//#define TRANSPOSE
#define DTM_MATF_MULTIPLY dtm_matf_multiply

int main(void)
{
  int i, transA = 1, transB = 1;
  float alpha = 2, beta = 3;
  Dtm_matf A = dtm_matf_dyn(m, p);
  Dtm_matf B = dtm_matf_dyn(p, n);
  Dtm_matf C = dtm_matf_dyn(m, n);
  struct timespec t0;

  for (i = 0; i < m * p; i++) A.data[i] = (float)rand() / (float)RAND_MAX;
  for (i = 0; i < p * n; i++) B.data[i] = (float)rand() / (float)RAND_MAX;
  for (i = 0; i < m * n; i++) C.data[i] = (float)rand() / (float)RAND_MAX;
  if (transA) dtm_matf_transpose(&A);
  if (transB) dtm_matf_transpose(&B);
#ifdef PRINT
  printf("A = [\n"); dtm_matf_print(&A, "%9.4f "); printf("];\n");
  printf("B = [\n"); dtm_matf_print(&B, "%9.4f "); printf("];\n");
  printf("C = [\n"); dtm_matf_print(&C, "%9.4f "); printf("];\n");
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
  tic(&t0);
#ifndef TRANSPOSE
  if (!DTM_MATF_MULTIPLY(&A, &B, &C, alpha, beta, transA, transB)) {
    printf("Elapsed time: %f s\n\n", toc(&t0));
  }
#else
  if (transB) dtm_matf_transpose(&B);
  if (!DTM_MATF_MULTIPLY(&A, &B, &C, alpha, beta, transA, 0)) {
    if (transB) dtm_matf_transpose(&B);
    printf("Elapsed time: %f s\n\n", toc(&t0));
  }
#endif
  else {
    printf("ERROR: size mismatch\n\n");
  }
#ifdef PRINT
  printf("%g * A%s * B%s + %g * C = D = [\n", alpha,
    transA ? "'" : "", transB ? "'" : "", beta);
  dtm_matf_print(&C, "%9.4f "); printf("];\n");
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
