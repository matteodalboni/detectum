#include "detectum_print.h"
#include "detectum.h"
#include <stdlib.h>

#define at(A, i, j) matrixf_at(A, i, j)

static inline Matrixf matrixf_new(size_t rows, size_t cols)
{
  Matrixf A = { rows, cols, calloc(rows * cols, sizeof(float)) };

  return A;
}

static void unpack_bidiag(Matrixf* A, Matrixf* U, Matrixf* V)
{
  size_t i, j;

  if (A->rows < A->cols) {
    matrixf_transpose(A);
    unpack_bidiag(A, V, U);
    matrixf_transpose(A);
    return;
  }
  for (i = 0; i < U->cols; i++) {
    at(U, i, i) = 1;
  }
  for (i = 0; i < V->cols; i++) {
    at(V, i, i) = 1;
  }
  matrixf_unpack_house(A, U, 0, 0);
  matrixf_transpose(A);
  matrixf_unpack_house(A, V, 1, 0);
  matrixf_transpose(A);
  if (U->rows > U->cols) {
    matrixf_transpose(A);
    A->cols = A->rows;
    matrixf_transpose(A);
  }
  for (j = 0; j < A->cols; j++) {
    for (i = 0; i < A->rows; i++) {
      if (i != j && (i + 1) != j) {
        at(A, i, j) = 0;
      }
    }
  }
}

#define ONE_STEP 1
#define m 10
#define n 5

int main(void)
{
  float A_data[m * n] = {
    92, 99,   1,  8, 15,
    98, 80,   7, 14, 16,
     4, 81,  88, 20, 22,
    85, 87,  19, 21,  3,
    86, 93,  25,  2,  9,
    17, 24,  76, 83, 90,
    23,  5,  82, 89, 91,
    79,  6,  13, 95, 97,
    10, 12,  94, 96, 78,
    11, 18, 100, 77, 84
  };
  float A_data_copy[m * n] = { 0 };
  size_t i;
  Matrixf A, C;
  Matrixf U = matrixf_new(m, m);
  Matrixf V = matrixf_new(n, n);

  matrixf_init(&A, m, n, A_data, 1);
  for (i = 0; i < m * n; i++) A_data_copy[i] = A_data[i];
  printf("A = [\n"); matrixf_print(&A, "%9.4f "); printf("];\n\n");
#if ONE_STEP
  matrixf_decomp_bidiag(&A, &U, &V);
#else
  matrixf_decomp_bidiag(&A, 0, 0);
  unpack_bidiag(&A, &U, &V);
#endif
  printf("B = [\n"); matrixf_print(&A, "%9.4f "); printf("];\n\n");
  printf("U = [\n"); matrixf_print(&U, "%9.4f "); printf("];\n\n");
  printf("V = [\n"); matrixf_print(&V, "%9.4f "); printf("];\n\n");

  C = matrixf_new(U.rows, A.cols);
  matrixf_multiply(&U, &A, &C, 1, 0, 0, 0);
  A.rows = m;
  A.cols = n;
  matrixf_multiply(&C, &V, &A, 1, 0, 0, 1);
  printf("U*B*V' = [\n"); matrixf_print(&A, "%9.4f "); printf("];\n\n");
  for (i = 0; i < m * n; i++) A_data_copy[i] -= A_data[i];
  printf("||U*B*V' - A||_F = %g\n", normf(A_data_copy, m * n, 1));

  free(U.data);
  free(V.data);
  free(C.data);

  return 0;
}
