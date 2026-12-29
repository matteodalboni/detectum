#include "detectum.h"
#include <stdio.h>

#define at(A, i, j) dtm_matf_at(A, i, j)

#define ALGO 2
#define TEST 0
#define ITER 50

static void copy_matrix(Dtm_matf* Dest, Dtm_matf* Src)
{
  size_t i, len = Src->rows * Src->cols;

  Dest->rows = Src->rows;
  Dest->cols = Src->cols;
  for (i = 0; i < len; i++) {
    Dest->data[i] = Src->data[i];
  }
}

int main(void)
{
#if (TEST == 0)
#define m 8
#define n 8
  float A_data[] = {
     0, 1, 0, 0, 0, 0, 0, 1,
     1, 0, 1, 0, 0, 0, 0, 0,
     0, 1, 0, 1, 0, 0, 0, 0,
     0, 0, 1, 0, 1, 0, 0, 0,
     0, 0, 0, 1, 0, 1, 0, 0,
     0, 0, 0, 0, 1, 0, 1, 0,
     0, 0, 0, 0, 0, 1, 0, 1,
    -1, 0, 0, 0, 0, 0, 1, 0
  };
#elif (TEST == 1)
#define m 4
#define n 5
  float A_data[] = {
    17, 24,  1,  8, 15,
    23,  5,  7, 14, 16,
     4,  6, 13, 20, 22,
    10, 12, 19, 21,  3
  };
#elif (TEST == 2)
#define m 5
#define n 4
  float A_data[m * n] = {
    17, 24,  1,  8,
    23,  5,  7, 14,
    4,  6, 13, 20,
    10, 12, 19, 21,
    11, 18, 25,  2
  };
#elif (TEST == 3)
#define m 6
#define n 5
  float A_data[m * n] = {
    0,  1, 0, 26, 26,
    0, 32, 0, 21, 21,
    0,  9, 0, 22, 22,
    0, 28, 0, 17, 17,
    0,  5, 0, 12, 12,
    0, 36, 0, 13, 13
  };
#else
#define m 6
#define n 5
  float A_data[m * n] = { 0 };
#endif
#define p (m > n ? m : n)

  int i, j = 0, k = 0, iter = ITER;
  float s = 0;
  float A_copy[m * n] = { 0 };
  float U_data[m * m] = { 0 };
  float V_data[n * n] = { 0 };
  float P_data[p * p] = { 0 };
  float Q_data[p * p] = { 0 };
  float W_data[p * p] = { 0 };
  Dtm_matf A = { 0 };
  Dtm_matf U = { m, m, U_data };
  Dtm_matf V = { n, n, V_data };
  Dtm_matf P = { m, m, P_data };
  Dtm_matf Q = { m, m, Q_data };
  Dtm_matf W = { m, n, W_data };
  Dtm_matf* X = 0;

  dtm_matf_init(&A, m, n, A_data, 1);
  for (i = 0; i < m * n; i++) A_copy[i] = A_data[i];
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");
#if (ALGO == 0)
  // Paul Godfrey (2026). Simple SVD 
  // (https://www.mathworks.com/matlabcentral/fileexchange/12674-simple-svd), 
  // MATLAB Central File Exchange. Retrieved November 26, 2026. 
  for (i = 0; i < p * p; i++) {
    if (i < m * m) U.data[i] = (float)!(i % (m + 1));
    if (i < n * n) V.data[i] = (float)!(i % (n + 1));
  }
  for (j = 0; j < 2 * iter; j++) {
    if (j) dtm_matf_permute(&A, &P, 1, 0);
    P.rows = 1;
    P.cols = A.cols;
    X = (j % 2) ? &V : &U;
    dtm_matf_transpose(X);
    dtm_matf_decomp_qr(&A, 0, &P, X);
    dtm_matf_transpose(X);
    for (k = 0; k < A.cols; k++)
      for (i = k + 1; i < A.rows; i++)
        at(&A, i, k) = 0;
    dtm_matf_transpose(&A);
  }
  dtm_matf_permute(&U, &P, 0, 0);
  for (j = 0; j < (m < n ? m : n); j++) {
    s = at(&A, j, j) < 0 ? -1.0f : 1.0f;
    for (i = 0; i < n; i++) at(&V, i, j) *= s;
    for (i = 0; i < m; i++) at(&A, i, j) *= s;
  }
#elif (ALGO == 1) 
  // See "Matrix Computations", Section 8.6.3 
  dtm_matf_init(&Q, n, n, Q_data, 0);
  dtm_matf_init(&P, 1, n, P_data, 0);
  dtm_matf_multiply(&A, &A, &Q, 1, 0, 1, 0);
  dtm_matf_decomp_schur_symm(&Q, &V);
  dtm_matf_multiply(&A, &V, &W, 1, 0, 0, 0);
  dtm_matf_decomp_qr(&W, &U, &P, 0);
  dtm_matf_permute(&V, &P, 0, 0);
  for (j = 0; j < (m < n ? m : n); j++) {
    if (at(&W, j, j) < 0) {
      at(&W, j, j) *= -1.0f;
      for (i = 0; i < m; i++)
        at(&U, i, j) *= -1.0f;
    }
    for (i = 0; i < j; i++)
      at(&W, i, j) = 0;
  }
  copy_matrix(&A, &W);
#elif (ALGO == 2)
  if (dtm_matf_decomp_svd_jacobi(&A, &U, &V) < 0) return -1;
#else
  if (dtm_matf_decomp_svd(&A, &U, &V) < 0) return -1;
#endif
  printf("\nU = \n"); dtm_matf_print(&U, "%9.4f ");
  printf("\nS = \n"); dtm_matf_print(&A, "%9.4f ");
  printf("\nV = \n"); dtm_matf_print(&V, "%9.4f ");

  copy_matrix(&W, &A);
  dtm_matf_multiply(&U, &A, &W, 1, 0, 0, 0);

  dtm_matf_multiply(&W, &V, &A, 1, 0, 0, 1);
  printf("\nU*S*V' = \n"); dtm_matf_print(&A, "%9.4f ");
  for (i = 0; i < m * n; i++) A_copy[i] -= A.data[i];
  printf("\n||A - U*S*V'||_F = %g\n", normf(A_copy, m * n, 1));

  dtm_matf_init(&P, m, m, P_data, 0);
  dtm_matf_multiply(&U, &U, &P, 1, 0, 0, 1);
  printf("\nU*U' = \n"); dtm_matf_print(&P, "%9.4f ");
  dtm_matf_multiply(&U, &U, &P, 1, 0, 1, 0);
  printf("\nU'*U = \n"); dtm_matf_print(&P, "%9.4f ");

  dtm_matf_init(&Q, n, n, Q_data, 0);
  dtm_matf_multiply(&V, &V, &Q, 1, 0, 0, 1);
  printf("\nV*V' = \n"); dtm_matf_print(&Q, "%9.4f ");
  dtm_matf_multiply(&V, &V, &Q, 1, 0, 1, 0);
  printf("\nV'*V = \n"); dtm_matf_print(&Q, "%9.4f ");

  return 0;
}
