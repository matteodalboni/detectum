#include "detectum.h"
#include <stdio.h>

#define at(A, i, j) dtm_matf_at(A, i, j)

int dtm_matf_decomp_ldl(Dtm_matf* A)
{
  const size_t n = A->rows;
  size_t i, j, k;
  float a, * Ai, * Aj;

  for (j = 0; j < n; j++) {
    Aj = &at(A, 0, j);
    for (i = 0; i < j; i++) {
      Ai = &at(A, 0, i);
      a = Ai[j] * at(A, i, i);
      for (k = j; k < n; k++) {
        Aj[k] -= Ai[k] * a;
      }
    }
    a = at(A, j, j);
    if (a != 0) {
      for (k = j; k < n; k++) {
        if (k > j) {
          Aj[k] /= a;
        }
      }
    }
  }
  return 0;
}

#define n 6

int main(void)
{
  float A_data[n * n] = {
     92,   85,   -4, -60,  -40,  55,
     85,  147,   44, -84, -111,  97,
     -4,   44,  152,  86, -125,  23,
    -60,  -84,   86, 334,   -4, -99,
    -40, -111, -125,  -4,  173, -93,
     55,   97,   23, -99,  -93,  93
  };
  float A_data_copy[n * n] = { 0 };
  float L_data[n * n] = { 0 };
  float D_data[n * n] = { 0 };
  Dtm_matf A = { n, n, A_data };
  Dtm_matf L = { n, n, L_data };
  Dtm_matf D = { n, n, D_data };
  size_t i, j;

  dtm_matf_init(&A, n, n, A_data, 1);
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");
  for (i = 0; i < n * n; i++) A_data_copy[i] = A_data[i];
  
  printf("\nLDL decomposition\n");
  dtm_matf_decomp_ldl(&A);
  for (j = 0; j < n; j++) {
    at(&D, j, j) = at(&A, j, j);
    at(&L, j, j) = 1;
    for (i = j + 1; i < n; i++)
      at(&L, i, j) = at(&A, i, j);
  }
  printf("\nL = \n"); dtm_matf_print(&L, "%9.4f ");
  printf("\nD = \n"); dtm_matf_print(&D, "%9.4f ");
  dtm_matf_multiply_inplace(&D, &L, &L, 0, 1, A_data);
  printf("\nL*D*L' = \n"); dtm_matf_print(&D, "%9.4f ");
  for (i = 0; i < n * n; i++) A_data_copy[i] -= D.data[i];
  printf("\n||L*D*L' - A||_F = %g\n", normf(A_data_copy, n * n, 1));
  for (i = 0; i < n * n; i++) A_data_copy[i] = D.data[i];

  printf("\nCholesky decomposition\n");
  if (dtm_matf_decomp_chol(&D)) {
    printf("The matrix is not positive definite!\n");
    return 1;
  }
  for (j = 0; j < n - 1; j++)
    for (i = j + 1; i < n; i++)
      at(&D, i, j) = 0;
  printf("\nR = \n"); dtm_matf_print(&D, "%9.4f ");
  dtm_matf_multiply(&D, &D, &L, 1, 0, 1, 0);
  printf("\nR'*R = \n"); dtm_matf_print(&L, "%9.4f ");
  for (i = 0; i < n * n; i++) A_data_copy[i] -= L.data[i];
  printf("\n||R'*R - A||_F = %g\n", normf(A_data_copy, n * n, 1));
  return 0;
}
