#include "detectum.h"
#include <stdio.h>
#include <math.h>

#define at(A, i, j) dtm_matf_at(A, i, j)

// This function extracts the eigenvalues from the quasitriangular Schur 
// matrix T. Unlike dtm_matf_get_eigenvalues, this can work with general
// 2-by-2 blocks.
static void get_eigvals(Dtm_matf* T, float* lambda_re, float* lambda_im)
{
  size_t i = 0;
  const size_t n = T->rows;
  float t, s, r;

  while (i < n)
  {
    if (i + 1 == n || at(T, i + 1, i) == 0) {
      lambda_re[i] = at(T, i, i);
      lambda_im[i] = 0;
      i += 1;
    }
    else {
      t = 0.5f * (at(T, i, i) - at(T, i + 1, i + 1));
      s = t * t + at(T, i + 1, i) * at(T, i, i + 1);
      r = (s < 0) ? sqrtf(-s) : sqrtf(s);
      lambda_re[i] = lambda_re[i + 1] = at(T, i + 1, i + 1) + t;
      lambda_im[i] = lambda_im[i + 1] = 0;
      if (s >= 0) {
        lambda_re[i + 0] -= r;
        lambda_re[i + 1] += r;
      }
      else {
        lambda_im[i + 0] -= r;
        lambda_im[i + 1] += r;
      }
      i += 2;
    }
  }
}

static void get_eigvals2x2(float* lambda,
  float a00, float a01, float a10, float a11)
{
  float t = 0.5f * (a00 - a11);
  float s = t * t + a10 * a01;
  float r = (s < 0) ? sqrtf(-s) : sqrtf(s);

  lambda[0] = lambda[2] = a11 + t;
  lambda[1] = lambda[3] = 0;
  lambda[0 + (s < 0)] -= r;
  lambda[2 + (s < 0)] += r;
}

static int is_quasitriu(Dtm_matf* T, float tol)
{
  size_t i = 0;
  const size_t n = T->rows;
  const float eps = tol * normf(T->data, n * n, 1);

  while (i + 2 < n) {
    if (fabsf(at(T, i + 1, i)) <= eps) {
      at(T, i + 1, i) = 0; i += 1;
    }
    else {
      if (fabsf(at(T, i + 2, i + 1)) <= eps) {
        at(T, i + 2, i + 1) = 0; i += 2;
      }
      else return 0;
    }
  }

  return 1;
}

#define ALGO 2
#define TEST 5
#define ITER 1000
#define TOL 1e-6f

float A_data[] = {
#if (TEST == 0) // gallery(3)
  - 149, -50, -154,
   537, 180,  546,
   -27,  -9,  -25
#elif (TEST == 1) // symmetric with repeated eigenvalues
  3, 2, 4,
  2, 0, 2,
  4, 2, 3
#elif (TEST == 2) // nonsymmetric with repeated real eigenvalues
   6,  12,  19,
  -9, -20, -33,
   4,  9,   15
#elif (TEST == 3) // gallery('minij',10)
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
  1, 2, 3, 3, 3, 3, 3, 3, 3, 3,
  1, 2, 3, 4, 4, 4, 4, 4, 4, 4,
  1, 2, 3, 4, 5, 5, 5, 5, 5, 5,
  1, 2, 3, 4, 5, 6, 6, 6, 6, 6,
  1, 2, 3, 4, 5, 6, 7, 7, 7, 7,
  1, 2, 3, 4, 5, 6, 7, 8, 8, 8,
  1, 2, 3, 4, 5, 6, 7, 8, 9, 9,
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10
#elif (TEST == 4) // A(n-1,n-1) = 0 and complex conjugate pair of eigenvalues
  0, 0, 1,
  1, 0, 0,
  0, 1, 0
#elif (TEST == 5) // complex conjugate pair of eigenvalues 
   1, 1, 1, 3,
   1, 2, 1, 1,
   1, 1, 3, 1,
  -2, 1, 1, 4
#elif (TEST == 6) // gallery('hanowa',10)
  - 1,  0,  0,  0,  0, -1,  0,  0,  0,  0,
   0, -1,  0,  0,  0,  0, -2,  0,  0,  0,
   0,  0, -1,  0,  0,  0,  0, -3,  0,  0,
   0,  0,  0, -1,  0,  0,  0,  0, -4,  0,
   0,  0,  0,  0, -1,  0,  0,  0,  0, -5,
   1,  0,  0,  0,  0, -1,  0,  0,  0,  0,
   0,  2,  0,  0,  0,  0, -1,  0,  0,  0,
   0,  0,  3,  0,  0,  0,  0, -1,  0,  0,
   0,  0,  0,  4,  0,  0,  0,  0, -1,  0,
   0,  0,  0,  0,  5,  0,  0,  0,  0, -1
#elif (TEST == 7)
  0, 0, 0, -1e5f,
  0, 0, -1e5f, 0,
  0, -1e5f, 0, 0,
  -1e5f, 0, 0, 0
#elif (TEST == 8) // see "Variants of the QR Algorithm" by Cleve Moler
  0, 2, 0, -1,
  1, 0, 0,  0,
  0, 1, 0,  0,
  0, 0, 1,  0
#elif (TEST == 9) // see "Variants of the QR Algorithm" by Cleve Moler
  0,     1,      0, 0,
  1,     0, -1e-4f, 0,
  0, 1e-4f,      0, 1,
  0,     0,      1, 0
#elif (TEST == 10) // permutation matrix
  0, 0, 0, 0, 0, 0, 0, 1,
  0, 0, 0, 0, 0, 0, 1, 0,
  0, 0, 0, 0, 1, 0, 0, 0,
  0, 1, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 1, 0, 0,
  0, 0, 0, 1, 0, 0, 0, 0,
  0, 0, 1, 0, 0, 0, 0, 0,
  1, 0, 0, 0, 0, 0, 0, 0
#elif (TEST == 11)
  0, 1,
  1, 0
#endif
};
#define NUMEL (sizeof(A_data) / sizeof(A_data[0]))

#if (ALGO == 0) 
// Single shift QR iteration
int main(void)
{
  int iter = ITER;
  size_t i, n = (size_t)sqrtf(NUMEL);
  float s = 0;
  const float eps = epsf(1);
  float A_data_copy[NUMEL] = { 0 };
  float lambda[NUMEL + 1] = { 0 };
  float U_data[NUMEL] = { 0 };
  float Q_data[NUMEL] = { 0 };
  float R_data[NUMEL] = { 0 };
  Dtm_matf A = { n, n, A_data };
  Dtm_matf U = { n, n, U_data };
  Dtm_matf Q = { n, n, Q_data };
  Dtm_matf R = { n, n, R_data };

  dtm_matf_transpose(&A);
  for (i = 0; i < n * n; i++) A_data_copy[i] = A_data[i];
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");

  dtm_matf_decomp_hess(&A, &U);
  dtm_matf_transpose(&U);
  while (iter && !is_quasitriu(&A, TOL)) {
    s = at(&A, n - 1, n - 1);
#if 1 // Demmel shift
    get_eigvals2x2(lambda,
      at(&A, n - 2, n - 2), at(&A, n - 2, n - 1),
      at(&A, n - 1, n - 2), at(&A, n - 1, n - 1));
    s = fabsf(lambda[0] - s) < fabsf(lambda[2] - s) ? lambda[0] : lambda[2];
#endif
    if (s == 0) s = eps;
    for (i = 0; i < n; i++) at(&A, i, i) -= s;
    dtm_matf_decomp_qr(&A, &Q, 0, &U);
    for (i = 0; i < n * n; i++) R.data[i] = A.data[i];
    dtm_matf_multiply(&R, &Q, &A, 1, 0, 0, 0);
    for (i = 0; i < n; i++) at(&A, i, i) += s;
    iter--;
  }
  dtm_matf_transpose(&U);

  printf("\n# iterations: %d\n", ITER - iter);

  for (i = 0; i < n * n; i++) R.data[i] = A.data[i];
  printf("\nT = \n"); dtm_matf_print(&R, "%9.4f ");
  printf("\nU = \n"); dtm_matf_print(&U, "%9.4f ");
  get_eigvals(&R, lambda, lambda + n);

  dtm_matf_multiply(&U, &R, &Q, 1, 0, 0, 0);
  dtm_matf_multiply(&Q, &U, &A, 1, 0, 0, 1);
  printf("\nU*T*U' = \n"); dtm_matf_print(&A, "%9.4f ");
  for (i = 0; i < n * n; i++) A_data_copy[i] -= A_data[i];
  printf("\n||U*T*U' - A||_F = %g\n", normf(A_data_copy, n * n, 1));

  printf("\nEigenvalues\n");
  for (i = 0; i < n; i++) {
    printf("%4zu: %+.4f", i + 1, lambda[i]);
    if (lambda[i + n]) printf("%+.4fi", lambda[i + n]);
    printf("\n");
  }

  return 0;
}
#elif (ALGO == 1)
// Orthogonal iteration (slow to converge with nonsymmetric matrices
// when the magnitudes of some eigenvalues are close to each other)
int main(void)
{
  int iter = ITER;
  size_t i, n = (size_t)sqrtf(NUMEL);
  float A_data_copy[NUMEL] = { 0 };
  float lambda[NUMEL + 1] = { 0 };
  float P_data[NUMEL] = { 0 };
  float U_data[NUMEL] = { 0 };
  float T_data[NUMEL] = { 0 };
  Dtm_matf A = { n, n, A_data };
  Dtm_matf P = { n, n, P_data };
  Dtm_matf U = { n, n, U_data };
  Dtm_matf T = { n, n, T_data };

  dtm_matf_transpose(&A);
  for (i = 0; i < n * n; i++) A_data_copy[i] = A_data[i];
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");

  dtm_matf_decomp_hess(&A, &P);
  //printf("\nH = \n"); dtm_matf_print(&A, "%9.4f ");
  //printf("\nP = \n"); dtm_matf_print(&P, "%9.4f ");

  for (i = 0; i < n * n; i++) T.data[i] = A.data[i];

  while (iter--) {
    dtm_matf_decomp_qr(&T, &U, 0, 0);
    dtm_matf_multiply(&A, &U, &T, 1, 0, 0, 0);
  }

  for (i = 0; i < n * n; i++) A.data[i] = T.data[i];
  dtm_matf_multiply(&U, &A, &T, 1, 0, 1, 0);
  for (i = 0; i < n * n; i++) A.data[i] = U.data[i];
  dtm_matf_multiply(&P, &A, &U, 1, 0, 0, 0);

  for (i = 0; i < n - 1; i++)
    if (fabsf(at(&T, i + 1, i)) < TOL) at(&T, i + 1, i) = 0;

  printf("\nT = \n"); dtm_matf_print(&T, "%9.4f ");
  printf("\nU = \n"); dtm_matf_print(&U, "%9.4f ");
  get_eigvals(&T, lambda, lambda + n);

  dtm_matf_multiply(&U, &T, &A, 1, 0, 0, 0);
  dtm_matf_multiply(&A, &U, &T, 1, 0, 0, 1);
  printf("\nU*T*U' = \n"); dtm_matf_print(&T, "%9.4f ");
  for (i = 0; i < n * n; i++) A_data_copy[i] -= T.data[i];
  printf("\n||U*T*U' - A||_F = %g\n", normf(A_data_copy, n * n, 1));

  printf("\nEigenvalues\n");
  for (i = 0; i < n; i++) {
    printf("%4zu: %+.4f", i + 1, lambda[i]);
    if (lambda[i + n]) printf("%+.4fi", lambda[i + n]);
    printf("\n");
  }

  return 0;
}
#else 
// Francis double implicit shift QR iteration
int main(void)
{
  int iter;
  size_t i, n = (size_t)sqrtf(NUMEL);
  float A_data_copy[NUMEL] = { 0 };
  float lambda[NUMEL + 1] = { 0 };
  float U_data[NUMEL] = { 0 };
  float B_data[NUMEL] = { 0 };
  Dtm_matf A = { n, n, A_data };
  Dtm_matf U = { n, n, U_data };
  Dtm_matf B = { n, n, B_data };

  dtm_matf_transpose(&A);
  for (i = 0; i < n * n; i++) A_data_copy[i] = A_data[i];
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");

  iter = dtm_matf_decomp_schur(&A, &U);

  printf("\n# iterations: %d\n", iter);

  printf("\nT = \n"); dtm_matf_print(&A, "%9.4f ");
  printf("\nU = \n"); dtm_matf_print(&U, "%9.4f ");
  dtm_matf_get_eigenvalues(&A, lambda, lambda + n);

  dtm_matf_multiply(&U, &A, &B, 1, 0, 0, 0);
  dtm_matf_multiply(&B, &U, &A, 1, 0, 0, 1);
  printf("\nU*T*U' = \n"); dtm_matf_print(&A, "%9.4f ");
  for (i = 0; i < n * n; i++) A_data_copy[i] -= A_data[i];
  printf("\n||U*T*U' - A||_F = %g\n", normf(A_data_copy, n * n, 1));

  printf("\nEigenvalues\n");
  for (i = 0; i < n; i++) {
    printf("%4zu: %+.5f", i + 1, lambda[i]);
    if (lambda[i + n]) printf("%+.5fi", lambda[i + n]);
    printf("\n");
  }

  return 0;
}
#endif
