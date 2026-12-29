// Fit the exponential model y = c exp(p x) + d exp(q x) 
// using Jacquelin's method.
// Jacquelin, Jean. "Régressions et équations intégrales."

#include "detectum.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#define at(A, i, j) dtm_matf_at(A, i, j)

#define m 36 // number of samples

int main(void)
{
  float c, d, p, q, dx;
  Dtm_matf x = dtm_matf(m, 1);
  Dtm_matf y = dtm_matf(m, 1);
  Dtm_matf A = dtm_matf(m, 4);
  Dtm_matf b = dtm_matf(m, 1);
  Dtm_matf coeff;
  size_t i;

  // Generate synthetic data
  printf("data = [\n");
  for (i = 0; i < m; i++) {
    x.data[i] = 0.2f * i;
    y.data[i] = 0.1f * (2.0f * (float)rand() / (float)RAND_MAX - 1.0f)
      + 2.0f * expf(-0.2f * x.data[i]) + 5.0f * expf(-0.7f * x.data[i]);
    printf("  %f %f\n", x.data[i], y.data[i]);
  }
  printf("];\n");

  // Compute the coefficients of the ODE y'' + a y' + b y = 0
  dtm_matf_init(&coeff, 4, 1, b.data, 0);
  at(&A, 0, 0) = 0.0f;
  at(&A, 0, 1) = 0.0f;
  at(&A, 0, 2) = x.data[0];
  at(&A, 0, 3) = 1.0f;
  at(&b, 0, 0) = -at(&y, 0, 0);
  for (i = 1; i < m; i++) {
    dx = x.data[i] - x.data[i - 1];
    at(&A, i, 0) = at(&A, i - 1, 0) + 0.5f * dx * (at(&y, i, 0) + at(&y, i - 1, 0));
    at(&A, i, 1) = at(&A, i - 1, 1) + 0.5f * dx * (at(&A, i, 0) + at(&A, i - 1, 0));
    at(&A, i, 2) = x.data[i];
    at(&A, i, 3) = 1.0f;
    at(&b, i, 0) = -at(&y, i, 0);
  }
  dtm_matf_solve_qr(&A, &b, &coeff);

  // Calculate the roots of the characteristic equation
  dtm_matf_init(&A, 2, 2, A.data, 0);
  at(&A, 0, 0) = -coeff.data[0];
  at(&A, 0, 1) = -coeff.data[1];
  at(&A, 1, 0) = 1.0f;
  at(&A, 1, 1) = 0.0f;
  dtm_matf_decomp_schur(&A, 0);
  if (at(&A, 1, 0) != 0.0f) {
    return -1;
  }
  p = at(&A, 0, 0);
  q = at(&A, 1, 1);

  // Obtain the linear coefficients
  dtm_matf_init(&A, m, 2, A.data, 0);
  dtm_matf_init(&coeff, 2, 1, b.data, 0);
  for (i = 0; i < m; i++) {
    at(&A, i, 0) = expf(p * x.data[i]);
    at(&A, i, 1) = expf(q * x.data[i]);
    at(&b, i, 0) = at(&y, i, 0);
  }
  dtm_matf_solve_qr(&A, &b, &coeff);
  c = coeff.data[0];
  d = coeff.data[1];

  // Print the fitted model
  printf("\ny = @(x) %g*exp(%g*x)%+g*exp(%g*x);\n", c, p, d, q);

  return 0;
}
