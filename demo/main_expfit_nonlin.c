// Fit the exponential model y = c exp(p x) + d exp(q x) 
// using Jacquelin's method.
// Jacquelin, Jean. "Régressions et équations intégrales."

#include "detectum.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#define at(A, i, j) matrixf_at(A, i, j)

#define m 36 // number of samples

int main(void)
{
  size_t i;
  Matrixf(x, m, 1);
  Matrixf(y, m, 1);
  Matrixf(A, m, 4);
  Matrixf(b, m, 1);
  Matrixf(c_ode, 4, 1);
  Matrixf(c_lin, 2, 1);
  Matrixf(A_eig, 2, 2);
  Matrixf(A_lin, m, 2);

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
  at(&A, 0, 0) = 0.0f;
  at(&A, 0, 1) = 0.0f;
  at(&A, 0, 2) = x.data[0];
  at(&A, 0, 3) = 1.0f;
  at(&b, 0, 0) = -at(&y, 0, 0);
  for (i = 1; i < m; i++) {
    at(&A, i, 0) = at(&A, i - 1, 0)
      + 0.5f * (x.data[i] - x.data[i - 1]) * (at(&y, i, 0) + at(&y, i - 1, 0));
    at(&A, i, 1) = at(&A, i - 1, 1)
      + 0.5f * (x.data[i] - x.data[i - 1]) * (at(&A, i, 0) + at(&A, i - 1, 0));
    at(&A, i, 2) = x.data[i];
    at(&A, i, 3) = 1.0f;
    at(&b, i, 0) = -at(&y, i, 0);
  }
  matrixf_solve_qr(&A, &b, &c_ode);

  // Calculate the roots of the characteristic equation (parameters p and q)
  at(&A_eig, 0, 0) = -c_ode.data[0];
  at(&A_eig, 0, 1) = -c_ode.data[1];
  at(&A_eig, 1, 0) = 1.0f;
  at(&A_eig, 1, 1) = 0.0f;
  matrixf_decomp_schur(&A_eig, 0);
  if (at(&A_eig, 1, 0) != 0.0f) {
    return -1;
  }

  // Obtain the linear coefficients (parameters c and d)
  for (i = 0; i < m; i++) {
    at(&A_lin, i, 0) = expf(at(&A_eig, 0, 0) * x.data[i]);
    at(&A_lin, i, 1) = expf(at(&A_eig, 1, 1) * x.data[i]);
    at(&b, i, 0) = at(&y, i, 0);
  }
  matrixf_solve_qr(&A_lin, &b, &c_lin);

  // Print the fitted model
  printf("\ny = @(x) %g*exp(%g*x)%+g*exp(%g*x);\n",
    at(&c_lin, 0, 0), at(&A_eig, 0, 0), at(&c_lin, 1, 0), at(&A_eig, 1, 1));

  return 0;
}
