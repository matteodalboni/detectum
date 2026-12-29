// This example is taken from Matlab documentation:
// https://it.mathworks.com/help/matlab/math/systems-of-linear-equations.html

#include <math.h>
#include <stdio.h>
#include "detectum.h"

#define M 6
#define N 2

int main(void)
{
  int i;
  float t[M] = { 0.0f, 0.3f, 0.8f, 1.1f, 1.6f, 2.3f };
  float y[M] = { 0.82f, 0.72f, 0.63f, 0.60f, 0.55f, 0.50f };
  float data[M * N] = { 0 };
  Dtm_matf E = { M, N, data }, Y = { M, 1, y }, X = { N, 1, y };

  for (i = 0; i < M; i++) {
    dtm_matf_at(&E, i, 0) = 1;
    dtm_matf_at(&E, i, 1) = expf(-t[i]);
  }
    
  dtm_matf_solve_qr(&E, &Y, &X);

  printf("The model is y(t) = %f%+f*exp(-t)", y[0], y[1]);

  return 0;
}
