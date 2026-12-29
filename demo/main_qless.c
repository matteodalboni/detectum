// Compute the solution to the linear system A*x = b without
// explicitly forming the matrix Q (Q-less QR decomposition):
// A'*A*x = A'*b --> R'*Q'*Q*R*x = A'*b --> R'*R*x = A'*b.

#include "detectum.h"
#include <stdio.h>

int main(void)
{
  float A_data[] = {
     0.358539f, -0.432372f, -0.494633f,
     0.163691f, -0.220791f, -0.214771f,
    -0.017439f,  0.025393f,  0.023145f,
    -0.190184f,  0.225201f,  0.264294f,
    -0.195261f,  0.216867f,  0.275309f
  };
  float b_data[] = { 1, 1, 1, 1, 1 };
  Dtm_matf A, b;
  Dtm_matf x = dtm_matf(3, 1);

  dtm_matf_init(&A, 5, 3, A_data, 1);
  dtm_matf_init(&b, 5, 1, b_data, 1);
  printf("\nA = \n"); dtm_matf_print(&A, "%10.6f ");
  printf("\nb = \n"); dtm_matf_print(&b, "%10.4f ");
  dtm_matf_multiply(&A, &b, &x, 1, 0, 1, 0);
  dtm_matf_decomp_qr(&A, 0, 0, 0);
  dtm_matf_transpose(&A); dtm_matf_solve_tril(&A, &x, &b, 0);
  dtm_matf_transpose(&A); dtm_matf_solve_triu(&A, &b, &x, 0);
  printf("\nx = \n"); dtm_matf_print(&x, "%10.4f ");
  return 0;
}
