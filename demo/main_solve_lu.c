#include "detectum.h"
#include <stdio.h>

#define at(A, i, j) dtm_matf_at(A, i, j)

#define n 4
#define p 4

int main(void)
{
  float A_data[n * n] = {
     4, -1, -6,  0,
    -5, -4, 10,  8,
     0,  9,  4, -2,
     1,  0, -7,  5,
  };
  float B_data[n * p] = {
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1
    //2, 21, -12, -6
  };
  float P_data[n * n] = { 0 };
  float L_data[n * n] = { 0 };
  Dtm_matf A, B, P, L;
  size_t i, j;

  dtm_matf_init(&A, n, n, A_data, 1);
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");
  if (1) {
    dtm_matf_init(&B, n, p, B_data, 1);
    printf("\nB = \n"); dtm_matf_print(&B, "%9.4f ");
    if (dtm_matf_solve_lu(&A, &B)) return 1; 
    printf("\nX = \n"); dtm_matf_print(&B, "%9.4f ");
  }
  else
  {
    dtm_matf_init(&P, n, n, P_data, 0);
    dtm_matf_init(&L, n, n, L_data, 0);
    for (j = 0; j < n; j++)
      for (i = 0; i < n; i++) {
        at(&P, i, j) = (float)(i == j);
        at(&L, i, j) = (float)(i == j);
      }
    if (dtm_matf_decomp_lu(&A, 0, &P)) return 1;
    for (j = 0; j < n; j++)
      for (i = j + 1; i < n; i++) {
        at(&L, i, j) = at(&A, i, j);
        at(&A, i, j) = 0;
      }
    printf("\nU = \n"); dtm_matf_print(&A, "%9.4f ");
    printf("\nL = \n"); dtm_matf_print(&L, "%9.4f ");
    printf("\nP = \n"); dtm_matf_print(&P, "%9.4f ");
  }

  return 0;
}
