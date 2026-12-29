#include "detectum.h"
#include <stdio.h>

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
  float B_data[n] = {
    128, 178, 176, 173, -200, 76
  };
  float C_data[n * n] = { 0 };
  int i, j;
  Dtm_matf A, B, C = { n, n, C_data };

  dtm_matf_init(&A, n, n, A_data, 1);
  dtm_matf_init(&B, n, 1, B_data, 1);
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");
  printf("\nB = \n"); dtm_matf_print(&B, "%9.4f ");
  if (dtm_matf_solve_chol(&A, &B)) {
    printf("The matrix is not positive definite!\n");
    return 1;
  }
  for (j = 0; j < n; j++)
    for (i = j + 1; i < n; i++) dtm_matf_at(&A, i, j) = 0;
  printf("\nR = \n"); dtm_matf_print(&A, "%9.4f ");
  printf("\nX = \n"); dtm_matf_print(&B, "%9.4f ");
  dtm_matf_multiply(&A, &A, &C, 1, 0, 1, 0);
  printf("\nR'*R = \n"); dtm_matf_print(&C, "%9.4f ");

  return 0;
}
