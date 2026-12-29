#include "detectum.h"
#include <stdio.h>

#define at(A, i, j) dtm_matf_at(A, i, j)

int main(void)
{
  size_t i;
  float A_data_copy[9] = { 0 };
  float work[30];
  Dtm_matf A = dtm_matf(3, 3);
  at(&A, 0, 0) = 1;
  at(&A, 0, 1) = 1;
  at(&A, 1, 2) = 2;
  at(&A, 2, 2) = -1;

  for (i = 0; i < 9; i++) A_data_copy[i] = A.data[i];
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");
  dtm_matf_exp(&A, work);
  printf("\nexp(A) = \n"); dtm_matf_print(&A, "%9.4f ");
  dtm_matf_log(&A, work);
  printf("\nlog(exp(A)) = \n"); dtm_matf_print(&A, "%9.4f ");
  for (i = 0; i < 9; i++) A_data_copy[i] -= A.data[i];
  printf("\n||log(exp(A)) - A||_F = %g\n", normf(A_data_copy, 9, 1));

  return 0;
}
