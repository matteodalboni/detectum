#include "detectum.h"
#include <stdio.h>

#define at(A, i, j) dtm_matf_at(A, i, j)

#define n 4

int main(void)
{
  float A_data[n * n] = {
    16,  2,  3, 13,
     5, 11, 10,  8,
     9,  7,  6, 12,
     4, 14, 15,  1
  };
  float work[3 * (2 * n) * (2 * n) + 2 * n];
  int i, j;
  Dtm_matf A;
  Dtm_matf Z = dtm_matf(2 * n, 2 * n);
  Dtm_matf S = dtm_matf(n, n);
  Dtm_matf C = dtm_matf(n, n);
  Dtm_matf I = dtm_matf(n, n);

  dtm_matf_init(&A, n, n, A_data, 1);
  printf("A =\n"); dtm_matf_print(&A, "%9.4f");
  for (j = 0; j < n; j++) {
    for (i = 0; i < n; i++) {
      at(&Z, i + n, j) = +at(&A, i, j);
      at(&Z, i, j + n) = -at(&A, i, j);
    }
  }
  dtm_matf_exp(&Z, work);
  for (j = 0; j < n; j++) {
    for (i = 0; i < n; i++) {
      at(&S, i, j) = at(&Z, i + n, j);
      at(&C, i, j) = at(&Z, i + 0, j);
    }
  }
  printf("\nsin(A) =\n"); dtm_matf_print(&S, "%9.4f");
  printf("\ncos(A) =\n"); dtm_matf_print(&C, "%9.4f");
  dtm_matf_multiply(&S, &S, &I, 1, 0, 0, 0);
  dtm_matf_multiply(&C, &C, &I, 1, 1, 0, 0);
  printf("\nsin(A)^2 + cos(A)^2 =\n"); dtm_matf_print(&I, "%9.4f");
  return 0;
}
