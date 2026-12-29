#include "detectum.h"
#include <stdio.h>

#define m 5
#define n 4
#define p 2

int main(void)
{
  Dtm_matf A, B, X;

  dtm_matf_init(&A, m, n,
    (float[]) {
      17, 24,  1,  8,
      23,  5,  7, 14,
       4,  6, 13, 20,
      10, 12, 19, 21,
      11, 18, 25,  2
  }, 1);
  dtm_matf_init(&B, m, p,
    (float[]) {
      15, 3 * 15,
      16, 3 * 16,
      22, 3 * 22,
       3, 3 * 3,
       9, 3 * 9
  }, 1);
  dtm_matf_init(&X, n, p, B.data, 0);
  printf("\nA = \n"); dtm_matf_print(&A, "%9.4f ");
  printf("\nB = \n"); dtm_matf_print(&B, "%9.4f ");
  dtm_matf_solve_qr(&A, &B, &X);
  printf("\nThe (least-squares) solution to the linear system A*X = B is:\n");
  printf("\nX = \n"); dtm_matf_print(&X, "%9.4f ");
  return 0;
}
