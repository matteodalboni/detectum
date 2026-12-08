#include "detectum.h"
#include <stdio.h>

#define m 5
#define n 4
#define p 2

int main(void)
{
#if 1 // Initialization by matrixf_init
  Matrixf A, B, X;

  matrixf_init(&A, m, n,
    (float[]) {
      17, 24,  1,  8,
      23,  5,  7, 14,
       4,  6, 13, 20,
      10, 12, 19, 21,
      11, 18, 25,  2
  }, 1);
  matrixf_init(&B, m, p,
    (float[]) {
      15, 3 * 15,
      16, 3 * 16,
      22, 3 * 22,
       3, 3 * 3,
       9, 3 * 9
  }, 1);
  matrixf_init(&X, n, p, B.data, 0);
#else // Initialization by matrixf_make
  Matrixf A = matrixf_make(m, n,
    (float[]) {
      17, 24,  1,  8,
      23,  5,  7, 14,
       4,  6, 13, 20,
      10, 12, 19, 21,
      11, 18, 25,  2
  }, 1);
  Matrixf B = matrixf_make(m, p,
    (float[]) {
      15, 3 * 15,
      16, 3 * 16,
      22, 3 * 22,
       3, 3 * 3,
       9, 3 * 9
  }, 1);
  Matrixf X = matrixf_make(n, p, B.data, 0);
#endif
  printf("\nA = \n"); matrixf_print(&A, "%9.4f ");
  printf("\nB = \n"); matrixf_print(&B, "%9.4f ");
  matrixf_solve_qr(&A, &B, &X);
  printf("\nThe (least-squares) solution to the linear system A*X = B is:\n");
  printf("\nX = \n"); matrixf_print(&X, "%9.4f ");
  return 0;
}
