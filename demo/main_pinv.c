#include "detectum.h"
#include <stdio.h>

#define m 8
#define n 6

int main(void)
{
  float A_data[] = {
        64,   2,   3,  61,  60,   6,
         9,  55,  54,  12,  13,  51,
        17,  47,  46,  20,  21,  43,
        40,  26,  27,  37,  36,  30,
        32,  34,  35,  29,  28,  38,
        41,  23,  22,  44,  45,  19,
        49,  15,  14,  52,  53,  11,
         8,  58,  59,   5,   4,  62
  };
    float b_data[] = { 
        260, 260, 260, 260, 260, 260, 260, 260 
    };
    float work[n * (n + 1)];
    Dtm_matf A, b, x = { n, 1, work };
    
    dtm_matf_init(&A, m, n, A_data, 1);
    dtm_matf_init(&b, m, 1, b_data, 0);
    printf("\nA = \n"); dtm_matf_print(&A, "%9.0f");
    dtm_matf_pseudoinv(&A, -1, work);
    printf("\npinv(A) = \n"); dtm_matf_print(&A, "%9.4f");
    dtm_matf_multiply(&A, &b, &x, 1, 0, 0, 0);
    printf("\nx = \n"); dtm_matf_print(&x, "%9.4f");

  return 0;
}
