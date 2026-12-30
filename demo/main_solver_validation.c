/*
clear; close all; clc;

m = 200;
n = 180;
d = 40;

p = "./";

A = single(randn(m, n));
b = single(randn(size(A, 1), d));

tic
x = A\b;
toc

fileID = fopen(p + "A.bin",'w');
fwrite(fileID, A, 'single');
fclose(fileID);
fileID = fopen(p + "b.bin",'w');
fwrite(fileID, b, 'single');
fclose(fileID);

disp('Run the program and press "enter" to continue...'); pause()

fileID = fopen(p + "x.bin",'r');
xc = fread(fileID, size(x), 'single');
fclose(fileID);

figure; plot(x(:)-xc(:))
*/

#include "detectum.h"
#include "utils/tictoc.h"
#include <stdlib.h>
#include <stdio.h>

#define m 200
#define n 180
#define p 40

int main(void)
{
  FILE* A_file = fopen("../A.bin", "rb");
  FILE* b_file = fopen("../b.bin", "rb");
  FILE* x_file = fopen("../x.bin", "wb");
  Dtm_matf A = dtm_matf_dyn(m, n), B = dtm_matf_dyn(m, p);
  Dtm_matf X = { n, p, B.data };
  struct timespec t0;

  if (!A.data || !B.data) return -1;
  fread(A.data, sizeof(float), A.rows * A.cols, A_file);
  fread(B.data, sizeof(float), B.rows * B.cols, b_file);
  fclose(A_file);
  fclose(b_file);
  tic(&t0);
  if (dtm_matf_solve_qr(&A, &B, &X)) return -1;
  printf("Elapsed time: %f s\n", toc(&t0));
  fwrite(X.data, sizeof(float), X.rows * X.cols, x_file);
  fclose(x_file);
  free(A.data);
  free(B.data);

  return 0;
}
