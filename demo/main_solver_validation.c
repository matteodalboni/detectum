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

#define TICKTOCK

#ifdef TICKTOCK
#include <time.h>
static inline int tick(struct timespec* t0) {
#ifdef _WIN32
  if (timespec_get(t0, TIME_UTC) == TIME_UTC) return 1;
#else
  if (clock_gettime(CLOCK_REALTIME, t0) == 0) return 1;
#endif
  return 0;
}
static inline double tock(struct timespec* t0) {
  struct timespec tf = { 0 }; tick(&tf);
  return ((tf.tv_sec - t0->tv_sec) + ((tf.tv_nsec - t0->tv_nsec) * 1e-9));
}
#endif
#include "detectum.h"
#include <stdlib.h>
#include <stdio.h>

static inline Matrixf matrixf_new(size_t rows, size_t cols)
{
  Matrixf A = { rows, cols, calloc(rows * cols, sizeof(float)) };

  return A;
}

#define M 200
#define N 180
#define P 40

int main(void)
{
  FILE* A_file = fopen("../A.bin", "rb");
  FILE* b_file = fopen("../b.bin", "rb");
  FILE* x_file = fopen("../x.bin", "wb");
  Matrixf A = matrixf_new(M, N), B = matrixf_new(M, P);
  Matrixf X = { N, P, B.data };
#ifdef TICKTOCK
  struct timespec t0;
#endif
  if (!A.data || !B.data) return -1;
  fread(A.data, sizeof(float), A.rows * A.cols, A_file);
  fread(B.data, sizeof(float), B.rows * B.cols, b_file);
  fclose(A_file);
  fclose(b_file);
#ifdef TICKTOCK
  tick(&t0);
#endif
  if (matrixf_solve_qr(&A, &B, &X)) return -1;
#ifdef TICKTOCK
  printf("Elapsed time: %f s\n", tock(&t0));
#endif
  fwrite(X.data, sizeof(float), X.rows * X.cols, x_file);
  fclose(x_file);
  free(A.data);
  free(B.data);

  return 0;
}
