#include "detectum.h"
#include <limits.h>
#include <float.h>
#include <math.h>
#ifndef DTM_MATF_PRINT_DISABLE
#include <stdio.h>
#endif

#ifndef NORMF_TSML
#define NORMF_TSML (1.0842022e-19f)
#endif
#ifndef NORMF_TBIG
#define NORMF_TBIG (4.5035996e+15f)
#endif
#ifndef HOUSEF_TOL
#define HOUSEF_TOL (1e-6f)
#endif
#ifndef DTM_MATF_TRANSPOSE_MIN_GCD
#define DTM_MATF_TRANSPOSE_MIN_GCD (8)
#endif
#ifndef DTM_MATF_DECOMP_SVD_MAX_ITER
#define DTM_MATF_DECOMP_SVD_MAX_ITER (100 * (int)n)
#endif
#ifndef DTM_MATF_DECOMP_SVD_TOL
#define DTM_MATF_DECOMP_SVD_TOL (1e-6f)
#endif
#ifndef DTM_MATF_DECOMP_SVD_JACOBI_MAX_ITER
#define DTM_MATF_DECOMP_SVD_JACOBI_MAX_ITER (10 * (int)n)
#endif
#ifndef DTM_MATF_DECOMP_SVD_JACOBI_TOL
#define DTM_MATF_DECOMP_SVD_JACOBI_TOL (1e-6f)
#endif
#ifndef DTM_MATF_DECOMP_SCHUR_SYMM_MAX_ITER
#define DTM_MATF_DECOMP_SCHUR_SYMM_MAX_ITER (100 * (int)n)
#endif
#ifndef DTM_MATF_DECOMP_SCHUR_SYMM_TOL
#define DTM_MATF_DECOMP_SCHUR_SYMM_TOL (1e-6f)
#endif
#ifndef DTM_MATF_DECOMP_SCHUR_MAX_ITER
#define DTM_MATF_DECOMP_SCHUR_MAX_ITER (100 * (int)n)
#endif
#ifndef DTM_MATF_DECOMP_SCHUR_TOL
#define DTM_MATF_DECOMP_SCHUR_TOL (1e-6f)
#endif
#ifndef DTM_MATF_DECOMP_SCHUR_AD_HOC_SHIFT_COUNT
#define DTM_MATF_DECOMP_SCHUR_AD_HOC_SHIFT_COUNT (5)
#endif
#ifndef DTM_MATF_EXP_PADE_ORDER
#define DTM_MATF_EXP_PADE_ORDER (4)
#endif
#ifndef DTM_MATF_LOG_ISS_THR
#define DTM_MATF_LOG_ISS_THR (0.5f)
#endif
#ifndef DTM_MATF_LOG_NTERMS
#define DTM_MATF_LOG_NTERMS (5)
#endif

#define at(A, i, j) dtm_matf_at(A, i, j)

float epsf(float x)
{
  return powf(2.0f, floorf(log2f(fabsf(x))) - 23.0f);
}

float dotf(const float* x, size_t step_x,
  const float* y, size_t step_y, size_t len)
{
  size_t i, b, p = 0;
  float v, w, sum = 0;
  float stack[sizeof(size_t) * CHAR_BIT];

  for (i = 0; i + 3 < len; i += 4) {
    v = x[(i + 0) * step_x] * y[(i + 0) * step_y]
      + x[(i + 1) * step_x] * y[(i + 1) * step_y];
    w = x[(i + 2) * step_x] * y[(i + 2) * step_y]
      + x[(i + 3) * step_x] * y[(i + 3) * step_y];
    v += w;
    for (b = 4; b & i; b <<= 1, p--) {
      v += stack[p - 1];
    }
    stack[p++] = v;
  }
  for (; i < len; i++) {
    sum += x[i * step_x] * y[i * step_y];
  }
  while (p) {
    sum += stack[--p];
  }
  return sum;
}

float normf(const float* v, size_t len, size_t step)
{
  size_t i;
  float s = 0, h = 0, a;
  const float tsml = NORMF_TSML;
  const float tbig = NORMF_TBIG;

  for (i = 0; i < len; i++) {
    a = fabsf(v[i * step]);
    if (a > tsml && a < tbig) {
      s += a * a;
    }
    else if (a > 0) {
      h = hypotf(h, a);
    }
  }
  return hypotf(sqrtf(s), h);
}

float givensf(float a, float b, float* c, float* s)
{
  float r = a;

  if (b == 0) {
    *c = 1.0f;
    *s = 0.0f;
  }
  else {
    r = hypotf(a, b);
    *c = +a / r;
    *s = -b / r;
  }
  return r;
}

float housef(float* x, size_t len, size_t step)
{
  size_t i;
  float b, beta = 0;
  const float a = x[0];
  const float tol = HOUSEF_TOL;
  const float nrm = normf(x + step, len - 1, step);

  if (nrm > tol * fabsf(a)) {
    b = a < 0 ? hypotf(a, nrm) : -hypotf(a, nrm);
    beta = (b - a) / b;
    x[0] = b;
    for (i = 1; i < len; i++) {
      x[step * i] /= a - b;
    }
  }
  else if (nrm > 0) {
    for (i = 1; i < len; i++) {
      x[step * i] = 0;
    }
  }
  return beta;
}

// Householder transformation X(imin:imax,jmin:jmax) = H*X(imin:imax,jmin:jmax),
// where H = I - beta*v*v' and v(0) = 1. step is the increment of v.
static void housef_lmul(Dtm_matf* X, const float* v, float beta,
  size_t imin, size_t imax, size_t jmin, size_t jmax, size_t step)
{
  size_t i, j;
  float h, * Xj;

  if (beta != 0) {
    for (j = jmin; j <= jmax; j++) {
      Xj = &at(X, 0, j);
      h = dotf(Xj + imin + 1, 1, v + step, step, imax - imin);
      h += Xj[imin];
      h *= beta;
      Xj[imin] -= h;
      for (i = imin + 1; i <= imax; i++) {
        Xj[i] -= h * v[(i - imin) * step];
      }
    }
  }
}

// Householder transformation X(imin:imax,jmin:jmax) = X(imin:imax,jmin:jmax)*H,
// where H = I - beta*v*v' and v(0) = 1. step is the increment of v.
static void housef_rmul(Dtm_matf* X, const float* v, float beta,
  size_t imin, size_t imax, size_t jmin, size_t jmax, size_t step)
{
  size_t i, j;
  const size_t m = X->rows;
  float h;

  if (beta != 0) {
    for (i = imin; i <= imax; i++) {
      h = dotf(&at(X, i, jmin + 1), m, v + step, step, jmax - jmin);
      h += at(X, i, jmin);
      h *= beta;
      at(X, i, jmin) -= h;
      for (j = jmin + 1; j <= jmax; j++) {
        at(X, i, j) -= h * v[(j - jmin) * step];
      }
    }
  }
}

void dtm_matf_init(Dtm_matf* A, size_t rows, size_t cols, float* data, int ordmem)
{
  A->data = data;
  if (ordmem) {
    A->rows = cols;
    A->cols = rows;
    dtm_matf_transpose(A);
  }
  else {
    A->rows = rows;
    A->cols = cols;
  }
}

void dtm_matf_print(Dtm_matf* A, const char* format)
{
#ifndef DTM_MATF_PRINT_DISABLE
  size_t i, j;

  for (i = 0; i < A->rows; i++) {
    for (j = 0; j < A->cols; j++) {
      printf(format, at(A, i, j));
    }
    printf("\n");
  }
#else
  (void)A;
  (void)format;
#endif
}

int dtm_matf_permute(Dtm_matf* A, Dtm_matf* perm, int reverse, int transP)
{
  size_t i, j, k, q;
  const size_t len = perm->rows * perm->cols;
  float t, * x = perm->data, * Ai, * Aj;

  if (reverse) {
    q = perm->rows;
    perm->rows = perm->cols;
    perm->cols = q;
  }
  if ((A->rows != perm->rows || perm->cols != 1)
    && (A->cols != perm->cols || perm->rows != 1)) {
    return -1;
  }
  if ((reverse && !transP)
    || (!reverse && transP)) {
    for (k = 0; k < len; k++) {
      if (x[k] >= 0) {
        j = k;
        i = (size_t)x[j];
        do {
          q = j + 1;
          j = i;
          i = (size_t)x[j];
          x[j] = -(float)q;
        } while (j != k);
      }
    }
    for (k = 0; k < len; k++) {
      x[k] = -x[k] - 1.0f;
    }
  }
  if (perm->cols == 1) {
    dtm_matf_transpose(A);
  }
  q = A->rows;
  for (i = 0; i < len - 1; i++) {
    j = (size_t)x[i];
    while (j < i) {
      j = (size_t)x[j];
    }
    if (i != j) {
      Ai = &at(A, 0, i);
      Aj = &at(A, 0, j);
      for (k = 0; k < q; k++) {
        t = Ai[k];
        Ai[k] = Aj[k];
        Aj[k] = t;
      }
    }
  }
  if (perm->cols == 1) {
    dtm_matf_transpose(A);
  }
  return 0;
}

// Blocked variant of dtm_matf_transpose. 
// Developed in collaboration with Claude, Anthropic.
static void transpose_blocks(float* d, size_t m, size_t n, size_t g)
{
  const size_t mb = m / g;
  const size_t nb = n / g;
  const size_t ns = m * nb - 1;
  const size_t c1 = mb * (n - 1);
  const size_t c2 = m - 1;
  size_t i, j, b, i0, j0;
  float t, * p, * q;

  // Transpose each g x g block in place
  for (j = 0; j < nb; j++) {
    for (i = 0; i < mb; i++) {
      b = i * g + j * g * m;
      for (j0 = 0; j0 < g; j0++) {
        for (i0 = j0 + 1; i0 < g; i0++) {
          t = d[b + i0 + j0 * m];
          d[b + i0 + j0 * m] = d[b + j0 + i0 * m];
          d[b + j0 + i0 * m] = t;
        }
      }
    }
  }
  // Permute the segments of g floats: (I, c, J) -> (J, c, I),
  // where I and J are the block subscripts, and c is the 
  // column subscript within the block (I, J).
  // In essence, this swaps the first and third dimensions of
  // a 3D tensor of size mb x g x nb (first index fastest),
  // whose elements are whole segments.
  for (i = 1; i < ns; i++) {
    j = i;
    do {
      j = j * m - c1 * (j / nb) - c2 * (j / n);
    } while (j < i);
    if (i != j) {
      p = d + i * g;
      q = d + j * g;
      for (j0 = 0; j0 < g; j0++) {
        t = p[j0];
        p[j0] = q[j0];
        q[j0] = t;
      }
    }
  }
}

void dtm_matf_transpose(Dtm_matf* A)
{
  size_t i, j, g, h;
  float t, * d = A->data;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t ns = m * n - 1;
  const size_t gmin = DTM_MATF_TRANSPOSE_MIN_GCD;

  if (m == n) {
    for (j = 0; j < n - 1; j++) {
      d = &at(A, 0, j);
      for (i = j + 1; i < m; i++) {
        t = d[i];
        d[i] = at(A, j, i);
        at(A, j, i) = t;
      }
    }
  }
  else if (m > 1 && n > 1) {
    for (g = m, h = n; h;) {
      i = g % h;
      g = h;
      h = i;
    }
    if (g >= gmin) {
      transpose_blocks(d, m, n, g);
    }
    else {
      for (i = 1; i < ns; i++) {
        j = i;
        do {
          j = j * m - ns * (j / n);
        } while (j < i);
        if (i != j) {
          t = d[i];
          d[i] = d[j];
          d[j] = t;
        }
      }
    }
  }
  A->rows = n;
  A->cols = m;
}

int dtm_matf_decomp_chol(Dtm_matf* A)
{
  size_t i, j, k;
  const size_t n = A->rows;
  float v, r = 0;
  float* Ai, * Aj;

  if (A->cols != n) {
    return -1;
  }
  for (j = 0; j < n; j++) {
    for (i = j; i < n; i++) {
      Ai = &at(A, 0, i);
      Aj = &at(A, 0, j);
      v = Ai[j];
      for (k = 0; k < j; k++) {
        v -= Ai[k] * Aj[k];
      }
      if (i == j) {
        if (v > 0) {
          r = sqrtf(v);
        }
        else {
          return -2;
        }
      }
      Ai[j] = v / r;
    }
  }
  return 0;
}

int dtm_matf_decomp_ltl(Dtm_matf* A)
{
  size_t i, j, jp, k;
  const size_t n = A->rows;
  float tmp, a00 = A->data[0], a01 = 0, * h = A->data;
  float* Ajp, * Aj1;

  if (A->cols != n) {
    return -1;
  }
  for (j = 1; j < n; j++) {
    at(A, 0, j) = (float)j;
  }
  for (j = 0; j < n; j++) {
    if (j > 0) {
      h[0] = at(A, 0, 1);
      if (j > 1) {
        h[0] *= at(A, j, 1);
        if (j == 2) {
          h[1] = at(A, 1, 1) * at(A, 2, 1) + at(A, 1, 2);
        }
        else {
          h[1] = at(A, 1, 1) * at(A, j, 1)
            + at(A, 1, 2) * at(A, j, 2);
          for (k = 2; k < j - 1; k++) {
            h[k] = at(A, k, k) * at(A, j, k)
              + at(A, k - 1, k) * at(A, j, k - 1)
              + at(A, k, k + 1) * at(A, j, k + 1);
          }
          h[j - 1] = at(A, j - 1, j - 1) * at(A, j, j - 1)
            + at(A, j - 2, j - 1) * at(A, j, j - 2)
            + at(A, j - 1, j);
        }
      }
      for (tmp = 0, k = 1; k < j; k++) {
        tmp += at(A, j, k) * h[k];
      }
      h[j] = at(A, j, j) - tmp;
      at(A, j, j) = h[j];
      if (j > 1) {
        at(A, j, j) -= at(A, j - 1, j) * at(A, j, j - 1);
      }
      for (i = j + 1; i < n; i++) {
        for (tmp = 0, k = 1; k <= j; k++) {
          tmp += at(A, i, k) * h[k];
        }
        h[i] = at(A, j, i) - tmp;
      }
    }
    if (j + 1 < n) {
      for (jp = j + 1, k = j + 1; k < n; k++) {
        if (fabsf(h[k]) > fabsf(h[jp])) {
          jp = k;
        }
      }
      for (k = 0; k < n; k++) {
        tmp = at(A, jp, k);
        at(A, jp, k) = at(A, j + 1, k);
        at(A, j + 1, k) = tmp;
      }
      Ajp = &at(A, 0, jp);
      Aj1 = &at(A, 0, j + 1);
      tmp = Ajp[0];
      Ajp[0] = Aj1[0];
      Aj1[0] = tmp;
      for (k = j + 1; k < n; k++) {
        tmp = Ajp[k];
        Ajp[k] = Aj1[k];
        Aj1[k] = tmp;
      }
      if (j == 0) {
        a01 = at(A, 0, 1);
      }
      at(A, j, j + 1) = h[j + 1];
      if (j + 2 < n) {
        if (h[jp] != 0) {
          for (i = j + 2; i < n; i++) {
            at(A, i, j + 1) = h[i] / h[j + 1];
          }
        }
        else {
          for (i = j + 2; i < n; i++) {
            at(A, i, j + 1) = 0;
          }
        }
      }
    }
  }
  A->data[0] = a00;
  if (n > 1) {
    A->data[1] = a01;
  }
  for (j = 2; j < n; j++) {
    at(A, j, 0) = at(A, 0, j);
    for (i = 0; i < j - 1; i++) {
      at(A, i, j) = 0;
    }
  }
  return 0;
}

int dtm_matf_decomp_lu(Dtm_matf* A, Dtm_matf* perm, Dtm_matf* B)
{
  size_t i, j, k;
  const size_t n = A->rows;
  float a, b, t;
  float* Xi, * Xk;

  if (A->cols != n) {
    return -1;
  }
  if (perm) {
    if (perm->rows != n || perm->cols != 1) {
      return -1;
    }
    for (j = 0; j < n; j++) {
      perm->data[j] = (float)j;
    }
  }
  if (B && B->rows != n) {
    return -1;
  }
  dtm_matf_transpose(A);
  if (B) {
    dtm_matf_transpose(B);
  }
  for (i = 0; i < n - 1; i++) {
    k = j = i;
    a = fabsf(at(A, i, j));
    for (j = i + 1; j < n; j++) {
      b = fabsf(at(A, i, j));
      if (b > a) {
        k = j;
        a = b;
      }
    }
    Xi = &at(A, 0, i);
    Xk = &at(A, 0, k);
    for (j = 0; j < n; j++) {
      t = Xk[j];
      Xk[j] = Xi[j];
      Xi[j] = t;
    }
    if (perm) {
      t = perm->data[k];
      perm->data[k] = perm->data[i];
      perm->data[i] = t;
    }
    if (B) {
      Xi = &at(B, 0, i);
      Xk = &at(B, 0, k);
      for (j = 0; j < B->rows; j++) {
        t = Xk[j];
        Xk[j] = Xi[j];
        Xi[j] = t;
      }
    }
    a = at(A, i, i);
    for (k = i + 1; k < n; k++) {
      if (a != 0) {
        at(A, i, k) /= a;
      }
      b = at(A, i, k);
      Xi = &at(A, 0, i);
      Xk = &at(A, 0, k);
      for (j = i + 1; j < n; j++) {
        Xk[j] -= Xi[j] * b;
      }
    }
  }
  dtm_matf_transpose(A);
  if (B) {
    dtm_matf_transpose(B);
  }
  return 0;
}

int dtm_matf_decomp_lu_banded(Dtm_matf* A, size_t ubw)
{
  size_t i, j, p;
  const size_t n = A->rows;
  float tau, piv, t;

  if (A->cols != n) {
    return -1;
  }
  for (i = 0; i < n - 1; i++) {
    piv = 0;
    p = (i + ubw + 2 < n) ? i + ubw + 2 : n;
    if (fabsf(at(A, i, i)) < fabsf(at(A, i + 1, i))) {
      for (j = i; j < p; j++) {
        t = at(A, i, j);
        at(A, i, j) = at(A, i + 1, j);
        at(A, i + 1, j) = t;
      }
      piv = 10.0f;
    }
    if (at(A, i, i) != 0) {
      tau = at(A, i + 1, i) / at(A, i, i);
      for (j = i + 1; j < p; j++) {
        at(A, i + 1, j) -= tau * at(A, i, j);
      }
      at(A, i + 1, i) = tau + piv;
    }
  }
  return 0;
}

int dtm_matf_unpack_lu_banded(Dtm_matf* A, Dtm_matf* B)
{
  size_t i, j;
  const size_t n = A->rows;
  const size_t p = B->cols;
  float tau, piv, t;

  if (B->rows != n) {
    return -1;
  }
  for (i = 0; i < n - 1; i++) {
    piv = (float)(fabsf(at(A, i + 1, i)) > 1);
    tau = at(A, i + 1, i) - 10.0f * piv;
    for (j = 0; j < p; j++) {
      if (piv > 0) {
        t = at(B, i, j);
        at(B, i, j) = at(B, i + 1, j);
        at(B, i + 1, j) = t;
      }
      at(B, i + 1, j) -= tau * at(B, i, j);
    }
  }
  return 0;
}

int dtm_matf_decomp_qr(Dtm_matf* A, Dtm_matf* Q, Dtm_matf* perm, Dtm_matf* B)
{
  size_t i, jm = 0, j = 0, k = 0, q = 0;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t kend = m < n ? m : n;
  float beta, t, c, cm, * v;
  float* Ak, * Aj, * Ajm;
  Dtm_matf A_econ = { n, n, A->data };

  if (Q) {
    if (Q->rows != m || (Q->cols != m && Q->cols != n)
      || (Q->cols == n && m < n)) {
      return -1;
    }
  }
  if (perm) {
    if (perm->rows != 1 || perm->cols != n) {
      return -1;
    }
    for (j = 0; j < n; j++) {
      perm->data[j] = (float)j;
    }
  }
  if (B && B->rows != m) {
    return -1;
  }
  for (k = 0; k < kend; k++) {
    Ak = &at(A, 0, k);
    if (perm) {
      cm = 0;
      jm = 0;
      for (j = k; j < n; j++) {
        Aj = &at(A, 0, j);
        c = 0;
        for (i = k; i < m; i++) {
          c += Aj[i] * Aj[i];
        }
        if (c > cm) {
          cm = c;
          jm = j;
        }
      }
      if (cm == 0) {
        break;
      }
      Ajm = &at(A, 0, jm);
      for (j = 0; j < m; j++) {
        t = Ak[j];
        Ak[j] = Ajm[j];
        Ajm[j] = t;
      }
      t = perm->data[k];
      perm->data[k] = perm->data[jm];
      perm->data[jm] = t;
    }
    v = Ak + k;
    beta = housef(v, m - k, 1);
    housef_lmul(A, v, beta, k, m - 1, k + 1, n - 1, 1);
    if (B) {
      housef_lmul(B, v, beta, k, m - 1, 0, B->cols - 1, 1);
    }
  }
  if (Q) {
    q = Q->cols;
    for (j = k = 0; j < q; j++) {
      for (i = 0; i < m; i++, k++) {
        Q->data[k] = (float)(i == j);
      }
    }
    dtm_matf_unpack_house(A, Q, 0, 0);
    if (q < m) {
      for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++) {
          at(&A_econ, i, j) = (i <= j) ? at(A, i, j) : 0;
        }
      }
      A->rows = n;
    }
    else {
      for (j = 0; j < n; j++) {
        for (i = j + 1; i < m; i++) {
          at(A, i, j) = 0;
        }
      }
    }
  }
  return 0;
}

int dtm_matf_unpack_house(Dtm_matf* A, Dtm_matf* B, size_t s, int fwd)
{
  size_t i, j, k;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t p = B->cols;
  const size_t jend = m < n + 1 ? m - 1 - s : n - s;
  float beta, gamma, * v;

  if (B->rows != m) {
    return -1;
  }
  for (j = 0; j < jend; j++) {
    k = fwd > 0 ? j : jend - 1 - j;
    v = &at(A, 0, k);
    gamma = 0;
    for (i = k + 1 + s; i < m; i++) {
      gamma += v[i] * v[i];
    }
    if (gamma > 0) {
      beta = 2.0f / (1.0f + gamma);
      housef_lmul(B, v + k + s, beta, k + s, m - 1, 0, p - 1, 1);
    }
  }
  return 0;
}

int dtm_matf_decomp_bidiag(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V)
{
  size_t i, j, k, q = A->rows;
  int f;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t kend = m < n + 1 ? m - 1 : n;
  float beta, * v;
  Dtm_matf A_econ = { n, n, A->data };

  if (m < n) {
    dtm_matf_transpose(A);
    f = dtm_matf_decomp_bidiag(A, V, U);
    dtm_matf_transpose(A);
    return f;
  }
  if ((U && (U->rows != m || (U->cols != m && U->cols != n)))
    || (V && (V->rows != n || (V->cols != n)))) {
    return -1;
  }
  for (k = 0; k < kend; k++) {
    v = &at(A, k, k);
    beta = housef(v, m - k, 1);
    housef_lmul(A, v, beta, k, m - 1, k + 1, n - 1, 1);
    if (k + 2 < n) {
      v = &at(A, k, k + 1);
      beta = housef(v, n - k - 1, m);
      housef_rmul(A, v, beta, k + 1, m - 1, k + 1, n - 1, m);
    }
  }
  if (U) {
    q = U->cols;
    for (j = k = 0; j < q; j++) {
      for (i = 0; i < m; i++, k++) {
        U->data[k] = (float)(i == j);
      }
    }
    dtm_matf_unpack_house(A, U, 0, 0);
    if (q < m) {
      for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++) {
          at(&A_econ, i, j) = (i <= j) ? at(A, i, j) : 0;
        }
      }
      A->rows = n;
    }
    else {
      for (j = 0; j < n; j++) {
        for (i = j + 1; i < m; i++) {
          at(A, i, j) = 0;
        }
      }
    }
  }
  if (V) {
    dtm_matf_transpose(A);
    for (j = k = 0; j < n; j++) {
      for (i = 0; i < n; i++, k++) {
        V->data[k] = (float)(i == j);
      }
    }
    if (n > 1) {
      dtm_matf_unpack_house(A, V, 1, 0);
    }
    for (j = 0; j < A->cols; j++) {
      for (i = j + 2; i < A->rows; i++) {
        at(A, i, j) = 0;
      }
    }
    dtm_matf_transpose(A);
  }
  return 0;
}

int dtm_matf_decomp_cod(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V, Dtm_matf* perm, float tol)
{
  size_t i, j, rank = 0;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t p = m < n ? m : n;

  if (dtm_matf_decomp_qr(A, U, perm, 0)) {
    return -1;
  }
  if (!U) {
    for (j = 0; j < n; j++) {
      for (i = j + 1; i < m; i++) {
        at(A, i, j) = 0;
      }
    }
  }
  if (tol < 0) {
    tol = 10.0f * epsf(at(A, 0, 0));
  }
  while (rank < p && fabsf(at(A, rank, rank)) > tol) {
    rank++;
  }
  dtm_matf_transpose(A);
  A->cols = rank;
  if (dtm_matf_decomp_qr(A, V, 0, 0)) {
    return -1;
  }
  A->cols = U ? U->cols : m;
  dtm_matf_transpose(A);
  return (int)rank;
}

int dtm_matf_decomp_svd(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V)
{
  const size_t m = A->rows;
  const size_t n = A->cols;
  size_t i, j, k, q, r = n - 1;
  int f, iter = 0;
  const int max_iter = DTM_MATF_DECOMP_SVD_MAX_ITER;
  const float tol = DTM_MATF_DECOMP_SVD_TOL;
  float small, nrm1, tmp, cosine, sine, a, b;
  float c00, c01, c11, y, z, mu;
  float* s = A->data, * p = 0;
  float* Xi, * Xj, * Xj1, * Xr;
  Dtm_matf perm = { 1, n, p };

  if (m < n) {
    dtm_matf_transpose(A);
    f = dtm_matf_decomp_svd(A, V, U);
    dtm_matf_transpose(A);
    return f;
  }
  if (dtm_matf_decomp_bidiag(A, U, V)) {
    return -1;
  }
  q = A->rows;
  for (j = 0; j < n; j++) {
    for (i = 0; i < q; i++) {
      if (i != j && (i + 1) != j) {
        at(A, i, j) = 0;
      }
    }
  }
  for (nrm1 = fabsf(at(A, 0, 0)), j = 1; j < n; j++) {
    tmp = fabsf(at(A, j - 1, j)) + fabsf(at(A, j, j));
    if (nrm1 < tmp) {
      nrm1 = tmp;
    }
  }
  small = tol * nrm1;
  while (r > 0 && iter < max_iter) {
    while (r > 0 && fabsf(at(A, r - 1, r)) <=
      tol * (fabsf(at(A, r - 1, r - 1)) + fabsf(at(A, r, r)))) {
      r--;
    }
    if (r > 0) {
      q = i = r;
      while (q > 0 && fabsf(at(A, q - 1, q)) >
        tol * (fabsf(at(A, q - 1, q - 1)) + fabsf(at(A, q, q)))) {
        q--;
      }
      while (i >= q && fabsf(at(A, i, i)) > small) {
        if (i-- == 0) {
          break;
        }
      }
      if (i + 1 == q) {
        j = r - 1;
        Xj = &at(A, 0, j);
        Xr = &at(A, 0, r);
        c00 = c01 = c11 = 0;
        for (k = (r < 2 ? 0 : r - 2); k <= r; k++) {
          a = Xj[k];
          b = Xr[k];
          c00 += a * a;
          c01 += a * b;
          c11 += b * b;
        }
        y = 0.5f * (c00 - c11);
        z = sqrtf(y * y + c01 * c01);
        mu = fabsf(y + z) < fabsf(y - z) ? c11 + y + z : c11 + y - z;
        y = at(A, q, q) * at(A, q, q) - mu;
        z = at(A, q, q + 1) * at(A, q, q);
        for (j = q; j < r; j++) {
          givensf(y, z, &cosine, &sine);
          Xj = &at(A, 0, j);
          Xj1 = &at(A, 0, j + 1);
          for (k = (j < 1 ? 0 : j - 1); k <= j + 1; k++) {
            a = Xj[k];
            b = Xj1[k];
            Xj[k] = cosine * a - sine * b;
            Xj1[k] = sine * a + cosine * b;
          }
          if (V) {
            Xj = &at(V, 0, j);
            Xj1 = &at(V, 0, j + 1);
            for (k = 0; k < n; k++) {
              a = Xj[k];
              b = Xj1[k];
              Xj[k] = cosine * a - sine * b;
              Xj1[k] = sine * a + cosine * b;
            }
          }
          y = at(A, j, j);
          z = at(A, j + 1, j);
          givensf(y, z, &cosine, &sine);
          for (k = j; k <= (j + 2 < r ? j + 2 : r); k++) {
            a = at(A, j, k);
            b = at(A, j + 1, k);
            at(A, j, k) = cosine * a - sine * b;
            at(A, j + 1, k) = sine * a + cosine * b;
          }
          if (U) {
            Xj = &at(U, 0, j);
            Xj1 = &at(U, 0, j + 1);
            for (k = 0; k < m; k++) {
              a = Xj[k];
              b = Xj1[k];
              Xj[k] = cosine * a - sine * b;
              Xj1[k] = sine * a + cosine * b;
            }
          }
          if (j < r - 1) {
            y = at(A, j, j + 1);
            z = at(A, j, j + 2);
          }
        }
        iter++;
      }
      else if (i < r) {
        for (j = i + 1; j <= r; j++) {
          givensf(-at(A, j, j), at(A, i, j), &cosine, &sine);
          for (k = j; k <= (j + 1 < r ? j + 1 : r); k++) {
            a = at(A, i, k);
            b = at(A, j, k);
            at(A, i, k) = cosine * a - sine * b;
            at(A, j, k) = sine * a + cosine * b;
          }
          if (U) {
            Xi = &at(U, 0, i);
            Xj = &at(U, 0, j);
            for (k = 0; k < m; k++) {
              a = Xi[k];
              b = Xj[k];
              Xi[k] = cosine * a - sine * b;
              Xj[k] = sine * a + cosine * b;
            }
          }
        }
      }
      else {
        for (j = r; j-- > q;) {
          givensf(at(A, j, j), at(A, j, r), &cosine, &sine);
          Xj = &at(A, 0, j);
          Xr = &at(A, 0, r);
          for (k = (j > q + 1 ? j - 1 : q); k <= j; k++) {
            a = Xj[k];
            b = Xr[k];
            Xj[k] = cosine * a - sine * b;
            Xr[k] = sine * a + cosine * b;
          }
          if (V) {
            Xj = &at(V, 0, j);
            Xr = &at(V, 0, r);
            for (k = 0; k < n; k++) {
              a = Xj[k];
              b = Xr[k];
              Xj[k] = cosine * a - sine * b;
              Xr[k] = sine * a + cosine * b;
            }
          }
        }
      }
    }
  }
  if (n > 1) {
    p = A->data + A->rows;
    perm.data = p;
  }
  for (j = 0; j < n; j++) {
    s[j] = at(A, j, j);
    if (j > 1) {
      for (i = 0; i < n; i++) {
        at(A, i, j) = 0;
      }
    }
    if (s[j] < 0) {
      s[j] *= -1.0f;
      if (U) {
        for (i = 0; i < m; i++) {
          at(U, i, j) *= -1.0f;
        }
      }
    }
    if (p) {
      p[j] = (float)j;
    }
  }
  if (p) {
    for (i = 1; i < n; i++) {
      for (j = i; j > 0; j--) {
        if (s[j - 1] < s[j]) {
          tmp = s[j - 1];
          s[j - 1] = s[j];
          s[j] = tmp;
          tmp = p[j - 1];
          p[j - 1] = p[j];
          p[j] = tmp;
        }
      }
    }
    if (U) {
      k = U->cols;
      U->cols = n;
      dtm_matf_permute(U, &perm, 0, 0);
      U->cols = k;
    }
    if (V) {
      dtm_matf_permute(V, &perm, 0, 0);
    }
    p[0] = 0;
    for (j = 1; j < n; j++) {
      p[j] = 0;
      at(A, j, j) = s[j];
      s[j] = 0;
    }
  }
  return iter == max_iter ? -2 : iter;
}

int dtm_matf_decomp_svd_jacobi(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V)
{
  size_t i, j, k, count = 1;
  int f, iter = 0, sorted, orthog;
  float x, y, p, q, v, a, b, s, sine, cosine;
  float* Xj, * Xk;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const int max_iter = DTM_MATF_DECOMP_SVD_JACOBI_MAX_ITER;
  const float tol = DTM_MATF_DECOMP_SVD_JACOBI_TOL;

  if (m < n) {
    dtm_matf_transpose(A);
    f = dtm_matf_decomp_svd_jacobi(A, V, U);
    dtm_matf_transpose(A);
    return f;
  }
  if (U) {
    if (U->rows != m || (U->cols != m && U->cols != n)) {
      return -1;
    }
  }
  if (V) {
    if (V->rows != n || V->cols != n) {
      return -1;
    }
    for (j = k = 0; j < n; j++) {
      for (i = 0; i < n; i++, k++) {
        V->data[k] = (float)(i == j);
      }
    }
  }
  while (count > 0 && iter < max_iter) {
    count = n * (n - 1) / 2;
    for (j = 0; j < n - 1; j++) {
      for (k = j + 1; k < n; k++) {
        x = y = p = 0;
        Xj = &at(A, 0, j);
        Xk = &at(A, 0, k);
        for (i = 0; i < m; i++) {
          a = Xj[i];
          b = Xk[i];
          x += a * a;
          y += b * b;
          p += a * b;
        }
        p *= 2.0f;
        q = x - y;
        v = hypotf(p, q);
        sorted = x >= y;
        orthog = fabsf(p) <= tol * sqrtf(x * y);
        if (sorted && orthog) {
          count--;
        }
        else {
          if (q < 0) {
            s = (p < 0) ? -1.0f : 1.0f;
            sine = sqrtf(0.5f * (1 - q / v)) * s;
            cosine = 0.5f * p / (v * sine);
          }
          else {
            cosine = sqrtf(0.5f * (1 + q / v));
            sine = 0.5f * p / (v * cosine);
          }
          for (i = 0; i < m; i++) {
            a = Xj[i];
            b = Xk[i];
            Xj[i] = +a * cosine + b * sine;
            Xk[i] = -a * sine + b * cosine;
          }
          if (V) {
            Xj = &at(V, 0, j);
            Xk = &at(V, 0, k);
            for (i = 0; i < n; i++) {
              a = Xj[i];
              b = Xk[i];
              Xj[i] = +a * cosine + b * sine;
              Xk[i] = -a * sine + b * cosine;
            }
          }
        }
      }
    }
    iter++;
  }
  if (U) {
    dtm_matf_decomp_qr(A, U, 0, 0);
    for (j = 0; j < n; j++) {
      if (at(A, j, j) < 0) {
        at(A, j, j) *= -1.0f;
        for (i = 0; i < m; i++) {
          at(U, i, j) *= -1.0f;
        }
      }
      for (i = 0; i < j; i++) {
        at(A, i, j) = 0;
      }
    }
  }
  return iter == max_iter ? -2 : iter;
}

int dtm_matf_decomp_hess(Dtm_matf* A, Dtm_matf* P)
{
  size_t i, j, k;
  const size_t n = A->rows;
  float beta, * v;

  if (A->cols != n || (P && (P->rows != n || P->cols != n))) {
    return -1;
  }
  for (k = 0; k + 2 < n; k++) {
    v = &at(A, k + 1, k);
    beta = housef(v, n - k - 1, 1);
    housef_lmul(A, v, beta, k + 1, n - 1, k + 1, n - 1, 1);
    housef_rmul(A, v, beta, 0, n - 1, k + 1, n - 1, 1);
  }
  if (P) {
    for (j = k = 0; j < n; j++) {
      for (i = 0; i < n; i++, k++) {
        P->data[k] = (float)(i == j);
      }
    }
    if (n > 1) {
      dtm_matf_unpack_house(A, P, 1, 0);
    }
    for (j = 0; j < n; j++) {
      for (i = j + 2; i < n; i++) {
        at(A, i, j) = 0;
      }
    }
  }
  return 0;
}

int dtm_matf_decomp_schur_symm(Dtm_matf* A, Dtm_matf* U)
{
  const size_t n = A->rows;
  size_t i, j, k, imin, imax, q, m = n - 1;
  int iter = 0;
  const int max_iter = DTM_MATF_DECOMP_SCHUR_SYMM_MAX_ITER;
  const float tol = DTM_MATF_DECOMP_SCHUR_SYMM_TOL;
  float a, b, d, f, g, x, y, cosine, sine;
  float* Uk, * Uk1;

  if (dtm_matf_decomp_hess(A, U)) {
    return -1;
  }
  if (!U) {
    for (k = 0; k + 2 < n; k++) {
      at(A, k + 2, k) = 0;
    }
  }
  while (m > 0 && iter < max_iter) {
    while (m > 0 && at(A, m, m - 1) == 0) {
      m--;
    }
    if (m > 0) {
      q = m - 1;
      while (q > 0 && at(A, q, q - 1) != 0) {
        q--;
      }
      d = 0.5f * (at(A, m - 1, m - 1) - at(A, m, m));
      f = d < 0 ? -1.0f : 1.0f;
      g = at(A, m, m - 1) * at(A, m, m - 1);
      x = at(A, q, q) - at(A, m, m) + g / (d + f * sqrtf(d * d + g));
      y = at(A, q + 1, q);
      for (k = q; k < m; k++) {
        givensf(x, y, &cosine, &sine);
        imin = k < 1 ? 0 : k - 1;
        imax = k + 2 > n - 1 ? n - 1 : k + 2;
        for (i = imin; i <= imax; i++) {
          a = at(A, k, i);
          b = at(A, k + 1, i);
          at(A, k, i) = cosine * a - sine * b;
          at(A, k + 1, i) = sine * a + cosine * b;
        }
        for (i = imin; i <= imax; i++) {
          a = at(A, i, k);
          b = at(A, i, k + 1);
          at(A, i, k) = cosine * a - sine * b;
          at(A, i, k + 1) = sine * a + cosine * b;
        }
        if (U) {
          Uk = &at(U, 0, k);
          Uk1 = &at(U, 0, k + 1);
          for (i = 0; i < n; i++) {
            a = Uk[i];
            b = Uk1[i];
            Uk[i] = cosine * a - sine * b;
            Uk1[i] = sine * a + cosine * b;
          }
        }
        if (k < m - 1) {
          x = at(A, k + 1, k);
          y = at(A, k + 2, k);
        }
      }
      for (k = q; k < m; k++) {
        if (fabsf(at(A, k + 1, k)) <=
          tol * (fabsf(at(A, k, k)) + fabsf(at(A, k + 1, k + 1)))) {
          at(A, k + 1, k) = 0;
        }
      }
      iter++;
    }
  }
  for (j = k = 0; j < n; j++) {
    for (i = 0; i < n; i++, k++) {
      if (i != j) {
        A->data[k] = 0;
      }
    }
  }
  return iter == max_iter ? -2 : iter;
}

int dtm_matf_decomp_schur(Dtm_matf* A, Dtm_matf* U)
{
  const size_t n = A->rows;
  size_t i, j, k, q, m = n - 1;
  int iter = 0, ad_hoc_shift;
  const int max_iter = DTM_MATF_DECOMP_SCHUR_MAX_ITER;
  const int ahsc = DTM_MATF_DECOMP_SCHUR_AD_HOC_SHIFT_COUNT;
  const float tol = DTM_MATF_DECOMP_SCHUR_TOL;
  const float eps = FLT_EPSILON;
  float r, s, t, x, y, z, mu, beta, v[3] = { 1, 0, 0 };
  float sine, cosine, a, b;
  float* Xk, * Xk1;

  if (dtm_matf_decomp_hess(A, U)) {
    return -1;
  }
  if (!U) {
    for (k = 0; k + 2 < n; k++) {
      for (i = k + 2; i < n; i++) {
        at(A, i, k) = 0;
      }
    }
  }
  else {
    dtm_matf_transpose(U);
  }
  while (m > 1 && iter < max_iter) {
    while (m > 1 && (at(A, m, m - 1) == 0 || at(A, m - 1, m - 2) == 0)) {
      if (at(A, m, m - 1) == 0) {
        m--;
      }
      else if (at(A, m - 1, m - 2) == 0) {
        m -= 2;
      }
    }
    if (m > 0) {
      q = m - 1;
      while (q > 0 && at(A, q, q - 1) != 0) {
        q--;
      }
      ad_hoc_shift = !((iter + 1) % ahsc);
      if (m > 1 + q) {
        if (ad_hoc_shift) {
          x = 0.5f * (at(A, m - 1, m - 1) - at(A, m, m));
          y = x * x + at(A, m - 1, m) * at(A, m, m - 1);
          s = t = x = at(A, m, m) + x;
          if (y > 0) {
            z = sqrtf(y);
            s -= z;
            t += z;
            x = fabsf(s - at(A, m, m)) < fabsf(t - at(A, m, m)) ? s : t;
          }
          if (x == 0) {
            x = eps;
          }
          s = x + x;
          t = x * x;
        }
        else {
          s = at(A, m - 1, m - 1) + at(A, m, m);
          t = at(A, m - 1, m - 1) * at(A, m, m) - at(A, m - 1, m) * at(A, m, m - 1);
        }
        x = at(A, q, q) * at(A, q, q) + at(A, q, q + 1) * at(A, q + 1, q) - s * at(A, q, q) + t;
        y = at(A, q + 1, q) * (at(A, q, q) + at(A, q + 1, q + 1) - s);
        z = at(A, q + 1, q) * at(A, q + 2, q + 1);
        for (k = q; k + 2 <= m; k++) {
          t = hypotf(x, y);
          mu = hypotf(t, z);
          if (mu > 0) {
            s = x >= 0 ? 1.0f : -1.0f;
            t = x + s * mu;
            v[1] = y / t;
            v[2] = z / t;
            beta = t * s / mu;
            housef_lmul(A, v, beta, k, k + 2, q >= k ? q : k - 1, n - 1, 1);
            housef_rmul(A, v, beta, 0, (k + 3) < m ? (k + 3) : m, k, k + 2, 1);
            if (U) {
              housef_lmul(U, v, beta, k, k + 2, 0, n - 1, 1);
            }
          }
          x = at(A, k + 1, k);
          y = at(A, k + 2, k);
          if (k + 2 < m) {
            z = at(A, k + 3, k);
          }
        }
        mu = hypotf(x, y);
        if (mu > 0) {
          s = x >= 0 ? 1.0f : -1.0f;
          t = x + s * mu;
          v[1] = y / t;
          beta = t * s / mu;
          housef_lmul(A, v, beta, m - 1, m, m - 2, n - 1, 1);
          housef_rmul(A, v, beta, 0, m, m - 1, m, 1);
          if (U) {
            housef_lmul(U, v, beta, m - 1, m, 0, n - 1, 1);
          }
        }
      }
      for (k = q; k < m; k++) {
        if (fabsf(at(A, k + 1, k)) <=
          tol * (fabsf(at(A, k, k)) + fabsf(at(A, k + 1, k + 1)))) {
          at(A, k + 1, k) = 0;
        }
      }
      iter++;
    }
  }
  if (U) {
    dtm_matf_transpose(U);
  }
  // Trangularize all 2-by-2 diagonal blocks in A that have real eigenvalues,
  // and transform the blocks with complex eigenvalues so that the real part
  // of the eigenvalues appears on the main diagonal. 
  for (k = 0; k < n - 1; k++) {
    if (at(A, k + 1, k) != 0) {
      sine = 0.0f;
      x = 0.5f * (at(A, k, k) - at(A, k + 1, k + 1));
      y = x * x + at(A, k + 1, k) * at(A, k, k + 1);
      if (y >= 0) { // real eigenvalues
        r = at(A, k, k + 1);
        s = at(A, k, k) - at(A, k + 1, k + 1) - x + sqrtf(y);
        t = hypotf(r, s);
        if (t != 0) {
          cosine = r / t;
          sine = s / t;
        }
        else {
          cosine = 0.0f;
          sine = 1.0f;
        }
      }
      else if (at(A, k, k) != at(A, k + 1, k + 1)) {
        r = (at(A, k + 1, k) + at(A, k, k + 1)) /
          (at(A, k + 1, k + 1) - at(A, k, k));
        t = r - sqrtf(r * r + 1);
        cosine = 1.0f / sqrtf(t * t + 1);
        sine = cosine * t;
      }
      if (sine != 0) {
        Xk = &at(A, 0, k);
        Xk1 = &at(A, 0, k + 1);
        for (i = 0; i <= k + 1; i++) {
          a = Xk[i];
          b = Xk1[i];
          Xk[i] = a * cosine - b * sine;
          Xk1[i] = a * sine + b * cosine;
        }
        for (j = k; j < n; j++) {
          a = at(A, k, j);
          b = at(A, k + 1, j);
          at(A, k, j) = a * cosine - b * sine;
          at(A, k + 1, j) = a * sine + b * cosine;
        }
        if (U) {
          Xk = &at(U, 0, k);
          Xk1 = &at(U, 0, k + 1);
          for (i = 0; i < n; i++) {
            a = Xk[i];
            b = Xk1[i];
            Xk[i] = a * cosine - b * sine;
            Xk1[i] = a * sine + b * cosine;
          }
        }
      }
      if (y >= 0) {
        at(A, k + 1, k) = 0;
      }
      else {
        a = 0.5f * (at(A, k, k) + at(A, k + 1, k + 1));
        at(A, k, k) = a;
        at(A, k + 1, k + 1) = a;
      }
    }
    for (i = k + 2; i < n; i++) {
      at(A, i, k) = 0;
    }
  }
  return iter == max_iter ? -2 : iter;
}

static inline float solve_eigvec(Dtm_matf* A, Dtm_matf* b,
  float eigval_re, float eigval_im)
{
  size_t i, j;
  const size_t n = A->rows;
  float aii, r, * b0 = b->data;
  float scale = 0, scale_inv, scale_out = 1.0f;
  float shift = FLT_EPSILON * hypotf(eigval_re, eigval_im);

  if (shift == 0) {
    shift = FLT_MIN;
  }
  for (i = 0; i < n; i++) {
    if (at(A, i, i) == 0) {
      at(A, i, i) = shift;
    }
  }
  for (i = 0; i < n * n; i++) {
    if (fabsf(A->data[i]) > scale) {
      scale = fabsf(A->data[i]);
    }
  }
  for (i = 0; i < n; i++) {
    if (fabsf(b->data[i]) > scale) {
      scale = fabsf(b->data[i]);
    }
  }
  if (scale > 0) {
    scale_inv = 1.0f / scale;
    for (i = 0; i < n * n; i++) {
      A->data[i] *= scale_inv;
    }
    for (i = 0; i < n; i++) {
      b->data[i] *= scale_inv;
    }
    dtm_matf_decomp_lu(A, 0, b);
    for (i = 1; i < n; i++) {
      for (j = 0; j < i; j++) {
        b0[i] -= at(A, i, j) * b0[j];
      }
    }
    for (i = n; i-- > 0;) {
      for (j = i + 1; j < n; j++) {
        b0[i] -= at(A, i, j) * b0[j];
      }
      aii = at(A, i, i);
      if (b0[i] != 0) {
        r = n * fabsf(b0[i] / aii);
        if (r > FLT_MAX) {
          for (j = i + 1; j < n; j++) {
            b0[j] *= aii;
          }
          scale_out *= aii;
        }
        else {
          b0[i] /= aii;
        }
      }
    }
  }
  return scale_out;
}

void dtm_matf_get_eigenvalues(Dtm_matf* T, float* eigvals_re, float* eigvals_im)
{
  const size_t n = T->rows;
  size_t i = 0;
  float re, im;

  while (i < n) {
    if (i == n - 1 || at(T, i + 1, i) == 0) {
      if (eigvals_re) {
        eigvals_re[i] = at(T, i, i);
      }
      if (eigvals_im) {
        eigvals_im[i] = 0;
      }
      i += 1;
    }
    else {
      if (eigvals_re) {
        re = at(T, i, i);
        eigvals_re[i] = re;
        eigvals_re[i + 1] = re;
      }
      if (eigvals_im) {
        im = sqrtf(-at(T, i + 1, i) * at(T, i, i + 1));
        eigvals_im[i] = im;
        eigvals_im[i + 1] = -im;
      }
      i += 2;
    }
  }
}

int dtm_matf_get_eigenvectors(Dtm_matf* T, Dtm_matf* U,
  Dtm_matf* V, Dtm_matf* W, int pseudo, float* work)
{
  size_t i, j, k, h;
  const size_t n = T->rows;
  float nrm_inv, eigval_re, eigval_im, g, s;
  Dtm_matf C = { 0, 0, work }, d = { 0, 1, 0 };

  if (V) {
    if (V->rows != n || V->cols != n) {
      return -1;
    }
    for (j = k = 0; j < n; j++) {
      for (i = 0; i < n; i++, k++) {
        V->data[k] = (float)(i == j);
      }
    }
  }
  if (W) {
    if (W->rows != n || W->cols != n) {
      return -1;
    }
    for (j = k = 0; j < n; j++) {
      for (i = 0; i < n; i++, k++) {
        W->data[k] = (float)(i == j);
      }
    }
  }
  k = 0;
  while (k < n) {
    if (k == n - 1 || at(T, k + 1, k) == 0) { // real eigenvalue
      eigval_re = at(T, k, k);
      eigval_im = 0.0f;
      if (V && k > 0) { // right eigenvector
        C.rows = C.cols = d.rows = k;
        d.data = &at(V, 0, k);
        for (j = 0; j < k; j++) {
          for (i = 0; i < k; i++) {
            at(&C, i, j) = at(T, i, j);
          }
          at(&C, j, j) -= eigval_re;
          at(&d, j, 0) = -at(T, j, k);
        }
        s = solve_eigvec(&C, &d, eigval_re, eigval_im);
        at(V, k, k) *= s;
        nrm_inv = 1.0f / normf(&at(V, 0, k), k + 1, 1);
        for (j = 0; j < k + 1; j++) {
          at(V, j, k) *= nrm_inv;
        }
      }
      if (W && k < n - 1) { // left eigenvector
        h = n - 1 - k;
        C.rows = C.cols = d.rows = h;
        d.data = &at(W, k + 1, k);
        for (j = 0; j < h; j++) {
          for (i = 0; i < h; i++) {
            at(&C, j, i) = at(T, k + 1 + i, k + 1 + j);
          }
          at(&C, j, j) -= eigval_re;
          at(&d, j, 0) = -at(T, k, k + 1 + j);
        }
        s = solve_eigvec(&C, &d, eigval_re, eigval_im);
        at(W, k, k) *= s;
        nrm_inv = 1.0f / normf(&at(W, k, k), n - k, 1);
        for (j = k; j < n; j++) {
          at(W, j, k) *= nrm_inv;
        }
      }
      k += 1;
    }
    else { // complex conjugate pair of eigenvalues
      // It is assumed that the 2-by-2 blocks have been transformed so 
      // that the real part of the eigenvalues appears on the diagonal
      eigval_re = at(T, k, k);
      eigval_im = sqrtf(-at(T, k + 1, k) * at(T, k, k + 1));
      if (pseudo) { // pseudo-eigenvectors
        g = at(T, k + 1, k) / eigval_im;
        if (V) { // right eigenvectors
          s = 1.0f;
          if (k > 0) {
            C.rows = C.cols = d.rows = 2 * k;
            d.data = &at(V, 0, k);
            for (j = 0; j < k; j++) {
              for (i = 0; i < k; i++) {
                at(&C, i, j) = at(&C, k + i, k + j) = at(T, i, j);
                at(&C, i, k + j) = at(&C, k + i, j) = 0;
              }
              at(&C, j, j) -= eigval_re;
              at(&C, k + j, k + j) -= eigval_re;
              at(&C, j, k + j) = +eigval_im;
              at(&C, k + j, j) = -eigval_im;
              at(&d, j, 0) = -at(T, j, k) - at(T, k + 1, k) * at(T, j, k + 1);
              at(&d, k + j, 0) = -eigval_im * at(T, j, k) + g * at(T, j, k + 1);
            }
            s = solve_eigvec(&C, &d, eigval_re, eigval_im);
            for (j = k; j-- > 0;) {
              at(V, j, k + 1) = d.data[k + j];
              d.data[k + j] = 0;
            }
          }
          at(V, k, k) = s;
          at(V, k + 1, k) = at(T, k + 1, k) * s;
          at(V, k, k + 1) = eigval_im * s;
          at(V, k + 1, k + 1) = -g * s;
          nrm_inv = 1.0f / normf(&at(V, 0, k), 2 * n, 1);
          for (j = 0; j < 2 * n; j++) {
            at(V, j, k) *= nrm_inv;
          }
        }
        if (W) { // left eigenvectors
          s = 1.0f;
          if (k + 2 < n) {
            h = n - 2 - k;
            C.rows = C.cols = d.rows = 2 * h;
            d.data = &at(W, k + 2, k);
            for (j = 0; j < h; j++) {
              for (i = 0; i < h; i++) {
                at(&C, j, i) = at(&C, h + j, h + i) =
                  at(T, k + 2 + i, k + 2 + j);
                at(&C, i, h + j) = at(&C, h + i, j) = 0;
              }
              at(&C, j, j) -= eigval_re;
              at(&C, h + j, h + j) -= eigval_re;
              at(&C, h + j, j) = +eigval_im;
              at(&C, j, h + j) = -eigval_im;
              at(&d, j, 0) = g * at(T, k, k + 2 + j) - eigval_im * at(T, k + 1, k + 2 + j);
              at(&d, h + j, 0) = -at(T, k + 1, k) * at(T, k, k + 2 + j) - at(T, k + 1, k + 2 + j);
            }
            s = solve_eigvec(&C, &d, eigval_re, eigval_im);
            for (j = h; j-- > 0;) {
              at(W, k + 2 + j, k + 1) = at(W, j, k + 1);
              at(W, j, k + 1) = 0;
            }
          }
          at(W, k, k) = -g * s;
          at(W, k + 1, k) = eigval_im * s;
          at(W, k, k + 1) = at(T, k + 1, k) * s;
          at(W, k + 1, k + 1) = s;
          nrm_inv = 1.0f / normf(&at(W, 0, k), 2 * n, 1);
          for (j = 0; j < 2 * n; j++) {
            at(W, j, k) *= nrm_inv;
          }
        }
      }
      else { // complex eigenvectors
        if (V) { // right eigenvectors
          s = 1.0f;
          if (k > 0) {
            C.rows = C.cols = d.rows = 2 * k;
            d.data = &at(V, 0, k);
            for (j = 0; j < k; j++) {
              for (i = 0; i < k; i++) {
                at(&C, i, j) = at(&C, k + i, k + j) = at(T, i, j);
                at(&C, i, k + j) = at(&C, k + i, j) = 0;
              }
              at(&C, j, j) -= eigval_re;
              at(&C, k + j, k + j) -= eigval_re;
              at(&C, k + j, j) = -eigval_im;
              at(&C, j, k + j) = +eigval_im;
              at(&d, j, 0) = -at(T, j, k + 1) * at(T, k + 1, k);
              at(&d, k + j, 0) = -at(T, j, k) * eigval_im;
            }
            s = solve_eigvec(&C, &d, eigval_re, eigval_im);
            for (j = k; j-- > 0;) {
              at(V, j, k + 1) = d.data[k + j];
              d.data[k + j] = 0;
            }
          }
          at(V, k, k) = at(V, k + 1, k + 1) = 0;
          at(V, k + 1, k) = at(T, k + 1, k) * s;
          at(V, k, k + 1) = eigval_im * s;
          nrm_inv = 1.0f / normf(&at(V, 0, k), 2 * n, 1);
          for (j = 0; j < 2 * n; j++) {
            at(V, j, k) *= nrm_inv;
          }
        }
        if (W) { // left eigenvectors
          s = 1.0f;
          if (k + 2 < n) {
            h = n - 2 - k;
            C.rows = C.cols = d.rows = 2 * h;
            d.data = &at(W, k + 2, k);
            for (j = 0; j < h; j++) {
              for (i = 0; i < h; i++) {
                at(&C, j, i) = at(&C, h + j, h + i) =
                  at(T, k + 2 + i, k + 2 + j);
                at(&C, i, h + j) = at(&C, h + i, j) = 0;
              }
              at(&C, j, j) -= eigval_re;
              at(&C, h + j, h + j) -= eigval_re;
              at(&C, h + j, j) = +eigval_im;
              at(&C, j, h + j) = -eigval_im;
              at(&d, j, 0) = -at(T, k + 1, k + 2 + j) * at(T, k, k + 1);
              at(&d, h + j, 0) = at(T, k, k + 2 + j) * eigval_im;
            }
            s = solve_eigvec(&C, &d, eigval_re, eigval_im);
            for (j = h; j-- > 0;) {
              at(W, k + 2 + j, k + 1) = at(W, j, k + 1);
              at(W, j, k + 1) = 0;
            }
          }
          at(W, k, k) = at(W, k + 1, k + 1) = 0;
          at(W, k + 1, k) = at(T, k, k + 1) * s;
          at(W, k, k + 1) = -eigval_im * s;
          nrm_inv = 1.0f / normf(&at(W, 0, k), 2 * n, 1);
          for (j = 0; j < 2 * n; j++) {
            at(W, j, k) *= nrm_inv;
          }
        }
      }
      k += 2;
    }
  }
  if (V) {
    dtm_matf_multiply_inplace(V, U, 0, 0, 0, work);
  }
  if (W) {
    dtm_matf_multiply_inplace(W, U, 0, 0, 0, work);
  }
  return 0;
}

int dtm_matf_solve_tril(Dtm_matf* L, Dtm_matf* B, Dtm_matf* X, int unitri)
{
  size_t i, j, k;
  const size_t m = L->rows;
  const size_t n = L->cols;
  const size_t h = B->cols;
  const size_t q = m < n ? m : n;
  float lij, lii;
  float* Bi, * Bj;

  if (B->rows != m || X->rows != n || X->cols != h) {
    return -1;
  }
  if (m < n) {
    for (k = h; k-- > 0;) {
      for (i = n; i-- > 0;) {
        at(X, i, k) = (i < q) ? at(B, i, k) : 0;
      }
    }
  }
  else {
    for (k = 0; k < h; k++) {
      for (i = 0; i < n; i++) {
        at(X, i, k) = (i < q) ? at(B, i, k) : 0;
      }
    }
  }
  dtm_matf_transpose(X);
  for (i = 0; i < q; i++) {
    Bi = &at(X, 0, i);
    for (j = 0; j < i; j++) {
      lij = at(L, i, j);
      Bj = &at(X, 0, j);
      for (k = 0; k < h; k++) {
        Bi[k] -= lij * Bj[k];
      }
    }
    if (!unitri) {
      lii = at(L, i, i);
      if (lii == 0) {
        return -2;
      }
      for (k = 0; k < h; k++) {
        Bi[k] /= lii;
      }
    }
  }
  dtm_matf_transpose(X);
  return 0;
}

int dtm_matf_solve_triu(Dtm_matf* U, Dtm_matf* B, Dtm_matf* X, int unitri)
{
  size_t i, j, k;
  const size_t m = U->rows;
  const size_t n = U->cols;
  const size_t h = B->cols;
  const size_t q = m < n ? m : n;
  float uij, uii;
  float* Bi, * Bj;

  if (B->rows != m || X->rows != n || X->cols != h) {
    return -1;
  }
  if (m < n) {
    for (k = h; k-- > 0;) {
      for (i = n; i-- > 0;) {
        at(X, i, k) = (i < q) ? at(B, i, k) : 0;
      }
    }
  }
  else {
    for (k = 0; k < h; k++) {
      for (i = 0; i < n; i++) {
        at(X, i, k) = (i < q) ? at(B, i, k) : 0;
      }
    }
  }
  dtm_matf_transpose(X);
  for (i = q; i-- > 0;) {
    Bi = &at(X, 0, i);
    for (j = i + 1; j < q; j++) {
      uij = at(U, i, j);
      Bj = &at(X, 0, j);
      for (k = 0; k < h; k++) {
        Bi[k] -= uij * Bj[k];
      }
    }
    if (!unitri) {
      uii = at(U, i, i);
      if (uii == 0) {
        return -2;
      }
      for (k = 0; k < h; k++) {
        Bi[k] /= uii;
      }
    }
  }
  dtm_matf_transpose(X);
  return 0;
}

int dtm_matf_solve_chol(Dtm_matf* A, Dtm_matf* B)
{
  size_t i, j, k;
  int f;
  const size_t n = A->rows;
  const size_t p = B->cols;
  float aji, aij, aii;
  float* Bi, * Bj;

  if (B->rows != n) {
    return -1;
  }
  f = dtm_matf_decomp_chol(A);
  if (f) {
    return f;
  }
  dtm_matf_transpose(B);
  for (i = 0; i < n; i++) {
    Bi = &at(B, 0, i);
    for (j = 0; j < i; j++) {
      aji = at(A, j, i);
      Bj = &at(B, 0, j);
      for (k = 0; k < p; k++) {
        Bi[k] -= aji * Bj[k];
      }
    }
    aii = at(A, i, i);
    for (k = 0; k < p; k++) {
      Bi[k] /= aii;
    }
  }
  for (i = n; i-- > 0;) {
    Bi = &at(B, 0, i);
    for (j = i + 1; j < n; j++) {
      aij = at(A, i, j);
      Bj = &at(B, 0, j);
      for (k = 0; k < p; k++) {
        Bi[k] -= aij * Bj[k];
      }
    }
    aii = at(A, i, i);
    for (k = 0; k < p; k++) {
      Bi[k] /= aii;
    }
  }
  dtm_matf_transpose(B);
  return 0;
}

int dtm_matf_solve_lu(Dtm_matf* A, Dtm_matf* B)
{
  size_t i, j, k;
  const size_t n = A->rows;
  const size_t p = B->cols;
  float aij, aii;
  float* Bi, * Bj;

  if (dtm_matf_decomp_lu(A, 0, B)) {
    return -1;
  }
  dtm_matf_transpose(B);
  for (i = 1; i < n; i++) {
    Bi = &at(B, 0, i);
    for (j = 0; j < i; j++) {
      aij = at(A, i, j);
      Bj = &at(B, 0, j);
      for (k = 0; k < p; k++) {
        Bi[k] -= aij * Bj[k];
      }
    }
  }
  for (i = n; i-- > 0;) {
    Bi = &at(B, 0, i);
    for (j = i + 1; j < n; j++) {
      aij = at(A, i, j);
      Bj = &at(B, 0, j);
      for (k = 0; k < p; k++) {
        Bi[k] -= aij * Bj[k];
      }
    }
    aii = at(A, i, i);
    if (aii == 0) {
      return -2;
    }
    for (k = 0; k < p; k++) {
      Bi[k] /= aii;
    }
  }
  dtm_matf_transpose(B);
  return 0;
}

int dtm_matf_solve_lu_banded(Dtm_matf* A, Dtm_matf* B, size_t ubw)
{
  size_t i, j, k, p;
  const size_t n = A->rows;
  const size_t h = B->cols;
  float bik, aii;
  float* Bk;

  if (dtm_matf_decomp_lu_banded(A, ubw)) {
    return -1;
  }
  if (dtm_matf_unpack_lu_banded(A, B)) {
    return -1;
  }
  for (k = 0; k < h; k++) {
    for (i = n; i-- > 0;) {
      p = ubw + i + 2;
      if (p > n) {
        p = n;
      }
      bik = at(B, i, k);
      Bk = &at(B, 0, k);
      for (j = i + 1; j < p; j++) {
        bik -= at(A, i, j) * Bk[j];
      }
      aii = at(A, i, i);
      if (aii == 0) {
        return -2;
      }
      at(B, i, k) = bik / aii;
    }
  }
  return 0;
}

int dtm_matf_solve_qr(Dtm_matf* A, Dtm_matf* B, Dtm_matf* X)
{
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t p = B->cols;

  if (B->rows != m || X->rows != n || X->cols != p) {
    return -1;
  }
  if (m < n) {
    dtm_matf_transpose(A);
    dtm_matf_decomp_qr(A, 0, 0, 0);
    dtm_matf_transpose(A);
    if (dtm_matf_solve_tril(A, B, X, 0)) {
      return -2;
    }
    dtm_matf_transpose(A);
    dtm_matf_unpack_house(A, X, 0, 0);
    A->rows = m;
    A->cols = n;
  }
  else {
    dtm_matf_decomp_qr(A, 0, 0, B);
    if (dtm_matf_solve_triu(A, B, X, 0)) {
      return -2;
    }
  }
  return 0;
}

int dtm_matf_solve_qrp(Dtm_matf* A, Dtm_matf* B, Dtm_matf* X, float tol, float* work)
{
  size_t i, j, k, rank;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t h = B->cols;
  const size_t p = m < n ? m : n;
  float aij, aii;
  float* Bi, * Bj;
  Dtm_matf perm = { 1, n, work };

  if (B->rows != m || X->rows != n || X->cols != h) {
    return -1;
  }
  dtm_matf_decomp_qr(A, 0, &perm, B);
  if (tol < 0) {
    tol = 10.0f * epsf(at(A, 0, 0));
  }
  j = 0;
  while (j < p && fabsf(at(A, j, j)) > tol) {
    j++;
  }
  rank = j;
  dtm_matf_transpose(B);
  for (i = rank; i-- > 0;) {
    Bi = &at(B, 0, i);
    for (j = i + 1; j < rank; j++) {
      aij = at(A, i, j);
      Bj = &at(B, 0, j);
      for (k = 0; k < h; k++) {
        Bi[k] -= aij * Bj[k];
      }
    }
    aii = at(A, i, i);
    for (k = 0; k < h; k++) {
      Bi[k] /= aii;
    }
  }
  dtm_matf_transpose(B);
  if (m < n) {
    for (k = h; k-- > 0;) {
      for (i = n; i-- > 0;) {
        at(X, i, k) = (i < rank) ? at(B, i, k) : 0;
      }
    }
  }
  else {
    for (k = 0; k < h; k++) {
      for (i = 0; i < n; i++) {
        at(X, i, k) = (i < rank) ? at(B, i, k) : 0;
      }
    }
  }
  dtm_matf_permute(X, &perm, 1, 0);
  return 0;
}

int dtm_matf_solve_cod(Dtm_matf* A, Dtm_matf* B, Dtm_matf* X, float tol, float* work)
{
  size_t i, j, k, rank;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t h = B->cols;
  const size_t p = m < n ? m : n;
  float aji, aii;
  float* Bi, * Bj;
  Dtm_matf perm = { 1, n, work };

  if (B->rows != m || X->rows != n || X->cols != h) {
    return -1;
  }
  dtm_matf_decomp_qr(A, 0, &perm, B);
  if (tol < 0) {
    tol = 10.0f * epsf(at(A, 0, 0));
  }
  j = 0;
  while (j < p && fabsf(at(A, j, j)) > tol) {
    for (i = j + 1; i < m; i++) {
      at(A, i, j) = 0;
    }
    j++;
  }
  rank = j;
  dtm_matf_transpose(A);
  A->cols = rank;
  dtm_matf_decomp_qr(A, 0, 0, 0);
  dtm_matf_transpose(B);
  for (i = 0; i < rank; i++) {
    Bi = &at(B, 0, i);
    for (j = 0; j < i; j++) {
      aji = at(A, j, i);
      Bj = &at(B, 0, j);
      for (k = 0; k < h; k++) {
        Bi[k] -= aji * Bj[k];
      }
    }
    aii = at(A, i, i);
    for (k = 0; k < h; k++) {
      Bi[k] /= aii;
    }
  }
  dtm_matf_transpose(B);
  if (m < n) {
    for (k = h; k-- > 0;) {
      for (i = n; i-- > 0;) {
        at(X, i, k) = (i < rank) ? at(B, i, k) : 0;
      }
    }
  }
  else {
    for (k = 0; k < h; k++) {
      for (i = 0; i < n; i++) {
        at(X, i, k) = (i < rank) ? at(B, i, k) : 0;
      }
    }
  }
  dtm_matf_unpack_house(A, X, 0, 0);
  dtm_matf_permute(X, &perm, 1, 0);
  A->rows = m;
  A->cols = n;
  return 0;
}

int dtm_matf_solve_bvls(Dtm_matf* C, Dtm_matf* d, Dtm_matf* x,
  float* lb, float* ub, float tol, float* work)
{
  size_t i, j, k, t;
  int done, ito = 0, iti = 0;
  const size_t m = C->rows;
  const size_t n = C->cols;
  const int max_iti = 3 * (int)n;
  float nrm1, tmp, alpha;
  float* xset = work;
  float* w_data = work + n;
  float* Cf_data = w_data + n;
  float* df_data = Cf_data + m * n;
  Dtm_matf Cf = { m, 0, Cf_data };
  Dtm_matf df = { m, 1, df_data };
  Dtm_matf z = { n, 1, df_data };
  Dtm_matf w = { n, 1, w_data };

  if (d->rows != m || d->cols != 1
    || x->rows != n || x->cols != 1) {
    return -1;
  }
  if (tol < 0) {
    for (nrm1 = 0, j = 0; j < n; j++) {
      for (tmp = 0, i = 0; i < m; i++) {
        tmp += fabsf(at(C, i, j));
      }
      if (nrm1 < tmp) {
        nrm1 = tmp;
      }
    }
    tol = 10.0f * epsf(nrm1);
  }
  for (j = 0; j < n; j++) {
    xset[j] = 0;
    z.data[j] = x->data[j];
    if (z.data[j] <= lb[j]) {
      z.data[j] = lb[j];
      xset[j] = -1;
    }
    else if (z.data[j] >= ub[j]) {
      z.data[j] = ub[j];
      xset[j] = 1;
    }
  }
  while (1) {
    for (j = 0; j < n; j++) {
      x->data[j] = z.data[j];
    }
    for (i = 0; i < m; i++) {
      df_data[i] = d->data[i];
    }
    dtm_matf_multiply(C, x, &df, -1.0f, 1.0f, 0, 0);
    dtm_matf_multiply(C, &df, &w, 1.0f, 0.0f, 1, 0);
    for (j = 0; j < n; j++) {
      if (xset[j] > 0) {
        w.data[j] *= -1.0f;
      }
    }
    if (ito) {
      for (done = 1, j = 0; j < n; j++) {
        if (xset[j] && w.data[j] >= tol) {
          done = 0;
          break;
        }
      }
      if (done) {
        return ito;
      }
    }
    ito++;
    tmp = -INFINITY;
    for (t = 0, j = 0; j < n; j++) {
      if (xset[j] && w.data[j] > tmp) {
        tmp = w.data[j];
        t = j;
      }
    }
    xset[t] = 0;
    for (k = 0, j = 0; j < n; j++) {
      if (xset[j] == 0) {
        for (i = 0; i < m; i++) {
          Cf_data[i + k * m] = at(C, i, j);
        }
        k++;
      }
    }
    if (k > 0) {
      Cf.cols = k;
      for (i = 0; i < m; i++) {
        df_data[i] = d->data[i];
        for (j = 0; j < n; j++) {
          if (xset[j]) {
            df_data[i] -= at(C, i, j) * x->data[j];
          }
        }
      }
      z.rows = k;
      dtm_matf_solve_qrp(&Cf, &df, &z, tol, w_data);
      z.rows = n;
    }
    for (j = n; j-- > 0;) {
      if (xset[j] < 0) {
        z.data[j] = lb[j];
      }
      else if (xset[j] > 0) {
        z.data[j] = ub[j];
      }
      else {
        z.data[j] = z.data[--k];
      }
    }
    while (1) {
      for (done = 1, j = 0; j < n; j++) {
        if (xset[j] == 0 && (z.data[j] <= lb[j] || z.data[j] >= ub[j])) {
          done = 0;
          break;
        }
      }
      if (done) {
        break;
      }
      iti++;
      if (iti > max_iti) {
        for (j = 0; j < n; j++) {
          x->data[j] = z.data[j];
        }
        return -2;
      }
      alpha = INFINITY;
      for (j = 0; j < n; j++) {
        if (z.data[j] <= lb[j] && xset[j] == 0) {
          tmp = fabsf((lb[j] - x->data[j]) / (z.data[j] - x->data[j]));
          if (tmp < alpha) {
            alpha = tmp;
          }
        }
        if (z.data[j] >= ub[j] && xset[j] == 0) {
          tmp = fabsf((ub[j] - x->data[j]) / (z.data[j] - x->data[j]));
          if (tmp < alpha) {
            alpha = tmp;
          }
        }
      }
      for (j = 0; j < n; j++) {
        x->data[j] += alpha * (z.data[j] - x->data[j]);
        if (xset[j] == 0) {
          if (x->data[j] - lb[j] < tol) {
            xset[j] = -1;
          }
          else if (ub[j] - x->data[j] < tol) {
            xset[j] = 1;
          }
        }
      }
      for (k = 0, j = 0; j < n; j++) {
        if (xset[j] == 0) {
          for (i = 0; i < m; i++) {
            Cf_data[i + k * m] = at(C, i, j);
          }
          k++;
        }
      }
      if (k > 0) {
        Cf.cols = k;
        for (i = 0; i < m; i++) {
          df_data[i] = d->data[i];
          for (j = 0; j < n; j++) {
            if (xset[j]) {
              df_data[i] -= at(C, i, j) * x->data[j];
            }
          }
        }
        z.rows = k;
        dtm_matf_solve_qrp(&Cf, &df, &z, tol, w_data);
        z.rows = n;
      }
      for (j = n; j-- > 0;) {
        if (xset[j] < 0) {
          z.data[j] = lb[j];
        }
        else if (xset[j] > 0) {
          z.data[j] = ub[j];
        }
        else {
          z.data[j] = z.data[--k];
        }
      }
    }
  }
}

int dtm_matf_pseudoinv(Dtm_matf* A, float tol, float* work)
{
  size_t i, j;
  int iter;
  const size_t m = A->rows;
  const size_t n = A->cols;
  const size_t p = m < n ? m : n;
  const size_t q = m > n ? m : n;
  float sj, rj, * Aj, * Xj;
  Dtm_matf V = { p, p, work + p };
  Dtm_matf* X = (m < n) ? A : &V;

  if (m < n) {
    dtm_matf_transpose(A);
  }
  iter = dtm_matf_decomp_svd_jacobi(A, 0, &V);
  if (tol < 0) {
    tol = 10.0f * epsf(normf(&at(A, 0, 0), q, 1));
  }
  for (j = 0; j < p; j++) {
    Aj = &at(A, 0, j);
    sj = normf(Aj, q, 1);
    if (sj > 0) {
      rj = sj > tol ? 1.0f / sj : 0;
      for (i = 0; i < q; i++) {
        Aj[i] /= sj;
      }
      Xj = &at(X, 0, j);
      for (i = 0; i < n; i++) {
        Xj[i] *= rj;
      }
    }
  }
  dtm_matf_transpose(A);
  dtm_matf_multiply_inplace(A, &V, 0, 0, 0, work);
  if (m < n) {
    dtm_matf_transpose(A);
  }
  return iter;
}

int dtm_matf_exp(Dtm_matf* A, float* work)
{
  size_t i, j, k, z, s;
  const size_t n = A->rows;
  const size_t q = DTM_MATF_EXP_PADE_ORDER;
  float c, t, nrm_inf;
  Dtm_matf X = { n, n, work + n };
  Dtm_matf N = { n, n, X.data + n * n };
  Dtm_matf D = { n, n, N.data + n * n };

  if (n != A->cols) {
    return -1;
  }
  for (nrm_inf = 0, i = 0; i < n; i++) {
    for (t = 0, j = 0; j < n; j++) {
      t += fabsf(at(A, i, j));
    }
    if (t > nrm_inf) {
      nrm_inf = t;
    }
  }
  t = 1.0f + floorf(log2f(nrm_inf));
  z = t < 0 ? 0 : (size_t)t;
  s = (size_t)1 << z;
  for (j = k = 0; j < n; j++) {
    for (i = 0; i < n; i++, k++) {
      t = (float)(i == j);
      X.data[k] = t;
      N.data[k] = t;
      D.data[k] = t;
      A->data[k] /= s;
    }
  }
  for (c = 1, k = 1; k <= q; k++) {
    c *= (float)(q - k + 1) / ((2 * q - k + 1) * k);
    dtm_matf_multiply_inplace(&X, A, 0, 0, 0, work);
    t = (k % 2) ? -1.0f : 1.0f;
    for (i = 0; i < n * n; i++) {
      N.data[i] += c * X.data[i];
      D.data[i] += c * X.data[i] * t;
    }
  }
  for (i = 0; i < n * n; i++) {
    A->data[i] = N.data[i];
  }
  if (dtm_matf_solve_lu(&D, A)) {
    return -2;
  }
  for (k = 0; k < z; k++) {
    for (i = 0; i < n * n; i++) {
      N.data[i] = A->data[i];
    }
    dtm_matf_multiply(&N, &N, A, 1, 0, 0, 0);
  }
  return 0;
}

int dtm_matf_log(Dtm_matf* A, float* work)
{
  size_t i, j, k, s = 1;
  int f;
  const size_t n = A->rows;
  const size_t nterms = DTM_MATF_LOG_NTERMS;
  const float thr = DTM_MATF_LOG_ISS_THR;
  float t, nrm1;
  Dtm_matf U = { n, n, work + n };
  Dtm_matf N = { n, n, U.data + n * n };
  Dtm_matf D = { n, n, N.data + n * n };

  f = dtm_matf_decomp_schur(A, &U);
  if (f < 0) {
    return f;
  }
  do {
    f = dtm_matf_sqrt_quasitriu(A);
    if (f < 0) {
      return f;
    }
    else if (f == 1) {
      return -3;
    }
    s <<= 1;
    for (nrm1 = 0, k = 0; k < n; k++) {
      for (t = 0, i = 0; i < n; i++) {
        t += fabsf(at(A, i, k) - (i == k));
      }
      if (t > nrm1) {
        nrm1 = t;
      }
    }
  } while (nrm1 > thr);
  dtm_matf_transpose(A);
  for (j = k = 0; j < n; j++) {
    for (i = 0; i < n; i++, k++) {
      t = (float)(i == j);
      D.data[k] = t + A->data[k];
      N.data[k] = t - A->data[k];
    }
  }
  if (dtm_matf_solve_lu(&D, &N) < 0) {
    return -4;
  }
  dtm_matf_transpose(&N);
  for (k = 0; k < n * n; k++) {
    A->data[k] = N.data[k];
  }
  dtm_matf_multiply(A, A, &D, 1, 0, 0, 0);
  for (i = 1; i < nterms; i++) {
    dtm_matf_multiply_inplace(&N, 0, &D, 0, 0, work);
    for (k = 0; k < n * n; k++) {
      A->data[k] += N.data[k] / (2 * i + 1);
    }
  }
  for (k = 0; k < n * n; k++) {
    A->data[k] *= -2.0f * s;
  }
  dtm_matf_multiply_inplace(A, &U, &U, 0, 1, work);
  return 0;
}

int dtm_matf_sqrt_quasitriu(Dtm_matf* T)
{
  size_t i, j = 0, r, k1, kj = 0, kr, kr1, sj, sr;
  int singular = 0;
  const size_t n = T->rows;
  float T00, T10, T01, t;
  float* k = T->data, C_data[16] = { 0 }, D_data[4] = { 0 };
  Dtm_matf C = { 0, 0, C_data };
  Dtm_matf D = { 0, 1, D_data };

  while (kj < n) {
    sj = kj < n - 1 ? 1 + (size_t)(at(T, kj + 1, kj) != 0) : 1;
    if (sj == 1) {
      T00 = at(T, kj, kj);
      if (T00 > 0) {
        at(T, kj, kj) = sqrtf(T00);
      }
      else if (T00 == 0) {
        singular = 1;
      }
      else {
        return -3;
      }
    }
    else {
      T00 = at(T, kj, kj);
      T10 = at(T, kj + 1, kj);
      T01 = at(T, kj, kj + 1);
      t = sqrtf(0.5f * (T00 + sqrtf(T00 * T00 - T10 * T01)));
      at(T, kj, kj) = at(T, kj + 1, kj + 1) = t;
      at(T, kj + 1, kj) = 0.5f * T10 / t;
      at(T, kj, kj + 1) = 0.5f * T01 / t;
    }
    if (j > 1) {
      k[j] = (float)kj;
    }
    else if (j == 1) {
      k1 = kj;
    }
    for (r = j; r-- > 0;) {
      if (r == 0) {
        kr = 0;
        kr1 = k1;
      }
      else if (r == 1) {
        kr = k1;
        kr1 = (size_t)k[2];
      }
      else {
        kr = (size_t)k[r];
        kr1 = (size_t)k[r + 1];
      }
      sr = 1 + (size_t)(at(T, kr + 1, kr) != 0);
      D.data[0] = at(T, kr, kj);
      if (sj + sr == 2) {
        C.data[0] = at(T, kr, kr) + at(T, kj, kj);
        for (i = kr1; i < kj; i++) {
          D.data[0] -= at(T, kr, i) * at(T, i, kj);
        }
        if (C.data[0] == 0) {
          return -4;
        }
        at(T, kr, kj) = D.data[0] / C.data[0];
      }
      else if (sj + sr == 3) {
        C.rows = C.cols = D.rows = 2;
        if (sr > sj) {
          D.data[1] = at(T, kr + 1, kj);
          for (i = kr1; i < kj; i++) {
            D.data[0] -= at(T, kr, i) * at(T, i, kj);
            D.data[1] -= at(T, kr + 1, i) * at(T, i, kj);
          }
          C.data[0] = at(T, kr, kr) + at(T, kj, kj);
          C.data[1] = at(T, kr + 1, kr);
          C.data[2] = at(T, kr, kr + 1);
          C.data[3] = at(T, kr + 1, kr + 1) + at(T, kj, kj);
          if (dtm_matf_solve_lu(&C, &D)) {
            return -4;
          }
          at(T, kr, kj) = D.data[0];
          at(T, kr + 1, kj) = D.data[1];
        }
        else {
          D.data[1] = at(T, kr, kj + 1);
          for (i = kr1; i < kj; i++) {
            D.data[0] -= at(T, kr, i) * at(T, i, kj);
            D.data[1] -= at(T, kr, i) * at(T, i, kj + 1);
          }
          C.data[0] = at(T, kr, kr) + at(T, kj, kj);
          C.data[1] = at(T, kj, kj + 1);
          C.data[2] = at(T, kj + 1, kj);
          C.data[3] = at(T, kr, kr) + at(T, kj + 1, kj + 1);
          if (dtm_matf_solve_lu(&C, &D)) {
            return -4;
          }
          at(T, kr, kj) = D.data[0];
          at(T, kr, kj + 1) = D.data[1];
        }
      }
      else if (sj + sr == 4) {
        C.rows = C.cols = D.rows = 4;
        D.data[1] = at(T, kr + 1, kj);
        D.data[2] = at(T, kr, kj + 1);
        D.data[3] = at(T, kr + 1, kj + 1);
        for (i = kr1; i < kj; i++) {
          D.data[0] -= at(T, kr, i) * at(T, i, kj);
          D.data[1] -= at(T, kr + 1, i) * at(T, i, kj);
          D.data[2] -= at(T, kr, i) * at(T, i, kj + 1);
          D.data[3] -= at(T, kr + 1, i) * at(T, i, kj + 1);
        }
        C.data[0] = C.data[10] = at(T, kr, kr) + at(T, kj, kj);
        C.data[1] = C.data[11] = at(T, kr + 1, kr);
        C.data[4] = C.data[14] = at(T, kr, kr + 1);
        C.data[5] = C.data[15] = at(T, kr + 1, kr + 1) + at(T, kj, kj);
        C.data[3] = C.data[6] = C.data[9] = C.data[12] = 0;
        C.data[2] = C.data[7] = at(T, kj, kj + 1);
        C.data[8] = C.data[13] = at(T, kj + 1, kj);
        if (dtm_matf_solve_lu(&C, &D)) {
          return -4;
        }
        at(T, kr, kj) = D.data[0];
        at(T, kr + 1, kj) = D.data[1];
        at(T, kr, kj + 1) = D.data[2];
        at(T, kr + 1, kj + 1) = D.data[3];
      }
    }
    kj += sj;
    j++;
  }
  for (i = 2; i < n; i++) {
    k[i] = 0;
  }
  return singular;
}

int dtm_matf_sqrt(Dtm_matf* A, float* work)
{
  int f;
  const size_t n = A->rows;
  Dtm_matf U = { n, n, work + n };

  f = dtm_matf_decomp_schur(A, &U);
  if (f < 0) {
    return f;
  }
  f = dtm_matf_sqrt_quasitriu(A);
  if (f < 0) {
    return f;
  }
  dtm_matf_multiply_inplace(A, &U, &U, 0, 1, work);
  return f;
}

int dtm_matf_multiply(Dtm_matf* A, Dtm_matf* B, Dtm_matf* C,
  float alpha, float beta, int transA, int transB)
{
  size_t i, j, k;
  const size_t m = C->rows;
  const size_t n = C->cols;
  const size_t p = transA ? A->rows : A->cols;
  const size_t q = transB ? B->cols : B->rows;
  const size_t r = transB ? B->rows : B->cols;
  const size_t f = transA && (A == B) ? !transB : transB;
  float b, * Ak, * Cj;

  if (m != (transA ? A->cols : A->rows) || p != q || r != n) {
    return -1;
  }
  if (beta != 0) {
    for (i = 0; i < m * n; i++) {
      C->data[i] *= beta;
    }
  }
  else {
    for (i = 0; i < m * n; i++) {
      C->data[i] = 0.0f;
    }
  }
  if (alpha != 0) {
    if (transA) {
      dtm_matf_transpose(A);
    }
    for (j = 0; j < n; j++) {
      Cj = &at(C, 0, j);
      for (k = 0; k < p; k++) {
        b = f ? at(B, j, k) : at(B, k, j);
        b *= alpha;
        Ak = &at(A, 0, k);
        for (i = 0; i < m; i++) {
          Cj[i] += Ak[i] * b;
        }
      }
    }
    if (transA) {
      dtm_matf_transpose(A);
    }
  }
  return 0;
}

int dtm_matf_multiply_inplace(Dtm_matf* A, Dtm_matf* L, Dtm_matf* R,
  int transL, int transR, float* work)
{
  size_t i, j, k;
  const size_t m = A->rows;
  const size_t n = A->cols;
  float* Aj, * Xi, * Xk;

  if (L) {
    if (m != L->rows || m != L->cols) {
      return -1;
    }
    if (transL) { // A = L' * A
      for (j = 0; j < n; j++) {
        Aj = &at(A, 0, j);
        for (i = 0; i < m; i++) {
          work[i] = Aj[i];
          Aj[i] = 0;
        }
        for (i = 0; i < m; i++) {
          Xi = &at(L, 0, i);
          for (k = 0; k < m; k++) {
            Aj[i] += work[k] * Xi[k];
          }
        }
      }
    }
    else { // A = L * A
      for (j = 0; j < n; j++) {
        Aj = &at(A, 0, j);
        for (i = 0; i < m; i++) {
          work[i] = Aj[i];
          Aj[i] = 0;
        }
        for (k = 0; k < m; k++) {
          Xk = &at(L, 0, k);
          for (i = 0; i < m; i++) {
            Aj[i] += work[k] * Xk[i];
          }
        }
      }
    }
  }
  if (R) {
    if (n != R->rows || n != R->cols) {
      return -1;
    }
    dtm_matf_transpose(A);
    if (transR) { // A = A * R'
      for (j = 0; j < m; j++) {
        Aj = &at(A, 0, j);
        for (i = 0; i < n; i++) {
          work[i] = Aj[i];
          Aj[i] = 0;
        }
        for (k = 0; k < n; k++) {
          Xk = &at(R, 0, k);
          for (i = 0; i < n; i++) {
            Aj[i] += work[k] * Xk[i];
          }
        }
      }
    }
    else { // A = A * R
      for (j = 0; j < m; j++) {
        Aj = &at(A, 0, j);
        for (i = 0; i < n; i++) {
          work[i] = Aj[i];
          Aj[i] = 0;
        }
        for (i = 0; i < n; i++) {
          Xi = &at(R, 0, i);
          for (k = 0; k < n; k++) {
            Aj[i] += work[k] * Xi[k];
          }
        }
      }
    }
    dtm_matf_transpose(A);
  }
  return 0;
}
