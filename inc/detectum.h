#ifndef DETECTUM_H
#define DETECTUM_H

#include <stddef.h>

// Matrix of single-precision floating-point values.
// The elements are stored contiguously in column-major order.
typedef struct {
  size_t rows; // number of rows (must be > 0 and <= 2^24 = 16777216)
  size_t cols; // number of columns (must be > 0 and <= 2^24 = 16777216)
  float* data; // pointer to the elements
} Dtm_matf;

// This macro initializes a rows-by-cols matrix A, allocating its data 
// memory on the stack and setting the elements to zero. rows and cols 
// must be known at compile time. The storage has the lifetime of the 
// enclosing block.
#define dtm_matf(rows, cols) \
{ rows, cols, (float[(rows) * (cols)]) { 0 } }

// This macro initializes a rows-by-cols matrix A, dynamically allocating 
// its data memory on the heap and setting the elements to zero. This 
// macro requires stdlib.h to be included. The allocated memory must be 
// freed by the user calling free().
#define dtm_matf_dyn(rows, cols) \
{ rows, cols, calloc((rows) * (cols), sizeof(float)) }

// This macro accesses the element at row i and column j of matrix A.
// Indices are zero-based.
#define dtm_matf_at(A, i, j) ((A)->data[(i) + (j) * (A)->rows])

// This function returns the positive distance from abs(x) to the next 
// larger floating-point number.
float epsf(float x);

// This function computes the dot product of the two vectors x and y
// using the pairwise summation algorithm by Dalton, Wang and Blainey.
// step_x (> 0) and step_y (> 0) are the increments of x and y,
// respectively. len is the length of the two vectors.
float dotf(const float* x, size_t step_x,
  const float* y, size_t step_y, size_t len);

// This function computes the 2-norm of vector v without underflow or 
// overflow. The number of elements of v is len, and step (> 0) is 
// its increment.
// Related macros
// - NORMF_TSML: Blue's underflow threshold. The default value is 
//   1.0842022e-19. 
// - NORMF_TBIG: Blue's overflow threshold. The default value is 
//   4.5035996e+15.
float normf(const float* v, size_t len, size_t step);

// This function computes the Givens rotation pair (c,s) so that 
// [c -s; s c]*[a; b] = [r; 0].
float givensf(float a, float b, float* c, float* s);

// This function generates a Householder vector. The vector x is
// transformed so that x(0) is the norm of x and v = [1; x(1:end)],
// where v is the normalized Householder vector. len is x number of
// elements and step (> 0) is its increment. Also, the function
// returns beta such that H = I - beta*v*v' is a Householder matrix.
// Related macros
// - HOUSEF_TOL: tolerance. The default value is 1e-6.
float housef(float* x, size_t len, size_t step);

// This function initializes the rows-by-cols matrix A. The array data
// collects the matrix elements, which must be stored in column-major order.
// If the data are initially arranged in row-major layout, the flag ordmem 
// can be raised to enable the conversion to column-major memory order.
void dtm_matf_init(Dtm_matf* A, size_t rows, size_t cols, float* data, int ordmem);

// This function prints the matrix A on the standard output using
// the specified format.
// Related macros
// - DTM_MATF_PRINT_DISABLE: if defined, this macro disables printing.
void dtm_matf_print(Dtm_matf* A, const char* format);

// This function permutes the m-by-n matrix A according to the vector of 
// permutation indices perm, which encodes the permutation matrix P: if perm is 
// m-by-1, the rows of A are permuted, whereas, if perm is 1-by-n, the columns
// of A are permuted. If the flag reverse is enabled, the multiplication order 
// between A and P is reversed, turning a column permutation into a row 
// permutation and vice versa (assuming the dimensions are compatible). If the
// flag transP is enabled, the permutation is applied according to the 
// transpose of P. The following table summarizes how A is transformed.
//               -------------------------------------
//               perm size | reverse | transP | Output 
//               ----------|---------|--------|-------
//                 m-by-1  |   no    |  no    |  P*A
//                 m-by-1  |   no    |  yes   |  P'*A
//                 m-by-1  |   yes   |  no    |  A*P
//                 m-by-1  |   yes   |  yes   |  A*P'
//                 1-by-n  |   no    |  no    |  A*P
//                 1-by-n  |   no    |  yes   |  A*P'
//                 1-by-n  |   yes   |  no    |  P*A
//                 1-by-n  |   yes   |  yes   |  P'*A
//               -------------------------------------
// In general, the vector perm is transformed to encode the new permutation. 
// On size mismatch, the function returns -1. On success, it returns 0.
int dtm_matf_permute(Dtm_matf* A, Dtm_matf* perm, int reverse, int transP);

// This function transposes in place the m-by-n matrix A. If A is square,
// the elements are swapped across the diagonal. Otherwise, when the greatest 
// common divisor (GCD) of m and n is < DTM_MATF_TRANSPOSE_MIN_GCD, the 
// function uses a follow-the-cycles algorithm. When the GCD of m and n 
// is >= DTM_MATF_TRANSPOSE_MIN_GCD, a blocked variant of the same algorithm 
// is used, which comprises three steps: 
// 1) the matrix is partitioned into g-by-g blocks (g is the GCD of m and n); 
// 2) each block is transposed in place; 
// 3) the g-element column segments of the blocks are moved to their final
//    locations by a follow-the-cycles algorithm.
// Related macros
// - DTM_MATF_TRANSPOSE_MIN_GCD: minimum GCD to use the blocked algorithm. 
//   The default value is 8.
void dtm_matf_transpose(Dtm_matf* A);

// This function performs the Cholesky decomposition of the square symmetric 
// positive definite matrix A such that A = R'*R. The upper triangular part of A 
// is overwritten by R. The function returns -1 if A is not square, -2 if A is 
// not positive definite. On success, it returns 0.
int dtm_matf_decomp_chol(Dtm_matf* A);

// This function performs the LTL' decomposition with pivoting using the method
// of Aasen. The n-by-n symmetric indefinite matrix A is decomposed so that  
// P*A*P' = L*T*L', where L is unit lower triangular, T is symmetric tridiagonal,
// and P is a permutation matrix. The matrix A is transformed so that:
// 1) its diagonal contains the main diagonal of T;
// 2) its superdiagonal stores the superdiagonal (and subdiagonal) of T;
// 3) its strictly lower part holds the strictly lower part of L, assuming also
//    L(i,0) = 0 for 0 < i < n;
// 4) the permutation matrix P is encoded in the first column of A, such that 
//    P(0,0) = 1, P(i,A(i,0)) = 1 for 0 < i < n, and all other entries are 0.
//    Alternatively, P can be represented by an n-by-1 permutation vector,
//    such that perm(0) = 0 and perm(i) = A(i,0) for 0 < i < n.
// The function returns -1 if A is not square. On success, it returns 0.
int dtm_matf_decomp_ltl(Dtm_matf* A);

// This function performs the LU decomposition with partial pivoting of the 
// n-by-n matrix A so that A = P'*L*U. The matrix A is transformed so that 
// its upper triangular part stores the matrix U, whereas its strictly lower
// triangular part contains the matrix L, assuming that all the entries of 
// the main diagonal of L are ones (unit lower triangular matrix). If perm 
// is a non-null pointer, the function returns the vector of permutations 
// that encodes the permutation matrix P. The vector perm must be initialized
// as an n-by-1 vector. Additionally, one can provide the matrix B, which is 
// transformed into P*B; this computation is skipped if B is a null pointer. 
// On size mismatch or non-square matrix, the function returns -1. On success,
// it returns 0.
int dtm_matf_decomp_lu(Dtm_matf* A, Dtm_matf* perm, Dtm_matf* B);

// This function performs the LU decomposition with partial pivoting of the 
// banded Hessenberg matrix A. In particular, A must be a Hessenberg matrix 
// with upper bandwidth ubw >= 0. For instance, if ubw = 1, A is tridiagonal.
// The matrix A is transformed so that its upper triangular part stores the 
// matrix U, whereas its first subdiagonal encodes the transformations that 
// are needed to assemble the inverse of the permuted lower triangular matrix
// L. If A is not square, the function returns -1. On success, it returns 0.
int dtm_matf_decomp_lu_banded(Dtm_matf* A, size_t ubw);

// This function unpacks the compact form of LU decomposition of the banded 
// Hessenberg matrix A. In particular, the function accumulates the inverse of
// the permuted lower triangular matrix L onto B, transforming B into inv(L)*B.
// Matrix A remains unchanged. For instance, this function enables the 
// solution to the linear system U*x = inv(L)*B, determining its right-hand 
// side. On size mismatch, the function returns -1. On success, it returns 0.
int dtm_matf_unpack_lu_banded(Dtm_matf* A, Dtm_matf* B);

// This function performs the QR decomposition of the m-by-n matrix A, which is
// transformed into matrix R. If Q is a null pointer, the explicit formation of 
// the orthogonal matrix is omitted and, on output, the strictly lower triangular
// part of A stores the essential parts of the Householder vectors, which can be 
// used to accumulate Q afterwards. For the sake of clarity, the essential part of 
// a Householder vector comprises all elements but the first, which is always 1. 
// If perm is a non-null pointer, the decomposition makes use of column pivoting 
// so that A*P = Q*R, where P is the permutation matrix encoded by the vector
// perm. The vector perm must be initialized as a 1-by-n vector. Additionally, 
// one can provide the matrix B, which is transformed into Q'*B; this computation
// is skipped if B is a null pointer. If m > n, the function can also produce the
// economy-size decomposition such that only the first n columns of Q are 
// computed (thin Q) and the last m - n rows of R are excluded so that R becomes 
// n-by-n. To enable the economy-size decomposition, Q must be initialized as an
// m-by-n matrix. On size mismatch, the function returns -1. On success, it 
// returns 0.
int dtm_matf_decomp_qr(Dtm_matf* A, Dtm_matf* Q, Dtm_matf* perm, Dtm_matf* B);

// This function unpacks an orthogonal matrix from its factored representation. 
// In particular, if flag fwd > 0, the function transforms B into Q'*B by forward
// accumulation of Householder matrices. Otherwise, if fwd <= 0, the function 
// transforms B into Q*B by backward accumulation of Householder matrices. Matrix
// A remains unchanged. The lower triangular part of A below the s-th subdiagonal
// must store the essential parts of the Householder vectors. For instance, if 
// s = 0, the Householder vectors are below the main diagonal of A; whereas, if 
// s = 1, the Householder vectors are below the first subdiagonal of A. On size
// mismatch, the function returns -1. On success, it returns 0.
int dtm_matf_unpack_house(Dtm_matf* A, Dtm_matf* B, size_t s, int fwd);

// This function accomplishes the bidiagonalization of the m-by-n matrix A so
// that A = U*B*V'. A is overwritten by the bidiagonal matrix B. Specifically,
// B is upper bidiagonal if m >= n, otherwise B is lower bidiagonal. The
// explicit formation of the matrices U and V is omitted if these are null 
// pointers. If U (V) is a null pointer, the essential parts of the Householder
// vectors are stored off the bidiagonal band and can be used to accumulate U 
// (V) afterwards. In particular: 
// - if m >= n, U is encoded below the main diagonal of A, whereas V is encoded 
//   below the first subdiagonal of A';
// - if m < n, U is encoded below the first subdiagonal of A, whereas V is 
//   encoded below the main diagonal of A'.
// The function can also produce the economy-size decomposition such that:
// - if m > n, only the first n columns of U are computed (thin U) and the last 
//   m - n rows of B are excluded so that B becomes n-by-n; to enable the 
//   economy-size decomposition, U must be initialized as an m-by-n matrix;
// - if m < n, only the first m columns of V are computed (thin V) and the last 
//   n - m columns of B are excluded so that B becomes m-by-m; to enable the 
//   economy-size decomposition, V must be initialized as an n-by-m matrix;
// - if m = n, the economy-size decomposition is the same as the full one.
// On size mismatch, the function returns -1. On success, it returns 0.
int dtm_matf_decomp_bidiag(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V);

// This function performs the complete orthogonal decomposition of the m-by-n matrix
// A so that A*P = U*T*V'; T = [L, 0; 0; 0], L being a lower triangular square block
// whose size is r-by-r, where r is the rank of A. The permutation vector perm, 
// which encodes the permutation matrix P, must be always provided, as the function 
// makes use of QR decomposition with column pivoting. The vector perm must be 
// initialized as a 1-by-n vector. If U is a null pointer, the computation of the
// matrix U is omitted. If V is a null pointer, the explicit formation of the matrix 
// V is omitted; in this case, the essential parts of the Householder vectors are 
// stored below the main diagonal of L' and can be used to accumulate V afterwards. 
// If m > n, the function can also produce the economy-size decomposition such that 
// only the first n columns of U are computed (thin U) and the last m - n rows of T
// are excluded so that T becomes n-by-n. To enable the economy-size decomposition, 
// U must be initialized as an m-by-n matrix. tol is the tolerance to determine the 
// rank of A: if the input tolerance is negative, the default value 10*eps(R(0,0)) 
// is used instead, where R(0,0) is the on-diagonal element of R with the largest 
// magnitude, R being the upper triangular matrix obtained by QR decomposition with
// column pivoting of A. On size mismatch, the function returns -1. On success, it 
// returns the rank of A.
int dtm_matf_decomp_cod(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V, Dtm_matf* perm, float tol);

// This function performs the singular value decomposition of the m-by-n matrix A
// by QR iteration. The decomposition is such that A = U*S*V'. The computation of 
// the matrix of the left singular vectors (i.e. matrix U) is performed only if U 
// is initialized as an m-by-m matrix, whereas it is omitted if U is a null pointer.
// Likewise, the computation of the matrix of the right singular vectors (i.e. matrix
// V) is performed only if V is initialized as an n-by-n matrix, whereas it is
// omitted if V is a null pointer. The function can also produce the economy-size 
// decomposition such that:
// - if m > n, only the first n columns of U are computed (thin U) and the last 
//   m - n rows of S are excluded so that S becomes n-by-n; to enable the 
//   economy-size decomposition, U must be initialized as an m-by-n matrix;
// - if m < n, only the first m columns of V are computed (thin V) and the last 
//   n - m columns of S are excluded so that S becomes m-by-m; to enable the 
//   economy-size decomposition, V must be initialized as an n-by-m matrix;
// - if m = n, the economy-size decomposition is the same as the full one.
// On size mismatch, the function returns -1. It returns -2 if the maximum number
// of iterations is reached: results may be inaccurate. On success, it returns the
// number of iterations taken. 
// Related macros
// - DTM_MATF_DECOMP_SVD_MAX_ITER: maximum number of iterations. The default value 
//   is 100*min(m,n).  
// - DTM_MATF_DECOMP_SVD_TOL: tolerance. The default value is 1e-6.
int dtm_matf_decomp_svd(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V);

// This function performs the singular value decomposition of the m-by-n matrix A
// by one-sided Jacobi algorithm. The decomposition is such that A = U*S*V'. 
// There exist two cases.
// Case I: m >= n
//   If U is a null pointer, the matrix A is overwritten by U*S: in this case the 
//   singular values are the norms of U*S columns. Whereas, if U is initialized 
//   as an m-by-m matrix, the matrix of the left singular vectors (i.e. matrix U) 
//   is explicitly computed, and A is overwritten by the diagonal matrix S. 
//   The computation of the matrix of the right singular vectors (i.e. matrix V) 
//   is performed only if V is initialized as an n-by-n matrix, whereas it is 
//   omitted if V is a null pointer. 
// Case II: m < n
//   If V is a null pointer, the matrix A is overwritten by S*V': in this case the 
//   singular values are the norms of S*V' rows. Whereas, if V is initialized 
//   as an n-by-n matrix, the matrix of the right singular vectors (i.e. matrix V) 
//   is explicitly computed, and A is overwritten by the diagonal matrix S. 
//   The computation of the matrix of the left singular vectors (i.e. matrix U) 
//   is performed only if U is initialized as an m-by-m matrix, whereas it is 
//   omitted if U is a null pointer. 
// The function can also produce the economy-size decomposition such that:
// - if m > n, only the first n columns of U are computed (thin U) and the last 
//   m - n rows of S are excluded so that S becomes n-by-n; to enable the 
//   economy-size decomposition, U must be initialized as an m-by-n matrix;
// - if m < n, only the first m columns of V are computed (thin V) and the last 
//   n - m columns of S are excluded so that S becomes m-by-m; to enable the 
//   economy-size decomposition, V must be initialized as an n-by-m matrix;
// - if m = n, the economy-size decomposition is the same as the full one.
// The function returns -1 on size mismatch. It returns -2 if the maximum 
// number of iterations is reached: results may be inaccurate. On success, it
// returns the number of iterations taken.
// Related macros
// - DTM_MATF_DECOMP_SVD_JACOBI_MAX_ITER: maximum number of iterations. The
//   default value is 10*min(m,n).
// - DTM_MATF_DECOMP_SVD_JACOBI_TOL: tolerance. The default value is 1e-6.
int dtm_matf_decomp_svd_jacobi(Dtm_matf* A, Dtm_matf* U, Dtm_matf* V);

// This function performs the Hessenberg decomposition of the square matrix A, 
// which is transformed into the Hessenberg matrix H so that A = P*H*P'. If P 
// is a null pointer, the explicit formation of the orthogonal matrix is omitted
// and, on output, the triangular part of A below the first subdiagonal stores the
// essential parts of the Householder vectors, which can be used to accumulate P 
// afterwards. The function returns -1 if the matrices are not square or on size 
// mismatch. On success, it returns 0.
int dtm_matf_decomp_hess(Dtm_matf* A, Dtm_matf* P);

// This function performs the Schur decomposition of the symmetric matrix A so that
// A = U*D*U'. A is transformed into the diagonal matrix D whose main diagonal holds
// the eigenvalues of A. If U is a null pointer, the computation of the orthogonal 
// matrix is omitted. The function returns -1 if the matrices are not square or on 
// size mismatch. It returns -2 if the maximum number of iterations is reached: 
// results may be inaccurate. On success, it returns the number of iterations taken.
// Related macros
// - DTM_MATF_DECOMP_SCHUR_SYMM_MAX_ITER: maximum number of iterations. The default
//   value is 100*n, where n is the number of rows.
// - DTM_MATF_DECOMP_SCHUR_SYMM_TOL: tolerance. The default value is 1e-6.
int dtm_matf_decomp_schur_symm(Dtm_matf* A, Dtm_matf* U);

// This function performs the Schur decomposition of the square matrix A so that
// A = U*T*U'. A is transformed into the quasitriangular matrix T whose main diagonal
// holds the real eigenvalues, whereas the complex eigenvalues are expressed as
// 2-by-2 blocks along the main diagonal. In particular, each 2-by-2 block has the
// form B = [x, y; z, x], and its complex conjugate eigenvalues, i.e. x+sqrt(-y*z)*i 
// and x-sqrt(-y*z)*i are also a complex conjugate pair of eigenvalues of A. 
// If U is a null pointer, the computation of the orthogonal matrix is omitted. The 
// function returns -1 if the matrices are not square or on size mismatch. It returns
// -2 if the maximum number of iterations is reached: results may be inaccurate. On 
// success, it returns the number of iterations taken.
// Related macros
// - DTM_MATF_DECOMP_SCHUR_MAX_ITER: maximum number of iterations. The default value 
//   is 100*n, where n is the number of rows.
// - DTM_MATF_DECOMP_SCHUR_TOL: tolerance. The default value is 1e-6.
// - DTM_MATF_DECOMP_SCHUR_AD_HOC_SHIFT_COUNT: iteration count defining the period
//   for the application of ad hoc shifts. The default value is 5.
int dtm_matf_decomp_schur(Dtm_matf* A, Dtm_matf* U);

// This function computes the eigenvalues of the n-by-n quasitriangular matrix T 
// obtained by Schur decomposition. The real and imaginary parts are stored in 
// eigvals_re and eigvals_im, respectively. Either eigvals_re or eigvals_im can 
// be a null pointer if the corresponding part is not requested; otherwise, it 
// must be an array with a minimum length of n. Matrix T remains unchanged.
void dtm_matf_get_eigenvalues(Dtm_matf* T, float* eigvals_re, float* eigvals_im);

// This function computes the matrices of right (V) and left (W) eigenvectors
// from the quasitriangular matrix T and orthogonal matrix U obtained by Schur 
// decomposition. Matrices T and U remain unchanged. If the flag pseudo is enabled,
// the function calculates the pseudo-eigenvectors; else, it calculates the 
// eigenvectors. If the k-th and (k+1)-th eigenvalues are a complex conjugate pair,
// since a complex conjugate pair of eigenvalues has complex conjugate eigenvectors, 
// the function computes only the right and left eigenvectors corresponding to the 
// eigenvalue with positive imaginary part: the real and imaginary parts of the 
// computed eigenvectors are stored in the k-th and (k+1)-th columns of V and W, 
// respectively. If V (or W) is a null pointer, its computation is omitted. The 
// array work is the additional workspace memory: in general, if T is n-by-n, its 
// minimum length is max(2,4*(n-2)^2); if all the eigenvalues are real, the 
// minimum length of work is max(2,(n-1)^2). If the matrices of eigenvectors are
// not n-by-n, the function returns -1. On success, it returns 0.
int dtm_matf_get_eigenvectors(Dtm_matf* T, Dtm_matf* U,
  Dtm_matf* V, Dtm_matf* W, int pseudo, float* work);

// This function performs the forward substitution on the lower-triangular
// matrix L to solve the the system L*X = B for X. The flag unitri indicates
// whether L is unitriangular: if the flag is enabled, the elements on the main
// diagonal are ignored. The matrix B can share the data array with X, provided
// that the array is large enough to accommodate the larger of B or X. Matrix L
// remains unchanged, whereas B remains unchanged only if it does not share the
// data array with X. If L is rank deficient, it returns -2. On size mismatch,
// it returns -1. On success, it returns 0.
int dtm_matf_solve_tril(Dtm_matf* L, Dtm_matf* B, Dtm_matf* X, int unitri);

// This function performs the backward substitution on the upper-triangular
// matrix U to solve the the system U*X = B for X. The flag unitri indicates
// whether U is unitriangular: if the flag is enabled, the elements on the main
// diagonal are ignored. The matrix B can share the data array with X, provided
// that the array is large enough to accommodate the larger of B or X. Matrix U
// remains unchanged, whereas B remains unchanged only if it does not share the
// data array with X. If U is rank deficient, it returns -2. On size mismatch,
// it returns -1. On success, it returns 0.
int dtm_matf_solve_triu(Dtm_matf* U, Dtm_matf* B, Dtm_matf* X, int unitri);

// This function solves in place the linear system A*X = B for X by Cholesky
// decomposition of the square symmetric positive definite matrix A. The upper 
// triangular part of A is transformed according to Cholesky decomposition,
// whereas B is overwritten with the matrix X. If A is not positive definite, the 
// function returns -2. On size mismatch or non-square system, the function 
// returns -1. On success, it returns 0.
int dtm_matf_solve_chol(Dtm_matf* A, Dtm_matf* B);

// This function solves in place the linear system A*X = B for X by LU
// decomposition with partial pivoting of the square matrix A. The matrix A
// is transformed according to LU decomposition, whereas B is overwritten with 
// the matrix X. If A is singular, the function returns -2. On size mismatch or 
// non-square system, the function returns -1. On success, it returns 0.
int dtm_matf_solve_lu(Dtm_matf* A, Dtm_matf* B);

// This function solves in place the linear system A*X = B for X by LU
// decomposition with partial pivoting of the banded Hessenberg matrix A. In 
// particular, A must be a Hessenberg matrix with upper bandwidth ubw >= 0. For
// instance, if ubw = 1, A is tridiagonal. The upper triangular part of matrix 
// A and its first subdiagonal are destroyed, whereas B is overwritten with the
// matrix X. If A is singular, the function returns -2. On size mismatch or 
// non-square system, the function returns -1. On success, it returns 0.
int dtm_matf_solve_lu_banded(Dtm_matf* A, Dtm_matf* B, size_t ubw);

// This function solves the linear system A*X = B by QR decomposition of the 
// full-rank matrix A. If the system is underdetermined, the returned solution 
// is of minimum norm. The matrix B can share the data array with X, provided 
// that the array is large enough to accommodate the larger of B or X. The 
// matrix A is always destroyed, whereas matrix B remains unchanged if the
// system is underdetermined and B does not share the data array with X. If A
// is rank deficient, the function returns -2. On size mismatch, the function
// returns -1. On success, it returns 0.
int dtm_matf_solve_qr(Dtm_matf* A, Dtm_matf* B, Dtm_matf* X);

// This function solves the linear system A*X = B for X by QR decomposition 
// with column pivoting of the m-by-n matrix A. The matrices A and B are 
// destroyed. The matrix B can share the data array with X, provided that the 
// array is large enough to accommodate the larger of B or X. tol is the 
// tolerance to determine the rank of A: if the input tolerance is negative,
// the default value 10*eps(R(0,0)) is used instead, where R(0,0) is the 
// on-diagonal element of R with the largest magnitude, R being the upper 
// triangular matrix obtained by the QR decomposition with column pivoting of A.
// The array work is the additional workspace memory: its minimum length is n. 
// On size mismatch, the function returns -1. On success, it returns 0.
int dtm_matf_solve_qrp(Dtm_matf* A, Dtm_matf* B, Dtm_matf* X, float tol, float* work);

// This function solves the linear system A*X = B for X by complete orthogonal
// decomposition of the m-by-n matrix A: this ensures that X be the minimum-norm
// solution. The matrices A and B are destroyed. The matrix B can share the data
// array with X, provided that the array is large enough to accommodate the larger
// of B or X. tol is the tolerance to determine the rank of A: if the input 
// tolerance is negative, the default value 10*eps(R(0,0)) is used instead, where 
// R(0,0) is the on-diagonal element of R with the largest magnitude, R being
// the upper triangular matrix obtained by QR decomposition with column pivoting
// of A. The array work is the additional workspace memory: its minimum length is n.
// On size mismatch, the function returns -1. On success, it returns 0.
int dtm_matf_solve_cod(Dtm_matf* A, Dtm_matf* B, Dtm_matf* X, float tol, float* work);

// This function solves the linear system C*x = d for x subject to lb <= x <= ub.
// The algorithm is a variant of the classic bounded-variable least-squares solver
// by Stark and Parker, which is in turn the natural generalization of the seminal
// active-set method for nonnegative least squares by Lawson and Hanson.
// If C is m-by-n, d must be specified as an m-by-1 vector and x must be specified
// as an n-by-1 vector. The initial x is the starting point. x is replaced by the
// solution vector. Conversely, C and d remain unchanged. lb and ub are the lower
// and upper bounds, respectively: they must be specified as arrays with length n.
// tol is the termination tolerance: if the input value is negative, the default 
// value 10*eps(norm(C,1)) is used instead, where norm(C,1) is the 1-norm of C.
// The array work is the additional workspace memory: its minimum length is 
// m*n+2*n+max(m,n). The function returns -1 on size mismatch. It returns -2 if 
// the maximum number of iterations is reached. On success, it returns the number
// of iterations taken.
int dtm_matf_solve_bvls(Dtm_matf* C, Dtm_matf* d, Dtm_matf* x,
  float* lb, float* ub, float tol, float* work);

// This function substitutes the m-by-n input matrix A with its Moore-Penrose
// pseudoinverse obtained by Jacobi SVD. tol is the tolerance to treat singular
// values as zero: if the input tolerance is negative, the default value 
// 10*eps(S(0,0)) is used instead, where S(0,0) is the maximum singular value of
// A. The array work is the additional workspace memory: its minimum length is 
// min(m,n)*(min(m,n)+1). The function returns -2 if the maximum number of 
// iterations is reached: results may be inaccurate. On success, it returns 
// the number of iterations taken.
int dtm_matf_pseudoinv(Dtm_matf* A, float tol, float* work);

// This function computes the exponential of the square matrix A by scaling
// and squaring algorithm with Padé approximation. The array work is the
// additional workspace memory: if A is n-by-n, its minimum length is 3*n*n+n.
// The function returns -1 if the input matrix is not square; if the matrix 
// exponential cannot be computed due to a singularity, it returns -2. On 
// success, it returns 0.
// Related macros
// - DTM_MATF_EXP_PADE_ORDER: order of diagonal Padé approximation. The 
//   default value is 4.
int dtm_matf_exp(Dtm_matf* A, float* work);

// This function computes the principal logarithm of matrix A by inverse scaling
// and squaring and Gregory series expansion. The n-by-n matrix A is transformed
// into its logarithm. The array work is the additional workspace memory: its 
// minimum length is 3*n*n+n. If A is not square, the function returns -1. If 
// Schur decomposition fails to converge, the function returns -2. If A has 
// nonpositive real eigenvalues, the principal logarithm does not exist, and the 
// function returns -3. If the matrix logarithm cannot be computed due to a 
// singularity, it returns -4. On success, it returns 0.
// Related macros
// - DTM_MATF_LOG_ISS_THR: inverse scaling and squaring threshold. The default 
//   value is 0.5.
// - DTM_MATF_LOG_NTERMS: number of terms of Gregory series expansion. The 
//   default value is 5.
int dtm_matf_log(Dtm_matf* A, float* work);

// This function computes the principal square root of the quasitriangular matrix 
// T by real Schur method. T is obtained by Schur decomposition. The n-by-n
// matrix T is transformed into X so that T = X*X. If T has negative real 
// eigenvalues, the principal square root does not exist, and the function returns
// -3. If the matrix logarithm cannot be computed due to a singularity, it returns
// -4. If T is singular, the function attempts to compute a matrix square root and,
// if no error occurs, returns 1; however, a singular matrix may not have a square
// root. Otherwise, on success, it returns 0.
int dtm_matf_sqrt_quasitriu(Dtm_matf* T);

// This function computes the principal square root of matrix A by real Schur method.
// The n-by-n matrix A is transformed into X so that A = X*X. The array work is the
// additional workspace memory: its minimum length is n*n+n. If A is not square, the
// function returns -1. If Schur decomposition fails to converge, the function 
// returns -2. If A has negative real eigenvalues, the principal square root does not
// exist, and the function returns -3. If the matrix square root cannot be computed
// due to a singularity, it returns -4. If A is singular, the function attempts to
// compute a matrix square root and, if no error occurs, returns 1; however, a 
// singular matrix may not have a square root. Otherwise, on success, it returns 0.
int dtm_matf_sqrt(Dtm_matf* A, float* work);

// This function performs the general matrix multiplication (GEMM), which has
// the form C = alpha*op(A)*op(B) + beta*C, where A, B and C are general 
// matrices, alpha and beta are scalars, and op(X) is one of X or its
// transpose. Therefore, if transX = 0, op(X) = X, else op(X) = X', X' being 
// the transpose of X. However, if beta is 0, C is not read and is computed 
// as C = alpha*op(A)*op(B). C must be a distinct instance with respect to A 
// and B. Matrix B remains unchanged. If transA is not 0, matrix A is temporarily 
// transposed in place during the function call and is transposed back before
// the function returns. On size mismatch, the function returns -1. On success,
// it returns 0.
int dtm_matf_multiply(Dtm_matf* A, Dtm_matf* B, Dtm_matf* C,
  float alpha, float beta, int transA, int transB);

// This function sequentially performs the matrix multiplications A = op(L)*A
// and A = A*op(R), where A is m-by-n, L and R are square, and op(X) is one of
// X or its transpose. Therefore, if transX = 0, op(X) = X, else op(X) = X', X' 
// being the transpose of X. A must be a distinct instance with respect to L 
// and R. Matrices L and R remain unchanged, whereas A in transformed in place.
// If L (R) is a null pointer, the left (right) multiplication is omitted. The
// array work is the additional workspace memory: if only L is provided, its
// minimum length is m; if only R is provided, its minimum length is n; if both
// are provided, its minimum length is max(m,n). On size mismatch, the function
// returns -1. On success, it returns 0.
int dtm_matf_multiply_inplace(Dtm_matf* A, Dtm_matf* L, Dtm_matf* R,
  int transL, int transR, float* work);

#endif
