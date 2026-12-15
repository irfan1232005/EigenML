
#ifndef ML_CORE_LINALG_HPP
#define ML_CORE_LINALG_HPP

#include "ml/core/matrix.hpp"
#include "ml/core/vector.hpp"

#include <cstddef>

namespace ml {
namespace core {

// Create an identity matrix of size n x n.
Matrix identity(std::size_t n);

// Create a diagonal matrix from a vector.
Matrix diagonal(const Vector& values);

// Calculate the determinant of a square matrix.
double determinant(const Matrix& matrix);

// Calculate the inverse of a square, non-singular matrix.
Matrix inverse(const Matrix& matrix);

// Solve the linear system Ax = b.
Vector solve(const Matrix& A, const Vector& b);

} // namespace core
} // namespace ml

#endif
