
#include "ml/core/linalg.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ml {
namespace core {

namespace {

constexpr double EPSILON = 1e-12;

void validateSquareMatrix(const Matrix& matrix) {
    if (matrix.rows() != matrix.columns()) {
        throw std::invalid_argument(
            "Operation requires a square matrix."
        );
    }
}

} // anonymous namespace


// --------------------------------------------------
// 1. Identity Matrix
// --------------------------------------------------

Matrix identity(std::size_t n) {
    Matrix result(n, n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        result.at(i, i) = 1.0;
    }

    return result;
}


// --------------------------------------------------
// 2. Diagonal Matrix
// --------------------------------------------------

Matrix diagonal(const Vector& values) {
    const std::size_t n = values.size();

    Matrix result(n, n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        result.at(i, i) = values.at(i);
    }

    return result;
}


// --------------------------------------------------
// 3. Determinant using Gaussian Elimination
//    with Partial Pivoting
// --------------------------------------------------

double determinant(const Matrix& matrix) {
    validateSquareMatrix(matrix);

    const std::size_t n = matrix.rows();

    if (n == 0) {
        return 1.0;
    }

    Matrix temp = matrix;
    double det = 1.0;

    for (std::size_t col = 0; col < n; ++col) {

        // Find the row with the largest absolute pivot.
        std::size_t pivotRow = col;

        for (std::size_t row = col + 1; row < n; ++row) {
            if (std::abs(temp.at(row, col)) >
                std::abs(temp.at(pivotRow, col))) {
                pivotRow = row;
            }
        }

        // Singular matrix.
        if (std::abs(temp.at(pivotRow, col)) < EPSILON) {
            return 0.0;
        }

        // Swap rows if necessary.
        if (pivotRow != col) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(
                    temp.at(col, j),
                    temp.at(pivotRow, j)
                );
            }

            det *= -1.0;
        }

        const double pivot = temp.at(col, col);
        det *= pivot;

        // Eliminate entries below the pivot.
        for (std::size_t row = col + 1; row < n; ++row) {
            const double factor = temp.at(row, col) / pivot;

            for (std::size_t j = col + 1; j < n; ++j) {
                temp.at(row, j) -= factor * temp.at(col, j);
            }
        }
    }

    return det;
}


// --------------------------------------------------
// 4. Solve Ax = b using Gaussian Elimination
//    with Partial Pivoting
// --------------------------------------------------

Vector solve(const Matrix& A, const Vector& b) {
    validateSquareMatrix(A);

    const std::size_t n = A.rows();

    if (b.size() != n) {
        throw std::invalid_argument(
            "Matrix and vector dimensions do not match."
        );
    }

    Matrix temp = A;
    Vector rhs = b;

    // Forward elimination.
    for (std::size_t col = 0; col < n; ++col) {

        // Find the best pivot row.
        std::size_t pivotRow = col;

        for (std::size_t row = col + 1; row < n; ++row) {
            if (std::abs(temp.at(row, col)) >
                std::abs(temp.at(pivotRow, col))) {
                pivotRow = row;
            }
        }

        if (std::abs(temp.at(pivotRow, col)) < EPSILON) {
            throw std::runtime_error(
                "Cannot solve system: matrix is singular."
            );
        }

        // Swap rows and corresponding RHS values.
        if (pivotRow != col) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(
                    temp.at(col, j),
                    temp.at(pivotRow, j)
                );
            }

            std::swap(rhs.at(col), rhs.at(pivotRow));
        }

        const double pivot = temp.at(col, col);

        // Eliminate entries below pivot.
        for (std::size_t row = col + 1; row < n; ++row) {
            const double factor = temp.at(row, col) / pivot;

            temp.at(row, col) = 0.0;

            for (std::size_t j = col + 1; j < n; ++j) {
                temp.at(row, j) -= factor * temp.at(col, j);
            }

            rhs.at(row) -= factor * rhs.at(col);
        }
    }

    // Back substitution.
    Vector x(n, 0.0);

    for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
        double sum = rhs.at(static_cast<std::size_t>(i));

        for (std::size_t j = static_cast<std::size_t>(i) + 1;
             j < n; ++j) {
            sum -= temp.at(static_cast<std::size_t>(i), j) * x.at(j);
        }

        const double pivot =
            temp.at(static_cast<std::size_t>(i),
                    static_cast<std::size_t>(i));

        if (std::abs(pivot) < EPSILON) {
            throw std::runtime_error(
                "Cannot solve system: matrix is singular."
            );
        }

        x.at(static_cast<std::size_t>(i)) = sum / pivot;
    }

    return x;
}


// --------------------------------------------------
// 5. Matrix Inverse using Gauss-Jordan Elimination
// --------------------------------------------------

Matrix inverse(const Matrix& matrix) {
    validateSquareMatrix(matrix);

    const std::size_t n = matrix.rows();

    Matrix left = matrix;
    Matrix right = identity(n);

    for (std::size_t col = 0; col < n; ++col) {

        // Find the pivot row.
        std::size_t pivotRow = col;

        for (std::size_t row = col + 1; row < n; ++row) {
            if (std::abs(left.at(row, col)) >
                std::abs(left.at(pivotRow, col))) {
                pivotRow = row;
            }
        }

        if (std::abs(left.at(pivotRow, col)) < EPSILON) {
            throw std::runtime_error(
                "Cannot invert matrix: matrix is singular."
            );
        }

        // Swap rows in both matrices.
        if (pivotRow != col) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(
                    left.at(col, j),
                    left.at(pivotRow, j)
                );

                std::swap(
                    right.at(col, j),
                    right.at(pivotRow, j)
                );
            }
        }

        // Normalize pivot row.
        const double pivot = left.at(col, col);

        for (std::size_t j = 0; j < n; ++j) {
            left.at(col, j) /= pivot;
            right.at(col, j) /= pivot;
        }

        // Eliminate all other entries in this column.
        for (std::size_t row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }

            const double factor = left.at(row, col);

            for (std::size_t j = 0; j < n; ++j) {
                left.at(row, j) -= factor * left.at(col, j);
                right.at(row, j) -= factor * right.at(col, j);
            }
        }
    }

    return right;
}

} // namespace core
} // namespace ml
