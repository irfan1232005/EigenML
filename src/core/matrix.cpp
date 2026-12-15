
#include "ml/core/matrix.hpp"

#include <iostream>
#include <stdexcept>

namespace ml {
namespace core {

// --------------------------------------------------
// Constructors
// --------------------------------------------------

Matrix::Matrix()
    : rowCount(0), columnCount(0), values() {}

Matrix::Matrix(
    std::size_t rows,
    std::size_t columns,
    double initialValue
)
    : rowCount(rows),
      columnCount(columns),
      values(rows * columns, initialValue) {}

Matrix::Matrix(
    std::initializer_list<std::initializer_list<double>> data
)
    : rowCount(data.size()),
      columnCount(data.size() == 0 ? 0 : data.begin()->size()) {

    for (const auto& row : data) {
        if (row.size() != columnCount) {
            throw std::invalid_argument(
                "All matrix rows must have equal length."
            );
        }

        values.insert(
            values.end(),
            row.begin(),
            row.end()
        );
    }
}

// --------------------------------------------------
// Shape information
// --------------------------------------------------

std::size_t Matrix::rows() const {
    return rowCount;
}

std::size_t Matrix::columns() const {
    return columnCount;
}

bool Matrix::empty() const {
    return rowCount == 0 || columnCount == 0;
}

// --------------------------------------------------
// Element access
// --------------------------------------------------

double& Matrix::at(
    std::size_t row,
    std::size_t column
) {
    if (row >= rowCount || column >= columnCount) {
        throw std::out_of_range(
            "Matrix index out of range."
        );
    }

    return values[row * columnCount + column];
}

const double& Matrix::at(
    std::size_t row,
    std::size_t column
) const {
    if (row >= rowCount || column >= columnCount) {
        throw std::out_of_range(
            "Matrix index out of range."
        );
    }

    return values[row * columnCount + column];
}

// --------------------------------------------------
// Matrix addition
// --------------------------------------------------

Matrix Matrix::operator+(const Matrix& other) const {

    if (rows() != other.rows() ||
        columns() != other.columns()) {

        throw std::invalid_argument(
            "Matrix addition requires equal dimensions."
        );
    }

    Matrix result(rows(), columns());

    for (std::size_t i = 0; i < values.size(); ++i) {
        result.values[i] = values[i] + other.values[i];
    }

    return result;
}

// --------------------------------------------------
// Matrix subtraction
// --------------------------------------------------

Matrix Matrix::operator-(const Matrix& other) const {

    if (rows() != other.rows() ||
        columns() != other.columns()) {

        throw std::invalid_argument(
            "Matrix subtraction requires equal dimensions."
        );
    }

    Matrix result(rows(), columns());

    for (std::size_t i = 0; i < values.size(); ++i) {
        result.values[i] = values[i] - other.values[i];
    }

    return result;
}

// --------------------------------------------------
// Scalar multiplication
// --------------------------------------------------

Matrix Matrix::operator*(double scalar) const {

    Matrix result(rows(), columns());

    for (std::size_t i = 0; i < values.size(); ++i) {
        result.values[i] = values[i] * scalar;
    }

    return result;
}

// --------------------------------------------------
// Matrix multiplication
// --------------------------------------------------

Matrix Matrix::operator*(const Matrix& other) const {

    if (columns() != other.rows()) {
        throw std::invalid_argument(
            "Matrix multiplication dimension mismatch."
        );
    }

    Matrix result(rows(), other.columns());

    for (std::size_t i = 0; i < rows(); ++i) {

        for (std::size_t j = 0; j < other.columns(); ++j) {

            double sum = 0.0;

            for (std::size_t k = 0; k < columns(); ++k) {

                sum += at(i, k) * other.at(k, j);
            }

            result.at(i, j) = sum;
        }
    }

    return result;
}

// --------------------------------------------------
// Matrix-vector multiplication
// --------------------------------------------------

Vector Matrix::operator*(const Vector& vector) const {

    if (columns() != vector.size()) {
        throw std::invalid_argument(
            "Matrix-vector multiplication dimension mismatch."
        );
    }

    Vector result(rows(), 0.0);

    for (std::size_t i = 0; i < rows(); ++i) {

        double sum = 0.0;

        for (std::size_t j = 0; j < columns(); ++j) {

            sum += at(i, j) * vector.at(j);
        }

        result.at(i) = sum;
    }

    return result;
}

// --------------------------------------------------
// Compound addition
// --------------------------------------------------

Matrix& Matrix::operator+=(const Matrix& other) {

    if (rows() != other.rows() ||
        columns() != other.columns()) {

        throw std::invalid_argument(
            "Matrix addition requires equal dimensions."
        );
    }

    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] += other.values[i];
    }

    return *this;
}

// --------------------------------------------------
// Compound subtraction
// --------------------------------------------------

Matrix& Matrix::operator-=(const Matrix& other) {

    if (rows() != other.rows() ||
        columns() != other.columns()) {

        throw std::invalid_argument(
            "Matrix subtraction requires equal dimensions."
        );
    }

    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] -= other.values[i];
    }

    return *this;
}

// --------------------------------------------------
// Compound scalar multiplication
// --------------------------------------------------

Matrix& Matrix::operator*=(double scalar) {

    for (double& value : values) {
        value *= scalar;
    }

    return *this;
}

// --------------------------------------------------
// Transpose
// --------------------------------------------------

Matrix Matrix::transpose() const {

    Matrix result(columns(), rows());

    for (std::size_t i = 0; i < rows(); ++i) {

        for (std::size_t j = 0; j < columns(); ++j) {

            result.at(j, i) = at(i, j);
        }
    }

    return result;
}

// --------------------------------------------------
// Print
// --------------------------------------------------

void Matrix::print() const {
    std::cout << *this << '\n';
}

// --------------------------------------------------
// Scalar multiplication from the left
// --------------------------------------------------

Matrix operator*(double scalar, const Matrix& matrix) {
    return matrix * scalar;
}

// --------------------------------------------------
// Stream output
// --------------------------------------------------

std::ostream& operator<<(
    std::ostream& output,
    const Matrix& matrix
) {
    for (std::size_t i = 0; i < matrix.rows(); ++i) {

        output << "[";

        for (std::size_t j = 0; j < matrix.columns(); ++j) {

            output << matrix.at(i, j);

            if (j + 1 < matrix.columns()) {
                output << ", ";
            }
        }

        output << "]";

        if (i + 1 < matrix.rows()) {
            output << '\n';
        }
    }

    return output;
}

} // namespace core
} // namespace ml
