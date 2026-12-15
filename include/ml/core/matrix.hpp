
#ifndef ML_CORE_MATRIX_HPP
#define ML_CORE_MATRIX_HPP

#include "ml/core/vector.hpp"

#include <cstddef>
#include <initializer_list>
#include <vector>
#include <iosfwd>

namespace ml {
namespace core {

class Matrix {
private:
    std::size_t rowCount;
    std::size_t columnCount;

    // Row-major storage
    std::vector<double> values;

public:
    // Constructors
    Matrix();

    Matrix(
        std::size_t rows,
        std::size_t columns,
        double initialValue = 0.0
    );

    Matrix(
        std::initializer_list<std::initializer_list<double>> data
    );

    // Shape information
    std::size_t rows() const;
    std::size_t columns() const;
    bool empty() const;

    // Element access
    double& at(std::size_t row, std::size_t column);
    const double& at(
        std::size_t row,
        std::size_t column
    ) const;

    // Matrix arithmetic
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(double scalar) const;

    // Matrix multiplication
    Matrix operator*(const Matrix& other) const;

    // Matrix-vector multiplication
    Vector operator*(const Vector& vector) const;

    // Compound operations
    Matrix& operator+=(const Matrix& other);
    Matrix& operator-=(const Matrix& other);
    Matrix& operator*=(double scalar);

    // Transpose
    Matrix transpose() const;

    // Display
    void print() const;

    friend Matrix operator*(
        double scalar,
        const Matrix& matrix
    );

    friend std::ostream& operator<<(
        std::ostream& output,
        const Matrix& matrix
    );
};

} // namespace core
} // namespace ml

#endif
