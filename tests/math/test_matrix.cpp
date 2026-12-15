
#include "ml/core/matrix.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

using ml::core::Matrix;
using ml::core::Vector;

bool approximatelyEqual(
    double a,
    double b,
    double tolerance = 1e-9
) {
    return std::abs(a - b) < tolerance;
}

int main() {

    Matrix A{
        {1.0, 2.0},
        {3.0, 4.0}
    };

    Matrix B{
        {5.0, 6.0},
        {7.0, 8.0}
    };

    // Test 1: Shape
    assert(A.rows() == 2);
    assert(A.columns() == 2);

    // Test 2: Addition
    Matrix sum = A + B;

    assert(sum.at(0, 0) == 6.0);
    assert(sum.at(0, 1) == 8.0);
    assert(sum.at(1, 0) == 10.0);
    assert(sum.at(1, 1) == 12.0);

    // Test 3: Subtraction
    Matrix difference = B - A;

    assert(difference.at(0, 0) == 4.0);
    assert(difference.at(1, 1) == 4.0);

    // Test 4: Scalar multiplication
    Matrix scaled = A * 2.0;

    assert(scaled.at(0, 0) == 2.0);
    assert(scaled.at(1, 1) == 8.0);

    // Test 5: Matrix multiplication
    Matrix product = A * B;

    assert(product.at(0, 0) == 19.0);
    assert(product.at(0, 1) == 22.0);
    assert(product.at(1, 0) == 43.0);
    assert(product.at(1, 1) == 50.0);

    // Test 6: Transpose
    Matrix T = A.transpose();

    assert(T.at(0, 0) == 1.0);
    assert(T.at(0, 1) == 3.0);
    assert(T.at(1, 0) == 2.0);
    assert(T.at(1, 1) == 4.0);

    // Test 7: Matrix-vector multiplication
    Matrix C{
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0}
    };

    Vector x{1.0, 2.0, 3.0};

    Vector result = C * x;

    assert(result.at(0) == 14.0);
    assert(result.at(1) == 32.0);

    // Test 8: Non-square matrix multiplication
    Matrix D{
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0}
    };

    Matrix E{
        {7.0, 8.0},
        {9.0, 10.0},
        {11.0, 12.0}
    };

    Matrix DE = D * E;

    assert(DE.rows() == 2);
    assert(DE.columns() == 2);

    assert(DE.at(0, 0) == 58.0);
    assert(DE.at(0, 1) == 64.0);
    assert(DE.at(1, 0) == 139.0);
    assert(DE.at(1, 1) == 154.0);

    // Test 9: Dimension mismatch
    bool exceptionCaught = false;

    try {
        Matrix invalid{
            {1.0, 2.0, 3.0}
        };

        Matrix invalidProduct = A * invalid;
        (void)invalidProduct;

    } catch (const std::invalid_argument&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    // Test 10: Bounds checking
    exceptionCaught = false;

    try {
        A.at(5, 5);

    } catch (const std::out_of_range&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    // Test 11: Ragged matrix rejection
    exceptionCaught = false;

    try {
        Matrix invalid{
            {1.0, 2.0},
            {3.0}
        };

        (void)invalid;

    } catch (const std::invalid_argument&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    std::cout << "All Matrix tests passed successfully!\n";

    return 0;
}
