
#include "ml/core/linalg.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ml::core;

bool approxEqual(double a, double b, double tolerance = 1e-9) {
    return std::abs(a - b) < tolerance;
}

void testIdentity() {
    Matrix I = identity(3);

    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            double expected = (i == j) ? 1.0 : 0.0;
            if (!approxEqual(I.at(i, j), expected)) {
                throw std::runtime_error("Identity test failed.");
            }
        }
    }
}

void testDiagonal() {
    Vector values{2.0, 3.0, 4.0};
    Matrix D = diagonal(values);

    if (!approxEqual(D.at(0, 0), 2.0) ||
        !approxEqual(D.at(1, 1), 3.0) ||
        !approxEqual(D.at(2, 2), 4.0) ||
        !approxEqual(D.at(0, 1), 0.0)) {
        throw std::runtime_error("Diagonal test failed.");
    }
}

void testDeterminant() {
    Matrix A{
        {4.0, 7.0},
        {2.0, 6.0}
    };

    if (!approxEqual(determinant(A), 10.0)) {
        throw std::runtime_error("Determinant test failed.");
    }

    Matrix B{
        {1.0, 2.0, 3.0},
        {0.0, 1.0, 4.0},
        {5.0, 6.0, 0.0}
    };

    if (!approxEqual(determinant(B), 1.0)) {
        throw std::runtime_error("3x3 determinant test failed.");
    }
}

void testSolve() {
    Matrix A{
        {3.0, 2.0, -1.0},
        {2.0, -2.0, 4.0},
        {-1.0, 0.5, -1.0}
    };

    Vector b{1.0, -2.0, 0.0};

    Vector x = solve(A, b);

    if (!approxEqual(x.at(0), 1.0) ||
        !approxEqual(x.at(1), -2.0) ||
        !approxEqual(x.at(2), -2.0)) {
        throw std::runtime_error("Linear system solve test failed.");
    }
}

void testInverse() {
    Matrix A{
        {4.0, 7.0},
        {2.0, 6.0}
    };

    Matrix A_inv = inverse(A);

    Matrix result = A * A_inv;
    Matrix I = identity(2);

    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            if (!approxEqual(result.at(i, j), I.at(i, j))) {
                throw std::runtime_error("Matrix inverse test failed.");
            }
        }
    }
}

void testSingularMatrix() {
    Matrix A{
        {1.0, 2.0},
        {2.0, 4.0}
    };

    bool threw = false;

    try {
        inverse(A);
    } catch (const std::runtime_error&) {
        threw = true;
    }

    if (!threw) {
        throw std::runtime_error("Singular matrix test failed.");
    }
}

int main() {
    testIdentity();
    testDiagonal();
    testDeterminant();
    testSolve();
    testInverse();
    testSingularMatrix();

    std::cout << "All Linear Algebra tests passed successfully!\n";

    return 0;
}

