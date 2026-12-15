
#include "ml/core/vector.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

using ml::core::Vector;

bool approximatelyEqual(
    double a,
    double b,
    double tolerance = 1e-9
) {
    return std::abs(a - b) < tolerance;
}

int main() {

    // Test 1: Construction
    Vector a{1.0, 2.0, 3.0};
    Vector b{4.0, 5.0, 6.0};

    assert(a.size() == 3);
    assert(!a.empty());

    // Test 2: Addition
    Vector sum = a + b;

    assert(sum.at(0) == 5.0);
    assert(sum.at(1) == 7.0);
    assert(sum.at(2) == 9.0);

    // Test 3: Subtraction
    Vector difference = b - a;

    assert(difference.at(0) == 3.0);
    assert(difference.at(1) == 3.0);
    assert(difference.at(2) == 3.0);

    // Test 4: Scalar multiplication
    Vector scaled = a * 2.0;

    assert(scaled.at(0) == 2.0);
    assert(scaled.at(1) == 4.0);
    assert(scaled.at(2) == 6.0);

    // Test 5: Dot product
    double dotProduct = a.dot(b);

    assert(dotProduct == 32.0);

    // Test 6: Squared norm
    assert(a.squaredNorm() == 14.0);

    // Test 7: Euclidean norm
    assert(approximatelyEqual(a.norm(), std::sqrt(14.0)));

    // Test 8: Compound operations
    Vector c{1.0, 1.0, 1.0};

    c += a;

    assert(c.at(0) == 2.0);
    assert(c.at(1) == 3.0);
    assert(c.at(2) == 4.0);

    c -= a;

    assert(c.at(0) == 1.0);
    assert(c.at(1) == 1.0);
    assert(c.at(2) == 1.0);

    c *= 3.0;

    assert(c.at(0) == 3.0);
    assert(c.at(1) == 3.0);
    assert(c.at(2) == 3.0);

    // Test 9: Dimension mismatch
    bool exceptionCaught = false;

    try {
        Vector invalid{1.0, 2.0};
        Vector result = a + invalid;
        (void)result;
    } catch (const std::invalid_argument&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    // Test 10: Bounds checking
    exceptionCaught = false;

    try {
        a.at(10);
    } catch (const std::out_of_range&) {
        exceptionCaught = true;
    }

    assert(exceptionCaught);

    std::cout << "All Vector tests passed successfully!\n";

    return 0;
}

