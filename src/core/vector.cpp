
#include "ml/core/vector.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace ml {
namespace core {

// --------------------------------------------------
// Constructors
// --------------------------------------------------

Vector::Vector()
    : values() {}

Vector::Vector(std::size_t size, double initialValue)
    : values(size, initialValue) {}

Vector::Vector(std::initializer_list<double> values)
    : values(values) {}

Vector::Vector(const std::vector<double>& values)
    : values(values) {}

// --------------------------------------------------
// Basic information
// --------------------------------------------------

std::size_t Vector::size() const {
    return values.size();
}

bool Vector::empty() const {
    return values.empty();
}

// --------------------------------------------------
// Element access
// --------------------------------------------------

double& Vector::at(std::size_t index) {
    return values.at(index);
}

const double& Vector::at(std::size_t index) const {
    return values.at(index);
}

// --------------------------------------------------
// Vector addition
// --------------------------------------------------

Vector Vector::operator+(const Vector& other) const {

    if (size() != other.size()) {
        throw std::invalid_argument(
            "Vector addition requires equal dimensions."
        );
    }

    Vector result(size());

    for (std::size_t i = 0; i < size(); ++i) {
        result.at(i) = at(i) + other.at(i);
    }

    return result;
}

// --------------------------------------------------
// Vector subtraction
// --------------------------------------------------

Vector Vector::operator-(const Vector& other) const {

    if (size() != other.size()) {
        throw std::invalid_argument(
            "Vector subtraction requires equal dimensions."
        );
    }

    Vector result(size());

    for (std::size_t i = 0; i < size(); ++i) {
        result.at(i) = at(i) - other.at(i);
    }

    return result;
}

// --------------------------------------------------
// Scalar multiplication
// --------------------------------------------------

Vector Vector::operator*(double scalar) const {

    Vector result(size());

    for (std::size_t i = 0; i < size(); ++i) {
        result.at(i) = at(i) * scalar;
    }

    return result;
}

// --------------------------------------------------
// Compound addition
// --------------------------------------------------

Vector& Vector::operator+=(const Vector& other) {

    if (size() != other.size()) {
        throw std::invalid_argument(
            "Vector addition requires equal dimensions."
        );
    }

    for (std::size_t i = 0; i < size(); ++i) {
        at(i) += other.at(i);
    }

    return *this;
}

// --------------------------------------------------
// Compound subtraction
// --------------------------------------------------

Vector& Vector::operator-=(const Vector& other) {

    if (size() != other.size()) {
        throw std::invalid_argument(
            "Vector subtraction requires equal dimensions."
        );
    }

    for (std::size_t i = 0; i < size(); ++i) {
        at(i) -= other.at(i);
    }

    return *this;
}

// --------------------------------------------------
// Compound scalar multiplication
// --------------------------------------------------

Vector& Vector::operator*=(double scalar) {

    for (std::size_t i = 0; i < size(); ++i) {
        at(i) *= scalar;
    }

    return *this;
}

// --------------------------------------------------
// Dot product
// --------------------------------------------------

double Vector::dot(const Vector& other) const {

    if (size() != other.size()) {
        throw std::invalid_argument(
            "Dot product requires equal dimensions."
        );
    }

    double result = 0.0;

    for (std::size_t i = 0; i < size(); ++i) {
        result += at(i) * other.at(i);
    }

    return result;
}

// --------------------------------------------------
// Squared Euclidean norm
// --------------------------------------------------

double Vector::squaredNorm() const {
    return dot(*this);
}

// --------------------------------------------------
// Euclidean norm
// --------------------------------------------------

double Vector::norm() const {
    return std::sqrt(squaredNorm());
}

// --------------------------------------------------
// Print vector
// --------------------------------------------------

void Vector::print() const {
    std::cout << *this << '\n';
}

// --------------------------------------------------
// Scalar multiplication from the left
// --------------------------------------------------

Vector operator*(double scalar, const Vector& vector) {
    return vector * scalar;
}

// --------------------------------------------------
// Stream output
// --------------------------------------------------

std::ostream& operator<<(
    std::ostream& output,
    const Vector& vector
) {
    output << "[";

    for (std::size_t i = 0; i < vector.size(); ++i) {

        output << vector.at(i);

        if (i + 1 < vector.size()) {
            output << ", ";
        }
    }

    output << "]";

    return output;
}

} // namespace core
} // namespace ml
