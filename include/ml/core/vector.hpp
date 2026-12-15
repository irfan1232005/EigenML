
#ifndef ML_CORE_VECTOR_HPP
#define ML_CORE_VECTOR_HPP

#include <cstddef>
#include <initializer_list>
#include <vector>
#include <iosfwd>

namespace ml {
namespace core {

class Vector {
private:
    std::vector<double> values;

public:
    // Constructors
    Vector();

    explicit Vector(std::size_t size, double initialValue = 0.0);

    Vector(std::initializer_list<double> values);

    explicit Vector(const std::vector<double>& values);

    // Basic information
    std::size_t size() const;

    bool empty() const;

    // Element access
    double& at(std::size_t index);

    const double& at(std::size_t index) const;

    // Vector arithmetic
    Vector operator+(const Vector& other) const;

    Vector operator-(const Vector& other) const;

    Vector operator*(double scalar) const;

    Vector& operator+=(const Vector& other);

    Vector& operator-=(const Vector& other);

    Vector& operator*=(double scalar);

    // Mathematical operations
    double dot(const Vector& other) const;

    double squaredNorm() const;

    double norm() const;

    // Display
    void print() const;

    // Scalar multiplication from the left
    friend Vector operator*(double scalar, const Vector& vector);

    // Stream output
    friend std::ostream& operator<<(
        std::ostream& output,
        const Vector& vector
    );
};

} // namespace core
} // namespace ml

#endif
