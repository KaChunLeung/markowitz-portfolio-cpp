#include "LinearAlgebra.h"

#include <cmath>
#include <stdexcept>

namespace cf {

// ---------------------------------------------------------------- Vector ----

Vector::Vector(std::size_t n, double value) : data_(n, value) {}

Vector::Vector(const std::vector<double>& data) : data_(data) {}

Vector Vector::operator+(const Vector& rhs) const {
    if (size() != rhs.size())
        throw std::invalid_argument("Vector::operator+ : size mismatch");
    Vector out(size());
    for (std::size_t i = 0; i < size(); ++i)
        out[i] = data_[i] + rhs[i];
    return out;
}

Vector Vector::operator-(const Vector& rhs) const {
    if (size() != rhs.size())
        throw std::invalid_argument("Vector::operator- : size mismatch");
    Vector out(size());
    for (std::size_t i = 0; i < size(); ++i)
        out[i] = data_[i] - rhs[i];
    return out;
}

Vector Vector::operator*(double scalar) const {
    Vector out(size());
    for (std::size_t i = 0; i < size(); ++i)
        out[i] = data_[i] * scalar;
    return out;
}

void Vector::axpy(double scalar, const Vector& other) {
    if (size() != other.size())
        throw std::invalid_argument("Vector::axpy : size mismatch");
    for (std::size_t i = 0; i < size(); ++i)
        data_[i] += scalar * other[i];
}

double Vector::dot(const Vector& rhs) const {
    if (size() != rhs.size())
        throw std::invalid_argument("Vector::dot : size mismatch");
    double s = 0.0;
    for (std::size_t i = 0; i < size(); ++i)
        s += data_[i] * rhs[i];
    return s;
}

double Vector::norm() const { return std::sqrt(squaredNorm()); }

double Vector::sum() const {
    double s = 0.0;
    for (double v : data_) s += v;
    return s;
}

double Vector::sumAbs() const {
    double s = 0.0;
    for (double v : data_) s += std::fabs(v);
    return s;
}

Vector operator*(double scalar, const Vector& v) { return v * scalar; }

// ---------------------------------------------------------------- Matrix ----

Matrix::Matrix(std::size_t rows, std::size_t cols, double value)
    : rows_(rows), cols_(cols), data_(rows * cols, value) {}

Vector Matrix::operator*(const Vector& x) const {
    if (x.size() != cols_)
        throw std::invalid_argument("Matrix::operator* : dimension mismatch");
    Vector y(rows_, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        double s = 0.0;
        const std::size_t base = i * cols_;
        for (std::size_t j = 0; j < cols_; ++j)
            s += data_[base + j] * x[j];
        y[i] = s;
    }
    return y;
}

bool Matrix::isSymmetric(double tol) const {
    if (rows_ != cols_) return false;
    for (std::size_t i = 0; i < rows_; ++i)
        for (std::size_t j = i + 1; j < cols_; ++j)
            if (std::fabs((*this)(i, j) - (*this)(j, i)) > tol)
                return false;
    return true;
}

} // namespace cf
