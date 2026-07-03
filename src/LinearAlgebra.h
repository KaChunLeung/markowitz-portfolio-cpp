#ifndef LINEAR_ALGEBRA_H
#define LINEAR_ALGEBRA_H

#include <vector>
#include <cstddef>

// ============================================================================
//  LinearAlgebra.h
//
//  Lightweight dense linear-algebra primitives used throughout the portfolio
//  solver: a Vector and a (row-major) Matrix.  They expose only the handful of
//  operations the Markowitz / conjugate-gradient pipeline needs
//  (dot products, axpy, matrix-vector products, ...), implemented from scratch
//  so the project has no external numerical dependency.
// ============================================================================

namespace cf {

// ----------------------------------------------------------------------------
//  Vector : a dense column vector of doubles.
// ----------------------------------------------------------------------------
class Vector {
public:
    Vector() = default;
    explicit Vector(std::size_t n, double value = 0.0);
    explicit Vector(const std::vector<double>& data);

    std::size_t size() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    double&       operator[](std::size_t i)       { return data_[i]; }
    const double& operator[](std::size_t i) const { return data_[i]; }

    // Element-wise arithmetic.
    Vector operator+(const Vector& rhs) const;
    Vector operator-(const Vector& rhs) const;
    Vector operator*(double scalar) const;        // scalar scaling

    // In-place fused update  this <- this + scalar * other   (the CG work-horse).
    void axpy(double scalar, const Vector& other);

    double dot(const Vector& rhs) const;          // inner product
    double squaredNorm() const { return dot(*this); }
    double norm() const;                          // Euclidean (l2) norm
    double sum() const;                           // sum of entries
    double sumAbs() const;                        // l1 norm (gross leverage)

    const std::vector<double>& raw() const { return data_; }

private:
    std::vector<double> data_;
};

// scalar * Vector
Vector operator*(double scalar, const Vector& v);

// ----------------------------------------------------------------------------
//  Matrix : a dense, row-major matrix of doubles.
// ----------------------------------------------------------------------------
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols, double value = 0.0);

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }

    double&       operator()(std::size_t i, std::size_t j)       { return data_[i * cols_ + j]; }
    const double& operator()(std::size_t i, std::size_t j) const { return data_[i * cols_ + j]; }

    // Matrix-vector product  y = A * x.
    Vector operator*(const Vector& x) const;

    bool isSymmetric(double tol = 1e-12) const;

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;
};

} // namespace cf

#endif // LINEAR_ALGEBRA_H
