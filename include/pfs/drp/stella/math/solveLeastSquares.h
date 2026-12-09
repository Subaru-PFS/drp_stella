#ifndef PFS_DRP_STELLA_MATH_SOLVELEASTSQUARES_H
#define PFS_DRP_STELLA_MATH_SOLVELEASTSQUARES_H

#include <cstddef>

#include "ndarray.h"
#include "ndarray/eigen_fwd.h"

namespace pfs {
namespace drp {
namespace stella {
namespace math {


/// Solve a matrix equation
///
/// Generates the normal equations and solves them using
/// lsst::afw::math::LeastSquares::fromNormalEquations .
///
/// For more information and description of terminology used (e.g., "design
/// matrix", "normal equations") see the doxygen of
/// lsst::afw::math::LeastSquares.
///
/// @param design : Design matrix of the equation
/// @param meas : Measurements
/// @param err : Measurement errors
/// @param forced : Whether to force a parameter to the provided value
/// @param params : Values of parameters to be forced (only those parameters fo
///     which forced is true are used)
/// @return equation solution
ndarray::Array<double, 1, 1> solveLeastSquaresDesign(
    ndarray::Array<double, 2, 1> const& design,
    ndarray::Array<double, 1, 1> const& meas,
    ndarray::Array<double, 1, 1> const& err=ndarray::Array<double, 1, 1>(),
    double threshold = 1.0e-6,
    ndarray::Array<bool, 1, 1> const& forced=ndarray::Array<bool, 1, 1>(),
    ndarray::Array<double, 1, 1> const& params=ndarray::Array<double, 1, 1>()
);


/// Solve the normal equations
///
/// Solves using lsst::afw::math::LeastSquares::fromNormalEquations, with an
/// eigenvalue threshold relative to the sum of the eigenvalues.
///
/// Forced parameters are removed from the problem: their contribution is
/// subtracted from the right-hand side, and the remaining parameters are
/// solved for.
///
/// @param fisher : Fisher matrix (design^T design, normalized by the errors)
/// @param rhs : Right-hand side of the normal equations (design^T meas,
///     normalized by the errors)
/// @param threshold : Eigenvalue threshold, relative to the sum of the
///     eigenvalues
/// @param forced : Whether to force a parameter to the provided value
/// @param params : Values of parameters to be forced (only those parameters
///     for which forced is true are used)
/// @return equation solution
ndarray::Array<double, 1, 1> solveNormalEquations(
    ndarray::Array<double, 2, 2> const& fisher,
    ndarray::Array<double, 1, 1> const& rhs,
    double threshold = 1.0e-6,
    ndarray::Array<bool, 1, 1> const& forced=ndarray::Array<bool, 1, 1>(),
    ndarray::Array<double, 1, 1> const& params=ndarray::Array<double, 1, 1>()
);


/// Accumulate and solve the normal equations for a least-squares fit
///
/// This avoids holding the entire design matrix in memory, which can be
/// prohibitive when there are many measurements. Rows of the design matrix
/// are buffered in blocks, which are added to the normal equations using
/// efficient matrix operations.
class NormalEquationsAccumulator {
  public:
    /// Ctor
    ///
    /// @param numParams : Number of parameters (columns of the design matrix)
    /// @param blockSize : Number of rows of the design matrix to buffer
    explicit NormalEquationsAccumulator(std::size_t numParams, std::size_t blockSize=1024);

    NormalEquationsAccumulator(NormalEquationsAccumulator const&) = delete;
    NormalEquationsAccumulator(NormalEquationsAccumulator &&) = default;
    NormalEquationsAccumulator & operator=(NormalEquationsAccumulator const&) = delete;
    NormalEquationsAccumulator & operator=(NormalEquationsAccumulator &&) = default;
    ~NormalEquationsAccumulator() = default;

    /// Add a measurement
    ///
    /// @param terms : Row of the design matrix for this measurement
    /// @param meas : Measured value
    /// @param err : Measurement error
    void add(ndarray::Array<double const, 1, 1> const& terms, double meas, double err);

    /// Return the number of parameters
    std::size_t getNumParameters() const { return _numParams; }

    /// Return the number of measurements added
    std::size_t getNumMeasurements() const { return _numMeas; }

    /// Solve the normal equations
    ///
    /// See solveNormalEquations for details of the parameters.
    ndarray::Array<double, 1, 1> solve(
        double threshold = 1.0e-6,
        ndarray::Array<bool, 1, 1> const& forced=ndarray::Array<bool, 1, 1>(),
        ndarray::Array<double, 1, 1> const& params=ndarray::Array<double, 1, 1>()
    );

  private:
    /// Add the buffered rows to the normal equations
    void _flush();

    std::size_t _numParams;  ///< Number of parameters
    std::size_t _blockSize;  ///< Number of rows to buffer
    std::size_t _numBuffered;  ///< Number of rows currently buffered
    std::size_t _numMeas;  ///< Number of measurements added
    ndarray::Array<double, 2, 2> _design;  ///< Buffered design matrix rows, normalized by errors
    ndarray::Array<double, 1, 1> _meas;  ///< Buffered measurements, normalized by errors
    ndarray::Array<double, 2, 2> _fisher;  ///< Fisher matrix (only lower triangle is accumulated)
    ndarray::Array<double, 1, 1> _rhs;  ///< Right-hand side
};


}}}}  // namespace pfs::drp::stella::math

#endif  // include guard
