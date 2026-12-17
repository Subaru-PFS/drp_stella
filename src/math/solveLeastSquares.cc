#include <algorithm>
#include <vector>

#include "ndarray.h"
#include "ndarray/eigen.h"

#include "lsst/log/Log.h"
#include "lsst/pex/exceptions.h"
#include "lsst/afw/math/LeastSquares.h"

#include "pfs/drp/stella/math/solveLeastSquares.h"
#include "pfs/drp/stella/utils/checkSize.h"
#include "pfs/drp/stella/utils/math.h"

namespace pfs {
namespace drp {
namespace stella {
namespace math {

namespace {

LOG_LOGGER _log = LOG_GET("pfs.drp.stella.math.solveLeastSquares");


/// Solve the normal equations, with no forced parameters
///
/// Eigenvalues below ``threshold`` times the sum of the eigenvalues are
/// truncated (the corresponding modes are set to zero), with a warning, since
/// this silently changes the model being fit.
ndarray::Array<double, 1, 1> solveUnforced(
    ndarray::Array<double, 2, 2> const& fisher,
    ndarray::Array<double, 1, 1> const& rhs,
    double threshold
) {
    if (asEigenMatrix(fisher).isZero(0.0)) {
        ndarray::Array<double, 1, 1> solution = ndarray::allocate(rhs.size());
        solution.deep() = 0.0;
        return solution;
    }

    auto lsq = lsst::afw::math::LeastSquares::fromNormalEquations(fisher, rhs);
    auto const diag = lsq.getDiagnostic(lsst::afw::math::LeastSquares::NORMAL_EIGENSYSTEM);
    double const sum = asEigenArray(diag).sum();
    double const cutoff = threshold*sum;
    lsq.setThreshold(cutoff/diag[0]);
    auto solution = ndarray::copy(lsq.getSolution());  // solution is owned by lsq
    std::size_t const numParams = diag.size();
    double const smallest = diag[numParams - 1];  // eigenvalues are sorted in decreasing order
    if (static_cast<std::size_t>(lsq.getRank()) < numParams) {
        LOGL_WARN(_log, "Least-squares solution truncated to rank %d of %ld parameters: "
                  "smallest eigenvalue is %g of the cutoff", lsq.getRank(), numParams, smallest/cutoff);
    } else {
        LOGL_DEBUG(_log, "Least-squares solution has full rank (%ld parameters): "
                   "smallest eigenvalue is %g times the cutoff", numParams, smallest/cutoff);
    }
    return solution;
}


/// Expand a solution for the free parameters to include the forced parameters
ndarray::Array<double, 1, 1> expandForced(
    ndarray::Array<double, 1, 1> const& solution,
    ndarray::Array<bool, 1, 1> const& forced,
    ndarray::Array<double, 1, 1> const& params
) {
    ndarray::Array<double, 1, 1> expanded = ndarray::allocate(forced.size());
    for (std::size_t ii = 0, jj = 0; ii < forced.size(); ++ii) {
        if (forced[ii]) {
            expanded[ii] = params.isEmpty() ? 0.0 : params[ii];
        } else {
            expanded[ii] = solution[jj];
            ++jj;
        }
    }
    return expanded;
}

}  // anonymous namespace


ndarray::Array<double, 1, 1> solveLeastSquaresDesign(
    ndarray::Array<double, 2, 1> const& design,
    ndarray::Array<double, 1, 1> const& meas,
    ndarray::Array<double, 1, 1> const& err,
    double threshold,
    ndarray::Array<bool, 1, 1> const& forced,
    ndarray::Array<double, 1, 1> const& params
) {
    std::size_t const numValues = design.getShape()[0];
    std::size_t numParams = design.getShape()[1];
    utils::checkSize(meas.size(), numValues, "meas vs design");
    if (!err.isEmpty()) {
        utils::checkSize(err.size(), numValues, "err vs design");
    }

    // Deal with any forced parameters
    ndarray::Array<double, 2, 1> modifiedDesign;
    ndarray::Array<double, 1, 1> modifiedMeas;
    std::size_t numForced = 0;
    if (!forced.isEmpty()) {
        utils::checkSize(forced.size(), numParams, "forced vs design");
        numForced = std::count(forced.begin(), forced.end(), true);
        if (!params.isEmpty()) {
            utils::checkSize(params.size(), numParams, "params vs design");
        }

        modifiedDesign = ndarray::allocate(numValues, numParams - numForced);
        modifiedMeas = ndarray::copy(meas);
        for (std::size_t ii = 0, jj = 0; ii < numParams; ++ii) {
            if (forced[ii]) {
                // Remove the contribution of the forced parameter from the measurements.
                double value = params.isEmpty() ? 0.0 : params[ii];
                asEigenArray(modifiedMeas) -= value*asEigenArray(design[ndarray::view()(ii)]);
            } else {
                // Copy the design matrix for the non-forced parameters.
                asEigenArray(modifiedDesign[ndarray::view()(jj)]) = asEigenArray(design[ndarray::view()(ii)]);
                ++jj;
            }
        }
        numParams -= numForced;
    } else {
        modifiedDesign = design;
        modifiedMeas = meas;
    }

    ndarray::Array<double, 2, 1> designNorm;
    ndarray::Array<double, 1, 1> measNorm;
    if (err.isEmpty()) {
        // No normalisation required
        designNorm = modifiedDesign;
        measNorm = modifiedMeas;
    } else {
        auto const invErr = 1.0/asEigenArray(err);
        designNorm = ndarray::allocate(modifiedDesign.getShape());
        measNorm = ndarray::allocate(modifiedMeas.getShape());
        for (std::size_t ii = 0; ii < numParams; ++ii) {
            asEigenArray(designNorm[ndarray::view()(ii)]) = asEigenArray(modifiedDesign[ndarray::view()(ii)])*invErr;
        }
        asEigenArray(measNorm) = asEigenArray(modifiedMeas)*invErr;
    }
    auto const dd = asEigenMatrix(designNorm);

    ndarray::Array<double, 2, 2> fisher = ndarray::allocate(numParams, numParams);
    ndarray::Array<double, 1, 1> rhs = ndarray::allocate(numParams);
    asEigenMatrix(fisher) = dd.transpose()*dd;
    asEigenMatrix(rhs) = dd.transpose()*asEigenMatrix(measNorm);

    ndarray::Array<double, 1, 1> const solution = solveUnforced(fisher, rhs, threshold);
    return forced.isEmpty() ? solution : expandForced(solution, forced, params);
}


ndarray::Array<double, 1, 1> solveNormalEquations(
    ndarray::Array<double, 2, 2> const& fisher,
    ndarray::Array<double, 1, 1> const& rhs,
    double threshold,
    ndarray::Array<bool, 1, 1> const& forced,
    ndarray::Array<double, 1, 1> const& params
) {
    std::size_t const numParams = rhs.size();
    utils::checkSize(fisher.getShape()[0], numParams, "fisher rows vs rhs");
    utils::checkSize(fisher.getShape()[1], numParams, "fisher columns vs rhs");
    if (forced.isEmpty()) {
        return solveUnforced(fisher, rhs, threshold);
    }
    utils::checkSize(forced.size(), numParams, "forced vs rhs");
    if (!params.isEmpty()) {
        utils::checkSize(params.size(), numParams, "params vs rhs");
    }

    // Remove the forced parameters: subtract their contribution from the right-hand side, and solve for
    // the remaining (free) parameters.
    std::vector<std::size_t> free;
    free.reserve(numParams);
    for (std::size_t ii = 0; ii < numParams; ++ii) {
        if (!forced[ii]) {
            free.push_back(ii);
        }
    }
    std::size_t const numFree = free.size();
    ndarray::Array<double, 2, 2> freeFisher = ndarray::allocate(numFree, numFree);
    ndarray::Array<double, 1, 1> freeRhs = ndarray::allocate(numFree);
    for (std::size_t ii = 0; ii < numFree; ++ii) {
        double value = rhs[free[ii]];
        for (std::size_t jj = 0; jj < numParams; ++jj) {
            if (forced[jj]) {
                value -= fisher[free[ii]][jj]*(params.isEmpty() ? 0.0 : params[jj]);
            }
        }
        freeRhs[ii] = value;
        for (std::size_t jj = 0; jj < numFree; ++jj) {
            freeFisher[ii][jj] = fisher[free[ii]][free[jj]];
        }
    }
    ndarray::Array<double, 1, 1> const solution = numFree > 0 ? solveUnforced(freeFisher, freeRhs, threshold) :
        ndarray::Array<double, 1, 1>(ndarray::allocate(0));
    return expandForced(solution, forced, params);
}


NormalEquationsAccumulator::NormalEquationsAccumulator(std::size_t numParams, std::size_t blockSize)
  : _numParams(numParams),
    _blockSize(std::max(blockSize, std::size_t(1))),
    _numBuffered(0),
    _numMeas(0),
    _design(ndarray::allocate(_blockSize, numParams)),
    _meas(ndarray::allocate(_blockSize)),
    _fisher(ndarray::allocate(numParams, numParams)),
    _rhs(ndarray::allocate(numParams))
{
    _fisher.deep() = 0.0;
    _rhs.deep() = 0.0;
}


void NormalEquationsAccumulator::add(
    ndarray::Array<double const, 1, 1> const& terms,
    double meas,
    double err
) {
    utils::checkSize(terms.size(), _numParams, "terms");
    double const invErr = 1.0/err;
    auto row = _design[_numBuffered];
    for (std::size_t ii = 0; ii < _numParams; ++ii) {
        row[ii] = terms[ii]*invErr;
    }
    _meas[_numBuffered] = meas*invErr;
    ++_numBuffered;
    ++_numMeas;
    if (_numBuffered == _blockSize) {
        _flush();
    }
}


void NormalEquationsAccumulator::_flush() {
    if (_numBuffered == 0) {
        return;
    }
    auto const design = asEigenMatrix(_design).topRows(_numBuffered);
    auto fisher = asEigenMatrix(_fisher);
    fisher.selfadjointView<Eigen::Lower>().rankUpdate(design.transpose());
    asEigenMatrix(_rhs) += design.transpose()*asEigenMatrix(_meas).head(_numBuffered);
    _numBuffered = 0;
}


ndarray::Array<double, 1, 1> NormalEquationsAccumulator::solve(
    double threshold,
    ndarray::Array<bool, 1, 1> const& forced,
    ndarray::Array<double, 1, 1> const& params
) {
    _flush();
    ndarray::Array<double, 2, 2> fisher = ndarray::allocate(_numParams, _numParams);
    asEigenMatrix(fisher) = asEigenMatrix(_fisher).selfadjointView<Eigen::Lower>();
    return solveNormalEquations(fisher, ndarray::copy(_rhs), threshold, forced, params);
}


}}}}  // namespace pfs::drp::stella::math
