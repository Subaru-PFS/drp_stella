#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <vector>

#include "Eigen/Dense"

#include "ndarray.h"

#include "lsst/log/Log.h"

#include "pfs/drp/stella/profile.h"

#include "pfs/drp/stella/math/quartiles.h"
#include "pfs/drp/stella/utils/checkSize.h"

#include "pfs/drp/stella/profile.h"
#include "pfs/drp/stella/math/SparseSquareMatrix.h"
#include "pfs/drp/stella/math/solveLeastSquares.h"
#include "pfs/drp/stella/spline.h"
#include "pfs/drp/stella/utils/math.h"

namespace pfs {
namespace drp {
namespace stella {


namespace {

LOG_LOGGER _log = LOG_GET("pfs.drp.stella.profile");


// The following is used to represent bound methods as a callable
template<typename ReturnT, class ClassT, typename... Args>
struct BoundMethod {
    using Function = ReturnT (ClassT::*)(Args...);
    BoundMethod(ClassT & obj_, Function func_) : obj(obj_), func(func_) {}
    ClassT & obj;
    Function func;
    ReturnT operator()(Args&... args) const { return (obj.*func)(args...); }
};
template<typename ReturnT, class ClassT, typename... Args>
struct BoundConstMethod {
    using Function = ReturnT (ClassT::*)(Args...) const;
    BoundConstMethod(ClassT const& obj_, Function func_) : obj(obj_), func(func_) {}
    ClassT const& obj;
    Function func;
    ReturnT operator()(Args&... args) const { return (obj.*func)(args...); }
};

template<typename ReturnT, class ClassT, class... Args>
BoundMethod<ReturnT, ClassT, Args...> bind_method(
    ClassT & obj,
    ReturnT (ClassT::* func)(Args...)
) {
    return BoundMethod<ReturnT, ClassT, Args...>(obj, func);
}
template<typename ReturnT, class ClassT, class... Args>
BoundConstMethod<ReturnT, ClassT, Args...> bind_method(
    ClassT const& obj,
    ReturnT (ClassT::* func)(Args...) const
) {
    return BoundConstMethod<ReturnT, ClassT, Args...>(obj, func);
}


// Cardinal not-a-knot cubic spline basis
//
// The fiber profile is evaluated (FiberTrace::fromProfile) by a not-a-knot
// cubic spline (math::Spline) through the good nodes. That spline is linear in
// the node values, so the profile at any position is a weighted sum of the node
// values; this class tabulates the weights, so that the profile fit uses the
// same model as its evaluation (PIPE2D-2088).
//
// Between good nodes i and i+1 the weight of node k is a cubic in the
// fractional position u in [0, 1]:
//     w_k(x_i + u*(x_{i+1} - x_i)) = sum_p coeff[i][k][p] u^p
// For uniformly spaced nodes the weights fall by about a factor of 3.7 per node
// away from the interval, so we keep only the nodes within HALF_WINDOW of the
// interval's ends (the dropped weights are below 3e-5).
//
// The good nodes are normally every node in a contiguous range, but when the
// sub-pixel sampling is incomplete (e.g., a trace that is nearly parallel to the
// columns) only the nodes near the sampled positions are good. Positions are
// relative to the first good node, in units of the node spacing.
class SplineBasis {
  public:
    static constexpr int HALF_WINDOW = 7;  // nodes kept beyond each end of the interval
    static constexpr int MAX_WINDOW = 2*HALF_WINDOW + 2;  // maximum number of nodes in the window
    // Minimum number of nodes: math::Spline's not-a-knot conditions are degenerate for 3 nodes
    // (the weights come out NaN), and it rejects fewer.
    static constexpr int MIN_NODES = 4;

    // Constructor
    //
    // @param nodes : Positions of the good nodes, relative to the first (which must be zero)
    explicit SplineBasis(std::vector<int> const& nodes) : _nodes(nodes) {
        int const numNodes = nodes.size();
        if (numNodes < MIN_NODES) {
            throw LSST_EXCEPT(lsst::pex::exceptions::LengthError, "Too few nodes for spline basis");
        }
        assert(nodes[0] == 0);
        int const numIntervals = numNodes - 1;
        _start.resize(numIntervals);
        _size.resize(numIntervals);
        _coeffs.assign(numIntervals*MAX_WINDOW*4, 0.0);
        for (int ii = 0; ii < numIntervals; ++ii) {
            _start[ii] = std::max(0, ii - HALF_WINDOW);
            _size[ii] = std::min(numNodes, ii + HALF_WINDOW + 2) - _start[ii];
        }
        _nodeToInterval.resize(nodes.back() + 1);
        for (int ii = 0, node = 0; node <= nodes.back(); ++node) {
            while (ii < numIntervals - 1 && node >= nodes[ii + 1]) ++ii;
            _nodeToInterval[node] = ii;
        }

        // Inverse of the Vandermonde matrix for u = 0, 1/3, 2/3, 1: converts the
        // spline sampled at those points to the coefficients of the cubic.
        Eigen::Matrix4d vandermonde;
        for (int mm = 0; mm < 4; ++mm) {
            double const uu = mm/3.0;
            for (int pp = 0; pp < 4; ++pp) {
                vandermonde(mm, pp) = std::pow(uu, pp);
            }
        }
        Eigen::Matrix4d const inverse = vandermonde.inverse();

        ndarray::Array<double, 1, 1> xx = ndarray::allocate(numNodes);
        ndarray::Array<double, 1, 1> yy = ndarray::allocate(numNodes);
        for (int ii = 0; ii < numNodes; ++ii) {
            xx[ii] = nodes[ii];
        }
        for (int kk = 0; kk < numNodes; ++kk) {
            yy.deep() = 0.0;
            yy[kk] = 1.0;
            math::Spline<double> const spline{xx, yy};
            for (int ii = std::max(0, kk - HALF_WINDOW - 1); ii < std::min(numIntervals, kk + HALF_WINDOW + 1);
                 ++ii) {
                int const index = kk - _start[ii];
                if (index < 0 || index >= _size[ii]) continue;
                double const length = nodes[ii + 1] - nodes[ii];
                Eigen::Vector4d samples;
                for (int mm = 0; mm < 4; ++mm) {
                    samples[mm] = spline(nodes[ii] + length*mm/3.0);
                }
                Eigen::Vector4d const cubic = inverse*samples;
                double * coeffs = getCoefficients(ii) + 4*index;
                for (int pp = 0; pp < 4; ++pp) {
                    coeffs[pp] = cubic[pp];
                }
            }
        }
    }

    int getNumNodes() const { return _nodes.size(); }

    // Position of good node kk, relative to the first
    int getNode(int kk) const { return _nodes[kk]; }

    // Position of the last good node, relative to the first
    int getSpan() const { return _nodes.back(); }

    // First good node in the window for interval ii
    int getStart(int ii) const { return _start[ii]; }

    // Number of good nodes in the window for interval ii
    int getSize(int ii) const { return _size[ii]; }

    // Coefficients for interval ii: [good node in window][power]
    double const* getCoefficients(int ii) const { return _coeffs.data() + ii*MAX_WINDOW*4; }

    // Interval containing the floor of a position
    //
    // @param node : floor of the position, relative to the first good node
    int getInterval(int node) const { return _nodeToInterval[std::clamp(node, 0, getSpan())]; }

    // Locate a position
    //
    // @param position : Position relative to the first good node
    // @param node : floor of the position, relative to the first good node
    // @return interval index and fractional position within the interval
    std::pair<int, double> locate(double position, int node) const {
        int const interval = getInterval(node);
        double const frac = (position - _nodes[interval])/(_nodes[interval + 1] - _nodes[interval]);
        return std::make_pair(interval, std::clamp(frac, 0.0, 1.0));
    }

  private:
    double * getCoefficients(int ii) { return _coeffs.data() + ii*MAX_WINDOW*4; }

    std::vector<int> _nodes;  // positions of good nodes, relative to the first
    std::vector<int> _start;  // first good node in the window, per interval
    std::vector<int> _size;  // number of good nodes in the window, per interval
    std::vector<int> _nodeToInterval;  // interval containing [node, node + 1)
    std::vector<double> _coeffs;  // coefficients: [interval][good node in window][power]
};


// Class to support the simultaneous fit of multiple fiber profiles
//
// This class constructs and solves the least-squares matrix problem.
// Model parameters are the values of the fiber profiles at the over-sampled
// nodes; the profile between the nodes is the not-a-knot cubic spline through
// the nodes (as used by FiberTrace::fromProfile). In order for this to be a
// linear problem, the user needs to supply the spectrum of each fiber.
//
// The spline weights of the nodes are cubics in the fractional position of the
// pixel within an interval between nodes, so rather than accumulating the
// least-squares matrix pixel by pixel we accumulate the moments of the
// fractional position for each interval (and, for overlapping fibers, each pair
// of intervals), and convert them to the matrix once per solution.
//
// The nodes that are fit for each fiber are those within one node of a
// position sampled by the pixels that are used (see 'measureCoverage'); other
// nodes are masked. The spline is through the good nodes, which is what
// fromProfile will use.
//
// Usage per iteration: reset, measureCoverage (all images), accumulateImage
// (all images), solve, and then reject (all images) if desired.
class SwathProfileBuilder {
  public:

    // Constructor
    //
    // @param numFibers : Number of fibers
    // @param oversample : Oversampling factor
    // @param radius : Radius of fiber profile, in pixels
    // @param width : Image width, in pixels (for memory allocation estimation)
    SwathProfileBuilder(
        std::size_t numFibers,
        int oversample,
        int radius,
        int width
    ) : _oversample(oversample),
        _radius(radius),
        _profileSize(2*std::size_t((radius + 1)*oversample + 0.5) + 1),
        _profileCenter((radius + 1)*oversample + 0.5),
        _numFibers(numFibers),
        _numParameters(numFibers*_profileSize),
        _nonZeroPerCol(calculateNonZeroPerCol(numFibers, radius, oversample, width)),
        _vector(ndarray::allocate(_numParameters)),
        _isZero(ndarray::allocate(_numParameters)),
        _covered(numFibers),
        _first(numFibers),
        _basis(numFibers),
        _pairRanges(numFibers),
        _self(numFibers),
        _pairs(numFibers),
        _prepared(false) {
            reset();
        }

    std::size_t getNumParameters() const { return _numParameters; }

    // Reset for a new swath or iteration
    void reset() {
        _vector.deep() = 0;
        _isZero.deep() = true;
        for (auto & covered : _covered) covered.assign(_profileSize, false);
        std::fill(_first.begin(), _first.end(), 0);
        std::fill(_basis.begin(), _basis.end(), nullptr);
        for (auto & ranges : _pairRanges) ranges.clear();
        for (auto & self : _self) self.clear();
        for (auto & pairs : _pairs) pairs.clear();
        _prepared = false;
    }

    // Measure the range of profile positions sampled by the data in a single image
    //
    // This must be called for all images before accumulateImage.
    //
    // @param image : Image to accumulate
    // @param centers : Fiber centers for each row, fiber
    // @param spectra : Spectrum for each fiber
    // @param yMin : Minimum row to accumulate
    // @param yMax : Maximum row to accumulate
    // @param rejected : Rejected pixels
    void measureCoverage(
        lsst::afw::image::MaskedImage<float> const& image,
        ndarray::Array<double, 2, 1> const& centers,
        ndarray::Array<float, 2, 1> const& spectra,
        int yMin,
        int yMax,
        ndarray::Array<bool, 2, 1> const& rejected
    ) {
        assert(centers.getShape() == spectra.getShape());
        assert(rejected.getShape()[1] == std::size_t(image.getWidth()));
        assert(rejected.getShape()[0] == std::size_t(yMax - yMin));
        std::size_t ii = 0;
        for (int yy = yMin; yy < yMax; ++yy, ++ii) {
            iterateRow(image, yy, centers[ndarray::view()(yy)],
                       bind_method<void>(*this, &SwathProfileBuilder::coverPixel),
                       spectra[ndarray::view()(yy)], rejected[ii]);
        }
        _prepared = false;
    }

    // Accumulate the data from a single image
    //
    // @param image : Image to accumulate (we don't use the mask for this part)
    // @param centers : Fiber centers for each row, fiber
    // @param spectra : Spectrum for each fiber
    // @param yMin : Minimum row to accumulate
    // @param yMax : Maximum row to accumulate
    // @param rejected : Rejected pixels
    void accumulateImage(
        lsst::afw::image::MaskedImage<float> const& image,
        ndarray::Array<double, 2, 1> const& centers,
        ndarray::Array<float, 2, 1> const& spectra,
        int yMin,
        int yMax,
        ndarray::Array<bool, 2, 1> const& rejected
    ) {
        assert(centers.getShape() == spectra.getShape());
        assert(rejected.getShape()[1] == std::size_t(image.getWidth()));
        assert(rejected.getShape()[0] == std::size_t(yMax - yMin));
        prepare();
        std::size_t ii = 0;
        for (int yy = yMin; yy < yMax; ++yy, ++ii) {
            iterateRow(image, yy, centers[ndarray::view()(yy)],
                       bind_method<void>(*this, &SwathProfileBuilder::accumulatePixel),
                       spectra[ndarray::view()(yy)], rejected[ii]);
        }
    }

    // Is this pixel used in the fit?
    bool usePixel(
        int xx,
        typename lsst::afw::image::MaskedImage<float>::x_iterator iter,
        ndarray::ArrayRef<bool, 1, 1> const& rejected
    ) const {
        assert(std::size_t(xx) < rejected.size());
        if (rejected[xx]) return false;
        return std::isfinite(iter.image()) && std::isfinite(1.0/iter.variance());
    }

    // Record the profile positions sampled by a single pixel
    //
    // @param xx : Column of pixel
    // @param iter : Iterator to pixel
    // @param centers : Fiber centers in this row for each fiber
    // @param left : Index of first fiber to consider (inclusive)
    // @param right : Index of last fiber to consider (exclusive)
    // @param norm : Spectrum values in this row for each fiber
    // @param rejected : Rejected pixels for this row
    void coverPixel(
        int xx,
        int yy,
        typename lsst::afw::image::MaskedImage<float>::x_iterator iter,
        ndarray::ArrayRef<double, 1, 0> const& centers,
        std::size_t left,
        std::size_t right,
        ndarray::ArrayRef<float, 1, 0> const& norm,
        ndarray::ArrayRef<bool, 1, 1> const& rejected
    ) {
        if (!usePixel(xx, iter, rejected)) return;
        for (std::size_t ii = left; ii < right; ++ii) {
            if (norm[ii] == 0) continue;
            // Nodes within one node of the position are good
            double const iPosition = getProfilePosition(xx, centers[ii]);
            int const iNode = getNodeFloor(iPosition);
            _covered[ii][iNode] = true;
            if (iPosition > iNode && iNode + 1 < int(_profileSize)) {
                _covered[ii][iNode + 1] = true;
            }
            for (std::size_t jj = ii + 1; jj < right; ++jj) {
                if (norm[jj] == 0) continue;
                int const diff = getNodeFloor(getProfilePosition(xx, centers[jj])) - iNode;
                auto & ranges = _pairRanges[ii];
                auto found = std::find_if(ranges.begin(), ranges.end(),
                                          [jj](auto const& rr) { return rr.other == jj; });
                if (found == ranges.end()) {
                    ranges.push_back(PairRange{jj, diff, diff});
                } else {
                    found->min = std::min(found->min, diff);
                    found->max = std::max(found->max, diff);
                }
            }
        }
    }

    // Accumulate the data from a single pixel
    //
    // @param xx : Column of pixel
    // @param iter : Iterator to pixel
    // @param centers : Fiber centers in this row for each fiber
    // @param left : Index of first fiber to consider (inclusive)
    // @param right : Index of last fiber to consider (exclusive)
    // @param norm : Spectrum values in this row for each fiber
    // @param rejected : Rejected pixels for this row
    void accumulatePixel(
        int xx,
        int yy,
        typename lsst::afw::image::MaskedImage<float>::x_iterator iter,
        ndarray::ArrayRef<double, 1, 0> const& centers,
        std::size_t left,
        std::size_t right,
        ndarray::ArrayRef<float, 1, 0> const& norm,
        ndarray::ArrayRef<bool, 1, 1> const& rejected
    ) {
        assert(norm.size() == centers.size());
        if (!usePixel(xx, iter, rejected)) return;
        double const pixelValue = iter.image();
        double const invVariance = 1.0/iter.variance();

        for (std::size_t ii = left; ii < right; ++ii) {
            double const iModel = norm[ii];
            if (iModel == 0 || !_basis[ii]) continue;
            int iInterval;
            double iFrac;
            std::tie(iInterval, iFrac) = locate(ii, xx, centers[ii]);
            std::array<double, 7> uPower;  // powers of iFrac
            uPower[0] = 1.0;
            for (int pp = 1; pp < 7; ++pp) uPower[pp] = uPower[pp - 1]*iFrac;

            SelfMoments & self = _self[ii][iInterval];
            double const iWeight = iModel*iModel*invVariance;
            double const iData = iModel*pixelValue*invVariance;
            for (int pp = 0; pp < 7; ++pp) self.matrix[pp] += iWeight*uPower[pp];
            for (int pp = 0; pp < 4; ++pp) self.vector[pp] += iData*uPower[pp];
            self.used = true;

            for (std::size_t jj = ii + 1; jj < right; ++jj) {
                double const jModel = norm[jj];
                if (jModel == 0 || !_basis[jj]) continue;
                int jInterval;
                double jFrac;
                std::tie(jInterval, jFrac) = locate(jj, xx, centers[jj]);
                std::array<double, 4> vPower;  // powers of jFrac
                vPower[0] = 1.0;
                for (int pp = 1; pp < 4; ++pp) vPower[pp] = vPower[pp - 1]*jFrac;

                PairMoments & pair = getPair(ii, jj);
                int const index = pair.getIndex(iInterval, jInterval);
                double const weight = iModel*jModel*invVariance;
                double * moments = pair.moments.data() + 16*index;
                for (int pp = 0; pp < 4; ++pp) {
                    double const ww = weight*uPower[pp];
                    for (int qq = 0; qq < 4; ++qq) {
                        moments[4*pp + qq] += ww*vPower[qq];
                    }
                }
                pair.used[index] = true;
            }
        }
    }

    // Iterate over a row of an image, calling a function for each pixel
    //
    // @param image : Image to iterate over
    // @param yy : Row to iterate over
    // @param centers : Fiber centers in this row for each fiber
    // @param func : Function to call for each pixel
    // @param args : Arguments to pass to func
    template<typename ImageT, typename Function, class... Args>
    void iterateRow(
        ImageT const& image,
        int yy,
        ndarray::ArrayRef<double, 1, 0> const& centers,
        Function func,
        Args... args
    ) const {
        int const width = image.getWidth();
        int const height = image.getHeight();
        utils::checkSize(centers.size(), _numFibers, "centers");
        if (yy < 0 || yy >= height) {
            throw LSST_EXCEPT(lsst::pex::exceptions::OutOfRangeError, "Row not in image");
        }

        // Determine position and bounds of each fiber
        ndarray::Array<int, 1, 1> lower = ndarray::allocate(_numFibers);  // inclusive
        ndarray::Array<int, 1, 1> upper = ndarray::allocate(_numFibers);  // exclusive
        for (std::size_t fiberIndex = 0; fiberIndex < _numFibers; ++fiberIndex) {
            if (fiberIndex > 0 && centers[fiberIndex] < centers[fiberIndex - 1]) {
                // Having the fiberIds sorted in order from left to right on the image makes
                // things so much easier, so we insist upon it.
                throw LSST_EXCEPT(lsst::pex::exceptions::RuntimeError,
                                  "fiberIds aren't sorted from left to right");
            }
            lower[fiberIndex] = std::max(0, int(std::ceil(centers[fiberIndex] - _radius - 1)));
            upper[fiberIndex] = std::min(width, int(std::floor(centers[fiberIndex] + _radius + 1)) + 1);
        }

        // Iterate over pixels in the row
        std::size_t left = 0;  // fiber index of lower bound of consideration for this pixel (inclusive)
        std::size_t right = 1;  // fiber index of upper bound of consideration for this pixel (exclusive)
        int xx = lower[0];  // column for pixel of interest
        auto const stop = image.row_begin(yy) + upper[_numFibers - 1];
        for (auto ptr = image.row_begin(yy) + xx; ptr != stop; ++ptr, ++xx) {
            // Which fibers are we dealing with?
            // pixel:                X
            // fiber 0: |-----------|
            // fiber 1:     |-----------|
            // fiber 2:         |-----------|
            // fiber 3:             |-----------|
            // fiber 4:                 |-----------|
            // Our pixel (X, at top) overlaps 1,2,3; therefore get left=1 (inclusive), right=4 (exclusive)
            while (left < _numFibers && xx >= upper[left]) ++left;
            while (right < _numFibers && xx >= lower[right]) ++right;

            func(xx, yy, ptr, centers, left, right, args...);
        }
    }

    //@{
    // Solve the matrix equation
    void solve(ndarray::Array<double, 1, 1> & solution, float matrixTol=1.0e-4) {
        math::NonsymmetricSparseSquareMatrix matrix{_numParameters, _nonZeroPerCol};
        buildEquations(matrix);

        // Deal with singular values
        for (std::size_t ii = 0; ii < getNumParameters(); ++ii) {
            if (_isZero[ii]) {
                matrix.add(ii, ii, 1.0);
                assert(_vector[ii] == 0.0);  // or we've done something wrong
            }
        }

        LOGL_DEBUG(_log, "Solving matrix equation of %ld parameters with %ld non-zero elements",
                   _numParameters, matrix.getTriplets().size());

        solution.deep() = std::numeric_limits<double>::quiet_NaN();

        // Solve the matrix equation
        // We use a preconditioned conjugate gradient solver, which is much less
        // picky about the matrix being close to singular.
        using Matrix = math::NonsymmetricSparseSquareMatrix::Matrix;
        using Solver = Eigen::ConjugateGradient<
            Matrix, Eigen::Lower|Eigen::Upper, Eigen::DiagonalPreconditioner<double>
        >;
        Solver solver;
        solver.setMaxIterations(getNumParameters()*10);
        solver.setTolerance(matrixTol);
        matrix.solve(solution, _vector, solver);

        for (std::size_t ii = 0; ii < getNumParameters(); ++ii) {
            if (_isZero[ii]) {
                solution[ii] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    ndarray::Array<double, 1, 1> solve(float matrixTol=1.0e-4) {
        ndarray::Array<double, 1, 1> solution = ndarray::allocate(_numParameters);
        solve(solution, matrixTol);
        return solution;
    }
    //@}

    // Repackage the solution into a 2-d array
    //
    // @param solution : Solution array
    // @return profile and mask arrays
    auto repackageSolution(ndarray::Array<double, 1, 1> const& solution) {
        // Repackage the solution
        ndarray::Array<double, 2, 1> profile = ndarray::allocate(_numFibers, _profileSize);
        ndarray::Array<bool, 2, 1> mask = ndarray::allocate(_numFibers, _profileSize);
        std::size_t index = 0;
        for (std::size_t ff = 0; ff < _numFibers; ++ff) {
            for (std::size_t pp = 0; pp < _profileSize; ++pp, ++index) {
                if (_isZero[index]) {
                    profile[ff][pp] = NAN;
                    mask[ff][pp] = true;
                } else {
                    profile[ff][pp] = solution[index];
                    mask[ff][pp] = false;
                }
            }
        }
        return std::make_pair(profile, mask);
    }

    // Reject pixels that are too far from the model
    //
    // @param solution : Solution array
    // @param image : Image to fit (mask is unused: we use the rejected array instead)
    // @param centers : Fiber centers for each row, fiber
    // @param spectra : Spectra for each row, fiber
    // @param yMin : Minimum row to fit
    // @param yMax : Maximum row to fit (exclusive)
    // @param rejected : Array of pixels to reject (true=rejected)
    // @param rejThreshold : Threshold for rejecting pixels (in sigma)
    void reject(
        ndarray::Array<double, 1, 1> const& solution,
        lsst::afw::image::MaskedImage<float> const& image,
        ndarray::Array<double, 2, 1> const& centers,
        ndarray::Array<float, 2, 1> const& spectra,
        int yMin,
        int yMax,
        ndarray::Array<bool, 2, 1> rejected,
        float rejThreshold
    ) const {
        assert(centers.getShape() == spectra.getShape());
        assert(rejected.getShape()[0] == std::size_t(yMax - yMin));
        assert(rejected.getShape()[1] == std::size_t(image.getWidth()));
        std::size_t ii = 0;
        for (int yy = yMin; yy < yMax; ++yy, ++ii) {
            iterateRow(image, yy, centers[ndarray::view()(yy)],
                       bind_method<void>(*this, &SwathProfileBuilder::applyPixelRejection),
                       rejected[ii], spectra[ndarray::view()(yy)], solution, rejThreshold);
        }
    }

    // Test a single pixel for rejection
    //
    // @param xx : Column of pixel
    // @param iter : Iterator to pixel
    // @param centers : Fiber centers for each row, fiber
    // @param left : Fiber index of lower bound of consideration for this pixel (inclusive)
    // @param right : Fiber index of upper bound of consideration for this pixel (exclusive)
    // @param rejected : Array of pixels to reject (true=rejected)
    // @param norm : Normalization for each fiber
    // @param solution : Solution array
    // @param rejThreshold : Threshold for rejecting pixels (in sigma)
    void applyPixelRejection(
        int xx,
        int yy,
        typename lsst::afw::image::MaskedImage<float>::x_iterator iter,
        ndarray::ArrayRef<double, 1, 0> const& centers,
        std::size_t left,
        std::size_t right,
        ndarray::ArrayRef<bool, 1, 1> & rejected,
        ndarray::ArrayRef<float, 1, 0> const& norm,
        ndarray::Array<double, 1, 1> const& solution,
        float rejThreshold
    ) const {
        assert(centers.size() == norm.size());
        assert(std::size_t(xx) < rejected.size());
        float const image = iter.image();
        float const variance = iter.variance();
        double model = 0.0;
        for (std::size_t ii = left; ii < right; ++ii) {
            double const iModel = norm[ii];
            if (iModel == 0 || !_basis[ii]) continue;
            int interval;
            double frac;
            std::tie(interval, frac) = locate(ii, xx, centers[ii]);
            SplineBasis const& basis = *_basis[ii];
            int const start = basis.getStart(interval);
            int const size = basis.getSize(interval);
            double const* coeffs = basis.getCoefficients(interval);
            double value = 0.0;
            for (int kk = 0; kk < size; ++kk, coeffs += 4) {
                double const weight = coeffs[0] + frac*(coeffs[1] + frac*(coeffs[2] + frac*coeffs[3]));
                value += weight*solution[getProfileIndex(ii, _first[ii] + basis.getNode(start + kk))];
            }
            model += iModel*value;
        }
        float const diff = (image - model)/std::sqrt(variance);
        if (std::abs(diff) > rejThreshold) {
            rejected[xx] = true;
        }
    }

    // Calculate the number of non-zero pixels per column
    //
    // @param numFibers : Number of fibers
    // @param radius : Radius of profile
    // @param oversample : Oversampling factor
    // @param width : Width of image
    // @return Number of non-zero pixels per column
    static float calculateNonZeroPerCol(int numFibers, int radius, float oversample, int width) {
        float const spacing = float(width)/numFibers;  // guess at space between fibers
        float const meanOverlap = 2*(radius + 1)/spacing;

        // Each node is coupled through the spline basis to the nodes within the
        // window of every interval whose window contains it: 2*MAX_WINDOW - 1 nodes
        // of the same fiber. Overlapping fibers couple similarly, with a little
        // spread from the variation of their separation within the swath.
        float const intraFiberTerms = 2*SplineBasis::MAX_WINDOW - 1;
        float const interFiberTerms = (2*SplineBasis::MAX_WINDOW + 2)*meanOverlap;

        // Add a fiddle factor for buffering
        float const fiddle = 1.5;

        return fiddle*(intraFiberTerms + interFiberTerms);
    }

  private:
    // Moments of the fractional position for an interval of a single fiber
    struct SelfMoments {
        std::array<double, 7> matrix;  // sum of model^2/variance*u^p for p = 0..6
        std::array<double, 4> vector;  // sum of model*data/variance*u^p for p = 0..3
        bool used;
        SelfMoments() : used(false) {
            matrix.fill(0.0);
            vector.fill(0.0);
        }
    };

    // Range of node offsets between a pair of fibers
    struct PairRange {
        std::size_t other;  // index of the other fiber
        int min;  // minimum offset between floor(positions) of the other fiber and this
        int max;  // maximum offset between floor(positions) of the other fiber and this
    };

    // Moments of the fractional positions for pairs of intervals of a pair of fibers
    //
    // For each interval of the first fiber, we store the moments for the range
    // of intervals of the second fiber that overlap pixels in that interval.
    struct PairMoments {
        std::size_t other;  // index of the other fiber
        std::vector<int> start;  // first interval of the second fiber, per interval of the first
        std::vector<int> count;  // number of intervals of the second fiber, per interval of the first
        std::vector<int> base;  // index of the first entry, per interval of the first fiber
        std::vector<double> moments;  // sum of model1*model2/variance*u^p*v^q: [entry][p][q]
        std::vector<bool> used;  // [entry]

        PairMoments(std::size_t other_, std::vector<int> const& start_, std::vector<int> const& count_)
          : other(other_), start(start_), count(count_), base(start_.size()) {
            int num = 0;
            for (std::size_t ii = 0; ii < count.size(); ++ii) {
                base[ii] = num;
                num += count[ii];
            }
            moments.assign(16*num, 0.0);
            used.assign(num, false);
        }

        int getIndex(int interval1, int interval2) const {
            int const offset = interval2 - start[interval1];
            if (offset < 0 || offset >= count[interval1]) {
                throw LSST_EXCEPT(lsst::pex::exceptions::LogicError, "Interval out of range");
            }
            return base[interval1] + offset;
        }
    };

    // Set up the bases and accumulators from the coverage
    void prepare() {
        if (_prepared) return;
        _prepared = true;
        for (std::size_t ff = 0; ff < _numFibers; ++ff) {
            _basis[ff] = nullptr;
            _self[ff].clear();
            std::vector<int> nodes;
            for (std::size_t pp = 0; pp < _profileSize; ++pp) {
                if (_covered[ff][pp]) nodes.push_back(pp);
            }
            if (nodes.size() < std::size_t(SplineBasis::MIN_NODES)) continue;
            int const first = nodes[0];
            for (auto & nn : nodes) nn -= first;
            _first[ff] = first;
            _basis[ff] = getBasis(nodes);
            _self[ff].resize(nodes.size() - 1);
        }
        for (std::size_t ff = 0; ff < _numFibers; ++ff) {
            _pairs[ff].clear();
            if (!_basis[ff]) continue;
            SplineBasis const& basis1 = *_basis[ff];
            int const numIntervals = basis1.getNumNodes() - 1;
            for (auto const& range : _pairRanges[ff]) {
                std::size_t const gg = range.other;
                if (!_basis[gg]) continue;
                SplineBasis const& basis2 = *_basis[gg];
                // Pixels in interval ii of the first fiber have floor(position) between the nodes
                // bounding the interval (the last interval includes its upper node); the floor of the
                // position for the second fiber is offset from that by range.min to range.max.
                int const shift = _first[ff] - _first[gg];
                std::vector<int> start(numIntervals);
                std::vector<int> count(numIntervals);
                for (int ii = 0; ii < numIntervals; ++ii) {
                    int const low = basis1.getNode(ii);
                    int const high = (ii == numIntervals - 1) ? basis1.getNode(ii + 1) : basis1.getNode(ii + 1) - 1;
                    start[ii] = basis2.getInterval(low + range.min + shift);
                    count[ii] = basis2.getInterval(high + range.max + shift) - start[ii] + 1;
                }
                _pairs[ff].emplace_back(gg, start, count);
            }
        }
    }

    // Get the spline basis for a set of good nodes (relative to the first)
    SplineBasis const* getBasis(std::vector<int> const& nodes) {
        auto iter = _bases.find(nodes);
        if (iter == _bases.end()) {
            iter = _bases.emplace(nodes, std::make_unique<SplineBasis>(nodes)).first;
        }
        return iter->second.get();
    }

    // Get the moments accumulator for a pair of fibers
    PairMoments & getPair(std::size_t ii, std::size_t jj) {
        for (auto & pair : _pairs[ii]) {
            if (pair.other == jj) return pair;
        }
        throw LSST_EXCEPT(lsst::pex::exceptions::LogicError, "Fiber pair not covered");
    }

    // Convert the accumulated moments to the least-squares equations
    void buildEquations(math::NonsymmetricSparseSquareMatrix & matrix) {
        prepare();
        _vector.deep() = 0.0;  // built here from the moments, so solve() can be called repeatedly
        std::size_t const maxNodes = _profileSize;
        Eigen::MatrixXd block(maxNodes, maxNodes);
        Eigen::Matrix<double, SplineBasis::MAX_WINDOW, 4> weighted;

        for (std::size_t ff = 0; ff < _numFibers; ++ff) {
            if (!_basis[ff]) continue;
            SplineBasis const& basis = *_basis[ff];
            int const numNodes = basis.getNumNodes();
            std::vector<std::size_t> index(numNodes);  // parameter index for each good node
            for (int kk = 0; kk < numNodes; ++kk) {
                index[kk] = getProfileIndex(ff, _first[ff] + basis.getNode(kk));
                _isZero[index[kk]] = false;
            }
            block.setZero();
            for (int ii = 0; ii < numNodes - 1; ++ii) {
                SelfMoments const& self = _self[ff][ii];
                if (!self.used) continue;
                int const start = basis.getStart(ii);
                int const size = basis.getSize(ii);
                double const* coeffs = basis.getCoefficients(ii);
                for (int kk = 0; kk < size; ++kk) {
                    double const* ck = coeffs + 4*kk;
                    double rhs = 0.0;
                    for (int pp = 0; pp < 4; ++pp) {
                        rhs += ck[pp]*self.vector[pp];
                        double sum = 0.0;
                        for (int qq = 0; qq < 4; ++qq) {
                            sum += ck[qq]*self.matrix[pp + qq];
                        }
                        weighted(kk, pp) = sum;
                    }
                    _vector[index[start + kk]] += rhs;
                }
                for (int kk = 0; kk < size; ++kk) {
                    for (int ll = 0; ll < size; ++ll) {
                        double const* cl = coeffs + 4*ll;
                        block(start + kk, start + ll) += weighted(kk, 0)*cl[0] + weighted(kk, 1)*cl[1] +
                            weighted(kk, 2)*cl[2] + weighted(kk, 3)*cl[3];
                    }
                }
            }
            for (int kk = 0; kk < numNodes; ++kk) {
                for (int ll = 0; ll < numNodes; ++ll) {
                    if (block(kk, ll) != 0.0) {
                        matrix.add(index[kk], index[ll], block(kk, ll));
                    }
                }
            }
        }

        for (std::size_t ff = 0; ff < _numFibers; ++ff) {
            for (auto const& pair : _pairs[ff]) {
                std::size_t const gg = pair.other;
                SplineBasis const& basis1 = *_basis[ff];
                SplineBasis const& basis2 = *_basis[gg];
                int const numNodes1 = basis1.getNumNodes();
                int const numNodes2 = basis2.getNumNodes();
                block.setZero();
                bool any = false;
                for (int ii = 0; ii < numNodes1 - 1; ++ii) {
                    for (int dd = 0; dd < pair.count[ii]; ++dd) {
                        int const index = pair.base[ii] + dd;
                        if (!pair.used[index]) continue;
                        any = true;
                        int const jj = pair.start[ii] + dd;
                        assert(jj >= 0 && jj < numNodes2 - 1);
                        double const* moments = pair.moments.data() + 16*index;
                        int const start1 = basis1.getStart(ii);
                        int const size1 = basis1.getSize(ii);
                        double const* coeffs1 = basis1.getCoefficients(ii);
                        int const start2 = basis2.getStart(jj);
                        int const size2 = basis2.getSize(jj);
                        double const* coeffs2 = basis2.getCoefficients(jj);
                        for (int kk = 0; kk < size1; ++kk) {
                            double const* ck = coeffs1 + 4*kk;
                            for (int qq = 0; qq < 4; ++qq) {
                                weighted(kk, qq) = ck[0]*moments[qq] + ck[1]*moments[4 + qq] +
                                    ck[2]*moments[8 + qq] + ck[3]*moments[12 + qq];
                            }
                        }
                        for (int kk = 0; kk < size1; ++kk) {
                            for (int ll = 0; ll < size2; ++ll) {
                                double const* cl = coeffs2 + 4*ll;
                                block(start1 + kk, start2 + ll) += weighted(kk, 0)*cl[0] +
                                    weighted(kk, 1)*cl[1] + weighted(kk, 2)*cl[2] + weighted(kk, 3)*cl[3];
                            }
                        }
                    }
                }
                if (!any) continue;
                for (int kk = 0; kk < numNodes1; ++kk) {
                    std::size_t const index1 = getProfileIndex(ff, _first[ff] + basis1.getNode(kk));
                    for (int ll = 0; ll < numNodes2; ++ll) {
                        double const value = block(kk, ll);
                        if (value != 0.0) {
                            std::size_t const index2 = getProfileIndex(gg, _first[gg] + basis2.getNode(ll));
                            matrix.add(index1, index2, value);
                            matrix.add(index2, index1, value);  // symmetric
                        }
                    }
                }
            }
        }
    }

    // Indices:
    // profile[fiberIndex=0, position=0]
    // ...
    // profile[fiberIndex=0, position=profileSize-1]
    // profile[fiberIndex=1, position=0]
    // ... ...
    // profile[fiberIndex=numFibers-1, position=profileSize-1]

    // Convert profile position --> index
    //
    // Given the integer index of a node relative to the start of the profile,
    // return the appropriate model index.
    std::size_t getProfileIndex(std::size_t fiberIndex, std::ptrdiff_t profilePosition) const {
        // "profile index" is the index in the matrix for the profile position
        assert(fiberIndex < _numFibers);
        assert(profilePosition >= 0 && profilePosition < std::ptrdiff_t(_profileSize));
        return profilePosition + _profileSize*fiberIndex;
    }

    // Convert pixel --> profile position
    //
    // Given the pixel column and fiber center, return the position of the
    // pixel in the oversampled space, in units of nodes relative to the start
    // of the profile.
    double getProfilePosition(int xx, double center) const {
        return (xx - center)*_oversample + _profileCenter;
    }

    // Floor of a profile position, clamped to the profile
    int getNodeFloor(double position) const {
        return std::clamp<int>(std::floor(position), 0, _profileSize - 1);
    }

    // Locate a pixel in the spline basis for a fiber
    //
    // @return interval index and fractional position
    std::pair<int, double> locate(std::size_t fiberIndex, int xx, double center) const {
        double const position = getProfilePosition(xx, center);
        int const first = _first[fiberIndex];
        return _basis[fiberIndex]->locate(position - first, getNodeFloor(position) - first);
    }

    int _oversample;  // oversampling factor for profiles
    int _radius;  // radius of profiles
    std::size_t _profileSize;  // size of profiles = 2*radius*oversample + 1
    std::size_t _profileCenter;  // index of center of profile = radius*oversample
    std::size_t _numFibers;  // number of fibers
    std::size_t _numParameters;  // number of parameters = profileSize*numFibers
    float _nonZeroPerCol;  // estimated number of non-zero matrix elements per column
    ndarray::Array<double, 1, 1> _vector;  // least-squares (right-hand side) vector
    ndarray::Array<bool, 1, 1> _isZero;  // parameter not constrained (outside the fitted range)?
    std::vector<std::vector<bool>> _covered;  // is the node constrained by the data? per fiber
    std::vector<int> _first;  // first good node, per fiber
    std::vector<SplineBasis const*> _basis;  // spline basis, per fiber (null if not fit)
    std::vector<std::vector<PairRange>> _pairRanges;  // offset ranges of overlapping fibers, per fiber
    std::vector<std::vector<SelfMoments>> _self;  // moments per interval, per fiber
    std::vector<std::vector<PairMoments>> _pairs;  // moments for overlapping fibers, per fiber
    std::map<std::vector<int>, std::unique_ptr<SplineBasis>> _bases;  // spline bases, by good nodes
    bool _prepared;  // have we set up the bases and accumulators from the coverage?
};

}  // anonymous namespace


std::pair<ndarray::Array<double, 2, 1>, ndarray::Array<bool, 2, 1>>
fitSwathProfiles(
    std::vector<lsst::afw::image::MaskedImage<float>> const& images,
    std::vector<ndarray::Array<double, 2, 1>> const& centers,
    std::vector<ndarray::Array<float, 2, 1>> const& spectra,
    ndarray::Array<int, 1, 1> const& fiberIds,
    int yMin,
    int yMax,
    lsst::afw::image::MaskPixel badBitMask,
    int oversample,
    int radius,
    int rejIter,
    float rejThresh,
    float matrixTol
) {
    std::size_t const num = images.size();
    if (num == 0) {
        throw LSST_EXCEPT(lsst::pex::exceptions::LengthError, "No images to fit");
    }
    if (fiberIds.size() == 0) {
        throw LSST_EXCEPT(lsst::pex::exceptions::LengthError, "No fibers to fit");
    }
    utils::checkSize(centers.size(), num, "images vs centers");
    utils::checkSize(spectra.size(), num, "images vs spectra");
    auto const dims = images[0].getDimensions();
    int const width = dims.getX();
    for (std::size_t ii = 1; ii < num; ++ii) {
        if (images[ii].getDimensions() != dims) {
            throw LSST_EXCEPT(lsst::pex::exceptions::LengthError, "Image dimension mismatch");
        }
        if (centers[ii].getShape() != ndarray::makeVector(fiberIds.size(), std::size_t(dims.getY()))) {
            throw LSST_EXCEPT(lsst::pex::exceptions::LengthError, "Centers dimension mismatch");
        }
    }
    if (yMax < yMin) {
        throw LSST_EXCEPT(lsst::pex::exceptions::LengthError, "No pixels to fit");
    }
    if (yMin < 0 || yMin >= images[0].getHeight() || yMax < 0 || yMax >= images[0].getHeight()) {
        throw LSST_EXCEPT(lsst::pex::exceptions::LengthError, "yMin/yMax outside of image");
    }

    // Reject pixels based on mask
    ndarray::Array<bool, 3, 1> rejected = ndarray::allocate(num, yMax - yMin, width);
    for (std::size_t ii = 0; ii < num; ++ii) {
        std::size_t jj = 0;
        for (int yy = yMin; yy < yMax; ++yy, ++jj) {
            auto mask = images[ii].getMask()->row_begin(yy);
            auto rej = rejected[ii][jj].begin();
            for (int xx = 0; xx < width; ++xx, ++mask, ++rej) {
                *rej = ((*mask & badBitMask) != 0);
            }
        }
    }

    LOGL_DEBUG(_log, "Guestimating %f non-zero matrix elements per column", SwathProfileBuilder::calculateNonZeroPerCol(fiberIds.size(), radius, oversample, width));

    SwathProfileBuilder builder{fiberIds.size(), oversample, radius, width};

    for (int iter = 0; iter < rejIter; ++iter) {
        // Solve for the profiles
        builder.reset();
        LOGL_DEBUG(_log, "Fitting profile for rows %d-%d: iteration %d", yMin, yMax, iter);
        for (std::size_t ii = 0; ii < images.size(); ++ii) {
            builder.measureCoverage(images[ii], centers[ii], spectra[ii], yMin, yMax, rejected[ii]);
        }
        for (std::size_t ii = 0; ii < images.size(); ++ii) {
            LOGL_DEBUG(_log, "    Accumulating image %d", ii);
            builder.accumulateImage(images[ii], centers[ii], spectra[ii], yMin, yMax,
                                    rejected[ii]);
        }
        auto const solution = builder.solve(matrixTol);

        // Reject bad pixels
        LOGL_DEBUG(_log, "Rejecting pixels for rows %d-%d: iteration %d", yMin, yMax, iter);
        for (std::size_t ii = 0; ii < images.size(); ++ii) {
            builder.reject(solution, images[ii], centers[ii], spectra[ii], yMin, yMax,
                           rejected[ii], rejThresh);
        }
    }
    // Final solution after iteration
    builder.reset();
    LOGL_DEBUG(_log, "Fitting profile for rows %d-%d: final iteration", yMin, yMax);
    for (std::size_t ii = 0; ii < images.size(); ++ii) {
        builder.measureCoverage(images[ii], centers[ii], spectra[ii], yMin, yMax, rejected[ii]);
    }
    for (std::size_t ii = 0; ii < images.size(); ++ii) {
        LOGL_DEBUG(_log, "    Accumulating image %d", ii);
        builder.accumulateImage(images[ii], centers[ii], spectra[ii], yMin, yMax, rejected[ii]);
    }
    auto const solution = builder.solve(matrixTol);

    return builder.repackageSolution(solution);
}


ndarray::Array<double, 2, 1>
fitAmplitudes(
    lsst::afw::image::MaskedImage<float> const& image,
    ndarray::Array<double, 2, 1> const& centers,
    float sigma,
    lsst::afw::image::MaskPixel badBitMask,
    float nSigma
) {
    std::size_t const width = image.getWidth();
    std::size_t const height = image.getHeight();
    std::size_t const numFibers = centers.getShape()[0];
    utils::checkSize(centers.getShape()[1], height, "centers vs image height");
    double const invSigma = 1.0/sigma;
    auto const pixels = image.getImage()->getArray();
    auto const mask = image.getMask()->getArray();

    ndarray::Array<double, 2, 1> amplitudes = ndarray::allocate(centers.getShape());
    ndarray::Array<double, 2, 1> design = ndarray::allocate(width, numFibers);
    ndarray::Array<double, 1, 1> meas = ndarray::allocate(width);
    for (std::size_t yy = 0; yy < height; ++yy) {
        for (std::size_t xx = 0; xx < width; ++xx) {
            if (mask[yy][xx] & badBitMask) {
                design[ndarray::view(xx)()] = 0;
                meas[xx] = 0;
                continue;
            }
            meas[xx] = pixels[yy][xx];
            for (std::size_t ii = 0; ii < numFibers; ++ii) {
                double const radius = (xx - centers[ii][yy])*invSigma;
                design[xx][ii] = std::abs(radius) > nSigma ? 0.0 : std::exp(-0.5*std::pow(radius, 2));
            }
        }

        auto const solution = math::solveLeastSquaresDesign(design, meas);
        amplitudes[ndarray::view()(yy)] = solution;
    }
    return amplitudes;
}


std::pair<ndarray::Array<double, 1, 1>, ndarray::Array<bool, 1, 1>>
calculateSwathProfile(
    ndarray::Array<double, 2, 1> const& values,
    ndarray::Array<bool, 2, 1> const& mask,
    int rejIter,
    float rejThresh
) {
    utils::checkSize(mask.getShape(), values.getShape(), "mask");
    std::size_t const height = values.getShape()[0];
    std::size_t const width = values.getShape()[1];
    ndarray::Array<double, 1, 1> outValues = ndarray::allocate(width);
    ndarray::Array<bool, 1, 1> outMask = ndarray::allocate(width);

    for (std::size_t col = 0; col < width; ++col) {
        bool anyRejected = true;
        for (int ii = 0; ii < rejIter && anyRejected; ++ii) {
            double lower, median, upper;
            std::tie(lower, median, upper) = math::calculateQuartiles(values[ndarray::view()(col)],
                                                                      mask[ndarray::view()(col)]);
            double const threshold = 0.741*(upper - lower)*rejThresh;
            anyRejected = false;
            for (std::size_t row = 0; row < height; ++row) {
                if (!mask[row][col] && std::abs(values[row][col] - median) > threshold) {
                    mask[row][col] = true;
                    anyRejected = true;
                }
            }
        }
        double sum = 0.0;
        std::size_t num = 0;
        for (std::size_t row = 0; row < height; ++row) {
            if (!mask[row][col]) {
                sum += values[row][col];
                ++num;
            }
        }
        outValues[col] = num > 0 ? sum/num : 0.0;
        outMask[col] = num == 0 || !std::isfinite(sum);
    }

    return std::make_pair(outValues, outMask);
}


}}} // namespace pfs::drp::stella
