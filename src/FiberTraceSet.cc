#include <numeric>
#include <algorithm>

#include "lsst/afw/math/LeastSquares.h"

#include "pfs/drp/stella/FiberTraceSet.h"
#include "pfs/drp/stella/math/symmetricTridiagonal.h"
#include "pfs/drp/stella/math/SparseSquareMatrix.h"

namespace pfs { namespace drp { namespace stella {


template<typename ImageT, typename MaskT, typename VarianceT>
FiberTraceSet<ImageT, MaskT, VarianceT>::FiberTraceSet(
    FiberTraceSet<ImageT, MaskT, VarianceT> const &other,
    bool const deep
) : _traces(other.getInternal()),
    _metadata(deep ? other._metadata : std::make_shared<lsst::daf::base::PropertyList>()) {
    if (deep) {
        // Replace entries in the collection with copies
        for (auto tt : _traces) {
            tt = std::make_shared<FiberTraceT>(*tt, true);
        }
    }
}


namespace {

// Functor for comparing vector values by their indices
template <typename T>
struct IndicesComparator {
    std::vector<T> const& data;
    IndicesComparator(std::vector<T> const& data_) : data(data_) {}
    bool operator()(std::size_t lhs, std::size_t rhs) const {
        return data[lhs] < data[rhs];
    }
};


/**
 * Returns an integer array of the same size like <data>,
 * containing the indixes of <data> in sorted order.
 *
 * @param[in] data       vector to sort
 **/
template<typename T>
std::vector<std::size_t> sortIndices(std::vector<T> const& data) {
    std::size_t const num = data.size();
    std::vector<std::size_t> indices(num);
    std::size_t index = 0;
    std::generate_n(indices.begin(), num, [&index]() { return index++; });
    std::sort(indices.begin(), indices.end(), IndicesComparator<T>(data));
    return indices;
}

}  // anonymous namespace


template<typename ImageT, typename MaskT, typename VarianceT>
void FiberTraceSet<ImageT, MaskT, VarianceT >::sortTracesByXCenter()
{
    std::size_t const num = _traces.size();
    std::vector<float> xCenters(num);
    std::transform(_traces.begin(), _traces.end(), xCenters.begin(),
                   [](std::shared_ptr<FiberTraceT> ft) {
                       auto const& box = ft->getTrace().getBBox();
                       return 0.5*(box.getMinX() + box.getMaxX()); });
    std::vector<std::size_t> indices = sortIndices(xCenters);

    Collection sorted(num);
    std::transform(indices.begin(), indices.end(), sorted.begin(),
                   [this](std::size_t ii) { return _traces[ii]; });
    _traces = std::move(sorted);
}


template<typename ImageT, typename MaskT, typename VarianceT>
SpectrumSet FiberTraceSet<ImageT, MaskT, VarianceT>::extractSpectra(
    lsst::afw::image::MaskedImage<ImageT, MaskT, VarianceT> const& image,
    MaskT badBitMask,
    float minFracMask,
    float minFracImage,
    float maxErrorFactor
) const {
    std::size_t const num = size();
    std::size_t const height = image.getHeight();
    std::size_t const width = image.getWidth();
    SpectrumSet result{num, height};
    MaskT const require = image.getMask()->getPlaneBitMask(fiberMaskPlane);
    std::ptrdiff_t const x0 = image.getX0();
    std::ptrdiff_t const y0 = image.getY0();

    ndarray::Array<bool, 1, 1> useTrace = ndarray::allocate(num);  // trace overlaps this row?
    ndarray::Array<MaskT, 1, 1> maskResult = ndarray::allocate(num);  // mask value for each trace
    ndarray::Array<MaskT, 1, 1> maskBadResult = ndarray::allocate(num);  // mask value if trace is bad
    ndarray::Array<double, 1, 1> vector = ndarray::allocate(num);  // least-squares: model dot data

    // Variance of the flux for each trace. We use the diagonal of the
    // least-squares problem, corrected for the covariances with neighbouring
    // traces where pixels are masked (see below).
    ndarray::Array<double, 1, 1> variances = ndarray::allocate(num);

    // Too little of the profile unmasked for a measurement? The trace stays in the least-squares fit (so its
    // flux isn't attributed to its neighbours), but its row is reported as having no data.
    ndarray::Array<bool, 1, 1> noInformation = ndarray::allocate(num);

    // sum(model^2) over the unmasked pixels (the matrix diagonal) and over all pixels, for each trace
    ndarray::Array<double, 1, 1> model2Used = ndarray::allocate(num);
    ndarray::Array<double, 1, 1> model2Total = ndarray::allocate(num);

    // Largest unmasked model value, and largest |data| + 5 sigma over the unmasked pixels, for each trace
    ndarray::Array<double, 1, 1> maxModel = ndarray::allocate(num);
    ndarray::Array<double, 1, 1> maxData = ndarray::allocate(num);

    auto const& dataImage = *image.getImage();
    auto const& dataMask = *image.getMask();
    auto const& dataVariance = *image.getVariance();

    MaskT const noData = 1 << dataMask.addMaskPlane("NO_DATA");
    MaskT const badFiberTrace = 1 << dataMask.addMaskPlane("BAD_FIBERTRACE");
    MaskT const suspect = 1 << dataMask.addMaskPlane("SUSPECT");

    // Initialize results, in case we miss anything
    for (auto & spectrum : result) {
        spectrum->getFlux().deep() = 0.0;
        spectrum->getMask().getArray().deep() = spectrum->getMask().getPlaneBitMask("NO_DATA");
        spectrum->getVariance().deep() = 0.0;
        spectrum->getNorm().deep() = 0.0;
    }

    // yData is the position on the image (and therefore the extracted spectrum)
    // yActual is the position on the trace
    std::ptrdiff_t yActual = y0;
    for (std::size_t yData = 0; yData < height; ++yData, ++yActual) {
         // Determine which traces are relevant for this row
        for (std::size_t ii = 0; ii < num; ++ii) {
            auto const& box = _traces[ii]->getTrace().getBBox();
            useTrace[ii] = (yActual >= box.getMinY() && yActual <= box.getMaxY());
            maskResult[ii] = 0;  // used in case of success
            maskBadResult[ii] = noData;  // used in case of failure

            if (useTrace[ii]) {
                std::size_t const yy = yActual - box.getMinY();
                auto const& traceImage = _traces[ii]->getTrace();
                auto const& mask = ndarray::asEigenMatrix(traceImage.getMask()->getArray()[yy]);
                auto const select = mask.unaryExpr(
                    [require](lsst::afw::image::MaskPixel value) { return value & require; }
                ).template cast<bool>();
                auto const& trace = ndarray::asEigenMatrix(traceImage.getImage()->getArray()[yy]);
                double const sumModel = select.select(trace.template cast<double>(), 0.0).sum();
                result[ii]->getNorm()[yData] = sumModel;
                if (sumModel == 0 || !std::isfinite(sumModel)) {
                    useTrace[ii] = false;
                    maskBadResult[ii] |= badFiberTrace;
                }
            }
        }

        // Construct least-squares matrix and vector
        math::SymmetricSparseSquareMatrix matrix{num};  // least-squares matrix: model dot model
        vector.deep() = 0.0;
        variances.deep() = 0.0;
        noInformation.deep() = false;
        model2Used.deep() = 0.0;
        model2Total.deep() = 0.0;
        maxModel.deep() = 0.0;
        maxData.deep() = 0.0;

        for (std::size_t ii = 0; ii < num; ++ii) {
            if (!useTrace[ii]) {
                matrix.add(ii, ii, 1.0);  // to avoid making the matrix singular
                variances[ii] = 1.0;
                continue;
            }

            // We solve for the fluxes without weighting by the inverse
            // variance, since the variance depends on the data through the
            // Poisson noise, and weighting would bias the fluxes (same reason
            // we don't weight by the variance when doing PSF photometry).
            // The variance of this un-weighted estimator (neglecting
            // covariances between traces) is:
            //     sum(model^2*sigma^2)/sum(model^2)^2
            // Note that this is not the inverse of the inverse-variance
            // weighted matrix diagonal, 1/sum(model^2/sigma^2): that is the
            // variance of the weighted estimator, and underestimates the
            // variance of the un-weighted estimator when sigma varies over
            // the trace.
            double model2 = 0.0;  // model^2
            double model2All = 0.0;  // model^2, including masked pixels: the information in the whole profile
            double model2Variance = 0.0;  // model^2*sigma^2
            double modelData = 0.0;  // model dot data
            double sumModel = 0.0;  // sum of model values
            auto const& iTrace = _traces[ii]->getTrace();
            auto const iyModel = yActual - iTrace.getBBox().getMinY();
            assert(iTrace.getBBox().getMinX() >= 0 && iTrace.getBBox().getMinY() >= 0);
            std::size_t const ixMin = iTrace.getBBox().getMinX();
            std::size_t const ixMax = iTrace.getBBox().getMaxX();
            auto const& iModelImage = *iTrace.getImage();
            auto const& iModelMask = *iTrace.getMask();
            double const iNorm = result[ii]->getNorm()[yData];
            std::size_t numTracePixels = 0;
            std::size_t const xStart = std::max(std::ptrdiff_t(ixMin), x0);
            MaskT maskCore = 0;
            for (std::size_t xModel = xStart - ixMin, xData = xStart - x0;
                 xModel < std::size_t(iTrace.getWidth()) && xData < width;
                 ++xModel, ++xData) {
                if (!(iModelMask(xModel, iyModel) & require)) continue;
                ++numTracePixels;
                double const modelValue = iModelImage(xModel, iyModel)/iNorm;
                MaskT const maskValue = dataMask(xData, yData);
                ImageT const imageValue = dataImage(xData, yData);
                VarianceT const varianceValue = dataVariance(xData, yData);
                bool const isCore = modelValue > minFracMask;
                if (isCore) {
                    maskCore |= maskValue;
                }
                model2All += std::pow(modelValue, 2);
                if ((maskValue & badBitMask) || !std::isfinite(imageValue) || !std::isfinite(varianceValue) ||
                    varianceValue <= 0) {
                    maskBadResult[ii] |= maskValue;
                    continue;
                }
                if (isCore) {
                    maskResult[ii] |= maskValue;
                }
                double const m2 = std::pow(modelValue, 2);
                model2 += m2;
                model2Variance += m2*varianceValue;
                modelData += modelValue*imageValue;
                sumModel += modelValue;
                maxModel[ii] = std::max(maxModel[ii], modelValue);
                maxData[ii] = std::max(maxData[ii], std::abs(imageValue) + 5.0*std::sqrt(varianceValue));
            }
            maskBadResult[ii] |= maskCore;

            if (sumModel == 0.0 || numTracePixels == 0 || model2 == 0.0 || model2Variance == 0.0) {
                useTrace[ii] = false;
                matrix.add(ii, ii, 1.0);  // to avoid making the matrix singular
                variances[ii] = 1.0;
                continue;
            } else if (sumModel < minFracImage) {
                if (maskCore == 0) {
                    // We need to give some indication of why it's suspect
                    maskCore = maskBadResult[ii];
                }
                maskResult[ii] |= suspect | maskCore;
                maskBadResult[ii] |= suspect | maskCore;
            }
            if (model2*std::pow(maxErrorFactor, 2) < model2All) {
                // The unmasked pixels are in the far wings of the profile: the estimate has an error more
                // than maxErrorFactor times that of an unmasked extraction, and means nothing
                noInformation[ii] = true;
                if (maskCore == 0) {
                    maskCore = maskBadResult[ii];
                }
                maskBadResult[ii] |= maskCore;
            }

            matrix.add(ii, ii, model2);
            variances[ii] = model2Variance/std::pow(model2, 2);
            vector[ii] = modelData;
            model2Used[ii] = model2;
            model2Total[ii] = model2All;

            if (ii >= num - 1) {
                continue;
            }

            for (std::size_t jj = ii + 1; jj < num; ++jj) {
                if (!useTrace[jj]) {
                    continue;
                }

                auto const& jTrace = _traces[jj]->getTrace();
                auto const& jModelImage = *jTrace.getImage();
                auto const& jModelMask = *jTrace.getMask();
                double const jNorm = result[jj]->getNorm()[yData];

                // Determine overlap
                assert(jTrace.getBBox().getMinX() >= 0 && jTrace.getBBox().getMinY() >= 0);
                std::size_t const jxMin = jTrace.getBBox().getMinX();
                std::size_t const jxMax = jTrace.getBBox().getMaxX();
                std::size_t const jyModel = yActual - jTrace.getBBox().getMinY();
                //   |----------------|
                // ixMin            ixMax
                //            |----------------|
                //          jxMin            jxMax
                std::size_t const overlapMin = std::max(ixMin, jxMin);
                std::size_t const overlapMax = std::min(ixMax, jxMax);

                if (overlapMax < overlapMin) {
                    // No more overlaps
                    break;
                }

                // Restrict the overlap to the image (inclusive bounds, in parent coordinates)
                std::ptrdiff_t const overlapStart = std::max(std::ptrdiff_t(overlapMin), x0);
                std::ptrdiff_t const overlapStop = std::min(
                    std::ptrdiff_t(overlapMax), x0 + std::ptrdiff_t(width) - 1
                );

                // Accumulate in overlap
                double modelModel = 0.0;  // model_i dot model_j
                for (std::ptrdiff_t xx = overlapStart; xx <= overlapStop; ++xx) {
                    std::size_t const xData = xx - x0;
                    std::size_t const xi = xx - ixMin;
                    std::size_t const xj = xx - jxMin;
                    if (!(iModelMask(xi, iyModel) & require)) continue;
                    if (!(jModelMask(xj, jyModel) & require)) continue;
                    MaskT const maskValue = dataMask(xData, yData);
                    ImageT const imageValue = dataImage(xData, yData);
                    VarianceT const varianceValue = dataVariance(xData, yData);
                    if ((maskValue & badBitMask) || !std::isfinite(imageValue) ||
                        !std::isfinite(varianceValue) || varianceValue <= 0) {
                        continue;
                    }
                    double const iModel = iModelImage(xi, iyModel)/iNorm;
                    double const jModel = jModelImage(xj, jyModel)/jNorm;
                    double const mm = iModel*jModel;
                    modelModel += mm;
                }
                matrix.add(ii, jj, modelModel);
            }
        }

        // Masked pixels can leave neighbouring traces nearly degenerate: e.g., two adjacent fibres whose
        // only unmasked pixels lie between them. Their joint solution is then meaningless (we have seen
        // 1e18), although each trace on its own looks well determined. For traces with masked pixels, and
        // their neighbours, use the diagonal of the inverse of the least-squares matrix, (A^-1)_ii, which
        // includes the covariances with the neighbours, rather than 1/A_ii:
        // * the noInformation test compares (A^-1)_ii with the 1/sum(model^2) of an unmasked extraction;
        // * the variance is scaled by (A^-1)_ii*A_ii (exact for uniform pixel variances).
        // For a trace without overlapping neighbours (A^-1)_ii = 1/A_ii, so neither changes.
        auto const isMasked = [&](std::size_t jj) {
            return useTrace[jj] && model2Used[jj] < model2Total[jj];
        };
        // A trace made NO_DATA here may have no masked pixels of its own: give it the bad bits of the
        // masked traces (itself and its neighbours) that caused it, so its mask says why
        auto const flagNoInformation = [&](std::size_t ii) {
            noInformation[ii] = true;
            for (std::size_t jj = (ii > 0 ? ii - 1 : 0); jj <= std::min(ii + 1, num - 1); ++jj) {
                if (isMasked(jj)) {
                    maskBadResult[ii] |= maskBadResult[jj] & badBitMask;
                }
            }
        };
        std::vector<std::ptrdiff_t> check;  // traces for which we need (A^-1)_ii
        for (std::size_t ii = 0; ii < num; ++ii) {
            if (!useTrace[ii] || noInformation[ii]) continue;
            if (isMasked(ii) || (ii > 0 && isMasked(ii - 1)) || (ii + 1 < num && isMasked(ii + 1))) {
                check.push_back(ii);
            }
        }

        // Solve least-squares and set results
        auto const solved = matrix.solveWithInverseDiagonal(vector, check);
        ndarray::Array<double, 1, 1> const& solution = solved.first;
        for (std::size_t kk = 0; kk < check.size(); ++kk) {
            std::size_t const ii = check[kk];
            double const inverseDiagonal = solved.second[kk];
            if (!std::isfinite(inverseDiagonal) || inverseDiagonal <= 0 ||
                inverseDiagonal*model2Total[ii] > std::pow(maxErrorFactor, 2)) {
                flagNoInformation(ii);
                continue;
            }
            variances[ii] *= std::max(1.0, inverseDiagonal*model2Used[ii]);

            // Even when the error looks acceptable, a fit that is nearly degenerate amplifies any mismatch
            // between the profiles and the light under the mask (e.g., a neighbour that is NO_DATA but stays
            // in the fit). A flux that predicts far more light in this trace's unmasked pixels than any of
            // them holds is nonsense.
            if (std::abs(solution[ii])*maxModel[ii] > maxErrorFactor*maxData[ii]) {
                flagNoInformation(ii);
            }
        }

        for (std::size_t ii = 0; ii < num; ++ii) {
            auto value = solution[ii];
            auto variance = variances[ii];
            MaskT maskValue = maskResult[ii];
            if (!useTrace[ii] || noInformation[ii]) {
                maskValue = maskBadResult[ii];
                variance = 0.0;
            }
            if (noInformation[ii]) {
                value = 0.0;
            }
            if (!std::isfinite(value)) {
                value = 0.0;
                maskValue = maskBadResult[ii];
            }
            if (!std::isfinite(variance) || variance <= 0) {
                variance = 0.0;
                maskValue = maskBadResult[ii];
            }
            result[ii]->getFlux()[yData] = value;
            result[ii]->getMask()(yData, 0) = maskValue;
            result[ii]->getVariance()[yData] = variance;
        }
    }

    for (std::size_t ii = 0; ii < num; ++ii) {
        result[ii]->setFiberId(_traces[ii]->getFiberId());
    }

    return result;
}


// Explicit instantiation
template class FiberTraceSet<float, lsst::afw::image::MaskPixel, float>;

}}} // namespace pfs::drp::stella
