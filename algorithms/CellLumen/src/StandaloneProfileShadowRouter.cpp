#include "StandaloneProfileShadowRouter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>

namespace
{

constexpr double kEpsilon = 1.0e-12;

double finiteOr(double value, double fallback = 0.0)
{
    return std::isfinite(value) ? value : fallback;
}

double percentile(std::vector<float> values, double fraction)
{
    if (values.empty()) return 0.0;
    fraction = std::clamp(fraction, 0.0, 1.0);
    const size_t index = static_cast<size_t>(
        std::floor(fraction * static_cast<double>(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return static_cast<double>(values[index]);
}

std::vector<float> deterministicVolumeSample(const std::vector<cv::Mat> &volume,
                                             size_t limit = 240000)
{
    size_t total = 0;
    for (const auto &slice : volume) total += slice.total();
    const size_t stride = std::max<size_t>(1, (total + limit - 1) / limit);

    std::vector<float> sample;
    sample.reserve(std::min(total, limit));
    size_t linearIndex = 0;
    for (const auto &slice : volume)
    {
        cv::Mat asFloat;
        slice.convertTo(asFloat, CV_32F);
        for (int y = 0; y < asFloat.rows; ++y)
        {
            const float *row = asFloat.ptr<float>(y);
            for (int x = 0; x < asFloat.cols; ++x, ++linearIndex)
            {
                if ((linearIndex % stride) == 0 && std::isfinite(row[x]))
                    sample.push_back(row[x]);
            }
        }
    }
    return sample;
}

cv::Mat normalizedMaximumProjection(const std::vector<cv::Mat> &volume,
                                    double low,
                                    double high)
{
    cv::Mat projection;
    for (const auto &slice : volume)
    {
        cv::Mat asFloat;
        slice.convertTo(asFloat, CV_32F);
        if (projection.empty()) projection = asFloat.clone();
        else cv::max(projection, asFloat, projection);
    }
    if (projection.empty()) return projection;

    const double scale = 1.0 / std::max(high - low, kEpsilon);
    projection = (projection - low) * scale;
    cv::max(projection, 0.0, projection);
    cv::min(projection, 1.0, projection);
    return projection;
}

cv::Mat normalizedNonnegativeImage(const cv::Mat &input)
{
    if (input.empty()) return {};
    std::vector<float> sample;
    const size_t stride = std::max<size_t>(1, input.total() / 80000);
    size_t linearIndex = 0;
    for (int y = 0; y < input.rows; ++y)
    {
        const float *row = input.ptr<float>(y);
        for (int x = 0; x < input.cols; ++x, ++linearIndex)
            if ((linearIndex % stride) == 0 && std::isfinite(row[x]))
                sample.push_back(std::max(0.0f, row[x]));
    }
    double high = percentile(std::move(sample), 0.995);
    if (high <= kEpsilon)
    {
        double ignoredMinimum = 0.0;
        cv::minMaxLoc(input, &ignoredMinimum, &high);
    }
    cv::Mat normalized;
    input.convertTo(normalized, CV_32F, 1.0 / std::max(high, kEpsilon));
    cv::max(normalized, 0.0, normalized);
    cv::min(normalized, 1.0, normalized);
    return normalized;
}

struct ProjectionEvidence
{
    cv::Mat normalizedMagnitude;
    double foregroundFraction = 0.0;
    double largestComponentFraction = 0.0;
    double polarityBalance = 0.0;
};

struct AcquisitionPaddingEvidence
{
    int lateralSideCount = 0;
    double totalWidthFraction = 0.0;
    double maximumWidthFraction = 0.0;
    double maximumTransitionConfidence = 0.0;
};

AcquisitionPaddingEvidence lateralAcquisitionPaddingEvidence(
    const std::vector<cv::Mat> &volume,
    double low,
    double high)
{
    AcquisitionPaddingEvidence result;
    if (volume.empty() || volume.front().empty()) return result;

    const int rows = volume.front().rows;
    const int cols = volume.front().cols;
    const double span = std::max(high - low, kEpsilon);
    const double darkLimit = low + 0.02 * span;

    // Camera exports can contain constant black strips outside the acquired
    // field. Their sharp transition creates a bright local-contrast ridge, so
    // the runtime selector measures all four lateral sides directly from raw
    // voxels. No path, frame number or dataset label participates here.
    const auto inspectSide = [&](bool alongX, bool fromHigh) {
        const int length = alongX ? cols : rows;
        const int crossLength = alongX ? rows : cols;
        const int maxDepth = std::max(2, std::min(length / 8, 64));
        std::vector<double> darkFractions;
        std::vector<double> means;
        darkFractions.reserve(maxDepth + 3);
        means.reserve(maxDepth + 3);
        for (int depth = 0; depth < std::min(length, maxDepth + 3); ++depth)
        {
            const int coordinate = fromHigh ? length - 1 - depth : depth;
            size_t dark = 0;
            size_t finite = 0;
            double sum = 0.0;
            for (const auto &slice : volume)
            {
                cv::Mat asFloat;
                slice.convertTo(asFloat, CV_32F);
                for (int cross = 0; cross < crossLength; ++cross)
                {
                    const float value = alongX
                        ? asFloat.at<float>(cross, coordinate)
                        : asFloat.at<float>(coordinate, cross);
                    if (!std::isfinite(value)) continue;
                    ++finite;
                    sum += value;
                    if (value <= darkLimit) ++dark;
                }
            }
            const double denominator = std::max<size_t>(1, finite);
            darkFractions.push_back(dark / denominator);
            means.push_back(sum / denominator);
        }

        int paddingWidth = 0;
        while (paddingWidth < maxDepth &&
               paddingWidth < static_cast<int>(darkFractions.size()) &&
               darkFractions[paddingWidth] >= 0.985)
        {
            ++paddingWidth;
        }
        if (paddingWidth < 2 || paddingWidth >= maxDepth ||
            paddingWidth + 2 >= static_cast<int>(means.size())) return;

        const double interiorDark = (darkFractions[paddingWidth] +
            darkFractions[paddingWidth + 1] +
            darkFractions[paddingWidth + 2]) / 3.0;
        const double interiorMean = (means[paddingWidth] +
            means[paddingWidth + 1] + means[paddingWidth + 2]) / 3.0;
        const double paddingMean = std::accumulate(
            means.begin(), means.begin() + paddingWidth, 0.0) / paddingWidth;
        const double normalizedJump = (interiorMean - paddingMean) / span;
        const double transitionConfidence = std::clamp(
            std::min((0.985 - interiorDark) / 0.20,
                     normalizedJump / 0.20), 0.0, 1.0);
        if (interiorDark > 0.90 || normalizedJump < 0.05 ||
            transitionConfidence < 0.25) return;

        const double widthFraction = static_cast<double>(paddingWidth) / length;
        ++result.lateralSideCount;
        result.totalWidthFraction += widthFraction;
        result.maximumWidthFraction = std::max(
            result.maximumWidthFraction, widthFraction);
        result.maximumTransitionConfidence = std::max(
            result.maximumTransitionConfidence, transitionConfidence);
    };

    inspectSide(true, false);
    inspectSide(true, true);
    inspectSide(false, false);
    inspectSide(false, true);
    return result;
}

double foregroundThreshold(const cv::Mat &normalizedProjection);
double largestComponentFraction(const cv::Mat &mask);

ProjectionEvidence localProjectionEvidence(const cv::Mat &projection)
{
    ProjectionEvidence evidence;
    if (projection.empty()) return evidence;
    const double sigma = std::max(
        3.0, static_cast<double>(std::min(projection.rows, projection.cols)) / 24.0);
    cv::Mat background;
    cv::GaussianBlur(projection, background, cv::Size(), sigma, sigma,
                     cv::BORDER_REFLECT101);
    cv::Mat positive, negative;
    cv::max(projection - background, 0.0, positive);
    cv::max(background - projection, 0.0, negative);
    const cv::Mat magnitude = positive + negative;
    evidence.normalizedMagnitude = normalizedNonnegativeImage(magnitude);

    const double positiveMass = cv::sum(positive)[0];
    const double negativeMass = cv::sum(negative)[0];
    evidence.polarityBalance = (positiveMass - negativeMass) /
        std::max(positiveMass + negativeMass, kEpsilon);
    const double threshold = foregroundThreshold(evidence.normalizedMagnitude);
    cv::Mat mask;
    cv::compare(evidence.normalizedMagnitude, threshold, mask, cv::CMP_GE);
    evidence.foregroundFraction = evidence.normalizedMagnitude.empty() ? 0.0 :
        static_cast<double>(cv::countNonZero(mask)) /
            evidence.normalizedMagnitude.total();
    evidence.largestComponentFraction = largestComponentFraction(mask);
    return evidence;
}

ProjectionEvidence zRangeProjectionEvidence(const std::vector<cv::Mat> &volume,
                                             double low,
                                             double high)
{
    ProjectionEvidence evidence;
    if (volume.empty()) return evidence;
    cv::Mat minimum, maximum;
    for (const auto &slice : volume)
    {
        cv::Mat asFloat;
        slice.convertTo(asFloat, CV_32F);
        if (minimum.empty())
        {
            minimum = asFloat.clone();
            maximum = asFloat.clone();
        }
        else
        {
            cv::min(minimum, asFloat, minimum);
            cv::max(maximum, asFloat, maximum);
        }
    }
    cv::Mat range = (maximum - minimum) /
        std::max(high - low, kEpsilon);
    evidence.normalizedMagnitude = normalizedNonnegativeImage(range);
    const double threshold = foregroundThreshold(evidence.normalizedMagnitude);
    cv::Mat mask;
    cv::compare(evidence.normalizedMagnitude, threshold, mask, cv::CMP_GE);
    evidence.foregroundFraction = evidence.normalizedMagnitude.empty() ? 0.0 :
        static_cast<double>(cv::countNonZero(mask)) /
            evidence.normalizedMagnitude.total();
    evidence.largestComponentFraction = largestComponentFraction(mask);
    return evidence;
}

double foregroundThreshold(const cv::Mat &normalizedProjection)
{
    cv::Mat asByte;
    normalizedProjection.convertTo(asByte, CV_8U, 255.0);
    cv::Mat ignored;
    const double thresholdByte = cv::threshold(
        asByte, ignored, 0.0, 255.0, cv::THRESH_BINARY | cv::THRESH_OTSU);
    return std::clamp(thresholdByte / 255.0, 0.08, 0.92);
}

struct SpatialShape
{
    double foregroundFraction = 0.0;
    double elongation = 1.0;
    double flatness = 1.0;
    double dispersion = 0.0;
    double coreFraction = 0.0;
    double shellFraction = 0.0;
    double hollowness = 0.0;
    double radialCompactness = 0.0;
};

SpatialShape foregroundSpatialShape(const std::vector<cv::Mat> &volume,
                                    double low,
                                    double high,
                                    double projectionThreshold)
{
    SpatialShape shape;
    if (volume.empty() || volume.front().empty()) return shape;

    const int slices = static_cast<int>(volume.size());
    const int rows = volume.front().rows;
    const int cols = volume.front().cols;
    const double intensityThreshold = low + projectionThreshold * (high - low);
    const size_t totalVoxelCount = static_cast<size_t>(slices) * rows * cols;
    const size_t stride = std::max<size_t>(
        1, (totalVoxelCount + 299999) / 300000);
    const double xyScale = 1.0 / std::max(1, std::min(rows, cols));
    const double zScale = 1.0 / std::max(1, slices - 1);

    struct WeightedPoint
    {
        cv::Vec3d position;
        double mass = 0.0;
    };
    std::vector<WeightedPoint> points;
    points.reserve(std::min<size_t>(totalVoxelCount / stride, 300000));
    size_t sampled = 0;
    size_t foreground = 0;
    size_t linearIndex = 0;
    for (int z = 0; z < slices; ++z)
    {
        cv::Mat asFloat;
        volume[static_cast<size_t>(z)].convertTo(asFloat, CV_32F);
        for (int y = 0; y < rows; ++y)
        {
            const float *row = asFloat.ptr<float>(y);
            for (int x = 0; x < cols; ++x, ++linearIndex)
            {
                if ((linearIndex % stride) != 0 || !std::isfinite(row[x])) continue;
                ++sampled;
                if (row[x] < intensityThreshold) continue;
                ++foreground;
                const double normalizedMass = std::clamp(
                    (static_cast<double>(row[x]) - low) /
                        std::max(high - low, kEpsilon),
                    0.0, 1.0);
                points.push_back({
                    cv::Vec3d(
                        (static_cast<double>(x) - 0.5 * (cols - 1)) * xyScale,
                        (static_cast<double>(y) - 0.5 * (rows - 1)) * xyScale,
                        (static_cast<double>(z) - 0.5 * (slices - 1)) * zScale),
                    std::max(normalizedMass, kEpsilon)
                });
            }
        }
    }
    shape.foregroundFraction = sampled > 0
        ? static_cast<double>(foreground) / sampled : 0.0;
    if (points.size() < 12) return shape;

    cv::Vec3d mean(0.0, 0.0, 0.0);
    double totalMass = 0.0;
    for (const auto &point : points)
    {
        mean += point.mass * point.position;
        totalMass += point.mass;
    }
    mean *= 1.0 / std::max(totalMass, kEpsilon);

    cv::Matx33d covariance = cv::Matx33d::zeros();
    for (const auto &point : points)
    {
        const cv::Vec3d delta = point.position - mean;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                covariance(i, j) += point.mass * delta[i] * delta[j];
    }
    covariance *= 1.0 / std::max(totalMass, kEpsilon);

    cv::Mat eigenvalues;
    cv::Mat eigenvectors;
    cv::eigen(cv::Mat(covariance), eigenvalues, eigenvectors);
    const double lambda0 = std::max(eigenvalues.at<double>(0), kEpsilon);
    const double lambda1 = std::max(eigenvalues.at<double>(1), kEpsilon);
    const double lambda2 = std::max(eigenvalues.at<double>(2), kEpsilon);
    shape.elongation = std::sqrt(lambda0 / lambda1);
    shape.flatness = std::sqrt(lambda1 / lambda2);
    shape.dispersion = std::sqrt(lambda0 + lambda1 + lambda2);

    std::vector<double> radii;
    radii.reserve(points.size());
    for (const auto &point : points)
    {
        const cv::Vec3d delta = point.position - mean;
        double squaredRadius = 0.0;
        for (int axis = 0; axis < 3; ++axis)
        {
            const double projection =
                eigenvectors.at<double>(axis, 0) * delta[0] +
                eigenvectors.at<double>(axis, 1) * delta[1] +
                eigenvectors.at<double>(axis, 2) * delta[2];
            const double lambda = std::max(eigenvalues.at<double>(axis), kEpsilon);
            squaredRadius += projection * projection / lambda;
        }
        radii.push_back(std::sqrt(std::max(0.0, squaredRadius)));
    }
    std::vector<double> sortedRadii = radii;
    const size_t q90Index = static_cast<size_t>(0.90 * (sortedRadii.size() - 1));
    std::nth_element(sortedRadii.begin(), sortedRadii.begin() + q90Index,
                     sortedRadii.end());
    const double q90 = std::max(sortedRadii[q90Index], kEpsilon);
    double coreMass = 0.0;
    double shellMass = 0.0;
    double radialMean = 0.0;
    double radialSecondMoment = 0.0;
    for (size_t index = 0; index < radii.size(); ++index)
    {
        const double normalized = radii[index] / q90;
        const double mass = points[index].mass;
        if (normalized <= 0.45) coreMass += mass;
        if (normalized >= 0.70 && normalized <= 1.10) shellMass += mass;
        radialMean += mass * normalized;
        radialSecondMoment += mass * normalized * normalized;
    }
    shape.coreFraction = coreMass / std::max(totalMass, kEpsilon);
    shape.shellFraction = shellMass / std::max(totalMass, kEpsilon);
    shape.hollowness = (shape.shellFraction - shape.coreFraction) /
        std::max(shape.shellFraction + shape.coreFraction, kEpsilon);
    radialMean /= std::max(totalMass, kEpsilon);
    radialSecondMoment /= std::max(totalMass, kEpsilon);
    const double radialStd = std::sqrt(std::max(
        0.0, radialSecondMoment - radialMean * radialMean));
    shape.radialCompactness = 1.0 /
        (1.0 + radialStd / std::max(radialMean, kEpsilon));
    return shape;
}

double largestComponentFraction(const cv::Mat &mask)
{
    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(
        mask, labels, stats, centroids, 8, CV_32S);
    const int foregroundArea = cv::countNonZero(mask);
    if (foregroundArea <= 0 || count <= 1) return 0.0;
    int largest = 0;
    for (int label = 1; label < count; ++label)
        largest = std::max(largest, stats.at<int>(label, cv::CC_STAT_AREA));
    return static_cast<double>(largest) / foregroundArea;
}

struct BlobFeatures
{
    double countPerMegapixel = 0.0;
    double medianRelativeRadius = 0.0;
    double scaleAgreement = 0.0;
};

BlobFeatures multiScaleBlobFeatures(const cv::Mat &projection)
{
    BlobFeatures result;
    if (projection.empty()) return result;
    const int minDimension = std::max(1, std::min(projection.rows, projection.cols));
    const double megapixels = std::max(
        1.0e-6, static_cast<double>(projection.total()) / 1.0e6);
    const std::array<double, 4> sigmas = {
        std::max(1.0, minDimension / 128.0),
        std::max(1.5, minDimension / 64.0),
        std::max(2.0, minDimension / 32.0),
        std::max(3.0, minDimension / 16.0)};

    std::vector<int> counts;
    cv::Mat bestResponse = cv::Mat::zeros(projection.size(), CV_32F);
    cv::Mat bestRadius = cv::Mat::zeros(projection.size(), CV_32F);
    for (double sigma : sigmas)
    {
        cv::Mat blurred, laplacian, response;
        cv::GaussianBlur(projection, blurred, cv::Size(), sigma, sigma,
                         cv::BORDER_REFLECT101);
        cv::Laplacian(blurred, laplacian, CV_32F, 3, 1.0, 0.0,
                      cv::BORDER_REFLECT101);
        response = -laplacian * static_cast<float>(sigma * sigma);
        cv::max(response, 0.0, response);

        std::vector<float> responseSample;
        const size_t stride = std::max<size_t>(1, response.total() / 60000);
        size_t index = 0;
        for (int y = 0; y < response.rows; ++y)
        {
            const float *row = response.ptr<float>(y);
            for (int x = 0; x < response.cols; ++x, ++index)
                if ((index % stride) == 0) responseSample.push_back(row[x]);
        }
        const double highResponse = std::max(
            0.002, percentile(std::move(responseSample), 0.985));
        cv::Mat dilated, maxima;
        cv::dilate(response, dilated,
                   cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
        cv::compare(response, dilated - 1.0e-7, maxima, cv::CMP_GE);
        cv::Mat strong;
        cv::compare(response, highResponse, strong, cv::CMP_GT);
        cv::bitwise_and(maxima, strong, maxima);
        // Collapse a flat maximum plateau to one blob. Counting plateau pixels
        // would make the fingerprint depend on raster sampling rather than
        // biological object scale.
        cv::Mat maximaLabels;
        const int count = std::max(
            0, cv::connectedComponents(maxima, maximaLabels, 8, CV_32S) - 1);
        counts.push_back(count);

        cv::Mat better;
        cv::compare(response, bestResponse, better, cv::CMP_GT);
        response.copyTo(bestResponse, better);
        bestRadius.setTo(sigma * std::sqrt(2.0), better);
    }

    std::vector<float> bestSample;
    const size_t sampleStride = std::max<size_t>(1, bestResponse.total() / 80000);
    size_t linearIndex = 0;
    for (int y = 0; y < bestResponse.rows; ++y)
    {
        const float *row = bestResponse.ptr<float>(y);
        for (int x = 0; x < bestResponse.cols; ++x, ++linearIndex)
            if ((linearIndex % sampleStride) == 0) bestSample.push_back(row[x]);
    }
    const double combinedThreshold = std::max(
        0.002, percentile(std::move(bestSample), 0.985));
    cv::Mat combinedDilated, combinedMaxima, strong;
    cv::dilate(bestResponse, combinedDilated,
               cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
    cv::compare(bestResponse, combinedDilated - 1.0e-7,
                combinedMaxima, cv::CMP_GE);
    cv::compare(bestResponse, combinedThreshold, strong, cv::CMP_GT);
    cv::bitwise_and(combinedMaxima, strong, combinedMaxima);

    struct Candidate
    {
        int x = 0;
        int y = 0;
        double response = 0.0;
        double radius = 0.0;
    };
    std::vector<Candidate> candidates;
    for (int y = 0; y < combinedMaxima.rows; ++y)
    {
        const uchar *maskRow = combinedMaxima.ptr<uchar>(y);
        const float *responseRow = bestResponse.ptr<float>(y);
        const float *radiusRow = bestRadius.ptr<float>(y);
        for (int x = 0; x < combinedMaxima.cols; ++x)
            if (maskRow[x] != 0)
                candidates.push_back({x, y, responseRow[x], radiusRow[x]});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
        [](const Candidate &lhs, const Candidate &rhs) {
            return lhs.response > rhs.response;
        });
    std::vector<Candidate> accepted;
    accepted.reserve(candidates.size());
    for (const Candidate &candidate : candidates)
    {
        bool overlaps = false;
        for (const Candidate &existing : accepted)
        {
            const double dx = candidate.x - existing.x;
            const double dy = candidate.y - existing.y;
            const double exclusionRadius = std::max(
                2.0, 0.60 * std::max(candidate.radius, existing.radius));
            if (dx * dx + dy * dy < exclusionRadius * exclusionRadius)
            {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) accepted.push_back(candidate);
    }
    result.countPerMegapixel = accepted.size() / megapixels;
    std::vector<double> radii;
    radii.reserve(accepted.size());
    for (const Candidate &candidate : accepted) radii.push_back(candidate.radius);
    if (!radii.empty())
    {
        const size_t middle = radii.size() / 2;
        std::nth_element(radii.begin(), radii.begin() + middle, radii.end());
        result.medianRelativeRadius = radii[middle] / minDimension;
    }

    const int maxCount = *std::max_element(counts.begin(), counts.end());
    const int minCount = *std::min_element(counts.begin(), counts.end());
    result.scaleAgreement = maxCount > 0
        ? static_cast<double>(minCount) / maxCount : 0.0;
    return result;
}

double intervalScore(double value,
                     const StandaloneProfileShadowFeatureRule &rule)
{
    if (value >= rule.minValue && value <= rule.maxValue) return 1.0;
    const double distance = value < rule.minValue
        ? rule.minValue - value : value - rule.maxValue;
    if (rule.softMargin <= 0.0) return 0.0;
    return std::clamp(1.0 - distance / rule.softMargin, 0.0, 1.0);
}

std::string compactNumber(double value)
{
    std::ostringstream out;
    out << std::setprecision(6) << finiteOr(value);
    return out.str();
}

std::vector<cv::Mat> loadRawVolume(const std::filesystem::path &imageFile)
{
    if (!std::filesystem::exists(imageFile))
        throw std::runtime_error("shadow router input image does not exist");

    std::vector<cv::Mat> input;
    const std::string extension = imageFile.extension().string();
    if (extension == ".tif" || extension == ".tiff" ||
        extension == ".TIF" || extension == ".TIFF")
    {
        cv::imreadmulti(imageFile.string(), input,
                        cv::IMREAD_ANYDEPTH | cv::IMREAD_GRAYSCALE);
    }
    else
    {
        cv::Mat image = cv::imread(
            imageFile.string(), cv::IMREAD_ANYDEPTH | cv::IMREAD_GRAYSCALE);
        if (!image.empty()) input.push_back(image);
    }
    if (input.empty())
        throw std::runtime_error("shadow router could not read input image");
    return input;
}

} // namespace

namespace StandaloneProfileShadowRouter
{

StandaloneProfileShadowFingerprint computeImageFingerprint(
    const std::vector<cv::Mat> &volume)
{
    StandaloneProfileShadowFingerprint fingerprint;
    if (volume.empty() || volume.front().empty()) return fingerprint;
    fingerprint.slices = static_cast<int>(volume.size());
    fingerprint.rows = volume.front().rows;
    fingerprint.cols = volume.front().cols;

    const std::vector<float> sample = deterministicVolumeSample(volume);
    const double p01 = percentile(sample, 0.01);
    const double p50 = percentile(sample, 0.50);
    const double p90 = percentile(sample, 0.90);
    const double p99 = percentile(sample, 0.99);
    const double p995 = percentile(sample, 0.995);
    const double dynamicRange = std::max(p995 - p01, kEpsilon);
    const cv::Mat projection = normalizedMaximumProjection(volume, p01, p995);
    const double threshold = foregroundThreshold(projection);
    cv::Mat projectionMask;
    cv::compare(projection, threshold, projectionMask, cv::CMP_GE);

    const SpatialShape spatial = foregroundSpatialShape(
        volume, p01, p995, threshold);
    const ProjectionEvidence local = localProjectionEvidence(projection);
    const ProjectionEvidence zRange = zRangeProjectionEvidence(
        volume, p01, p995);
    const AcquisitionPaddingEvidence padding =
        lateralAcquisitionPaddingEvidence(volume, p01, p995);
    // The local magnitude is invariant to bright-on-dark versus dark-on-bright
    // acquisition. This prevents high-pedestal volumes from becoming a false
    // 95% biological foreground merely because their polarity is different.
    const BlobFeatures blobs = multiScaleBlobFeatures(local.normalizedMagnitude);
    const double projectionForeground = projection.empty() ? 0.0 :
        static_cast<double>(cv::countNonZero(projectionMask)) / projection.total();

    fingerprint.features = {
        {"image_slice_count", static_cast<double>(fingerprint.slices)},
        {"image_xy_aspect", fingerprint.rows > 0
            ? static_cast<double>(fingerprint.cols) / fingerprint.rows : 0.0},
        {"intensity_log_dynamic_range", std::log10(dynamicRange + 1.0)},
        {"intensity_median_position", (p50 - p01) / dynamicRange},
        {"intensity_upper_tail_position", (p99 - p90) / dynamicRange},
        {"projection_foreground_fraction", projectionForeground},
        {"projection_largest_component_fraction",
            largestComponentFraction(projectionMask)},
        {"foreground_voxel_fraction", spatial.foregroundFraction},
        {"foreground_global_elongation", spatial.elongation},
        {"foreground_global_flatness", spatial.flatness},
        {"foreground_global_dispersion", spatial.dispersion},
        {"foreground_core_fraction", spatial.coreFraction},
        {"foreground_shell_fraction", spatial.shellFraction},
        {"foreground_hollowness", spatial.hollowness},
        {"foreground_radial_compactness", spatial.radialCompactness},
        {"local_contrast_projection_foreground_fraction",
            local.foregroundFraction},
        {"local_contrast_projection_largest_component_fraction",
            local.largestComponentFraction},
        {"local_contrast_projection_polarity_balance",
            local.polarityBalance},
        {"multiscale_blob_count_per_megapixel", blobs.countPerMegapixel},
        {"multiscale_blob_median_relative_radius", blobs.medianRelativeRadius},
        {"multiscale_blob_scale_agreement", blobs.scaleAgreement},
        {"z_range_projection_foreground_fraction", zRange.foregroundFraction},
        {"z_range_projection_largest_component_fraction",
            zRange.largestComponentFraction},
        {"acquisition_lateral_padding_side_count",
            static_cast<double>(padding.lateralSideCount)},
        {"acquisition_lateral_padding_total_width_fraction",
            padding.totalWidthFraction},
        {"acquisition_lateral_padding_max_width_fraction",
            padding.maximumWidthFraction},
        {"acquisition_lateral_padding_transition_confidence",
            padding.maximumTransitionConfidence}
    };
    return fingerprint;
}

std::map<std::string, double> computePilotFeatures(
    const std::vector<StandaloneProfileShadowPilotCell> &cells,
    int rows,
    int cols,
    int slices)
{
    std::map<std::string, double> features;
    features["pilot_candidate_count"] = static_cast<double>(cells.size());
    const double megapixels = std::max(
        1.0e-6, static_cast<double>(rows) * cols / 1.0e6);
    features["pilot_candidate_count_per_megapixel"] = cells.size() / megapixels;
    if (cells.empty()) return features;

    std::vector<double> radii;
    std::vector<double> axisRatios;
    std::vector<double> nearest;
    radii.reserve(cells.size());
    axisRatios.reserve(cells.size());
    nearest.reserve(cells.size());
    const double minDimension = std::max(1, std::min(rows, cols));
    const double diagonal = std::sqrt(
        static_cast<double>(rows) * rows + static_cast<double>(cols) * cols +
        static_cast<double>(std::max(1, slices)) * std::max(1, slices));
    for (size_t i = 0; i < cells.size(); ++i)
    {
        const auto &cell = cells[i];
        const double geometricRadius = std::cbrt(std::max(
            0.0, cell.majorRadius * cell.bRadius * cell.minorRadius));
        radii.push_back(geometricRadius / minDimension);
        axisRatios.push_back(cell.minorRadius /
            std::max(cell.majorRadius, kEpsilon));
        double best = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < cells.size(); ++j)
        {
            if (i == j) continue;
            const double dx = cells[i].x - cells[j].x;
            const double dy = cells[i].y - cells[j].y;
            const double dz = cells[i].z - cells[j].z;
            best = std::min(best, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        if (std::isfinite(best)) nearest.push_back(best / diagonal);
    }
    auto median = [](std::vector<double> values) {
        if (values.empty()) return 0.0;
        const size_t middle = values.size() / 2;
        std::nth_element(values.begin(), values.begin() + middle, values.end());
        return values[middle];
    };
    features["pilot_median_relative_radius"] = median(std::move(radii));
    features["pilot_median_minor_major_ratio"] = median(std::move(axisRatios));
    features["pilot_median_nn_relative"] = median(std::move(nearest));
    return features;
}

StandaloneProfileShadowOutcome scoreProfiles(
    const StandaloneProfileShadowRouterConfig &config,
    const StandaloneProfileShadowFingerprint &fingerprint,
    const std::map<std::string, double> &pilotFeatures)
{
    StandaloneProfileShadowOutcome outcome;
    std::map<std::string, double> observed = fingerprint.features;
    if (config.usePilotMetrics)
        observed.insert(pilotFeatures.begin(), pilotFeatures.end());

    for (const auto &profile : config.profiles)
    {
        StandaloneProfileShadowProfileScore score;
        score.profile = profile.profile;
        score.configuredFeatureCount = static_cast<int>(profile.features.size());
        double totalWeight = 0.0;
        double observedWeight = 0.0;
        double weightedScore = 0.0;
        for (const auto &rule : profile.features)
        {
            const double weight = std::max(0.0, rule.weight);
            totalWeight += weight;
            const auto found = observed.find(rule.feature);
            if (found == observed.end() || !std::isfinite(found->second))
            {
                score.evidence.push_back(rule.feature + "=missing");
                continue;
            }
            ++score.observedFeatureCount;
            observedWeight += weight;
            const double featureScore = intervalScore(found->second, rule);
            weightedScore += weight * featureScore;
            score.evidence.push_back(
                rule.feature + "=" + compactNumber(found->second) +
                ":score=" + compactNumber(featureScore));
        }
        score.evidenceCoverage = totalWeight > 0.0
            ? observedWeight / totalWeight : 0.0;
        score.rawScore = observedWeight > 0.0
            ? weightedScore / observedWeight : 0.0;
        const double requiredCoverage = profile.minEvidenceCoverage >= 0.0
            ? profile.minEvidenceCoverage : config.minEvidenceCoverage;
        score.sufficientEvidence = totalWeight > 0.0 &&
            score.evidenceCoverage + kEpsilon >= requiredCoverage;
        score.adjustedScore = score.sufficientEvidence
            ? score.rawScore : score.rawScore * score.evidenceCoverage;
        outcome.scores.push_back(std::move(score));
    }

    std::stable_sort(outcome.scores.begin(), outcome.scores.end(),
        [](const auto &lhs, const auto &rhs) {
            if (lhs.sufficientEvidence != rhs.sufficientEvidence)
                return lhs.sufficientEvidence > rhs.sufficientEvidence;
            if (std::abs(lhs.adjustedScore - rhs.adjustedScore) > kEpsilon)
                return lhs.adjustedScore > rhs.adjustedScore;
            return lhs.profile < rhs.profile;
        });

    if (outcome.scores.empty())
    {
        outcome.reason = "no_shadow_profile_rules";
        return outcome;
    }
    const auto &winner = outcome.scores.front();
    const double runnerUp = outcome.scores.size() > 1
        ? outcome.scores[1].adjustedScore : 0.0;
    outcome.winningMargin = winner.adjustedScore - runnerUp;
    if (!winner.sufficientEvidence)
    {
        outcome.reason = "insufficient_evidence";
        return outcome;
    }
    if (winner.adjustedScore + kEpsilon < config.minRecommendedScore)
    {
        outcome.reason = "low_absolute_score";
        return outcome;
    }
    if (outcome.scores.size() > 1 &&
        outcome.winningMargin + kEpsilon < config.ambiguityMargin)
    {
        outcome.reason = "winning_margin_too_small";
        return outcome;
    }
    outcome.recommendedProfile = winner.profile;
    outcome.ambiguous = false;
    outcome.reason = "evidence_supported_recommendation";
    return outcome;
}

void observeAndLog(const std::filesystem::path &imageFile,
                   const std::vector<StandaloneProfileShadowPilotCell> &cells,
                   const StandaloneProfileShadowRouterConfig &config,
                   std::ostream &out,
                   std::ostream &warningOut) noexcept
{
    if (!config.enabled) return;
    try
    {
        const std::vector<cv::Mat> volume = loadRawVolume(imageFile);
        const StandaloneProfileShadowFingerprint fingerprint =
            computeImageFingerprint(volume);
        const auto pilot = computePilotFeatures(
            cells, fingerprint.rows, fingerprint.cols, fingerprint.slices);
        const StandaloneProfileShadowOutcome outcome =
            scoreProfiles(config, fingerprint, pilot);

        out << "[CellLumen Standalone Profile Shadow]"
            << " enabled=1"
            << " observer_only=1"
            << " config_changed=0"
            << " output_changed=0"
            << " recommended="
            << (outcome.recommendedProfile.empty() ? "none" : outcome.recommendedProfile)
            << " ambiguous=" << (outcome.ambiguous ? 1 : 0)
            << " reason=" << outcome.reason
            << " winning_margin=" << compactNumber(outcome.winningMargin)
            << '\n';
        out << "[CellLumen Standalone Profile Shadow Fingerprint]";
        for (const auto &feature : fingerprint.features)
            out << ' ' << feature.first << '=' << compactNumber(feature.second);
        for (const auto &feature : pilot)
            out << ' ' << feature.first << '=' << compactNumber(feature.second);
        out << '\n';
        for (const auto &score : outcome.scores)
        {
            out << "[CellLumen Standalone Profile Shadow Score]"
                << " profile=" << score.profile
                << " adjusted=" << compactNumber(score.adjustedScore)
                << " raw=" << compactNumber(score.rawScore)
                << " coverage=" << compactNumber(score.evidenceCoverage)
                << " sufficient=" << (score.sufficientEvidence ? 1 : 0)
                << " observed=" << score.observedFeatureCount
                << " configured=" << score.configuredFeatureCount;
            for (const auto &evidence : score.evidence)
                out << " evidence=" << evidence;
            out << '\n';
        }
    }
    catch (const std::exception &error)
    {
        // Failure of an observer must never turn a successful segmentation
        // into a failed standalone command.
        warningOut << "[WARN] CellLumen standalone profile shadow skipped: "
                   << error.what()
                   << " config_changed=0 output_changed=0\n";
    }
    catch (...)
    {
        // Keep the same fail-open guarantee for non-standard exceptions. The
        // legacy CSV was already completed before this observer was called.
        warningOut << "[WARN] CellLumen standalone profile shadow skipped: "
                   << "unknown observer failure"
                   << " config_changed=0 output_changed=0\n";
    }
}

} // namespace StandaloneProfileShadowRouter
