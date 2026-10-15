#include "TemporalMedianPeakRescue.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>

namespace
{

constexpr int kMaxSequenceFrames = 15;

double percentile(std::vector<float> values, double percentile100)
{
    if (values.empty()) return 0.0;
    const double q = std::clamp(percentile100, 0.0, 100.0) / 100.0;
    const std::size_t index = std::min(
        values.size() - 1,
        static_cast<std::size_t>(std::floor(q * static_cast<double>(values.size() - 1))));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

bool consistentVolume(const std::vector<cv::Mat> &volume,
                      int slices,
                      int rows,
                      int cols)
{
    if (static_cast<int>(volume.size()) != slices) return false;
    for (const cv::Mat &slice : volume)
    {
        if (slice.empty() || slice.rows != rows || slice.cols != cols) return false;
    }
    return true;
}

std::vector<cv::Mat> normalizeVolume(
    const std::vector<cv::Mat> &raw,
    const TemporalMedianPeakRescueBounds &requestedBounds,
    const TemporalMedianPeakRescueConfig &config)
{
    if (raw.empty() || raw.front().empty()) return {};
    const int rows = raw.front().rows;
    const int cols = raw.front().cols;
    const int minX = std::clamp(requestedBounds.minX, 0, cols - 1);
    const int maxX = std::clamp(
        requestedBounds.maxX >= 0 ? requestedBounds.maxX : cols - 1,
        minX,
        cols - 1);
    const int minY = std::clamp(requestedBounds.minY, 0, rows - 1);
    const int maxY = std::clamp(
        requestedBounds.maxY >= 0 ? requestedBounds.maxY : rows - 1,
        minY,
        rows - 1);

    std::vector<cv::Mat> converted;
    converted.reserve(raw.size());
    std::vector<float> values;
    values.reserve(raw.size() * static_cast<std::size_t>(maxY - minY + 1) *
                   static_cast<std::size_t>(maxX - minX + 1));
    for (const cv::Mat &slice : raw)
    {
        cv::Mat floatSlice;
        slice.convertTo(floatSlice, CV_32F);
        converted.push_back(floatSlice);
        for (int y = minY; y <= maxY; ++y)
        {
            const float *row = floatSlice.ptr<float>(y);
            for (int x = minX; x <= maxX; ++x)
            {
                if (std::isfinite(row[x])) values.push_back(row[x]);
            }
        }
    }
    if (values.empty()) return {};
    const double low = percentile(values, config.normalizeLowPercentile);
    const double high = percentile(std::move(values), config.normalizeHighPercentile);
    const double scale = 1.0 / std::max(1.0, high - low);
    for (cv::Mat &slice : converted)
    {
        slice = (slice - low) * scale;
        cv::max(slice, 0.0, slice);
        cv::min(slice, 3.0, slice);
    }
    return converted;
}

std::vector<double> gaussianKernel(double sigma)
{
    if (!(sigma > 1.0e-6)) return {1.0};
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<std::size_t>(2 * radius + 1));
    double total = 0.0;
    for (int offset = -radius; offset <= radius; ++offset)
    {
        const double weight = std::exp(
            -0.5 * static_cast<double>(offset * offset) / (sigma * sigma));
        kernel[static_cast<std::size_t>(offset + radius)] = weight;
        total += weight;
    }
    for (double &weight : kernel) weight /= total;
    return kernel;
}

std::vector<cv::Mat> gaussianVolume(const std::vector<cv::Mat> &volume,
                                    double sigmaXy,
                                    double sigmaZ)
{
    std::vector<cv::Mat> xy;
    xy.reserve(volume.size());
    for (const cv::Mat &slice : volume)
    {
        cv::Mat blurred;
        if (sigmaXy > 1.0e-6)
            cv::GaussianBlur(slice, blurred, cv::Size(), sigmaXy, sigmaXy,
                             cv::BORDER_REPLICATE);
        else
            blurred = slice.clone();
        xy.push_back(std::move(blurred));
    }
    const std::vector<double> kernel = gaussianKernel(sigmaZ);
    const int radius = static_cast<int>(kernel.size() / 2);
    std::vector<cv::Mat> result;
    result.reserve(xy.size());
    for (int z = 0; z < static_cast<int>(xy.size()); ++z)
    {
        cv::Mat blurred = cv::Mat::zeros(xy.front().size(), CV_32F);
        for (int offset = -radius; offset <= radius; ++offset)
        {
            const int sourceZ = std::clamp(z + offset, 0,
                                           static_cast<int>(xy.size()) - 1);
            blurred += xy[static_cast<std::size_t>(sourceZ)] *
                kernel[static_cast<std::size_t>(offset + radius)];
        }
        result.push_back(std::move(blurred));
    }
    return result;
}

std::vector<cv::Mat> dogVolume(const std::vector<cv::Mat> &volume,
                               double signalSigmaXy,
                               double signalSigmaZ,
                               double backgroundSigmaXy,
                               double backgroundSigmaZ)
{
    std::vector<cv::Mat> signal = gaussianVolume(
        volume, signalSigmaXy, signalSigmaZ);
    std::vector<cv::Mat> background = gaussianVolume(
        volume, backgroundSigmaXy, backgroundSigmaZ);
    for (std::size_t z = 0; z < signal.size(); ++z)
        signal[z] -= background[z];
    return signal;
}

std::vector<cv::Mat> medianVolume(
    const std::vector<std::vector<cv::Mat>> &volumes)
{
    if (volumes.empty()) return {};
    const int slices = static_cast<int>(volumes.front().size());
    const int rows = volumes.front().front().rows;
    const int cols = volumes.front().front().cols;
    std::vector<cv::Mat> result;
    result.reserve(static_cast<std::size_t>(slices));
    for (int z = 0; z < slices; ++z)
        result.emplace_back(rows, cols, CV_32F);
    std::array<float, kMaxSequenceFrames> samples{};
    const int count = static_cast<int>(volumes.size());
    for (int z = 0; z < slices; ++z)
    {
        for (int y = 0; y < rows; ++y)
        {
            float *output = result[static_cast<std::size_t>(z)].ptr<float>(y);
            for (int x = 0; x < cols; ++x)
            {
                for (int frame = 0; frame < count; ++frame)
                    samples[static_cast<std::size_t>(frame)] =
                        volumes[static_cast<std::size_t>(frame)]
                               [static_cast<std::size_t>(z)].ptr<float>(y)[x];
                std::nth_element(samples.begin(), samples.begin() + count / 2,
                                 samples.begin() + count);
                output[x] = samples[static_cast<std::size_t>(count / 2)];
            }
        }
    }
    return result;
}

double physicalDistance(const TemporalMedianPeakCandidate &candidate,
                        const TemporalMedianPeakExistingCenter &center,
                        double zScaling)
{
    const double dx = candidate.x - center.x;
    const double dy = candidate.y - center.y;
    const double dz = (candidate.zRaw - center.zRaw) * zScaling;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double physicalDistance(const TemporalMedianPeakCandidate &left,
                        const TemporalMedianPeakCandidate &right,
                        double zScaling)
{
    const double dx = left.x - right.x;
    const double dy = left.y - right.y;
    const double dz = (left.zRaw - right.zRaw) * zScaling;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

std::vector<TemporalMedianPeakCandidate> localMaxima(
    const std::vector<cv::Mat> &score,
    const TemporalMedianPeakRescueBounds &requestedBounds,
    int radiusXy,
    int radiusZ,
    bool coarseScale,
    int *rawCount)
{
    std::vector<TemporalMedianPeakCandidate> candidates;
    if (score.empty() || score.front().empty()) return candidates;
    const int slices = static_cast<int>(score.size());
    const int rows = score.front().rows;
    const int cols = score.front().cols;
    const int minX = std::clamp(requestedBounds.minX, 0, cols - 1);
    const int maxX = std::clamp(
        requestedBounds.maxX >= 0 ? requestedBounds.maxX : cols - 1,
        minX,
        cols - 1);
    const int minY = std::clamp(requestedBounds.minY, 0, rows - 1);
    const int maxY = std::clamp(
        requestedBounds.maxY >= 0 ? requestedBounds.maxY : rows - 1,
        minY,
        rows - 1);
    const int xyRadius = std::max(0, radiusXy);
    const int zRadius = std::max(0, radiusZ);
    const cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_RECT, cv::Size(2 * xyRadius + 1, 2 * xyRadius + 1));
    std::vector<cv::Mat> xyMax(score.size());
    for (std::size_t z = 0; z < score.size(); ++z)
        cv::dilate(score[z], xyMax[z], kernel, cv::Point(-1, -1), 1,
                   cv::BORDER_REPLICATE);
    for (int z = 0; z < slices; ++z)
    {
        cv::Mat neighborhood = xyMax[static_cast<std::size_t>(z)].clone();
        for (int offset = -zRadius; offset <= zRadius; ++offset)
        {
            const int otherZ = std::clamp(z + offset, 0, slices - 1);
            cv::max(neighborhood, xyMax[static_cast<std::size_t>(otherZ)],
                    neighborhood);
        }
        for (int y = minY; y <= maxY; ++y)
        {
            const float *valueRow = score[static_cast<std::size_t>(z)].ptr<float>(y);
            const float *maxRow = neighborhood.ptr<float>(y);
            for (int x = minX; x <= maxX; ++x)
            {
                const float value = valueRow[x];
                if (!(value > 0.0f) || value + 1.0e-7f < maxRow[x]) continue;
                TemporalMedianPeakCandidate candidate;
                candidate.x = static_cast<double>(x);
                candidate.y = static_cast<double>(y);
                candidate.zRaw = static_cast<double>(z);
                candidate.score = static_cast<double>(value);
                candidate.coarseScale = coarseScale;
                candidates.push_back(candidate);
            }
        }
    }
    if (rawCount) *rawCount = static_cast<int>(candidates.size());
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto &a,
                                                              const auto &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.zRaw != b.zRaw) return a.zRaw < b.zRaw;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    return candidates;
}

void annotateEvidence(
    std::vector<TemporalMedianPeakCandidate> &candidates,
    const std::vector<std::vector<cv::Mat>> &fineResponses,
    const std::vector<cv::Mat> &fineMedian,
    const std::vector<cv::Mat> &coarseMedian,
    int targetFrameIndex,
    int supportRadiusXy,
    int supportRadiusZ,
    double zScaling)
{
    if (fineResponses.empty() || fineMedian.empty() || coarseMedian.empty()) return;
    const int slices = static_cast<int>(fineMedian.size());
    const int rows = fineMedian.front().rows;
    const int cols = fineMedian.front().cols;
    const int xyRadius = std::max(1, supportRadiusXy);
    const int zRadius = std::max(0, supportRadiusZ);
    std::vector<double> frameValues;
    frameValues.reserve(fineResponses.size());
    std::vector<std::array<double, 3>> localPeakPositions;
    localPeakPositions.reserve(fineResponses.size());
    for (auto &candidate : candidates)
    {
        const int x = std::clamp(static_cast<int>(std::lround(candidate.x)), 0, cols - 1);
        const int y = std::clamp(static_cast<int>(std::lround(candidate.y)), 0, rows - 1);
        const int z = std::clamp(static_cast<int>(std::lround(candidate.zRaw)), 0, slices - 1);
        candidate.broadScore = coarseMedian[static_cast<std::size_t>(z)].ptr<float>(y)[x];
        candidate.targetScore = fineResponses[static_cast<std::size_t>(
            std::clamp(targetFrameIndex, 0,
                       static_cast<int>(fineResponses.size()) - 1))]
                [static_cast<std::size_t>(z)].ptr<float>(y)[x];

        frameValues.clear();
        int positiveFrames = 0;
        int peakFrames = 0;
        localPeakPositions.clear();
        for (const auto &frame : fineResponses)
        {
            const double value = frame[static_cast<std::size_t>(z)].ptr<float>(y)[x];
            frameValues.push_back(value);
            if (value > 0.0) ++positiveFrames;
            double localMaximum = -std::numeric_limits<double>::infinity();
            std::array<double, 3> localPeak{
                static_cast<double>(x), static_cast<double>(y),
                static_cast<double>(z) * zScaling};
            for (int otherZ = std::max(0, z - zRadius);
                 otherZ <= std::min(slices - 1, z + zRadius); ++otherZ)
            {
                for (int otherY = std::max(0, y - xyRadius);
                     otherY <= std::min(rows - 1, y + xyRadius); ++otherY)
                {
                    const float *row = frame[static_cast<std::size_t>(otherZ)]
                        .ptr<float>(otherY);
                    for (int otherX = std::max(0, x - xyRadius);
                         otherX <= std::min(cols - 1, x + xyRadius); ++otherX)
                    {
                        const int dx = otherX - x;
                        const int dy = otherY - y;
                        if (dx * dx + dy * dy > xyRadius * xyRadius) continue;
                        if (row[otherX] <= localMaximum) continue;
                        localMaximum = row[otherX];
                        localPeak = {static_cast<double>(otherX),
                                     static_cast<double>(otherY),
                                     static_cast<double>(otherZ) * zScaling};
                    }
                }
            }
            if (value > 0.0 && value >= 0.5 * localMaximum) ++peakFrames;
            localPeakPositions.push_back(localPeak);
        }
        candidate.positiveFrameFraction =
            static_cast<double>(positiveFrames) / fineResponses.size();
        candidate.peakFrameFraction =
            static_cast<double>(peakFrames) / fineResponses.size();
        std::vector<double> deviations;
        deviations.reserve(frameValues.size());
        for (const double value : frameValues)
            deviations.push_back(std::abs(value - candidate.score));
        const std::size_t middle = deviations.size() / 2;
        std::nth_element(deviations.begin(), deviations.begin() + middle,
                         deviations.end());
        candidate.temporalMadRatio = deviations[middle] /
            std::max(1.0e-9, std::abs(candidate.score));

        std::array<double, 3> meanPosition{};
        const double meanTime = 0.5 * static_cast<double>(
            localPeakPositions.size() - 1);
        for (const auto &position : localPeakPositions)
            for (int axis = 0; axis < 3; ++axis)
                meanPosition[static_cast<std::size_t>(axis)] +=
                    position[static_cast<std::size_t>(axis)];
        for (double &coordinate : meanPosition)
            coordinate /= static_cast<double>(localPeakPositions.size());
        double timeVariance = 0.0;
        std::array<double, 3> slope{};
        for (int frameIndex = 0;
             frameIndex < static_cast<int>(localPeakPositions.size()); ++frameIndex)
        {
            const double centeredTime = static_cast<double>(frameIndex) - meanTime;
            timeVariance += centeredTime * centeredTime;
            for (int axis = 0; axis < 3; ++axis)
                slope[static_cast<std::size_t>(axis)] += centeredTime *
                    (localPeakPositions[static_cast<std::size_t>(frameIndex)]
                        [static_cast<std::size_t>(axis)] -
                     meanPosition[static_cast<std::size_t>(axis)]);
        }
        if (timeVariance > 0.0)
            for (double &component : slope) component /= timeVariance;
        double squaredResidual = 0.0;
        double pathLength = 0.0;
        for (int frameIndex = 0;
             frameIndex < static_cast<int>(localPeakPositions.size()); ++frameIndex)
        {
            const double centeredTime = static_cast<double>(frameIndex) - meanTime;
            for (int axis = 0; axis < 3; ++axis)
            {
                const double residual =
                    localPeakPositions[static_cast<std::size_t>(frameIndex)]
                        [static_cast<std::size_t>(axis)] -
                    (meanPosition[static_cast<std::size_t>(axis)] +
                     slope[static_cast<std::size_t>(axis)] * centeredTime);
                squaredResidual += residual * residual;
            }
            if (frameIndex == 0) continue;
            double squaredStep = 0.0;
            for (int axis = 0; axis < 3; ++axis)
            {
                const double delta =
                    localPeakPositions[static_cast<std::size_t>(frameIndex)]
                        [static_cast<std::size_t>(axis)] -
                    localPeakPositions[static_cast<std::size_t>(frameIndex - 1)]
                        [static_cast<std::size_t>(axis)];
                squaredStep += delta * delta;
            }
            pathLength += std::sqrt(squaredStep);
        }
        candidate.trajectoryResidual = std::sqrt(
            squaredResidual / static_cast<double>(localPeakPositions.size()));
        const double timeSpan = static_cast<double>(
            std::max<std::size_t>(1, localPeakPositions.size() - 1));
        candidate.trajectorySpan = timeSpan * std::sqrt(
            slope[0] * slope[0] + slope[1] * slope[1] + slope[2] * slope[2]);
        candidate.trajectoryEfficiency = pathLength > 1.0e-9
            ? candidate.trajectorySpan / pathLength : 0.0;

        int positiveSupport = 0;
        int totalSupport = 0;
        for (int otherZ = std::max(0, z - zRadius);
             otherZ <= std::min(slices - 1, z + zRadius); ++otherZ)
        {
            for (int otherY = std::max(0, y - xyRadius);
                 otherY <= std::min(rows - 1, y + xyRadius); ++otherY)
            {
                const float *row = fineMedian[static_cast<std::size_t>(otherZ)]
                    .ptr<float>(otherY);
                for (int otherX = std::max(0, x - xyRadius);
                     otherX <= std::min(cols - 1, x + xyRadius); ++otherX)
                {
                    const int dx = otherX - x;
                    const int dy = otherY - y;
                    if (dx * dx + dy * dy > xyRadius * xyRadius) continue;
                    ++totalSupport;
                    if (row[otherX] > 0.0f) ++positiveSupport;
                }
            }
        }
        candidate.localPositiveFraction = totalSupport > 0
            ? static_cast<double>(positiveSupport) / totalSupport : 0.0;
    }
}

void appendDistinct(std::vector<TemporalMedianPeakCandidate> &output,
                    const std::vector<TemporalMedianPeakCandidate> &ranked,
                    const std::vector<TemporalMedianPeakExistingCenter> &existing,
                    double zScaling,
                    double minDistance,
                    int maxAdded)
{
    int added = 0;
    for (const auto &candidate : ranked)
    {
        if (added >= std::max(0, maxAdded)) break;
        bool near = false;
        for (const auto &center : existing)
        {
            if (physicalDistance(candidate, center, zScaling) < minDistance)
            {
                near = true;
                break;
            }
        }
        if (near) continue;
        // Keep independently ranked local maxima distinct here. A close
        // coarse maximum may be the only visible center of a true pair whose
        // fine-scale list was filled by texture. The spatial maximum filters
        // already provide within-scale NMS, and this terminal recall stage has
        // no later count deletion that could restore an incorrectly removed
        // member.
        output.push_back(candidate);
        ++added;
    }
}

double median(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    if (values.size() % 2 != 0) return values[middle];
    const double upper = values[middle];
    std::nth_element(values.begin(), values.begin() + middle - 1,
                     values.begin() + middle);
    return 0.5 * (values[middle - 1] + upper);
}

double quantile(std::vector<double> values, double fraction)
{
    if (values.empty()) return 0.0;
    const double q = std::clamp(fraction, 0.0, 1.0);
    const std::size_t index = std::min(
        values.size() - 1,
        static_cast<std::size_t>(std::floor(
            q * static_cast<double>(values.size() - 1))));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return values[index];
}

bool robustUpperGapCutoff(const std::vector<double> &input,
                          double madMultiplier,
                          int minPool,
                          double *cutoff,
                          int *clusterSize)
{
    if (input.size() < 2) return false;
    std::vector<double> sorted = input;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    std::vector<double> gaps;
    gaps.reserve(sorted.size() - 1);
    for (std::size_t index = 0; index + 1 < sorted.size(); ++index)
        gaps.push_back(sorted[index] - sorted[index + 1]);
    const double gapMedian = median(gaps);
    std::vector<double> deviations;
    deviations.reserve(gaps.size());
    for (const double gap : gaps)
        deviations.push_back(std::abs(gap - gapMedian));
    const double gapMad = 1.4826 * median(std::move(deviations));
    const auto largest = std::max_element(gaps.begin(), gaps.end());
    const std::size_t largestIndex = static_cast<std::size_t>(
        std::distance(gaps.begin(), largest));
    const bool stablePool = static_cast<int>(sorted.size()) >=
        std::max(2, minPool);
    const double significantGap = gapMedian +
        std::max(0.0, madMultiplier) * gapMad;
    const bool separatesUpperTail = largestIndex + 1 <=
        std::max<std::size_t>(1, sorted.size() / 2);
    const bool significant = stablePool
        ? *largest > significantGap
        : *largest > std::max(0.15 * std::abs(sorted.front()), significantGap);
    if (!separatesUpperTail || !significant) return false;
    if (cutoff)
        *cutoff = 0.5 * (sorted[largestIndex] + sorted[largestIndex + 1]);
    if (clusterSize) *clusterSize = static_cast<int>(largestIndex + 1);
    return true;
}

const TemporalMedianPeakCandidate *strongestNearby(
    const std::vector<TemporalMedianPeakCandidate> &ranked,
    const TemporalMedianPeakCandidate &anchor,
    double zScaling,
    double maxDistance,
    int *rank)
{
    const TemporalMedianPeakCandidate *best = nullptr;
    int index = 0;
    for (const auto &candidate : ranked)
    {
        ++index;
        if (physicalDistance(candidate, anchor, zScaling) > maxDistance) continue;
        if (!best || candidate.score > best->score)
        {
            best = &candidate;
            if (rank) *rank = index;
        }
    }
    return best;
}

void annotateSupportEvidence(
    TemporalMedianPeakCandidate &candidate,
    const std::vector<cv::Mat> &rawMedian,
    const std::vector<cv::Mat> &coarseMedian,
    double zScaling,
    double thresholdFraction)
{
    if (rawMedian.empty() || coarseMedian.empty()) return;
    const int slices = static_cast<int>(rawMedian.size());
    const int rows = rawMedian.front().rows;
    const int cols = rawMedian.front().cols;
    const int centerX = std::clamp(
        static_cast<int>(std::lround(candidate.x)), 0, cols - 1);
    const int centerY = std::clamp(
        static_cast<int>(std::lround(candidate.y)), 0, rows - 1);
    const int centerZ = std::clamp(
        static_cast<int>(std::lround(candidate.zRaw)), 0, slices - 1);

    std::vector<float> inner;
    std::vector<float> shell;
    const int rawRadiusXy = 22;
    const int rawRadiusZ = std::max(1,
        static_cast<int>(std::ceil(22.0 / zScaling)));
    for (int z = std::max(0, centerZ - rawRadiusZ);
         z <= std::min(slices - 1, centerZ + rawRadiusZ); ++z)
    {
        for (int y = std::max(0, centerY - rawRadiusXy);
             y <= std::min(rows - 1, centerY + rawRadiusXy); ++y)
        {
            const float *row = rawMedian[static_cast<std::size_t>(z)].ptr<float>(y);
            for (int x = std::max(0, centerX - rawRadiusXy);
                 x <= std::min(cols - 1, centerX + rawRadiusXy); ++x)
            {
                const double dx = x - centerX;
                const double dy = y - centerY;
                const double dz = (z - centerZ) * zScaling;
                const double squaredDistance = dx * dx + dy * dy + dz * dz;
                if (squaredDistance <= 100.0) inner.push_back(row[x]);
                else if (squaredDistance >= 196.0 && squaredDistance <= 484.0)
                    shell.push_back(row[x]);
            }
        }
    }
    if (!inner.empty() && !shell.empty())
    {
        const double shellMedian = percentile(shell, 50.0);
        std::vector<float> deviations;
        deviations.reserve(shell.size());
        for (const float value : shell)
            deviations.push_back(static_cast<float>(std::abs(value - shellMedian)));
        const double noise = 1.4826 * percentile(std::move(deviations), 50.0);
        const double innerHigh = percentile(std::move(inner), 90.0);
        candidate.rawRobustSnr = (innerHigh - shellMedian) /
            std::max(0.01, noise);
    }

    const int supportRadiusXy = 20;
    const int supportRadiusZ = std::max(1,
        static_cast<int>(std::ceil(20.0 / zScaling)));
    const int minX = std::max(0, centerX - supportRadiusXy);
    const int maxX = std::min(cols - 1, centerX + supportRadiusXy);
    const int minY = std::max(0, centerY - supportRadiusXy);
    const int maxY = std::min(rows - 1, centerY + supportRadiusXy);
    const int minZ = std::max(0, centerZ - supportRadiusZ);
    const int maxZ = std::min(slices - 1, centerZ + supportRadiusZ);
    const int width = maxX - minX + 1;
    const int height = maxY - minY + 1;
    const int depth = maxZ - minZ + 1;
    const auto offset = [width, height, minX, minY, minZ](int x, int y, int z) {
        return ((z - minZ) * height + (y - minY)) * width + (x - minX);
    };
    std::vector<unsigned char> visited(
        static_cast<std::size_t>(width * height * depth), 0);
    std::vector<std::array<int, 3>> queue;
    queue.reserve(4096);
    const double threshold = std::max(
        0.0, thresholdFraction * std::max(0.0, candidate.broadScore));
    if (coarseMedian[static_cast<std::size_t>(centerZ)].ptr<float>(centerY)[centerX]
        >= threshold)
    {
        queue.push_back({centerX, centerY, centerZ});
        visited[static_cast<std::size_t>(offset(centerX, centerY, centerZ))] = 1;
    }
    int supportMinX = centerX;
    int supportMaxX = centerX;
    int supportMinY = centerY;
    int supportMaxY = centerY;
    int supportMinZ = centerZ;
    int supportMaxZ = centerZ;
    for (std::size_t head = 0; head < queue.size(); ++head)
    {
        const auto point = queue[head];
        supportMinX = std::min(supportMinX, point[0]);
        supportMaxX = std::max(supportMaxX, point[0]);
        supportMinY = std::min(supportMinY, point[1]);
        supportMaxY = std::max(supportMaxY, point[1]);
        supportMinZ = std::min(supportMinZ, point[2]);
        supportMaxZ = std::max(supportMaxZ, point[2]);
        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0 && dz == 0) continue;
            const int x = point[0] + dx;
            const int y = point[1] + dy;
            const int z = point[2] + dz;
            if (x < minX || x > maxX || y < minY || y > maxY ||
                z < minZ || z > maxZ) continue;
            const std::size_t index = static_cast<std::size_t>(offset(x, y, z));
            if (visited[index]) continue;
            visited[index] = 1;
            if (coarseMedian[static_cast<std::size_t>(z)].ptr<float>(y)[x]
                < threshold) continue;
            queue.push_back({x, y, z});
        }
    }
    candidate.supportVoxelCount = static_cast<int>(queue.size());
    const double spanX = supportMaxX - supportMinX;
    const double spanY = supportMaxY - supportMinY;
    const double spanZ = (supportMaxZ - supportMinZ) * zScaling;
    candidate.supportPhysicalSpan = std::max({spanX, spanY, spanZ});
    const double boundingVolume = (spanX + 1.0) * (spanY + 1.0) *
        (spanZ + zScaling);
    candidate.supportBoundingBoxDensity = boundingVolume > 0.0
        ? static_cast<double>(candidate.supportVoxelCount) * zScaling /
              boundingVolume
        : 0.0;
    double supportWeight = 0.0;
    double weightedX = 0.0;
    double weightedY = 0.0;
    double weightedZ = 0.0;
    for (const auto &point : queue)
    {
        const double response = coarseMedian[static_cast<std::size_t>(point[2])]
            .ptr<float>(point[1])[point[0]];
        const double weight = std::max(1.0e-6, response - threshold);
        supportWeight += weight;
        weightedX += weight * point[0];
        weightedY += weight * point[1];
        weightedZ += weight * point[2];
    }
    if (supportWeight > 0.0)
    {
        candidate.supportMassCentroidX = weightedX / supportWeight;
        candidate.supportMassCentroidY = weightedY / supportWeight;
        candidate.supportMassCentroidZRaw = weightedZ / supportWeight;
    }
}

void selectEvidenceFilteredCandidates(
    TemporalMedianPeakRescueResult &result,
    const std::vector<TemporalMedianPeakCandidate> &fineCandidates,
    const std::vector<TemporalMedianPeakCandidate> &coarseCandidates,
    const std::vector<std::vector<TemporalMedianPeakCandidate>> &coarseByFrame,
    const std::vector<TemporalMedianPeakExistingCenter> &existing,
    const std::vector<cv::Mat> &rawMedian,
    const std::vector<cv::Mat> &coarseMedian,
    int targetFrameIndex,
    const TemporalMedianPeakRescueBounds &candidateBounds,
    double zScaling,
    const TemporalMedianPeakRescueConfig &config)
{
    std::vector<TemporalMedianPeakCandidate> eligible;
    const double crossScaleDistance = std::max(1.0, config.crossScaleMaxDistance);
    const double ownershipDistance = std::max(
        config.minExistingDistance, config.existingOwnershipDistance);
    const double rankFractionLimit = std::clamp(
        config.temporalRankFraction, 1.0e-6, 1.0);
    const double persistentFractionLimit = std::clamp(
        config.minPersistentFrameFraction, 0.0, 1.0);
    for (const auto &anchor : coarseCandidates)
    {
        TemporalMedianPeakCandidate auditCandidate = anchor;
        auditCandidate.boundaryDistance = std::min({
            anchor.x - candidateBounds.minX,
            static_cast<double>(candidateBounds.maxX) - anchor.x,
            anchor.y - candidateBounds.minY,
            static_cast<double>(candidateBounds.maxY) - anchor.y});
        bool owned = false;
        double nearestExistingDistance = std::numeric_limits<double>::infinity();
        for (const auto &center : existing)
        {
            const double distance = physicalDistance(anchor, center, zScaling);
            nearestExistingDistance = std::min(nearestExistingDistance, distance);
            double centerOwnershipDistance = ownershipDistance;
            if (config.adaptiveOwnershipBySupportRadius &&
                center.supportRadius > 0.0)
            {
                centerOwnershipDistance = std::clamp(
                    std::max(0.0, config.adaptiveOwnershipRadiusFraction) *
                        center.supportRadius,
                    std::max(0.0, config.minExistingDistance),
                    ownershipDistance);
            }
            if (distance < centerOwnershipDistance)
            {
                owned = true;
            }
        }
        auditCandidate.nearestExistingDistance = nearestExistingDistance;
        if (owned)
        {
            ++result.evidenceRejectedOwnedCount;
            if (!config.auditCandidateLedger &&
                !config.ownedZCorrectionEnabled) continue;
        }

        int fineRank = 0;
        const auto *fine = strongestNearby(
            fineCandidates, anchor, zScaling, crossScaleDistance, &fineRank);
        if (!fine)
        {
            ++result.evidenceRejectedCrossScaleCount;
            if (config.auditCandidateLedger)
            {
                auditCandidate.evidenceDisposition = 2;
                result.evidenceAuditCandidates.push_back(auditCandidate);
            }
            continue;
        }
        TemporalMedianPeakCandidate candidate = *fine;
        candidate.broadScore = anchor.score;
        candidate.nearestExistingDistance = nearestExistingDistance;
        candidate.boundaryDistance = auditCandidate.boundaryDistance;
        candidate.crossScaleDistance = physicalDistance(
            candidate, anchor, zScaling);

        std::vector<double> rankFractions;
        rankFractions.reserve(coarseByFrame.size());
        std::vector<std::array<double, 4>> coarseTrack;
        coarseTrack.reserve(coarseByFrame.size());
        std::vector<const TemporalMedianPeakCandidate *> anchoredFramePeaks(
            coarseByFrame.size(), nullptr);
        int persistentFrames = 0;
        for (std::size_t frameIndex = 0; frameIndex < coarseByFrame.size();
             ++frameIndex)
        {
            const auto &frameCandidates = coarseByFrame[frameIndex];
            int rank = 0;
            const auto *framePeak = strongestNearby(
                frameCandidates, anchor, zScaling, crossScaleDistance, &rank);
            const double fraction = framePeak && !frameCandidates.empty()
                ? static_cast<double>(rank) / frameCandidates.size() : 1.0;
            rankFractions.push_back(fraction);
            if (static_cast<int>(frameIndex) == targetFrameIndex)
            {
                candidate.targetCoarseRankFraction = fraction;
                if (framePeak)
                {
                    candidate.targetFrameX = framePeak->x;
                    candidate.targetFrameY = framePeak->y;
                    candidate.targetFrameZRaw = framePeak->zRaw;
                }
            }
            if (framePeak)
            {
                coarseTrack.push_back({static_cast<double>(frameIndex),
                                       framePeak->x, framePeak->y,
                                       framePeak->zRaw});
                anchoredFramePeaks[frameIndex] = framePeak;
            }
            if (fraction <= rankFractionLimit) ++persistentFrames;
        }
        candidate.coarseTrajectoryFrameCount = static_cast<int>(coarseTrack.size());
        if (!coarseTrack.empty())
        {
            double meanTime = 0.0;
            std::array<double, 3> meanPosition{};
            for (const auto &sample : coarseTrack)
            {
                meanTime += sample[0];
                meanPosition[0] += sample[1];
                meanPosition[1] += sample[2];
                meanPosition[2] += sample[3];
            }
            meanTime /= coarseTrack.size();
            for (double &value : meanPosition) value /= coarseTrack.size();
            double timeVariance = 0.0;
            std::array<double, 3> slope{};
            for (const auto &sample : coarseTrack)
            {
                const double centeredTime = sample[0] - meanTime;
                timeVariance += centeredTime * centeredTime;
                for (int axis = 0; axis < 3; ++axis)
                    slope[static_cast<std::size_t>(axis)] += centeredTime *
                        (sample[static_cast<std::size_t>(axis + 1)] -
                         meanPosition[static_cast<std::size_t>(axis)]);
            }
            if (timeVariance > 0.0)
                for (double &value : slope) value /= timeVariance;
            const double centeredTarget = targetFrameIndex - meanTime;
            candidate.projectedTargetX = meanPosition[0] + slope[0] * centeredTarget;
            candidate.projectedTargetY = meanPosition[1] + slope[1] * centeredTarget;
            candidate.projectedTargetZRaw = meanPosition[2] +
                slope[2] * centeredTarget;
            double squaredResidual = 0.0;
            double pathLength = 0.0;
            for (std::size_t sampleIndex = 0; sampleIndex < coarseTrack.size();
                 ++sampleIndex)
            {
                const auto &sample = coarseTrack[sampleIndex];
                const double centeredTime = sample[0] - meanTime;
                const double dx = sample[1] -
                    (meanPosition[0] + slope[0] * centeredTime);
                const double dy = sample[2] -
                    (meanPosition[1] + slope[1] * centeredTime);
                const double dz = (sample[3] -
                    (meanPosition[2] + slope[2] * centeredTime)) * zScaling;
                squaredResidual += dx * dx + dy * dy + dz * dz;
                if (sampleIndex == 0) continue;
                const auto &previous = coarseTrack[sampleIndex - 1];
                const double stepX = sample[1] - previous[1];
                const double stepY = sample[2] - previous[2];
                const double stepZ = (sample[3] - previous[3]) * zScaling;
                pathLength += std::sqrt(
                    stepX * stepX + stepY * stepY + stepZ * stepZ);
            }
            candidate.coarseTrajectoryResidual = std::sqrt(
                squaredResidual / coarseTrack.size());
            const double timeSpan = coarseTrack.back()[0] - coarseTrack.front()[0];
            const double displacement = std::abs(timeSpan) * std::sqrt(
                slope[0] * slope[0] + slope[1] * slope[1] +
                zScaling * zScaling * slope[2] * slope[2]);
            candidate.coarseTrajectoryEfficiency = pathLength > 1.0e-9
                ? displacement / pathLength : 0.0;
        }
        candidate.medianCoarseRankFraction = median(rankFractions);
        candidate.persistentCoarseFrameFraction = coarseByFrame.empty() ? 0.0 :
            static_cast<double>(persistentFrames) / coarseByFrame.size();
        if (config.auditCandidateLedger && !coarseByFrame.empty() &&
            (owned || candidate.medianCoarseRankFraction <=
                std::max(0.30, 10.0 * rankFractionLimit)))
        {
            int seedFrame = -1;
            double seedRankFraction = std::numeric_limits<double>::infinity();
            for (std::size_t frameIndex = 0; frameIndex < coarseByFrame.size();
                 ++frameIndex)
            {
                if (!anchoredFramePeaks[frameIndex]) continue;
                if (rankFractions[frameIndex] < seedRankFraction)
                {
                    seedRankFraction = rankFractions[frameIndex];
                    seedFrame = static_cast<int>(frameIndex);
                }
            }
            std::vector<const TemporalMedianPeakCandidate *> linkedPeaks(
                coarseByFrame.size(), nullptr);
            if (seedFrame >= 0)
                linkedPeaks[static_cast<std::size_t>(seedFrame)] =
                    anchoredFramePeaks[static_cast<std::size_t>(seedFrame)];
            const double linkDistance = std::sqrt(2.0) * crossScaleDistance;
            const auto linkDirection = [&](int begin, int end, int step) {
                for (int frameIndex = begin; frameIndex != end; frameIndex += step)
                {
                    const int previousIndex = frameIndex - step;
                    const auto *previous = linkedPeaks[static_cast<std::size_t>(
                        previousIndex)];
                    if (!previous) break;
                    double predictedX = previous->x;
                    double predictedY = previous->y;
                    double predictedZ = previous->zRaw;
                    const int priorIndex = previousIndex - step;
                    if (priorIndex >= 0 &&
                        priorIndex < static_cast<int>(linkedPeaks.size()) &&
                        linkedPeaks[static_cast<std::size_t>(priorIndex)])
                    {
                        const auto *prior = linkedPeaks[static_cast<std::size_t>(
                            priorIndex)];
                        predictedX += previous->x - prior->x;
                        predictedY += previous->y - prior->y;
                        predictedZ += previous->zRaw - prior->zRaw;
                    }
                    TemporalMedianPeakCandidate predicted;
                    predicted.x = predictedX;
                    predicted.y = predictedY;
                    predicted.zRaw = predictedZ;
                    const TemporalMedianPeakCandidate *best = nullptr;
                    double bestCost = std::numeric_limits<double>::infinity();
                    int rank = 0;
                    for (const auto &proposal : coarseByFrame[
                             static_cast<std::size_t>(frameIndex)])
                    {
                        ++rank;
                        const double previousDistance = physicalDistance(
                            proposal, *previous, zScaling);
                        if (previousDistance > linkDistance) continue;
                        const double predictionDistance = physicalDistance(
                            proposal, predicted, zScaling);
                        const double cost = predictionDistance / linkDistance +
                            0.15 * previousDistance / linkDistance +
                            0.03 * std::log1p(static_cast<double>(rank));
                        if (cost < bestCost)
                        {
                            bestCost = cost;
                            best = &proposal;
                        }
                    }
                    if (!best) break;
                    linkedPeaks[static_cast<std::size_t>(frameIndex)] = best;
                }
            };
            if (seedFrame >= 0)
            {
                linkDirection(seedFrame + 1,
                              static_cast<int>(coarseByFrame.size()), 1);
                linkDirection(seedFrame - 1, -1, -1);
            }
            std::vector<std::array<double, 4>> linkedTrack;
            for (std::size_t frameIndex = 0; frameIndex < linkedPeaks.size();
                 ++frameIndex)
            {
                const auto *peak = linkedPeaks[frameIndex];
                if (!peak) continue;
                linkedTrack.push_back({static_cast<double>(frameIndex), peak->x,
                                       peak->y, peak->zRaw});
            }
            candidate.linkedTrajectoryFrameCount = static_cast<int>(
                linkedTrack.size());
            if (targetFrameIndex >= 0 &&
                targetFrameIndex < static_cast<int>(linkedPeaks.size()) &&
                linkedPeaks[static_cast<std::size_t>(targetFrameIndex)])
            {
                const auto *targetPeak = linkedPeaks[static_cast<std::size_t>(
                    targetFrameIndex)];
                candidate.linkedTargetX = targetPeak->x;
                candidate.linkedTargetY = targetPeak->y;
                candidate.linkedTargetZRaw = targetPeak->zRaw;
            }
            if (!linkedTrack.empty())
            {
                double pathLength = 0.0;
                double squaredResidual = 0.0;
                for (std::size_t index = 1; index < linkedTrack.size(); ++index)
                {
                    const auto &previous = linkedTrack[index - 1];
                    const auto &current = linkedTrack[index];
                    const double dx = current[1] - previous[1];
                    const double dy = current[2] - previous[2];
                    const double dz = (current[3] - previous[3]) * zScaling;
                    pathLength += std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (index < 2) continue;
                    const auto &prior = linkedTrack[index - 2];
                    const double predictedX = 2.0 * previous[1] - prior[1];
                    const double predictedY = 2.0 * previous[2] - prior[2];
                    const double predictedZ = 2.0 * previous[3] - prior[3];
                    const double residualX = current[1] - predictedX;
                    const double residualY = current[2] - predictedY;
                    const double residualZ = (current[3] - predictedZ) * zScaling;
                    squaredResidual += residualX * residualX +
                        residualY * residualY + residualZ * residualZ;
                }
                candidate.linkedTrajectoryResidual = linkedTrack.size() > 2
                    ? std::sqrt(squaredResidual / (linkedTrack.size() - 2)) : 0.0;
                const auto &first = linkedTrack.front();
                const auto &last = linkedTrack.back();
                const double dx = last[1] - first[1];
                const double dy = last[2] - first[2];
                const double dz = (last[3] - first[3]) * zScaling;
                const double displacement = std::sqrt(
                    dx * dx + dy * dy + dz * dz);
                candidate.linkedTrajectoryEfficiency = pathLength > 1.0e-9
                    ? displacement / pathLength : 0.0;
            }
        }
        if (owned)
        {
            annotateSupportEvidence(candidate, rawMedian, coarseMedian, zScaling,
                                    std::clamp(config.supportThresholdFraction,
                                               0.05, 0.95));
            candidate.evidenceDisposition = 1;
            if (config.auditCandidateLedger || config.ownedZCorrectionEnabled)
                result.evidenceAuditCandidates.push_back(candidate);
            continue;
        }
        if (candidate.medianCoarseRankFraction > rankFractionLimit ||
            candidate.persistentCoarseFrameFraction < persistentFractionLimit)
        {
            ++result.evidenceRejectedPersistenceCount;
            if (config.auditCandidateLedger ||
                config.targetTrackScoreMadMultiplier >= 0.0)
            {
                candidate.evidenceDisposition = 3;
                result.evidenceAuditCandidates.push_back(candidate);
            }
            continue;
        }
        annotateSupportEvidence(candidate, rawMedian, coarseMedian, zScaling,
                                std::clamp(config.supportThresholdFraction,
                                           0.05, 0.95));
        if (!(candidate.rawRobustSnr > 0.0) || candidate.supportVoxelCount <= 0 ||
            !(candidate.supportPhysicalSpan > 0.0))
        {
            ++result.evidenceRejectedPersistenceCount;
            if (config.auditCandidateLedger)
            {
                candidate.evidenceDisposition = 4;
                result.evidenceAuditCandidates.push_back(candidate);
            }
            continue;
        }
        candidate.evidenceScore =
            -std::log(std::max(1.0e-9, candidate.medianCoarseRankFraction)) +
            2.0 * candidate.persistentCoarseFrameFraction +
            0.5 * std::log1p(candidate.rawRobustSnr) +
            0.15 * std::log1p(static_cast<double>(candidate.supportVoxelCount));
        if (config.auditCandidateLedger)
        {
            candidate.evidenceDisposition = 5;
            candidate.evidenceAuditIndex = static_cast<int>(
                result.evidenceAuditCandidates.size());
            result.evidenceAuditCandidates.push_back(candidate);
        }
        eligible.push_back(std::move(candidate));
    }

    if (config.minSupportSpanQuantile >= 0.0 && !eligible.empty())
    {
        std::vector<double> spans;
        spans.reserve(eligible.size());
        for (const auto &candidate : eligible)
            spans.push_back(candidate.supportPhysicalSpan);
        result.evidenceSupportSpanCutoff = quantile(
            std::move(spans), config.minSupportSpanQuantile);
        eligible.erase(std::remove_if(
            eligible.begin(), eligible.end(), [&](const auto &candidate) {
                if (candidate.supportPhysicalSpan + 1.0e-12 >=
                    result.evidenceSupportSpanCutoff) return false;
                ++result.evidenceRejectedShortSpanCount;
                if (candidate.evidenceAuditIndex >= 0)
                    result.evidenceAuditCandidates[static_cast<std::size_t>(
                        candidate.evidenceAuditIndex)].evidenceDisposition = 8;
                return true;
            }), eligible.end());
    }
    result.evidenceEligibleCount = static_cast<int>(eligible.size());
    if (eligible.empty()) return;

    std::vector<double> evidenceScores;
    evidenceScores.reserve(eligible.size());
    for (const auto &candidate : eligible)
        evidenceScores.push_back(candidate.evidenceScore);
    const double evidenceMedian = median(evidenceScores);
    std::vector<double> deviations;
    deviations.reserve(evidenceScores.size());
    for (const double score : evidenceScores)
        deviations.push_back(std::abs(score - evidenceMedian));
    const double evidenceMad = 1.4826 * median(std::move(deviations));
    std::vector<double> sortedScores = evidenceScores;
    std::sort(sortedScores.begin(), sortedScores.end(), std::greater<double>());
    result.evidenceScoreMin = sortedScores.back();
    result.evidenceScoreMedian = evidenceMedian;
    result.evidenceScoreMax = sortedScores.front();
    result.evidenceScoreMad = evidenceMad;
    result.evidenceNaturalClusterSize = 1;
    result.adaptiveEvidenceCutoff = sortedScores.front();
    if (sortedScores.size() >= 2)
    {
        std::vector<double> gaps;
        gaps.reserve(sortedScores.size() - 1);
        for (std::size_t index = 0; index + 1 < sortedScores.size(); ++index)
            gaps.push_back(sortedScores[index] - sortedScores[index + 1]);
        const double gapMedian = median(gaps);
        std::vector<double> gapDeviations;
        gapDeviations.reserve(gaps.size());
        for (const double gap : gaps)
            gapDeviations.push_back(std::abs(gap - gapMedian));
        const double gapMad = 1.4826 * median(std::move(gapDeviations));
        const auto largest = std::max_element(gaps.begin(), gaps.end());
        result.evidenceLargestGap = *largest;
        const std::size_t largestIndex = static_cast<std::size_t>(
            std::distance(gaps.begin(), largest));
        const bool enoughForStableGap = static_cast<int>(sortedScores.size()) >=
            std::max(2, config.adaptiveScoreMinPool);
        const double significantGap = gapMedian +
            std::max(0.0, config.adaptiveScoreMadMultiplier) * gapMad;
        const bool separatesUpperTail = largestIndex + 1 <=
            std::max<std::size_t>(1, sortedScores.size() / 2);
        if (separatesUpperTail &&
            ((enoughForStableGap && *largest > significantGap) ||
             (!enoughForStableGap &&
              *largest > std::max(0.15, significantGap))))
        {
            result.evidenceNaturalClusterSize =
                static_cast<int>(largestIndex + 1);
            result.adaptiveEvidenceCutoff = 0.5 *
                (sortedScores[largestIndex] + sortedScores[largestIndex + 1]);
        }
    }
    std::stable_sort(eligible.begin(), eligible.end(), [](const auto &left,
                                                           const auto &right) {
        if (left.evidenceScore != right.evidenceScore)
            return left.evidenceScore > right.evidenceScore;
        if (left.medianCoarseRankFraction != right.medianCoarseRankFraction)
            return left.medianCoarseRankFraction < right.medianCoarseRankFraction;
        return left.score > right.score;
    });
    const double competitionDistance = std::max(
        0.0, config.candidateCompetitionDistance);
    double distanceSupplementCutoff = std::numeric_limits<double>::infinity();
    if (config.supplementalDistanceMadMultiplier >= 0.0)
    {
        std::vector<double> distances;
        distances.reserve(eligible.size());
        for (const auto &candidate : eligible)
            distances.push_back(candidate.nearestExistingDistance);
        const double distanceMedian = median(distances);
        std::vector<double> distanceDeviations;
        distanceDeviations.reserve(distances.size());
        for (const double distance : distances)
            distanceDeviations.push_back(std::abs(distance - distanceMedian));
        const double distanceMad = 1.4826 * median(std::move(distanceDeviations));
        distanceSupplementCutoff = distanceMedian +
            config.supplementalDistanceMadMultiplier * distanceMad;
        result.evidenceDistanceSupplementCutoff = distanceSupplementCutoff;
    }
    double supportSupplementCutoff = std::numeric_limits<double>::infinity();
    if (config.supplementalSupportDensityMadMultiplier >= 0.0)
    {
        std::vector<double> densities;
        densities.reserve(eligible.size());
        for (const auto &candidate : eligible)
            densities.push_back(candidate.supportBoundingBoxDensity);
        const double densityMedian = median(densities);
        std::vector<double> densityDeviations;
        densityDeviations.reserve(densities.size());
        for (const double density : densities)
            densityDeviations.push_back(std::abs(density - densityMedian));
        const double densityMad = 1.4826 * median(std::move(densityDeviations));
        supportSupplementCutoff = densityMedian +
            config.supplementalSupportDensityMadMultiplier * densityMad;
        result.evidenceSupportSupplementCutoff = supportSupplementCutoff;
    }
    for (const auto &candidate : eligible)
    {
        const bool scoreSelected = candidate.evidenceScore + 1.0e-12 >=
            result.adaptiveEvidenceCutoff;
        const bool distanceSupplement = candidate.nearestExistingDistance +
            1.0e-12 >= distanceSupplementCutoff;
        const bool supportSupplement = candidate.supportBoundingBoxDensity +
            1.0e-12 >= supportSupplementCutoff;
        if (!scoreSelected && !distanceSupplement && !supportSupplement)
        {
            ++result.evidenceRejectedAdaptiveCount;
            continue;
        }
        bool competing = false;
        for (const auto &kept : result.candidates)
        {
            if (physicalDistance(candidate, kept, zScaling) < competitionDistance)
            {
                competing = true;
                break;
            }
        }
        if (competing)
        {
            ++result.evidenceCompetitionMergedCount;
            if (candidate.evidenceAuditIndex >= 0)
                result.evidenceAuditCandidates[static_cast<std::size_t>(
                    candidate.evidenceAuditIndex)].evidenceDisposition = 6;
            continue;
        }
        if (candidate.evidenceAuditIndex >= 0)
            result.evidenceAuditCandidates[static_cast<std::size_t>(
                candidate.evidenceAuditIndex)].evidenceDisposition = 0;
        TemporalMedianPeakCandidate published = candidate;
        if (config.supportMassRelocalization &&
            published.supportMassCentroidX >= 0.0)
        {
            published.x = published.supportMassCentroidX;
            published.y = published.supportMassCentroidY;
            published.zRaw = published.supportMassCentroidZRaw;
        }
        result.candidates.push_back(std::move(published));
        if (!scoreSelected && distanceSupplement)
            ++result.evidenceDistanceSupplementCount;
        if (!scoreSelected && !distanceSupplement && supportSupplement)
            ++result.evidenceSupportSupplementCount;
    }
}

void extractImageSupportedZCorrections(
    TemporalMedianPeakRescueResult &result,
    const std::vector<TemporalMedianPeakExistingCenter> &existing,
    double zScaling,
    const TemporalMedianPeakRescueConfig &config)
{
    if (!config.ownedZCorrectionEnabled || existing.empty() ||
        !(zScaling > 0.0)) return;

    struct Observation
    {
        TemporalMedianPeakCandidate candidate;
        double x = 0.0;
        double y = 0.0;
        double zRaw = 0.0;
        double quality = 0.0;
        int publishedIndex = -1;
    };
    std::vector<Observation> observations;
    observations.reserve(result.candidates.size() + 8);
    for (std::size_t index = 0; index < result.candidates.size(); ++index)
    {
        const auto &candidate = result.candidates[index];
        observations.push_back({candidate, candidate.x, candidate.y,
                                candidate.zRaw, candidate.evidenceScore,
                                static_cast<int>(index)});
    }
    const double rankLimit = std::clamp(
        config.temporalRankFraction, 1.0e-6, 1.0);
    const double persistenceLimit = std::clamp(
        config.minPersistentFrameFraction, 0.0, 1.0);
    for (const auto &candidate : result.evidenceAuditCandidates)
    {
        if (candidate.evidenceDisposition != 1 ||
            candidate.targetFrameX < 0.0 ||
            candidate.medianCoarseRankFraction > rankLimit ||
            candidate.persistentCoarseFrameFraction + 1.0e-12 <
                persistenceLimit ||
            candidate.positiveFrameFraction + 1.0e-12 < persistenceLimit ||
            candidate.peakFrameFraction + 1.0e-12 < 0.5 ||
            candidate.supportVoxelCount <= 0 ||
            !(candidate.supportPhysicalSpan > 0.0))
            continue;
        const double quality =
            -std::log(std::max(1.0e-9,
                               candidate.medianCoarseRankFraction)) +
            2.0 * candidate.persistentCoarseFrameFraction +
            0.5 * std::log1p(std::max(0.0, candidate.rawRobustSnr)) +
            0.15 * std::log1p(
                static_cast<double>(candidate.supportVoxelCount));
        observations.push_back({candidate, candidate.targetFrameX,
                                candidate.targetFrameY,
                                candidate.targetFrameZRaw, quality, -1});
    }
    if (observations.empty()) return;

    double spanCutoff = 0.0;
    if (config.minSupportSpanQuantile >= 0.0)
    {
        std::vector<double> spans;
        spans.reserve(observations.size());
        for (const auto &observation : observations)
            spans.push_back(observation.candidate.supportPhysicalSpan);
        spanCutoff = quantile(std::move(spans),
                              config.minSupportSpanQuantile);
    }

    struct CorrectionChoice
    {
        bool valid = false;
        double zRaw = 0.0;
        double quality = 0.0;
    };
    std::vector<CorrectionChoice> choices(existing.size());
    std::vector<bool> removePublished(result.candidates.size(), false);
    const double maxXyDistance = std::max(0.0, config.minExistingDistance);
    const double minScaledZShift = 0.5 * maxXyDistance;
    const double maxPhysicalDistance = std::max(
        config.existingOwnershipDistance,
        config.candidateCompetitionDistance);
    for (const auto &observation : observations)
    {
        if (observation.candidate.supportPhysicalSpan + 1.0e-12 < spanCutoff)
            continue;
        std::size_t nearestIndex = 0;
        double nearestXy = std::numeric_limits<double>::infinity();
        for (std::size_t index = 0; index < existing.size(); ++index)
        {
            const double dx = observation.x - existing[index].x;
            const double dy = observation.y - existing[index].y;
            const double distance = std::sqrt(dx * dx + dy * dy);
            if (distance < nearestXy)
            {
                nearestXy = distance;
                nearestIndex = index;
            }
        }
        const double scaledZShift = std::abs(
            observation.zRaw - existing[nearestIndex].zRaw) * zScaling;
        const double physicalDistance = std::sqrt(
            nearestXy * nearestXy + scaledZShift * scaledZShift);
        if (nearestXy > maxXyDistance ||
            scaledZShift + 1.0e-12 < minScaledZShift ||
            physicalDistance > maxPhysicalDistance)
            continue;
        if (observation.publishedIndex >= 0)
            removePublished[static_cast<std::size_t>(
                observation.publishedIndex)] = true;
        auto &choice = choices[nearestIndex];
        const double quality = observation.quality -
            0.05 * nearestXy - 0.01 * physicalDistance;
        if (!choice.valid || quality > choice.quality)
        {
            choice.valid = true;
            choice.zRaw = observation.zRaw;
            choice.quality = quality;
        }
    }
    for (std::size_t index = 0; index < choices.size(); ++index)
    {
        if (!choices[index].valid) continue;
        result.centerCorrections.push_back({index, choices[index].zRaw,
                                            choices[index].quality});
    }
    if (!removePublished.empty())
    {
        std::vector<TemporalMedianPeakCandidate> kept;
        kept.reserve(result.candidates.size());
        for (std::size_t index = 0; index < result.candidates.size(); ++index)
            if (!removePublished[index])
                kept.push_back(std::move(result.candidates[index]));
        result.candidates = std::move(kept);
    }
    result.evidenceZCorrectionCount = static_cast<int>(
        result.centerCorrections.size());
}

bool parseNumericStem(const std::filesystem::path &target,
                      std::string *prefix,
                      long long *number,
                      int *width)
{
    const std::string stem = target.stem().string();
    std::size_t begin = stem.size();
    while (begin > 0 && std::isdigit(static_cast<unsigned char>(stem[begin - 1])))
        --begin;
    if (begin == stem.size()) return false;
    *prefix = stem.substr(0, begin);
    *width = static_cast<int>(stem.size() - begin);
    try
    {
        *number = std::stoll(stem.substr(begin));
    }
    catch (...)
    {
        return false;
    }
    return true;
}

} // namespace

namespace TemporalMedianPeakRescue
{

TemporalMedianPeakRescueResult analyzeVolumes(
    const std::vector<std::vector<cv::Mat>> &rawFrames,
    int targetFrameIndex,
    const std::vector<TemporalMedianPeakExistingCenter> &existingCenters,
    double zScaling,
    const TemporalMedianPeakRescueBounds &bounds,
    const TemporalMedianPeakRescueConfig &config)
{
    TemporalMedianPeakRescueResult result;
    if (!config.enabled || rawFrames.empty() ||
        targetFrameIndex < 0 || targetFrameIndex >= static_cast<int>(rawFrames.size()) ||
        static_cast<int>(rawFrames.size()) < std::max(2, config.minFrames) ||
        static_cast<int>(rawFrames.size()) > kMaxSequenceFrames || !(zScaling > 0.0))
        return result;
    const int slices = static_cast<int>(rawFrames.front().size());
    if (slices <= 0 || rawFrames.front().front().empty()) return result;
    const int rows = rawFrames.front().front().rows;
    const int cols = rawFrames.front().front().cols;
    for (const auto &frame : rawFrames)
        if (!consistentVolume(frame, slices, rows, cols)) return result;

    result.sequenceFrameCount = static_cast<int>(rawFrames.size());
    result.targetFrameIndex = targetFrameIndex;
    std::vector<std::vector<cv::Mat>> working;
    working.reserve(rawFrames.size());
    for (const auto &frame : rawFrames)
    {
        auto normalized = normalizeVolume(frame, bounds, config);
        if (normalized.empty()) return TemporalMedianPeakRescueResult{};
        working.push_back(std::move(normalized));
    }
    const std::vector<cv::Mat> rawMedian = medianVolume(working);
    TemporalMedianPeakRescueBounds candidateBounds = bounds;
    const int margin = std::max(0, config.boundaryMargin);
    candidateBounds.minX += margin;
    candidateBounds.maxX = candidateBounds.maxX >= 0
        ? candidateBounds.maxX - margin : cols - 1 - margin;
    candidateBounds.minY += margin;
    candidateBounds.maxY = candidateBounds.maxY >= 0
        ? candidateBounds.maxY - margin : rows - 1 - margin;
    std::vector<std::vector<TemporalMedianPeakCandidate>> coarseByFrame;
    if (config.evidenceFilterEnabled)
    {
        coarseByFrame.reserve(working.size());
        for (const auto &normalized : working)
        {
            const auto frameCoarse = dogVolume(
                normalized,
                config.coarseSignalSigmaXy,
                config.coarseSignalSigmaZ,
                config.coarseBackgroundSigmaXy,
                config.coarseBackgroundSigmaZ);
            coarseByFrame.push_back(localMaxima(
                frameCoarse, candidateBounds,
                std::max(config.localMaxRadiusXy,
                         static_cast<int>(std::ceil(config.coarseSignalSigmaXy))),
                config.localMaxRadiusZ, true, nullptr));
        }
    }
    for (auto &frame : working)
    {
        frame = dogVolume(frame,
                          config.signalSigmaXy,
                          config.signalSigmaZ,
                          config.backgroundSigmaXy,
                          config.backgroundSigmaZ);
    }
    const std::vector<cv::Mat> fineMedian = medianVolume(working);

    const std::vector<cv::Mat> coarse = dogVolume(
        rawMedian,
        config.coarseSignalSigmaXy,
        config.coarseSignalSigmaZ,
        config.coarseBackgroundSigmaXy,
        config.coarseBackgroundSigmaZ);
    auto fineCandidates = localMaxima(
        fineMedian, candidateBounds, config.localMaxRadiusXy, config.localMaxRadiusZ,
        false, &result.fineLocalMaximumCount);
    auto coarseCandidates = localMaxima(
        coarse, candidateBounds,
        std::max(config.localMaxRadiusXy,
                 static_cast<int>(std::ceil(config.coarseSignalSigmaXy))),
        config.localMaxRadiusZ,
        true, &result.coarseLocalMaximumCount);
    if (config.evidenceFilterEnabled)
    {
        selectEvidenceFilteredCandidates(
            result, fineCandidates, coarseCandidates, coarseByFrame,
            existingCenters, rawMedian, coarse, targetFrameIndex,
            candidateBounds, zScaling, config);
    }
    else
    {
        const double minDistance = std::max(0.0, config.minExistingDistance);
        appendDistinct(result.candidates, fineCandidates, existingCenters,
                       zScaling, minDistance, config.maxAdded);
        appendDistinct(result.candidates, coarseCandidates, existingCenters,
                       zScaling, minDistance, config.coarseMaxAdded);
    }
    annotateEvidence(result.candidates, working, fineMedian, coarse,
                     targetFrameIndex,
                     std::max(2, config.localMaxRadiusXy),
                     std::max(1, config.localMaxRadiusZ),
                     zScaling);
    if (config.auditCandidateLedger ||
        config.targetTrackScoreMadMultiplier >= 0.0 ||
        config.ownedZCorrectionEnabled)
        annotateEvidence(result.evidenceAuditCandidates, working, fineMedian,
                         coarse, targetFrameIndex,
                         std::max(2, config.localMaxRadiusXy),
                         std::max(1, config.localMaxRadiusZ), zScaling);
    if (config.targetTrackScoreMadMultiplier >= 0.0 &&
        config.evidenceFilterEnabled)
    {
        std::vector<TemporalMedianPeakCandidate> targetTrackCandidates;
        for (auto candidate : result.evidenceAuditCandidates)
        {
            if (candidate.evidenceDisposition != 3 ||
                candidate.targetFrameX < 0.0 ||
                candidate.targetCoarseRankFraction >
                    std::clamp(config.temporalRankFraction, 1.0e-6, 1.0) ||
                candidate.coarseTrajectoryFrameCount <
                    std::max(2, config.minFrames) ||
                candidate.positiveFrameFraction < 0.5 ||
                candidate.peakFrameFraction < 0.4)
                continue;
            candidate.evidenceScore =
                -std::log(std::max(1.0e-9,
                                   candidate.targetCoarseRankFraction)) +
                candidate.positiveFrameFraction + candidate.peakFrameFraction +
                0.5 * candidate.coarseTrajectoryEfficiency -
                0.05 * candidate.coarseTrajectoryResidual +
                std::log1p(static_cast<double>(
                    candidate.coarseTrajectoryFrameCount));
            targetTrackCandidates.push_back(std::move(candidate));
        }
        if (!targetTrackCandidates.empty())
        {
            std::vector<double> scores;
            scores.reserve(targetTrackCandidates.size());
            for (const auto &candidate : targetTrackCandidates)
                scores.push_back(candidate.evidenceScore);
            const double scoreMedian = median(scores);
            std::vector<double> deviations;
            deviations.reserve(scores.size());
            for (const double score : scores)
                deviations.push_back(std::abs(score - scoreMedian));
            const double scoreMad = 1.4826 * median(std::move(deviations));
            result.evidenceTargetTrackScoreCutoff = scoreMedian +
                config.targetTrackScoreMadMultiplier * scoreMad;
            std::stable_sort(targetTrackCandidates.begin(),
                              targetTrackCandidates.end(),
                              [](const auto &left, const auto &right) {
                return left.evidenceScore > right.evidenceScore;
            });
            for (auto candidate : targetTrackCandidates)
            {
                if (candidate.evidenceScore + 1.0e-12 <
                    result.evidenceTargetTrackScoreCutoff) continue;
                candidate.x = candidate.targetFrameX;
                candidate.y = candidate.targetFrameY;
                candidate.zRaw = candidate.targetFrameZRaw;
                bool competing = false;
                for (const auto &kept : result.candidates)
                    if (physicalDistance(candidate, kept, zScaling) <
                        std::max(0.0, config.candidateCompetitionDistance))
                    {
                        competing = true;
                        break;
                    }
                if (competing) continue;
                result.candidates.push_back(std::move(candidate));
                ++result.evidenceTargetTrackPublishedCount;
            }
        }
    }
    if ((config.auditCandidateLedger ||
         config.fineOnlySnrMadMultiplier >= 0.0 ||
         config.fineOnlyResponseGapEnabled) &&
        config.evidenceFilterEnabled)
    {
        std::vector<TemporalMedianPeakCandidate> fineOnlyCandidates;
        auto fineOnlyAudit = fineCandidates;
        annotateEvidence(fineOnlyAudit, working, fineMedian, coarse,
                         targetFrameIndex,
                         std::max(2, config.localMaxRadiusXy),
                         std::max(1, config.localMaxRadiusZ), zScaling);
        const double ownershipDistance = std::max(
            config.minExistingDistance, config.existingOwnershipDistance);
        const double crossScaleDistance = std::max(
            1.0, config.crossScaleMaxDistance);
        for (auto &candidate : fineOnlyAudit)
        {
            double nearestExisting = std::numeric_limits<double>::infinity();
            for (const auto &center : existingCenters)
                nearestExisting = std::min(
                    nearestExisting,
                    physicalDistance(candidate, center, zScaling));
            if (nearestExisting < ownershipDistance) continue;
            double nearestCoarse = std::numeric_limits<double>::infinity();
            for (const auto &coarseCandidate : coarseCandidates)
                nearestCoarse = std::min(
                    nearestCoarse,
                    physicalDistance(candidate, coarseCandidate, zScaling));
            if (nearestCoarse <= crossScaleDistance) continue;
            if (candidate.positiveFrameFraction + 1.0e-12 <
                    std::clamp(config.minPersistentFrameFraction, 0.0, 1.0) ||
                candidate.peakFrameFraction + 1.0e-12 < 0.5 ||
                candidate.localPositiveFraction + 1.0e-12 <
                    std::clamp(config.supportThresholdFraction, 0.05, 0.95))
                continue;
            candidate.nearestExistingDistance = nearestExisting;
            candidate.crossScaleDistance = nearestCoarse;
            candidate.boundaryDistance = std::min({
                candidate.x - candidateBounds.minX,
                static_cast<double>(candidateBounds.maxX) - candidate.x,
                candidate.y - candidateBounds.minY,
                static_cast<double>(candidateBounds.maxY) - candidate.y});
            annotateSupportEvidence(candidate, rawMedian, coarse, zScaling,
                                    std::clamp(config.supportThresholdFraction,
                                               0.05, 0.95));
            candidate.evidenceScore =
                2.0 * candidate.positiveFrameFraction +
                candidate.peakFrameFraction -
                std::log1p(std::max(0.0, candidate.temporalMadRatio)) +
                0.5 * std::log1p(std::max(0.0, candidate.rawRobustSnr)) +
                0.15 * std::log1p(
                    static_cast<double>(candidate.supportVoxelCount));
            candidate.evidenceDisposition = 7;
            if (config.auditCandidateLedger)
                result.evidenceAuditCandidates.push_back(candidate);
            fineOnlyCandidates.push_back(candidate);
            ++result.evidenceFineOnlyAuditCount;
        }
        if (config.minSupportSpanQuantile >= 0.0 &&
            !fineOnlyCandidates.empty())
        {
            std::vector<double> spans;
            spans.reserve(fineOnlyCandidates.size());
            for (const auto &candidate : fineOnlyCandidates)
                spans.push_back(candidate.supportPhysicalSpan);
            const double spanCutoff = quantile(
                std::move(spans), config.minSupportSpanQuantile);
            fineOnlyCandidates.erase(std::remove_if(
                fineOnlyCandidates.begin(), fineOnlyCandidates.end(),
                [spanCutoff](const auto &candidate) {
                    return candidate.supportPhysicalSpan + 1.0e-12 < spanCutoff;
                }), fineOnlyCandidates.end());
        }
        if (!fineOnlyCandidates.empty() &&
            (config.fineOnlySnrMadMultiplier >= 0.0 ||
             config.fineOnlyResponseGapEnabled))
        {
            std::vector<double> snrValues;
            snrValues.reserve(fineOnlyCandidates.size());
            for (const auto &candidate : fineOnlyCandidates)
                snrValues.push_back(candidate.rawRobustSnr);
            const double snrMedian = median(snrValues);
            std::vector<double> deviations;
            deviations.reserve(snrValues.size());
            for (const double snr : snrValues)
                deviations.push_back(std::abs(snr - snrMedian));
            const double snrMad = 1.4826 * median(std::move(deviations));
            result.evidenceFineOnlySnrCutoff =
                config.fineOnlySnrMadMultiplier >= 0.0
                ? snrMedian + config.fineOnlySnrMadMultiplier * snrMad
                : std::numeric_limits<double>::infinity();
            double responseCutoff = std::numeric_limits<double>::infinity();
            if (config.fineOnlyResponseGapEnabled)
            {
                std::vector<double> responses;
                responses.reserve(fineOnlyCandidates.size());
                for (const auto &candidate : fineOnlyCandidates)
                    responses.push_back(candidate.score);
                if (robustUpperGapCutoff(
                        responses, config.adaptiveScoreMadMultiplier,
                        config.adaptiveScoreMinPool, &responseCutoff,
                        nullptr))
                    result.evidenceFineOnlyResponseCutoff = responseCutoff;
            }
            for (auto candidate : fineOnlyCandidates)
            {
                const bool snrSelected = candidate.rawRobustSnr + 1.0e-12 >=
                    result.evidenceFineOnlySnrCutoff;
                const bool responseSelected = candidate.score + 1.0e-12 >=
                    responseCutoff;
                if (!snrSelected && !responseSelected) continue;
                bool competing = false;
                for (const auto &kept : result.candidates)
                    if (physicalDistance(candidate, kept, zScaling) <
                        std::max(0.0, config.candidateCompetitionDistance))
                    {
                        competing = true;
                        break;
                    }
                if (competing) continue;
                if (config.supportMassRelocalization &&
                    candidate.supportMassCentroidX >= 0.0)
                {
                    candidate.x = candidate.supportMassCentroidX;
                    candidate.y = candidate.supportMassCentroidY;
                    candidate.zRaw = candidate.supportMassCentroidZRaw;
                }
                result.candidates.push_back(std::move(candidate));
                ++result.evidenceFineOnlyPublishedCount;
                if (responseSelected)
                    ++result.evidenceFineOnlyResponsePublishedCount;
            }
        }
    }
    extractImageSupportedZCorrections(result, existingCenters, zScaling,
                                      config);
    working.clear();
    working.shrink_to_fit();
    return result;
}

TemporalMedianPeakRescueResult analyzeNeighboringFrames(
    const std::filesystem::path &targetImage,
    const std::vector<cv::Mat> &targetRawFrame,
    const std::vector<TemporalMedianPeakExistingCenter> &existingCenters,
    double zScaling,
    const TemporalMedianPeakRescueBounds &bounds,
    const TemporalMedianPeakRescueConfig &config)
{
    TemporalMedianPeakRescueResult empty;
    if (!config.enabled || targetRawFrame.empty()) return empty;
    std::string prefix;
    long long targetNumber = 0;
    int width = 0;
    if (!parseNumericStem(targetImage, &prefix, &targetNumber, &width)) return empty;

    std::vector<std::vector<cv::Mat>> frames;
    int targetIndex = -1;
    const int halfWindow = std::clamp(config.halfWindow, 1, 7);
    for (int offset = -halfWindow; offset <= halfWindow; ++offset)
    {
        const long long number = targetNumber + offset;
        if (number < 0) continue;
        std::ostringstream name;
        name << prefix << std::setw(width) << std::setfill('0') << number
             << targetImage.extension().string();
        const std::filesystem::path path = targetImage.parent_path() / name.str();
        if (!std::filesystem::exists(path)) continue;
        if (offset == 0)
        {
            targetIndex = static_cast<int>(frames.size());
            frames.push_back(targetRawFrame);
            continue;
        }
        std::vector<cv::Mat> slices;
        if (!cv::imreadmulti(path.string(), slices, cv::IMREAD_UNCHANGED) ||
            slices.empty())
            continue;
        frames.push_back(std::move(slices));
    }
    if (targetIndex < 0) return empty;
    return analyzeVolumes(frames, targetIndex, existingCenters, zScaling,
                          bounds, config);
}

} // namespace TemporalMedianPeakRescue
