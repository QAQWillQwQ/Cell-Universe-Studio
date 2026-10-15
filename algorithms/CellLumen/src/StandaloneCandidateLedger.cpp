#include "StandaloneCandidateLedger.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace
{

constexpr double kMadToSigma = 1.482602218505602;

struct Peak
{
    int x = 0;
    int y = 0;
    int z = 0;
    int scaleIndex = 0;
    double sigma = 0.0;
    double response = 0.0;
    double prominence = 0.0;
    double background = 0.0;
    double noiseSigma = 0.0;
    double rawSnr = 0.0;
};

struct PeakCluster
{
    std::vector<Peak> peaks;
    Peak representative;
};

int largestScaleIndex(const PeakCluster &cluster)
{
    int index = cluster.representative.scaleIndex;
    for (const Peak &peak : cluster.peaks) index = std::max(index, peak.scaleIndex);
    return index;
}

struct SupportMeasurement
{
    bool valid = false;
    bool overflow = false;
    bool touchesBoundary = false;
    bool containsExistingCenter = false;
    int voxelCount = 0;
    double centroidX = 0.0;
    double centroidY = 0.0;
    double centroidZ = 0.0;
    double physicalSpan = 0.0;
    double pcaAspect = 0.0;
    std::vector<std::size_t> voxelIndices;
};

double percentile(std::vector<float> values, double q)
{
    if (values.empty()) return 0.0;
    q = std::clamp(q, 0.0, 100.0);
    const std::size_t index = static_cast<std::size_t>(
        std::llround((q / 100.0) * static_cast<double>(values.size() - 1)));
    std::nth_element(values.begin(), values.begin() + index, values.end());
    return static_cast<double>(values[index]);
}

std::pair<double, double> medianAndNoise(std::vector<float> values)
{
    if (values.empty()) return {0.0, 0.0};
    const double median = percentile(values, 50.0);
    for (float &value : values)
    {
        value = static_cast<float>(std::abs(static_cast<double>(value) - median));
    }
    return {median, std::max(1.0e-9, kMadToSigma * percentile(values, 50.0))};
}

std::vector<cv::Mat> convertVolume(const std::vector<cv::Mat> &rawSlices)
{
    if (rawSlices.empty()) throw std::runtime_error("candidate ledger got empty volume");
    const int rows = rawSlices.front().rows;
    const int cols = rawSlices.front().cols;
    if (rows <= 0 || cols <= 0) throw std::runtime_error("candidate ledger got empty slice");

    std::vector<cv::Mat> volume;
    volume.reserve(rawSlices.size());
    for (const cv::Mat &input : rawSlices)
    {
        if (input.empty() || input.rows != rows || input.cols != cols)
        {
            throw std::runtime_error("candidate ledger volume shape is inconsistent");
        }
        cv::Mat gray;
        if (input.channels() == 1)
        {
            gray = input;
        }
        else
        {
            cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
        }
        cv::Mat converted;
        gray.convertTo(converted, CV_32F);
        volume.push_back(std::move(converted));
    }
    return volume;
}

std::vector<float> sampledValues(const std::vector<cv::Mat> &volume,
                                 bool positiveOnly)
{
    std::size_t total = 0;
    for (const cv::Mat &slice : volume) total += slice.total();
    const std::size_t stride = std::max<std::size_t>(1, total / 250000);
    std::vector<float> values;
    values.reserve(std::min<std::size_t>(total, 250000));
    std::size_t linear = 0;
    for (const cv::Mat &slice : volume)
    {
        for (int y = 0; y < slice.rows; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = 0; x < slice.cols; ++x, ++linear)
            {
                if (linear % stride != 0) continue;
                if (!positiveOnly || row[x] > 0.0f) values.push_back(row[x]);
            }
        }
    }
    return values;
}

std::vector<cv::Mat> dogVolume(const std::vector<cv::Mat> &raw,
                               double signalSigma,
                               double backgroundRatio)
{
    std::vector<cv::Mat> response;
    response.reserve(raw.size());
    const double backgroundSigma = std::max(signalSigma + 0.75,
                                             signalSigma * backgroundRatio);
    for (const cv::Mat &slice : raw)
    {
        cv::Mat signal;
        cv::Mat background;
        cv::GaussianBlur(slice, signal, cv::Size(), signalSigma, signalSigma,
                         cv::BORDER_REFLECT101);
        cv::GaussianBlur(slice, background, cv::Size(), backgroundSigma,
                         backgroundSigma, cv::BORDER_REFLECT101);
        response.push_back(signal - background);
    }
    return response;
}

bool isLocalMaximum(const std::vector<cv::Mat> &response,
                    int x,
                    int y,
                    int z)
{
    const float value = response[static_cast<std::size_t>(z)].at<float>(y, x);
    bool strictlyGreater = false;
    for (int dz = -1; dz <= 1; ++dz)
    {
        const int nz = z + dz;
        if (nz < 0 || nz >= static_cast<int>(response.size())) continue;
        for (int dy = -1; dy <= 1; ++dy)
        {
            const int ny = y + dy;
            if (ny < 0 || ny >= response.front().rows) continue;
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int nx = x + dx;
                if (nx < 0 || nx >= response.front().cols) continue;
                if (dx == 0 && dy == 0 && dz == 0) continue;
                const float neighbor = response[static_cast<std::size_t>(nz)].at<float>(ny, nx);
                if (neighbor > value) return false;
                if (neighbor < value) strictlyGreater = true;
            }
        }
    }
    return strictlyGreater;
}

std::vector<float> shellSamples(const std::vector<cv::Mat> &volume,
                                int x,
                                int y,
                                int z,
                                double sigma,
                                double zScaling)
{
    const double inner = std::max(2.0, sigma * 2.25);
    const double outer = std::max(4.0, sigma * 5.0);
    const int zRadius = std::max(1, static_cast<int>(std::ceil(outer / zScaling)));
    std::vector<float> values;
    for (int dz = -zRadius; dz <= zRadius; ++dz)
    {
        const int nz = z + dz;
        if (nz < 0 || nz >= static_cast<int>(volume.size())) continue;
        const double pz = static_cast<double>(dz) * zScaling;
        const int xyRadius = static_cast<int>(std::ceil(outer));
        for (int dy = -xyRadius; dy <= xyRadius; ++dy)
        {
            const int ny = y + dy;
            if (ny < 0 || ny >= volume.front().rows) continue;
            for (int dx = -xyRadius; dx <= xyRadius; ++dx)
            {
                const int nx = x + dx;
                if (nx < 0 || nx >= volume.front().cols) continue;
                const double radius = std::sqrt(static_cast<double>(dx * dx + dy * dy) + pz * pz);
                if (radius >= inner && radius <= outer)
                {
                    values.push_back(volume[static_cast<std::size_t>(nz)].at<float>(ny, nx));
                }
            }
        }
    }
    return values;
}

double coreMean(const std::vector<cv::Mat> &volume,
                int x,
                int y,
                int z,
                double sigma,
                double zScaling)
{
    const double radius = std::max(0.75, sigma);
    const int xyRadius = std::max(1, static_cast<int>(std::ceil(radius)));
    const int zRadius = std::max(0, static_cast<int>(std::floor(radius / zScaling)));
    double sum = 0.0;
    int count = 0;
    for (int dz = -zRadius; dz <= zRadius; ++dz)
    {
        const int nz = z + dz;
        if (nz < 0 || nz >= static_cast<int>(volume.size())) continue;
        const double pz = static_cast<double>(dz) * zScaling;
        for (int dy = -xyRadius; dy <= xyRadius; ++dy)
        {
            const int ny = y + dy;
            if (ny < 0 || ny >= volume.front().rows) continue;
            for (int dx = -xyRadius; dx <= xyRadius; ++dx)
            {
                const int nx = x + dx;
                if (nx < 0 || nx >= volume.front().cols) continue;
                if (static_cast<double>(dx * dx + dy * dy) + pz * pz > radius * radius) continue;
                sum += volume[static_cast<std::size_t>(nz)].at<float>(ny, nx);
                ++count;
            }
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}

std::pair<double, double> responseProminence(
    const std::vector<cv::Mat> &response,
    const std::vector<cv::Mat> &raw,
    int x,
    int y,
    int z,
    double sigma,
    double zScaling,
    double &background,
    double &noiseSigma)
{
    const auto responseStats = medianAndNoise(shellSamples(
        response, x, y, z, sigma, zScaling));
    const auto rawStats = medianAndNoise(shellSamples(
        raw, x, y, z, sigma, zScaling));
    background = rawStats.first;
    noiseSigma = rawStats.second;
    const double value = response[static_cast<std::size_t>(z)].at<float>(y, x);
    const double prominence = (value - responseStats.first) / responseStats.second;
    const double snr = (coreMean(raw, x, y, z, sigma, zScaling) - background) /
        noiseSigma;
    return {prominence, snr};
}

double physicalDistance(double ax,
                        double ay,
                        double az,
                        double bx,
                        double by,
                        double bz,
                        double zScaling)
{
    const double dx = ax - bx;
    const double dy = ay - by;
    const double dz = (az - bz) * zScaling;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

std::size_t linearIndex(int x, int y, int z, int rows, int cols)
{
    return (static_cast<std::size_t>(z) * static_cast<std::size_t>(rows) +
            static_cast<std::size_t>(y)) * static_cast<std::size_t>(cols) +
           static_cast<std::size_t>(x);
}

SupportMeasurement measureSupport(
    const std::vector<cv::Mat> &raw,
    const Peak &peak,
    double zScaling,
    const StandaloneCandidateLedgerConfig &config,
    const std::vector<StandaloneCandidateLedgerExistingCell> &existingCells)
{
    SupportMeasurement result;
    const int slices = static_cast<int>(raw.size());
    const int rows = raw.front().rows;
    const int cols = raw.front().cols;
    const double threshold = peak.background +
        config.supportNoiseMultiplier * peak.noiseSigma;
    const double supportRadius = std::max(config.supportMinRadius,
                                          peak.sigma * config.supportRadiusFactor);
    if (raw[static_cast<std::size_t>(peak.z)].at<float>(peak.y, peak.x) < threshold)
    {
        return result;
    }

    std::queue<std::array<int, 3>> work;
    std::unordered_set<std::size_t> visited;
    const std::size_t seedIndex = linearIndex(peak.x, peak.y, peak.z, rows, cols);
    visited.insert(seedIndex);
    work.push({peak.x, peak.y, peak.z});
    result.voxelIndices.reserve(1024);

    double sumWeight = 0.0;
    double sumX = 0.0;
    double sumY = 0.0;
    double sumZPhysical = 0.0;
    std::vector<std::array<double, 4>> weightedPoints;
    weightedPoints.reserve(1024);
    while (!work.empty())
    {
        const auto point = work.front();
        work.pop();
        const int x = point[0];
        const int y = point[1];
        const int z = point[2];
        if (physicalDistance(x, y, z, peak.x, peak.y, peak.z, zScaling) >
            supportRadius)
        {
            continue;
        }
        const std::size_t index = linearIndex(x, y, z, rows, cols);
        result.voxelIndices.push_back(index);
        result.touchesBoundary = result.touchesBoundary || x == 0 || y == 0 || z == 0 ||
            x == cols - 1 || y == rows - 1 || z == slices - 1;
        const double value = raw[static_cast<std::size_t>(z)].at<float>(y, x);
        const double weight = std::max(1.0e-6, value - peak.background);
        const double pz = static_cast<double>(z) * zScaling;
        sumWeight += weight;
        sumX += weight * static_cast<double>(x);
        sumY += weight * static_cast<double>(y);
        sumZPhysical += weight * pz;
        weightedPoints.push_back({static_cast<double>(x), static_cast<double>(y), pz, weight});

        if (static_cast<int>(result.voxelIndices.size()) > config.maxSupportVoxels)
        {
            result.overflow = true;
            break;
        }
        for (int dz = -1; dz <= 1; ++dz)
        {
            const int nz = z + dz;
            if (nz < 0 || nz >= slices) continue;
            for (int dy = -1; dy <= 1; ++dy)
            {
                const int ny = y + dy;
                if (ny < 0 || ny >= rows) continue;
                for (int dx = -1; dx <= 1; ++dx)
                {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    const int nx = x + dx;
                    if (nx < 0 || nx >= cols) continue;
                    const std::size_t next = linearIndex(nx, ny, nz, rows, cols);
                    if (visited.count(next) != 0) continue;
                    visited.insert(next);
                    if (raw[static_cast<std::size_t>(nz)].at<float>(ny, nx) >= threshold)
                    {
                        work.push({nx, ny, nz});
                    }
                }
            }
        }
    }

    result.voxelCount = static_cast<int>(result.voxelIndices.size());
    if (sumWeight <= 0.0 || result.voxelCount == 0) return result;
    result.centroidX = sumX / sumWeight;
    result.centroidY = sumY / sumWeight;
    const double centroidZPhysical = sumZPhysical / sumWeight;
    result.centroidZ = centroidZPhysical / zScaling;

    cv::Matx33d covariance = cv::Matx33d::zeros();
    for (const auto &point : weightedPoints)
    {
        const cv::Vec3d delta(point[0] - result.centroidX,
                              point[1] - result.centroidY,
                              point[2] - centroidZPhysical);
        for (int row = 0; row < 3; ++row)
        {
            for (int col = 0; col < 3; ++col)
            {
                covariance(row, col) += point[3] * delta[row] * delta[col];
            }
        }
    }
    covariance *= 1.0 / sumWeight;
    cv::Mat eigenvalues;
    cv::eigen(cv::Mat(covariance), eigenvalues);
    const double first = std::max(0.0, eigenvalues.at<double>(0));
    const double second = std::max(1.0e-9, eigenvalues.at<double>(1));
    result.physicalSpan = 4.0 * std::sqrt(first);
    result.pcaAspect = std::sqrt(first / second);

    const std::unordered_set<std::size_t> supportSet(
        result.voxelIndices.begin(), result.voxelIndices.end());
    for (const auto &cell : existingCells)
    {
        const int cx = static_cast<int>(std::lround(cell.x));
        const int cy = static_cast<int>(std::lround(cell.y));
        const int cz = static_cast<int>(std::lround(cell.zRaw));
        if (cx < 0 || cx >= cols || cy < 0 || cy >= rows || cz < 0 || cz >= slices) continue;
        if (supportSet.count(linearIndex(cx, cy, cz, rows, cols)) != 0)
        {
            result.containsExistingCenter = true;
            break;
        }
    }
    result.valid = true;
    return result;
}

std::string csvNumber(double value)
{
    if (!std::isfinite(value)) return "";
    std::ostringstream out;
    out << std::setprecision(10) << value;
    return out.str();
}

void writeCsvImpl(const std::filesystem::path &path,
                  const StandaloneCandidateLedgerResult &result)
{
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot open candidate ledger CSV: " + path.string());
    output << "seed_x,seed_y,seed_z_raw,centroid_x,centroid_y,centroid_z_raw,"
              "best_sigma_xy,dog_response,dog_prominence,local_background,"
              "local_noise_sigma,local_raw_snr,persistent_scale_count,"
              "support_voxels,support_physical_span,pca_aspect,"
              "nearest_existing_distance,support_touches_boundary,"
              "represented_by_existing,supplemental_ready,status\n";
    for (const auto &entry : result.entries)
    {
        output << csvNumber(entry.seedX) << ',' << csvNumber(entry.seedY) << ','
               << csvNumber(entry.seedZRaw) << ',' << csvNumber(entry.centroidX) << ','
               << csvNumber(entry.centroidY) << ',' << csvNumber(entry.centroidZRaw) << ','
               << csvNumber(entry.bestSigmaXY) << ',' << csvNumber(entry.dogResponse) << ','
               << csvNumber(entry.dogProminence) << ',' << csvNumber(entry.localBackground) << ','
               << csvNumber(entry.localNoiseSigma) << ',' << csvNumber(entry.localRawSnr) << ','
               << entry.persistentScaleCount << ',' << entry.supportVoxelCount << ','
               << csvNumber(entry.supportPhysicalSpan) << ',' << csvNumber(entry.pcaAspect) << ','
               << csvNumber(entry.nearestExistingDistance) << ','
               << (entry.supportTouchesBoundary ? 1 : 0) << ','
               << (entry.representedByExisting ? 1 : 0) << ','
               << (entry.supplementalReady ? 1 : 0) << ',' << entry.status << '\n';
    }
}

} // namespace

namespace StandaloneCandidateLedger
{

void writeResultCsv(const std::filesystem::path &path,
                    const StandaloneCandidateLedgerResult &result)
{
    writeCsvImpl(path, result);
}

StandaloneCandidateLedgerResult analyzeVolume(
    const std::vector<cv::Mat> &rawSlices,
    const std::vector<StandaloneCandidateLedgerExistingCell> &existingCells,
    double zScaling,
    const StandaloneCandidateLedgerConfig &config)
{
    StandaloneCandidateLedgerResult result;
    if (!config.enabled) return result;
    const std::vector<cv::Mat> raw = convertVolume(rawSlices);
    zScaling = std::max(1.0e-6, zScaling);
    result.slices = static_cast<int>(raw.size());
    result.rows = raw.front().rows;
    result.cols = raw.front().cols;

    const auto globalStats = medianAndNoise(sampledValues(raw, false));
    std::vector<std::vector<Peak>> peaksByScale;
    peaksByScale.reserve(config.sigmaXY.size());
    for (int scaleIndex = 0; scaleIndex < static_cast<int>(config.sigmaXY.size()); ++scaleIndex)
    {
        const double sigma = config.sigmaXY[static_cast<std::size_t>(scaleIndex)];
        if (!(sigma > 0.0)) continue;
        const std::vector<cv::Mat> response = dogVolume(raw, sigma,
                                                        config.backgroundSigmaRatio);
        std::vector<float> positive = sampledValues(response, true);
        if (positive.empty())
        {
            peaksByScale.emplace_back();
            continue;
        }
        // Unlike the old FinePeak gate, this threshold is the percentile
        // itself. Multiplying a top percentile by 3.3 made real maxima
        // mathematically unreachable on weak MDA frames.
        auto collectPeaks = [&](double threshold,
                                double minProminence,
                                double minSnr) {
            std::vector<Peak> found;
            int rawMaximumCount = 0;
            for (int z = 0; z < result.slices; ++z)
            {
                for (int y = 0; y < result.rows; ++y)
                {
                    const float *row = response[static_cast<std::size_t>(z)].ptr<float>(y);
                    for (int x = 0; x < result.cols; ++x)
                    {
                        if (row[x] < threshold ||
                            !isLocalMaximum(response, x, y, z)) continue;
                        ++rawMaximumCount;
                        Peak peak;
                        peak.x = x;
                        peak.y = y;
                        peak.z = z;
                        peak.scaleIndex = scaleIndex;
                        peak.sigma = sigma;
                        peak.response = row[x];
                        const auto evidence = responseProminence(
                            response, raw, x, y, z, sigma, zScaling,
                            peak.background, peak.noiseSigma);
                        peak.prominence = evidence.first;
                        peak.rawSnr = evidence.second;
                        if (peak.prominence >= minProminence &&
                            peak.rawSnr >= minSnr)
                        {
                            found.push_back(peak);
                        }
                    }
                }
            }
            return std::make_pair(std::move(found), rawMaximumCount);
        };

        const double primaryThreshold = percentile(positive, config.peakPercentile);
        auto collected = collectPeaks(primaryThreshold,
                                      config.minDogProminence,
                                      config.minLocalSnr);
        std::vector<Peak> candidates = std::move(collected.first);
        result.rawLocalMaximumCount += collected.second;
        std::sort(candidates.begin(), candidates.end(), [](const Peak &a, const Peak &b) {
            if (a.prominence != b.prominence) return a.prominence > b.prominence;
            return a.rawSnr > b.rawSnr;
        });
        if (!config.uncappedPerScale &&
            static_cast<int>(candidates.size()) > config.maxLocalMaximaPerScale)
        {
            candidates.resize(static_cast<std::size_t>(config.maxLocalMaximaPerScale));
        }
        std::vector<Peak> nms;
        for (const Peak &candidate : candidates)
        {
            bool near = false;
            for (const Peak &kept : nms)
            {
                if (physicalDistance(candidate.x, candidate.y, candidate.z,
                                     kept.x, kept.y, kept.z, zScaling) <=
                    std::max(1.0, sigma))
                {
                    near = true;
                    break;
                }
            }
            if (!near) nms.push_back(candidate);
        }
        peaksByScale.push_back(std::move(nms));
    }

    std::vector<PeakCluster> clusters;
    for (const auto &scalePeaks : peaksByScale)
    {
        for (const Peak &peak : scalePeaks)
        {
            int bestCluster = -1;
            double bestDistance = std::numeric_limits<double>::infinity();
            for (int index = 0; index < static_cast<int>(clusters.size()); ++index)
            {
                bool alreadyHasScale = false;
                for (const Peak &member : clusters[static_cast<std::size_t>(index)].peaks)
                {
                    alreadyHasScale = alreadyHasScale || member.scaleIndex == peak.scaleIndex;
                }
                if (alreadyHasScale) continue;
                const Peak &representative = clusters[static_cast<std::size_t>(index)].representative;
                const double distance = physicalDistance(
                    peak.x, peak.y, peak.z,
                    representative.x, representative.y, representative.z,
                    zScaling);
                const double limit = std::max(1.5,
                    config.crossScaleDistanceFactor * (peak.sigma + representative.sigma));
                if (distance <= limit && distance < bestDistance)
                {
                    bestCluster = index;
                    bestDistance = distance;
                }
            }
            if (bestCluster < 0)
            {
                PeakCluster cluster;
                cluster.peaks.push_back(peak);
                cluster.representative = peak;
                clusters.push_back(std::move(cluster));
            }
            else
            {
                PeakCluster &cluster = clusters[static_cast<std::size_t>(bestCluster)];
                cluster.peaks.push_back(peak);
                if (peak.prominence * std::sqrt(std::max(1.0, peak.rawSnr)) >
                    cluster.representative.prominence *
                        std::sqrt(std::max(1.0, cluster.representative.rawSnr)))
                {
                    cluster.representative = peak;
                }
            }
        }
    }
    // Widen collection only when the complete primary multiscale pool is
    // sparse. This image-driven decision keeps MDA on its selective q99.5
    // pass while allowing weak Original frames to receive a q95 evidence
    // ledger. Recursion is bounded because fallback disables itself.
    if (config.sparseFallbackEnabled &&
        static_cast<int>(clusters.size()) < config.sparseFallbackMinPrimaryCandidates &&
        config.sparseFallbackPeakPercentile < config.peakPercentile)
    {
        StandaloneCandidateLedgerConfig fallback = config;
        fallback.sparseFallbackEnabled = false;
        fallback.peakPercentile = config.sparseFallbackPeakPercentile;
        fallback.minDogProminence = config.sparseFallbackMinDogProminence;
        fallback.minLocalSnr = config.sparseFallbackMinLocalSnr;
        return analyzeVolume(rawSlices, existingCells, zScaling, fallback);
    }
    std::sort(clusters.begin(), clusters.end(), [](const PeakCluster &a,
                                                    const PeakCluster &b) {
        const double scoreA = a.representative.prominence *
            std::sqrt(std::max(1.0, a.representative.rawSnr)) *
            std::sqrt(static_cast<double>(a.peaks.size()));
        const double scoreB = b.representative.prominence *
            std::sqrt(std::max(1.0, b.representative.rawSnr)) *
            std::sqrt(static_cast<double>(b.peaks.size()));
        return scoreA > scoreB;
    });

    // A globally ranked list was almost completely consumed by sigma=0.5
    // texture peaks on MDA volumes.  Reserve a fair share for every requested
    // scale before filling remaining slots by score, so weak large or
    // elongated bodies are not erased from the diagnostic ledger by fine
    // texture. The base detector is unchanged, but downstream G2 models
    // consume this ledger, so truncation can remove their candidate support.
    std::vector<const PeakCluster *> selectedClusters;
    const int candidateLimit = std::max(0, config.maxLedgerCandidates);
    if (config.uncappedFinal)
    {
        // Preserve every image-qualified cluster, with no count quota.
        selectedClusters.reserve(clusters.size());
        for (const PeakCluster &cluster : clusters)
        {
            selectedClusters.push_back(&cluster);
        }
    }
    else if (candidateLimit > 0)
    {
        const int scaleCount = std::max(1, static_cast<int>(config.sigmaXY.size()));
        const int perScaleQuota = std::max(1, candidateLimit / scaleCount);
        std::vector<int> selectedPerScale(static_cast<std::size_t>(scaleCount), 0);
        std::unordered_set<const PeakCluster *> selected;
        for (const PeakCluster &cluster : clusters)
        {
            if (static_cast<int>(selectedClusters.size()) >= candidateLimit) break;
            const int bucket = std::clamp(largestScaleIndex(cluster), 0, scaleCount - 1);
            if (selectedPerScale[static_cast<std::size_t>(bucket)] >= perScaleQuota) continue;
            selectedClusters.push_back(&cluster);
            selected.insert(&cluster);
            ++selectedPerScale[static_cast<std::size_t>(bucket)];
        }
        for (const PeakCluster &cluster : clusters)
        {
            if (static_cast<int>(selectedClusters.size()) >= candidateLimit) break;
            if (selected.count(&cluster) != 0) continue;
            selectedClusters.push_back(&cluster);
        }
    }

    std::unordered_map<std::size_t, int> claimedSupport;
    for (const PeakCluster *clusterPointer : selectedClusters)
    {
        const PeakCluster &cluster = *clusterPointer;
        const Peak &peak = cluster.representative;
        StandaloneCandidateLedgerEntry entry;
        entry.seedX = peak.x;
        entry.seedY = peak.y;
        entry.seedZRaw = peak.z;
        entry.centroidX = peak.x;
        entry.centroidY = peak.y;
        entry.centroidZRaw = peak.z;
        entry.bestSigmaXY = peak.sigma;
        entry.dogResponse = peak.response;
        entry.dogProminence = peak.prominence;
        entry.localBackground = peak.background;
        entry.localNoiseSigma = peak.noiseSigma > 1.0e-8 ? peak.noiseSigma : globalStats.second;
        entry.localRawSnr = peak.rawSnr;
        entry.persistentScaleCount = static_cast<int>(cluster.peaks.size());
        entry.nearestExistingDistance = std::numeric_limits<double>::infinity();
        for (const auto &cell : existingCells)
        {
            const double distance = physicalDistance(
                peak.x, peak.y, peak.z, cell.x, cell.y, cell.zRaw, zScaling);
            entry.nearestExistingDistance = std::min(entry.nearestExistingDistance,
                                                     distance);
            // Existing Cell Lumen geometry is used only to avoid proposing a
            // texture peak inside a body that was already detected. The
            // ledger never changes that geometry or lets it generate a peak.
            const double measuredRadius = std::max({
                cell.majorRadius, cell.middleRadius, cell.minorRadius, 0.0});
            if (measuredRadius > 0.0 && distance <= measuredRadius)
            {
                entry.representedByExisting = true;
            }
        }

        const SupportMeasurement support = measureSupport(
            raw, peak, zScaling, config, existingCells);
        entry.supportVoxelCount = support.voxelCount;
        entry.supportTouchesBoundary = support.touchesBoundary;
        entry.supportPhysicalSpan = support.physicalSpan;
        entry.pcaAspect = support.pcaAspect;
        if (support.valid)
        {
            entry.centroidX = support.centroidX;
            entry.centroidY = support.centroidY;
            entry.centroidZRaw = support.centroidZ;
        }
        entry.representedByExisting = entry.representedByExisting ||
            support.containsExistingCenter ||
            entry.nearestExistingDistance <= config.existingCenterDistance;

        bool sameClaimedSupport = false;
        for (const std::size_t index : support.voxelIndices)
        {
            if (claimedSupport.count(index) != 0)
            {
                sameClaimedSupport = true;
                break;
            }
        }
        if (entry.representedByExisting)
        {
            entry.status = "represented_by_existing";
        }
        else if (!support.valid || support.voxelCount < config.minSupportVoxels)
        {
            entry.status = "support_too_small";
        }
        else if (support.overflow || support.voxelCount > config.maxSupportVoxels)
        {
            entry.status = "support_too_large";
        }
        else if (support.physicalSpan < config.minSupportPhysicalSpan)
        {
            entry.status = "support_span_too_small";
        }
        else if (sameClaimedSupport)
        {
            entry.status = "same_support_as_stronger_peak";
        }
        else if (entry.persistentScaleCount < config.minPersistentScales ||
                 entry.dogProminence < config.readyDogProminence ||
                 entry.localRawSnr < config.readyLocalSnr)
        {
            entry.status = "evidence_only_below_ready_gate";
        }
        else
        {
            // Boundary contact remains evidence rather than an automatic
            // rejection because real MDA bodies are clipped laterally.
            entry.status = "supplemental_ready_diagnostic_only";
            entry.supplementalReady = true;
            ++result.supplementalReadyCount;
            for (const std::size_t index : support.voxelIndices)
            {
                claimedSupport.emplace(index, static_cast<int>(result.entries.size()));
            }
        }
        result.entries.push_back(std::move(entry));
    }
    return result;
}

void observeAndWrite(
    const std::filesystem::path &inputTiff,
    const std::filesystem::path &outputDirectory,
    const std::vector<StandaloneCandidateLedgerExistingCell> &existingCells,
    double zScaling,
    const StandaloneCandidateLedgerConfig &config,
    std::ostream &log,
    std::ostream &warnings)
{
    if (!config.enabled) return;
    try
    {
        std::vector<cv::Mat> slices;
        if (!cv::imreadmulti(inputTiff.string(), slices, cv::IMREAD_UNCHANGED) ||
            slices.empty())
        {
            throw std::runtime_error("could not read raw TIFF volume");
        }
        const StandaloneCandidateLedgerResult result = analyzeVolume(
            slices, existingCells, zScaling, config);
        std::filesystem::path csvPath;
        if (config.writeCsv)
        {
            std::filesystem::create_directories(outputDirectory);
            csvPath = outputDirectory /
                (inputTiff.stem().string() + "_multiscale_candidate_ledger.csv");
            writeCsvImpl(csvPath, result);
        }
        log << "[CellLumen Candidate Ledger] diagnostic_only=1 output_changed=0 "
            << "config_changed=0 raw_local_maxima=" << result.rawLocalMaximumCount
            << " ledger_entries=" << result.entries.size()
            << " supplemental_ready=" << result.supplementalReadyCount;
        if (!csvPath.empty()) log << " csv=" << csvPath;
        log << '\n';
    }
    catch (const std::exception &error)
    {
        warnings << "[CellLumen Candidate Ledger Warning] " << error.what()
                 << " diagnostic_only=1 output_changed=0 config_changed=0\n";
    }
    catch (...)
    {
        warnings << "[CellLumen Candidate Ledger Warning] unknown observer failure "
                 << "diagnostic_only=1 output_changed=0 config_changed=0\n";
    }
}

} // namespace StandaloneCandidateLedger
