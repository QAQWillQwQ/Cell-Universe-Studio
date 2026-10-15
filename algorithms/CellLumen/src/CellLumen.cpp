#include "../includes/CellLumen.hpp"
#include "../includes/CsvHandler.hpp"
#include "../includes/ImageHandler.hpp"
#include "../includes/IrregularBodyReconciler.hpp"
#include "../includes/StandaloneCandidateLedger.hpp"
#include "../includes/TemporalMedianPeakRescue.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>

namespace
{
std::int64_t stableFloatRank(float value, double scale = 1000000.0)
{
    if (!std::isfinite(value))
    {
        return value < 0.0f
            ? std::numeric_limits<std::int64_t>::min()
            : std::numeric_limits<std::int64_t>::max();
    }
    return static_cast<std::int64_t>(std::llround(static_cast<double>(value) * scale));
}

bool centerYxzLess(const cv::Point3f &lhs, const cv::Point3f &rhs)
{
    const std::int64_t lhsY = stableFloatRank(lhs.y);
    const std::int64_t rhsY = stableFloatRank(rhs.y);
    if (lhsY != rhsY)
    {
        return lhsY < rhsY;
    }
    const std::int64_t lhsX = stableFloatRank(lhs.x);
    const std::int64_t rhsX = stableFloatRank(rhs.x);
    if (lhsX != rhsX)
    {
        return lhsX < rhsX;
    }
    return stableFloatRank(lhs.z) < stableFloatRank(rhs.z);
}

bool detectedCellCenterYxzLess(const CellLumen::DetectedCell &lhs,
                               const CellLumen::DetectedCell &rhs)
{
    return centerYxzLess(lhs.centerScaled, rhs.centerScaled);
}

cv::Matx33d cellLumenEulerZYXToRotation(double thetaX,
                                        double thetaY,
                                        double thetaZ)
{
    const double cx = std::cos(thetaX);
    const double sx = std::sin(thetaX);
    const double cy = std::cos(thetaY);
    const double sy = std::sin(thetaY);
    const double cz = std::cos(thetaZ);
    const double sz = std::sin(thetaZ);

    // Keep the same world-from-local convention as Ellipsoid: R=Rz*Ry*Rx.
    return cv::Matx33d(
        cz * cy,
        cz * sy * sx - sz * cx,
        cz * sy * cx + sz * sx,
        sz * cy,
        sz * sy * sx + cz * cx,
        sz * sy * cx - cz * sx,
        -sy,
        cy * sx,
        cy * cx);
}

void cellLumenRotationToEulerZYX(const cv::Matx33d &rotation,
                                 float &thetaX,
                                 float &thetaY,
                                 float &thetaZ)
{
    const double sinY = std::clamp(-rotation(2, 0), -1.0, 1.0);
    const double y = std::asin(sinY);
    const double cosY = std::cos(y);
    double x = 0.0;
    double z = 0.0;
    if (std::abs(cosY) > 1.0e-6)
    {
        x = std::atan2(rotation(2, 1), rotation(2, 2));
        z = std::atan2(rotation(1, 0), rotation(0, 0));
    }
    else
    {
        x = std::atan2(-rotation(1, 2), rotation(1, 1));
    }
    thetaX = static_cast<float>(x);
    thetaY = static_cast<float>(y);
    thetaZ = static_cast<float>(z);
}

cv::Vec3d cellLumenDirectionInLocalAxes(
    const CellLumen::DetectedCell &cell,
    const cv::Point3f &worldDirection)
{
    // Keep the historical axis-aligned calculation exact for every existing
    // YAML. Rotation is populated only by the default-off stable-support PCA
    // path, so the matrix multiply is unnecessary in the common zero case.
    if (cell.thetaX == 0.0f &&
        cell.thetaY == 0.0f &&
        cell.thetaZ == 0.0f)
    {
        return cv::Vec3d(
            static_cast<double>(worldDirection.x),
            static_cast<double>(worldDirection.y),
            static_cast<double>(worldDirection.z));
    }
    const cv::Matx33d rotation = cellLumenEulerZYXToRotation(
        cell.thetaX, cell.thetaY, cell.thetaZ);
    return rotation.t() * cv::Vec3d(
        static_cast<double>(worldDirection.x),
        static_cast<double>(worldDirection.y),
        static_cast<double>(worldDirection.z));
}

double cellLumenAbsoluteAxisDot(const cv::Matx33d &lhs,
                                const cv::Matx33d &rhs,
                                int axis)
{
    return std::abs(
        lhs(0, axis) * rhs(0, axis) +
        lhs(1, axis) * rhs(1, axis) +
        lhs(2, axis) * rhs(2, axis));
}

std::vector<float> collectSampledValues(const std::vector<cv::Mat> &volume)
{
    std::vector<float> values;
    values.reserve(200000);

    for (const auto &slice : volume)
    {
        for (int y = 0; y < slice.rows; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = 0; x < slice.cols; ++x)
            {
                values.push_back(row[x]);
            }
        }
    }

    return values;
}

float percentileFromValues(std::vector<float> values, float percentileFraction)
{
    if (values.empty())
    {
        return 0.0f;
    }

    percentileFraction = std::clamp(percentileFraction, 0.0f, 1.0f);
    const size_t index = static_cast<size_t>(
        std::floor(percentileFraction * static_cast<float>(values.size() - 1)));
    std::nth_element(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(index),
                     values.end());
    return values[index];
}

float stackPercentile(const std::vector<cv::Mat> &volume,
                      float percentileFraction,
                      bool excludeZeros)
{
    std::vector<float> values;
    size_t totalCount = 0;
    for (const auto &slice : volume)
    {
        if (!slice.empty())
        {
            totalCount += static_cast<size_t>(slice.total());
        }
    }
    values.reserve(totalCount);

    for (const auto &slice : volume)
    {
        if (slice.empty()) continue;
        for (int y = 0; y < slice.rows; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = 0; x < slice.cols; ++x)
            {
                const float value = row[x];
                if (!std::isfinite(value)) continue;
                if (excludeZeros && value == 0.0f) continue;
                values.push_back(value);
            }
        }
    }

    return percentileFromValues(std::move(values), percentileFraction);
}

float stackMaxValue(const std::vector<cv::Mat> &volume)
{
    float maxValue = 0.0f;
    bool foundValue = false;
    for (const auto &slice : volume)
    {
        if (slice.empty()) continue;
        double sliceMin = 0.0;
        double sliceMax = 0.0;
        cv::minMaxLoc(slice, &sliceMin, &sliceMax);
        if (!foundValue || static_cast<float>(sliceMax) > maxValue)
        {
            maxValue = static_cast<float>(sliceMax);
            foundValue = true;
        }
    }
    return foundValue ? maxValue : 0.0f;
}

float stackMeanValue(const std::vector<cv::Mat> &volume)
{
    double sum = 0.0;
    size_t count = 0;
    for (const auto &slice : volume)
    {
        if (slice.empty()) continue;
        for (int y = 0; y < slice.rows; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = 0; x < slice.cols; ++x)
            {
                const float value = row[x];
                if (!std::isfinite(value)) continue;
                sum += value;
                ++count;
            }
        }
    }
    if (count == 0) return 0.0f;
    return static_cast<float>(sum / static_cast<double>(count));
}

struct CropContextEvidence
{
    bool applied = false;
    int geometrySides = 0;
    float bestEdgeContinuity = 0.0f;
    float minimumEdgeContinuity = 0.0f;
};

CropContextEvidence evaluateCropContextEvidence(
    const std::vector<cv::Mat> &volume,
    const CellLumenConfig &settings)
{
    CropContextEvidence evidence;
    evidence.minimumEdgeContinuity = std::clamp(
        settings.seededWatershedCropContextMinEdgeContinuity,
        0.0f,
        1.0f);
    if (volume.empty() || volume.front().empty())
    {
        return evidence;
    }

    const int rows = volume.front().rows;
    const int cols = volume.front().cols;
    const int stripWidth = std::max(2, std::min(16, std::min(rows, cols) / 64));
    const float boundTolerance = 1.0f;
    const bool touchesLeft =
        settings.minOutputCenterX >= 0.0f &&
        settings.minOutputCenterX <= boundTolerance;
    const bool touchesRight =
        settings.maxOutputCenterX >= 0.0f &&
        settings.maxOutputCenterX >= static_cast<float>(cols - 1) - boundTolerance;
    const bool touchesTop =
        settings.minOutputCenterY >= 0.0f &&
        settings.minOutputCenterY <= boundTolerance;
    const bool touchesBottom =
        settings.maxOutputCenterY >= 0.0f &&
        settings.maxOutputCenterY >= static_cast<float>(rows - 1) - boundTolerance;

    auto stripMean = [&](int x, int y, int width, int height) {
        double sum = 0.0;
        std::size_t samples = 0;
        const cv::Rect roi(x, y, width, height);
        for (const auto &slice : volume)
        {
            sum += cv::mean(slice(roi))[0];
            ++samples;
        }
        return samples > 0 ? sum / static_cast<double>(samples) : 0.0;
    };
    auto continuity = [](double edgeMean, double neighborMean) {
        const double denominator = std::abs(edgeMean) + std::abs(neighborMean) + 1e-12;
        return static_cast<float>(1.0 - std::abs(edgeMean - neighborMean) / denominator);
    };

    auto includeContinuity = [&](float value) {
        evidence.bestEdgeContinuity = std::max(evidence.bestEdgeContinuity, value);
        ++evidence.geometrySides;
    };
    if (cols >= 2 * stripWidth && touchesLeft)
    {
        includeContinuity(continuity(
            stripMean(0, 0, stripWidth, rows),
            stripMean(stripWidth, 0, stripWidth, rows)));
    }
    if (cols >= 2 * stripWidth && touchesRight)
    {
        includeContinuity(continuity(
            stripMean(cols - stripWidth, 0, stripWidth, rows),
            stripMean(cols - 2 * stripWidth, 0, stripWidth, rows)));
    }
    if (rows >= 2 * stripWidth && touchesTop)
    {
        includeContinuity(continuity(
            stripMean(0, 0, cols, stripWidth),
            stripMean(0, stripWidth, cols, stripWidth)));
    }
    if (rows >= 2 * stripWidth && touchesBottom)
    {
        includeContinuity(continuity(
            stripMean(0, rows - stripWidth, cols, stripWidth),
            stripMean(0, rows - 2 * stripWidth, cols, stripWidth)));
    }

    evidence.applied =
        settings.seededWatershedCropContextAdaptationEnabled &&
        evidence.geometrySides > 0 &&
        evidence.bestEdgeContinuity >= evidence.minimumEdgeContinuity;
    return evidence;
}

std::vector<cv::Mat> loadCellLumenRawStack(const fs::path &imageFile)
{
    std::vector<cv::Mat> rawSlices;
    std::string extension = imageFile.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });

    if (extension == ".tif" || extension == ".tiff")
    {
        std::vector<cv::Mat> tiffImage;
        cv::imreadmulti(imageFile.string(), tiffImage, cv::IMREAD_ANYDEPTH | cv::IMREAD_COLOR);
        if (tiffImage.empty())
        {
            throw std::runtime_error("CellLumen TIFF has 0 slices: " + imageFile.string());
        }

        rawSlices.resize(tiffImage.size());
        for (size_t i = 0; i < tiffImage.size(); ++i)
        {
            cv::Mat slice = tiffImage[i];
            if (slice.channels() == 3)
            {
                cv::cvtColor(slice, slice, cv::COLOR_BGR2GRAY);
            }
            slice.convertTo(rawSlices[i], CV_32F);
        }
    }
    else
    {
        cv::Mat image = cv::imread(imageFile.string(), cv::IMREAD_ANYDEPTH | cv::IMREAD_COLOR);
        if (image.empty())
        {
            throw std::runtime_error("Could not read CellLumen image: " + imageFile.string());
        }
        if (image.channels() == 3)
        {
            cv::cvtColor(image, image, cv::COLOR_BGR2GRAY);
        }
        cv::Mat raw;
        image.convertTo(raw, CV_32F);
        rawSlices.push_back(raw);
    }

    return rawSlices;
}

std::vector<cv::Mat> normalizeStackForPreview(const std::vector<cv::Mat> &volume)
{
    std::vector<cv::Mat> preview;
    preview.reserve(volume.size());
    if (volume.empty())
    {
        return preview;
    }

    float low = stackPercentile(volume, 0.01f, false);
    float high = stackPercentile(volume, 0.995f, false);
    if (high <= low + 1e-6f)
    {
        low = 0.0f;
        high = std::max(1.0f, stackMaxValue(volume));
    }

    const float denom = high - low;
    for (const auto &slice : volume)
    {
        cv::Mat normalized;
        slice.convertTo(normalized, CV_32F, 1.0 / denom, -low / denom);
        cv::max(normalized, 0.0f, normalized);
        cv::min(normalized, 1.0f, normalized);
        preview.push_back(normalized);
    }
    return preview;
}

std::vector<float> cellLumenPercentiles()
{
    const char *overrideValue = std::getenv("CELLUNIVERSE_CELL_LUMEN_PERCENTILES");
    if (overrideValue == nullptr || std::string(overrideValue).empty())
    {
        return {99.3f, 99.0f, 98.7f, 98.5f, 98.3f, 98.0f, 97.7f};
    }

    std::vector<float> percentiles;
    std::stringstream stream(overrideValue);
    std::string token;
    while (std::getline(stream, token, ','))
    {
        try
        {
            const float percentile = std::stof(token);
            if (percentile > 0.0f && percentile < 100.0f)
            {
                percentiles.push_back(percentile);
            }
        }
        catch (const std::exception &)
        {
        }
    }
    if (percentiles.empty())
    {
        return {99.3f, 99.0f, 98.7f, 98.5f, 98.3f, 98.0f, 97.7f};
    }
    return percentiles;
}

std::vector<float> cellLumenPercentiles(const CellLumenConfig &config)
{
    const std::vector<float> envPercentiles = cellLumenPercentiles();
    if (!config.percentiles.empty())
    {
        std::vector<float> cleaned;
        cleaned.reserve(config.percentiles.size());
        for (float percentile : config.percentiles)
        {
            if (percentile > 0.0f && percentile < 100.0f)
            {
                cleaned.push_back(percentile);
            }
        }
        if (!cleaned.empty())
        {
            return cleaned;
        }
    }
    return envPercentiles;
}

bool shouldSkipCellLumenTiffOutput()
{
    const char *value = std::getenv("CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF");
    return value != nullptr && std::string(value) == "1";
}

bool shouldDisableCellLumenFragmentMerge()
{
    const char *value = std::getenv("CELLUNIVERSE_CELL_LUMEN_DISABLE_FRAGMENT_MERGE");
    return value != nullptr && std::string(value) == "1";
}

float cellLumenGeometricCenterBlend(const std::string &profileLabel)
{
    const char *value = std::getenv("CELLUNIVERSE_CELL_LUMEN_GEOMETRIC_CENTER_BLEND");
    if (value != nullptr && std::string(value).size() > 0)
    {
        try
        {
            return std::clamp(std::stof(value), 0.0f, 1.0f);
        }
        catch (const std::exception &)
        {
        }
    }

    return profileLabel == "celegans_embryo" ? 0.35f : 0.15f;
}

float cellLumenGeometricCenterBlend(const BaseConfig &config,
                                      const std::string &profileLabel)
{
    if (config.cellLumen.geometricCenterBlend >= 0.0f)
    {
        return std::clamp(config.cellLumen.geometricCenterBlend, 0.0f, 1.0f);
    }
    return cellLumenGeometricCenterBlend(profileLabel);
}

float continuousEllipsoidVolume(float aRadius, float bRadius, float cRadius)
{
    return static_cast<float>((4.0 / 3.0) * M_PI *
                              std::max(aRadius, 1e-3f) *
                              std::max(bRadius, 1e-3f) *
                              std::max(cRadius, 1e-3f));
}

float meanOfTopFraction(std::vector<float> values, float fraction)
{
    if (values.empty())
    {
        return 0.0f;
    }
    const float clamped = std::clamp(fraction, 0.0f, 1.0f);
    if (clamped <= 0.0f)
    {
        return 0.0f;
    }
    const size_t keep = std::max<size_t>(
        1,
        static_cast<size_t>(std::ceil(clamped * static_cast<float>(values.size()))));
    const size_t index = values.size() - keep;
    std::nth_element(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(index),
                     values.end());
    double sum = 0.0;
    for (size_t i = index; i < values.size(); ++i)
    {
        sum += values[i];
    }
    return static_cast<float>(sum / static_cast<double>(keep));
}

std::vector<cv::Mat> interpolateStackForPreview(const std::vector<cv::Mat> &volume, int zScale)
{
    if (volume.empty())
    {
        return {};
    }
    if (volume.size() == 1 || zScale <= 1)
    {
        return volume;
    }

    const int outputSlices = zScale * (static_cast<int>(volume.size()) - 1) + 1;
    std::vector<cv::Mat> interpolated(static_cast<size_t>(outputSlices));
    for (int outputZ = 0; outputZ < outputSlices; ++outputZ)
    {
        const int sourceZ = outputZ / zScale;
        const int offset = outputZ % zScale;
        if (offset == 0)
        {
            interpolated[static_cast<size_t>(outputZ)] =
                volume[static_cast<size_t>(sourceZ)].clone();
            continue;
        }

        const float alpha = static_cast<float>(offset) / static_cast<float>(zScale);
        cv::Mat blended;
        cv::addWeighted(volume[static_cast<size_t>(sourceZ)],
                        1.0f - alpha,
                        volume[static_cast<size_t>(sourceZ + 1)],
                        alpha,
                        0.0,
                        blended);
        interpolated[static_cast<size_t>(outputZ)] = blended;
    }
    return interpolated;
}

cv::Mat makeTiffReadySlice(const cv::Mat &slice)
{
    if (slice.empty())
    {
        return {};
    }

    cv::Mat gray;
    if (slice.channels() == 1)
    {
        gray = slice;
    }
    else if (slice.channels() == 3)
    {
        cv::cvtColor(slice, gray, cv::COLOR_BGR2GRAY);
    }
    else if (slice.channels() == 4)
    {
        cv::cvtColor(slice, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        throw std::runtime_error("Unsupported channel count for CellLumen TIFF export: " +
                                 std::to_string(slice.channels()));
    }

    cv::Mat output;
    if (gray.depth() == CV_8U)
    {
        output = gray.clone();
    }
    else
    {
        cv::Mat clipped = gray.clone();
        cv::patchNaNs(clipped, 0.0);
        cv::min(clipped, 1.0f, clipped);
        cv::max(clipped, 0.0f, clipped);
        clipped.convertTo(output, CV_8U, 255.0);
    }
    return output;
}

void writeCellLumenTiffStack(const fs::path &path,
                             const std::vector<cv::Mat> &stack,
                             int compression = 1)
{
    const auto removeIncompleteOutput = [&path]() {
        std::error_code cleanupError;
        fs::remove(path, cleanupError);
        if (cleanupError)
        {
            std::cerr << "[WARN] CellLumen could not remove incomplete TIFF: "
                      << path << " error=" << cleanupError.message()
                      << std::endl;
        }
    };
    std::vector<cv::Mat> output;
    output.reserve(stack.size());

    cv::Size expectedSize;
    for (const auto &slice : stack)
    {
        cv::Mat converted = makeTiffReadySlice(slice);
        if (converted.empty())
        {
            continue;
        }
        if (expectedSize.empty())
        {
            expectedSize = converted.size();
        }
        else if (converted.size() != expectedSize)
        {
            throw std::runtime_error("CellLumen TIFF export requires same-size slices: " +
                                     path.string());
        }
        output.push_back(std::move(converted));
    }

    if (output.empty())
    {
        throw std::runtime_error("CellLumen TIFF export received an empty stack: " +
                                 path.string());
    }

    const std::vector<int> params = {
        cv::IMWRITE_TIFF_COMPRESSION, compression
    };
    const auto tryWrite = [&](const std::vector<int> &writeParams) {
        try
        {
            return cv::imwritemulti(path.string(), output, writeParams);
        }
        catch (...)
        {
            // OpenCV normally reports a libtiff write error by returning
            // false, but some codecs throw after already opening the target.
            // Apply the same partial-file cleanup on both failure routes.
            removeIncompleteOutput();
            throw;
        }
    };
    if (!tryWrite(params))
    {
        if (compression != 1)
        {
            // This preview TIFF must remain review-safe. Compression is optional,
            // so unsupported OpenCV codecs fall back to the historical uncompressed
            // writer instead of changing pixels or stopping a long run.
            std::cout << "[CellLumen Output] compression_write_failed="
                      << compression
                      << " fallback=1 path=" << path.string()
                      << std::endl;
            const std::vector<int> fallbackParams = {
                cv::IMWRITE_TIFF_COMPRESSION, 1
            };
            if (tryWrite(fallbackParams))
            {
                return;
            }
        }
        // libtiff can leave a truncated file behind when the destination runs
        // out of space. Never let a later Studio load mistake that partial
        // artifact for a valid preview from this completed center run.
        removeIncompleteOutput();
        throw std::runtime_error("Failed to write CellLumen TIFF stack: " + path.string());
    }
}

void writeCellLumenNativeTiffStack(const fs::path &path,
                                   const std::vector<cv::Mat> &stack,
                                   int compression = 1)
{
    if (stack.empty())
    {
        throw std::runtime_error("CellLumen native TIFF export received an empty stack: " +
                                 path.string());
    }

    std::vector<cv::Mat> output;
    output.reserve(stack.size());
    const cv::Size expectedSize = stack.front().size();
    const int expectedType = stack.front().type();
    for (const auto &slice : stack)
    {
        if (slice.empty() || slice.size() != expectedSize || slice.type() != expectedType ||
            slice.channels() != 1)
        {
            throw std::runtime_error(
                "CellLumen native TIFF export requires equal single-channel slices: " +
                path.string());
        }
        output.push_back(slice);
    }

    const std::vector<int> params = {
        cv::IMWRITE_TIFF_COMPRESSION, compression
    };
    if (!cv::imwritemulti(path.string(), output, params))
    {
        throw std::runtime_error("Failed to write native CellLumen TIFF stack: " +
                                 path.string());
    }
}

int losslessTiffCompressionOrNone(int requestedCompression)
{
    // Keep CellLumen review previews visually identical. The value is a raw
    // TIFF compression tag, so only known lossless tags are accepted here.
    switch (requestedCompression)
    {
        case 1:     // COMPRESSION_NONE
        case 5:     // COMPRESSION_LZW
        case 8:     // COMPRESSION_ADOBE_DEFLATE
        case 32946: // COMPRESSION_DEFLATE
            return requestedCompression;
        default:
            std::cout << "[CellLumen Output] unsupported_or_lossy_tiff_compression="
                      << requestedCompression
                      << " fallback=1 reason=lossless_preview_guard"
                      << std::endl;
            return 1;
    }
}

struct FineShapeMaskRun
{
    int z = 0;
    int y = 0;
    int x0 = 0;
    int x1 = 0;
};

std::string csvCell(const std::string &value)
{
    if (value.find_first_of(",\"\n\r") == std::string::npos)
    {
        return value;
    }
    std::string escaped = "\"";
    for (char c : value)
    {
        if (c == '"')
        {
            escaped += "\"\"";
        }
        else
        {
            escaped += c;
        }
    }
    escaped += "\"";
    return escaped;
}

float squaredDistance(const cv::Point3f &lhs, const cv::Point3f &rhs)
{
    const float dx = lhs.x - rhs.x;
    const float dy = lhs.y - rhs.y;
    const float dz = lhs.z - rhs.z;
    return dx * dx + dy * dy + dz * dz;
}

float sampleLineMinimum(const std::vector<cv::Mat> &volume,
                        const cv::Point3f &a,
                        const cv::Point3f &b)
{
    if (volume.empty())
    {
        return 0.0f;
    }

    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float dz = b.z - a.z;
    const int steps = std::max(4, static_cast<int>(std::ceil(
                                      std::sqrt(dx * dx + dy * dy + dz * dz))));
    float minValue = std::numeric_limits<float>::max();
    for (int i = 0; i <= steps; ++i)
    {
        const float t = static_cast<float>(i) / static_cast<float>(steps);
        const int x = static_cast<int>(std::lround(a.x + t * dx));
        const int y = static_cast<int>(std::lround(a.y + t * dy));
        const int z = static_cast<int>(std::lround(a.z + t * dz));
        if (z < 0 || z >= static_cast<int>(volume.size()))
        {
            continue;
        }
        const cv::Mat &slice = volume[static_cast<size_t>(z)];
        if (y < 0 || y >= slice.rows || x < 0 || x >= slice.cols)
        {
            continue;
        }
        const float value = slice.ptr<float>(y)[x];
        if (std::isfinite(value))
        {
            minValue = std::min(minValue, value);
        }
    }

    return minValue == std::numeric_limits<float>::max() ? 0.0f : minValue;
}

struct LineIntensityProfile
{
    int count = 0;
    float minimum = 0.0f;
    float q20 = 0.0f;
    float median = 0.0f;
};

struct SlabBridgeProfile
{
    int gapCount = 0;
    int edgeCount = 0;
    int minSlabIndex = -1;
    float gapBright = 0.0f;
    float gapBrightMean = 0.0f;
    float edge1Bright = 0.0f;
    float edge2Bright = 0.0f;
    float edgeBright = 0.0f;
    float valleyFromBright = 1.0f;
};

struct ValleySheetMorphology
{
    int darkSamples = 0;
    int connectedSamples = 0;
    float threshold = 0.0f;
    float majorSpan = 0.0f;
    float minorSpan = 0.0f;
    float elongation = 0.0f;
    float continuity = 0.0f;
};

std::optional<SlabBridgeProfile> sampleSlabBridgeProfile(
    const std::vector<cv::Mat> &volume,
    const cv::Point3f &aScaled,
    const cv::Point3f &bScaled,
    float zScale,
    float crossRadius,
    int minVoxelsPerSlab)
{
    if (volume.empty() || zScale <= 0.0f)
    {
        return std::nullopt;
    }

    const int Z = static_cast<int>(volume.size());
    const int Y = volume.front().rows;
    const int X = volume.front().cols;
    if (Z <= 0 || Y <= 0 || X <= 0)
    {
        return std::nullopt;
    }

    cv::Point3f axis = bScaled - aScaled;
    const float axisLen = static_cast<float>(cv::norm(axis));
    if (axisLen <= 1e-3f)
    {
        return std::nullopt;
    }
    axis.x /= axisLen;
    axis.y /= axisLen;
    axis.z /= axisLen;

    const cv::Point3f midpoint(
        0.5f * (aScaled.x + bScaled.x),
        0.5f * (aScaled.y + bScaled.y),
        0.5f * (aScaled.z + bScaled.z));
    const float halfLen = 0.5f * axisLen;
    const float gapHalf = std::max(0.15f * halfLen, 1.0f);
    const float radius = std::max(1.0f, crossRadius);
    const float radiusSq = radius * radius;

    const int x0 = std::clamp(
        static_cast<int>(std::floor(std::min(aScaled.x, bScaled.x) - radius - 2.0f)),
        0,
        X - 1);
    const int x1 = std::clamp(
        static_cast<int>(std::ceil(std::max(aScaled.x, bScaled.x) + radius + 2.0f)),
        0,
        X - 1);
    const int y0 = std::clamp(
        static_cast<int>(std::floor(std::min(aScaled.y, bScaled.y) - radius - 2.0f)),
        0,
        Y - 1);
    const int y1 = std::clamp(
        static_cast<int>(std::ceil(std::max(aScaled.y, bScaled.y) + radius + 2.0f)),
        0,
        Y - 1);
    const int z0 = std::clamp(
        static_cast<int>(std::floor((std::min(aScaled.z, bScaled.z) - radius - 2.0f) / zScale)),
        0,
        Z - 1);
    const int z1 = std::clamp(
        static_cast<int>(std::ceil((std::max(aScaled.z, bScaled.z) + radius + 2.0f) / zScale)),
        0,
        Z - 1);
    if (x1 < x0 || y1 < y0 || z1 < z0)
    {
        return std::nullopt;
    }

    static constexpr int kGapSlabs = 5;
    std::array<double, kGapSlabs> slabSum{};
    std::array<int, kGapSlabs> slabCount{};
    const float slabWidth = (2.0f * gapHalf) / static_cast<float>(kGapSlabs);
    double gapSum = 0.0;
    double edge1Sum = 0.0;
    double edge2Sum = 0.0;
    int gapCount = 0;
    int edge1Count = 0;
    int edge2Count = 0;

    for (int z = z0; z <= z1; ++z)
    {
        const cv::Mat &slice = volume[static_cast<size_t>(z)];
        const float zScaled = static_cast<float>(z) * zScale;
        for (int y = y0; y <= y1; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = x0; x <= x1; ++x)
            {
                const float value = row[x];
                if (!std::isfinite(value))
                {
                    continue;
                }
                const cv::Point3f rel(
                    static_cast<float>(x) - midpoint.x,
                    static_cast<float>(y) - midpoint.y,
                    zScaled - midpoint.z);
                const float proj = rel.x * axis.x + rel.y * axis.y + rel.z * axis.z;
                if (std::abs(proj) > halfLen * 1.5f)
                {
                    continue;
                }
                const float closestX = proj * axis.x;
                const float closestY = proj * axis.y;
                const float closestZ = proj * axis.z;
                const float perpX = rel.x - closestX;
                const float perpY = rel.y - closestY;
                const float perpZ = rel.z - closestZ;
                const float perpSq = perpX * perpX + perpY * perpY + perpZ * perpZ;
                if (perpSq > radiusSq)
                {
                    continue;
                }

                if (std::abs(proj) < gapHalf)
                {
                    gapSum += value;
                    ++gapCount;
                    int bin = slabWidth > 0.0f
                        ? static_cast<int>((proj + gapHalf) / slabWidth)
                        : 0;
                    bin = std::clamp(bin, 0, kGapSlabs - 1);
                    slabSum[static_cast<size_t>(bin)] += value;
                    slabCount[static_cast<size_t>(bin)] += 1;
                }
                else if (proj < -gapHalf && proj > -halfLen * 1.1f)
                {
                    edge1Sum += value;
                    ++edge1Count;
                }
                else if (proj > gapHalf && proj < halfLen * 1.1f)
                {
                    edge2Sum += value;
                    ++edge2Count;
                }
            }
        }
    }

    const int edgeCount = edge1Count + edge2Count;
    if (gapCount <= 0 || edgeCount <= 0)
    {
        return std::nullopt;
    }

    const float gapBrightMean =
        static_cast<float>(gapSum / static_cast<double>(gapCount));
    const int minPerSlab =
        std::max(1, std::max(minVoxelsPerSlab, gapCount / (kGapSlabs * 3)));
    float gapBrightMinSlab = std::numeric_limits<float>::infinity();
    int minSlabIndex = -1;
    for (int i = 0; i < kGapSlabs; ++i)
    {
        if (slabCount[static_cast<size_t>(i)] < minPerSlab)
        {
            continue;
        }
        const float slabMean =
            static_cast<float>(slabSum[static_cast<size_t>(i)] /
                               static_cast<double>(slabCount[static_cast<size_t>(i)]));
        if (slabMean < gapBrightMinSlab)
        {
            gapBrightMinSlab = slabMean;
            minSlabIndex = i;
        }
    }

    SlabBridgeProfile profile;
    profile.gapCount = gapCount;
    profile.edgeCount = edgeCount;
    profile.minSlabIndex = minSlabIndex;
    profile.gapBrightMean = gapBrightMean;
    profile.gapBright = minSlabIndex >= 0 ? gapBrightMinSlab : gapBrightMean;
    profile.edge1Bright =
        edge1Count > 0 ? static_cast<float>(edge1Sum / static_cast<double>(edge1Count)) : 0.0f;
    profile.edge2Bright =
        edge2Count > 0 ? static_cast<float>(edge2Sum / static_cast<double>(edge2Count)) : 0.0f;
    profile.edgeBright =
        static_cast<float>((edge1Sum + edge2Sum) / static_cast<double>(edgeCount));
    const float brighterEdge = std::max(profile.edge1Bright, profile.edge2Bright);
    profile.valleyFromBright =
        brighterEdge > 1e-6f ? profile.gapBright / brighterEdge : 1.0f;
    return profile;
}

std::optional<ValleySheetMorphology> sampleValleySheetMorphology(
    const std::vector<cv::Mat> &volume,
    const cv::Point3f &aScaled,
    const cv::Point3f &bScaled,
    float zScale,
    float crossRadius,
    float darkRiseFraction,
    int gridHalfSize,
    float explicitThreshold = std::numeric_limits<float>::quiet_NaN(),
    std::optional<cv::Point3f> explicitPlanePoint = std::nullopt,
    float negativeFlankOffset = std::numeric_limits<float>::quiet_NaN(),
    float positiveFlankOffset = std::numeric_limits<float>::quiet_NaN(),
    float negativeFlankThreshold = std::numeric_limits<float>::quiet_NaN(),
    float positiveFlankThreshold = std::numeric_limits<float>::quiet_NaN())
{
    if (volume.empty() || zScale <= 0.0f || gridHalfSize < 2)
    {
        return std::nullopt;
    }
    std::optional<SlabBridgeProfile> bridge;
    if (!std::isfinite(explicitThreshold))
    {
        bridge = sampleSlabBridgeProfile(
            volume, aScaled, bScaled, zScale, crossRadius, 2);
        if (!bridge || bridge->edgeBright <= bridge->gapBright)
        {
            return std::nullopt;
        }
    }

    cv::Point3f axis = bScaled - aScaled;
    const float axisLength = static_cast<float>(cv::norm(axis));
    if (axisLength <= 1e-3f)
    {
        return std::nullopt;
    }
    axis *= 1.0f / axisLength;
    cv::Point3f reference = std::abs(axis.z) < 0.8f
        ? cv::Point3f(0.0f, 0.0f, 1.0f)
        : cv::Point3f(0.0f, 1.0f, 0.0f);
    cv::Point3f basisU = axis.cross(reference);
    const float basisULength = static_cast<float>(cv::norm(basisU));
    if (basisULength <= 1e-3f)
    {
        return std::nullopt;
    }
    basisU *= 1.0f / basisULength;
    cv::Point3f basisV = axis.cross(basisU);
    basisV *= 1.0f / std::max(1e-3f, static_cast<float>(cv::norm(basisV)));

    const cv::Point3f midpoint = explicitPlanePoint.value_or(
        0.5f * (aScaled + bScaled));
    const int side = 2 * gridHalfSize + 1;
    const float step = std::max(0.25f, crossRadius / static_cast<float>(gridHalfSize));
    const float threshold = std::isfinite(explicitThreshold)
        ? explicitThreshold
        : bridge->gapBright +
              std::clamp(darkRiseFraction, 0.0f, 1.0f) *
                  (bridge->edgeBright - bridge->gapBright);
    std::vector<std::uint8_t> dark(static_cast<size_t>(side * side), 0);
    int darkSamples = 0;
    const int Z = static_cast<int>(volume.size());
    const int Y = volume.front().rows;
    const int X = volume.front().cols;
    for (int gv = -gridHalfSize; gv <= gridHalfSize; ++gv)
    {
        for (int gu = -gridHalfSize; gu <= gridHalfSize; ++gu)
        {
            const float u = static_cast<float>(gu) * step;
            const float v = static_cast<float>(gv) * step;
            if (u * u + v * v > crossRadius * crossRadius)
            {
                continue;
            }
            const cv::Point3f point = midpoint + basisU * u + basisV * v;
            const bool flankGateEnabled =
                std::isfinite(negativeFlankOffset) &&
                std::isfinite(positiveFlankOffset) &&
                std::isfinite(negativeFlankThreshold) &&
                std::isfinite(positiveFlankThreshold);
            if (flankGateEnabled)
            {
                const auto nearestValue = [&](const cv::Point3f &samplePoint) {
                    const int sx = static_cast<int>(std::lround(samplePoint.x));
                    const int sy = static_cast<int>(std::lround(samplePoint.y));
                    const int sz = static_cast<int>(std::lround(
                        samplePoint.z / zScale));
                    if (sx < 0 || sx >= X || sy < 0 || sy >= Y ||
                        sz < 0 || sz >= Z)
                    {
                        return std::numeric_limits<float>::quiet_NaN();
                    }
                    return volume[static_cast<size_t>(sz)].ptr<float>(sy)[sx];
                };
                const float negativeValue = nearestValue(
                    point - axis * negativeFlankOffset);
                const float positiveValue = nearestValue(
                    point + axis * positiveFlankOffset);
                if (!std::isfinite(negativeValue) ||
                    !std::isfinite(positiveValue) ||
                    negativeValue < negativeFlankThreshold ||
                    positiveValue < positiveFlankThreshold)
                {
                    continue;
                }
            }
            const int x = static_cast<int>(std::lround(point.x));
            const int y = static_cast<int>(std::lround(point.y));
            const int z = static_cast<int>(std::lround(point.z / zScale));
            if (x < 0 || x >= X || y < 0 || y >= Y || z < 0 || z >= Z)
            {
                continue;
            }
            const float value = volume[static_cast<size_t>(z)].ptr<float>(y)[x];
            if (std::isfinite(value) && value <= threshold)
            {
                dark[static_cast<size_t>((gv + gridHalfSize) * side + gu + gridHalfSize)] = 1;
                ++darkSamples;
            }
        }
    }
    if (darkSamples < 3)
    {
        return std::nullopt;
    }

    // Keep the dark component nearest the center of the separating plane.
    // This rejects unrelated background darkness near the circular audit edge.
    int start = -1;
    int bestCenterDistance = std::numeric_limits<int>::max();
    for (int y = 0; y < side; ++y)
    {
        for (int x = 0; x < side; ++x)
        {
            const int index = y * side + x;
            if (!dark[static_cast<size_t>(index)])
            {
                continue;
            }
            const int dx = x - gridHalfSize;
            const int dy = y - gridHalfSize;
            const int distance = dx * dx + dy * dy;
            if (distance < bestCenterDistance)
            {
                bestCenterDistance = distance;
                start = index;
            }
        }
    }
    if (start < 0)
    {
        return std::nullopt;
    }

    std::vector<std::uint8_t> visited(dark.size(), 0);
    std::queue<int> queue;
    std::vector<cv::Point2f> points;
    queue.push(start);
    visited[static_cast<size_t>(start)] = 1;
    while (!queue.empty())
    {
        const int index = queue.front();
        queue.pop();
        const int x = index % side;
        const int y = index / side;
        points.emplace_back(
            static_cast<float>(x - gridHalfSize) * step,
            static_cast<float>(y - gridHalfSize) * step);
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                if (dx == 0 && dy == 0)
                {
                    continue;
                }
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx < 0 || nx >= side || ny < 0 || ny >= side)
                {
                    continue;
                }
                const int neighbor = ny * side + nx;
                if (!visited[static_cast<size_t>(neighbor)] &&
                    dark[static_cast<size_t>(neighbor)])
                {
                    visited[static_cast<size_t>(neighbor)] = 1;
                    queue.push(neighbor);
                }
            }
        }
    }
    if (points.size() < 3)
    {
        return std::nullopt;
    }

    cv::Point2f mean(0.0f, 0.0f);
    for (const cv::Point2f &point : points)
    {
        mean += point;
    }
    mean *= 1.0f / static_cast<float>(points.size());
    float cxx = 0.0f;
    float cxy = 0.0f;
    float cyy = 0.0f;
    for (const cv::Point2f &point : points)
    {
        const float dx = point.x - mean.x;
        const float dy = point.y - mean.y;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    const float inverseCount = 1.0f / static_cast<float>(points.size());
    cxx *= inverseCount;
    cxy *= inverseCount;
    cyy *= inverseCount;
    const float angle = 0.5f * std::atan2(2.0f * cxy, cxx - cyy);
    const cv::Point2f majorAxis(std::cos(angle), std::sin(angle));
    const cv::Point2f minorAxis(-majorAxis.y, majorAxis.x);
    float majorMin = std::numeric_limits<float>::max();
    float majorMax = std::numeric_limits<float>::lowest();
    float minorMin = std::numeric_limits<float>::max();
    float minorMax = std::numeric_limits<float>::lowest();
    for (const cv::Point2f &point : points)
    {
        const cv::Point2f centered = point - mean;
        const float majorProjection = centered.dot(majorAxis);
        const float minorProjection = centered.dot(minorAxis);
        majorMin = std::min(majorMin, majorProjection);
        majorMax = std::max(majorMax, majorProjection);
        minorMin = std::min(minorMin, minorProjection);
        minorMax = std::max(minorMax, minorProjection);
    }

    ValleySheetMorphology result;
    result.darkSamples = darkSamples;
    result.connectedSamples = static_cast<int>(points.size());
    result.threshold = threshold;
    result.majorSpan = std::max(0.0f, majorMax - majorMin + step);
    result.minorSpan = std::max(step, minorMax - minorMin + step);
    result.elongation = result.majorSpan / result.minorSpan;
    result.continuity = static_cast<float>(result.connectedSamples) /
        static_cast<float>(darkSamples);
    return result;
}

std::optional<LineIntensityProfile> sampleLineProfile(const std::vector<cv::Mat> &volume,
                                                      const cv::Point3f &a,
                                                      const cv::Point3f &b,
                                                      float zScale)
{
    if (volume.empty())
    {
        return std::nullopt;
    }

    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float dzScaled = (b.z - a.z) * zScale;
    const float distance = std::sqrt(dx * dx + dy * dy + dzScaled * dzScaled);
    const int steps = std::clamp(static_cast<int>(std::ceil(distance / 1.5f)), 8, 64);
    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(steps + 1));
    for (int i = 0; i <= steps; ++i)
    {
        const float t = static_cast<float>(i) / static_cast<float>(steps);
        const int x = static_cast<int>(std::lround(a.x + t * dx));
        const int y = static_cast<int>(std::lround(a.y + t * dy));
        const int z = static_cast<int>(std::lround(a.z + t * (b.z - a.z)));
        if (z < 0 || z >= static_cast<int>(volume.size()))
        {
            continue;
        }
        const cv::Mat &slice = volume[static_cast<size_t>(z)];
        if (y < 0 || y >= slice.rows || x < 0 || x >= slice.cols)
        {
            continue;
        }
        const float value = slice.ptr<float>(y)[x];
        if (std::isfinite(value))
        {
            samples.push_back(value);
        }
    }

    if (samples.size() < 5)
    {
        return std::nullopt;
    }

    std::sort(samples.begin(), samples.end());
    LineIntensityProfile profile;
    profile.count = static_cast<int>(samples.size());
    profile.minimum = samples.front();
    profile.q20 = samples[static_cast<size_t>(0.20f * static_cast<float>(samples.size() - 1))];
    profile.median = samples[samples.size() / 2];
    return profile;
}

float squaredDistanceXY(const cv::Point3f &lhs, const cv::Point3f &rhs)
{
    const float dx = lhs.x - rhs.x;
    const float dy = lhs.y - rhs.y;
    return dx * dx + dy * dy;
}

float absoluteDistanceZ(const cv::Point3f &lhs, const cv::Point3f &rhs)
{
    return std::abs(lhs.z - rhs.z);
}

int findRoot(std::vector<int> &parent, int index)
{
    while (parent[index] != index)
    {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    return index;
}

void unionRoots(std::vector<int> &parent, int a, int b)
{
    a = findRoot(parent, a);
    b = findRoot(parent, b);
    if (a != b)
    {
        parent[b] = a;
    }
}

class ScopedCellLumenConfigRestore
{
public:
    ScopedCellLumenConfigRestore(CellLumenConfig &target, bool enabled)
        : target(enabled ? &target : nullptr)
    {
        if (this->target != nullptr)
        {
            saved.emplace(target);
        }
    }

    ~ScopedCellLumenConfigRestore()
    {
        if (target != nullptr && saved.has_value())
        {
            *target = std::move(*saved);
        }
    }

    ScopedCellLumenConfigRestore(const ScopedCellLumenConfigRestore &) = delete;
    ScopedCellLumenConfigRestore &operator=(const ScopedCellLumenConfigRestore &) = delete;

private:
    CellLumenConfig *target = nullptr;
    std::optional<CellLumenConfig> saved;
};
} // namespace

CellLumen::CellLumen(BaseConfig config, const fs::path &outputDir)
    : config(std::move(config)),
      outputDir(outputDir),
      tracker(this->config, outputDir.string()),
      activeProfile{}
{
    tracker.setDebugVerbose(false);
    activeProfile.effectiveZScaling = std::max(1.0f, this->config.simulation.z_scaling);
    if (this->config.cellLumen.finalFinePeakRescueEnabled)
    {
        std::cout << "[CellLumen FinePeakRescue Constructor] enabled=1"
                  << " diagnostic_only="
                  << this->config.cellLumen.finalFinePeakRescueDiagnosticOnly
                  << std::endl;
    }
}

float CellLumen::clampf(float value, float lo, float hi)
{
    return std::max(lo, std::min(value, hi));
}

std::string CellLumen::toLowerCopy(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

std::string CellLumen::extractFrameFolderName(const fs::path &imageFile)
{
    const std::string stem = imageFile.stem().string();
    std::string digits;
    for (char ch : stem)
    {
        if (std::isdigit(static_cast<unsigned char>(ch)))
        {
            digits.push_back(ch);
        }
    }
    return digits.empty() ? stem : std::to_string(std::stoi(digits));
}

std::string CellLumen::makeCellName(const std::string &frameStem, int index)
{
    std::ostringstream name;
    name << frameStem << "_cell_" << std::setfill('0') << std::setw(3) << index;
    return name.str();
}

CellLumen::DatasetProfile CellLumen::inferDatasetProfile(const fs::path &imageFile) const
{
    DatasetProfile profile;
    profile.effectiveZScaling = std::max(1.0f, config.simulation.z_scaling);

    const float minMajor = config.cell ? static_cast<float>(config.cell->minARadius) : 10.0f;
    const int minComponentVoxels = computeMinComponentVoxels();
    profile.minHighSeedVoxels = std::max(8, minComponentVoxels / 8);
    profile.seedMergeDistance = std::max(6.0f, minMajor * 0.95f);
    profile.seedSplitSeparation = std::max(8.0f, minMajor * 1.10f);
    profile.dedupDistance = std::max(5.0f, minMajor * 0.90f);

    // Unified dispatch explicitly disables the old path-name shortcut. This
    // branch is left intact for every existing dataset YAML, while the new
    // selector uses only pixel evidence and an output-free pilot.
    const std::string imagePath = config.cellLumen.legacyDatasetPathInferenceDisabled
        ? std::string() : toLowerCopy(imageFile.string());
    if (!config.cellLumen.legacyDatasetPathInferenceDisabled &&
        (imagePath.find("simulated_nuclei_hl60 cells_stained_with_hoechst") != std::string::npos ||
         imagePath.find("fluo-n3dh-sim+") != std::string::npos))
    {
        profile.label = "hl60_sim";
        profile.effectiveZScaling = 0.200f / 0.125f;
        profile.minHighSeedVoxels = std::max(profile.minHighSeedVoxels, 14);
        profile.seedMergeDistance = std::max(profile.seedMergeDistance, minMajor * 1.10f);
        profile.seedSplitSeparation = std::max(profile.seedSplitSeparation, minMajor * 1.35f);
        profile.dedupDistance = std::max(profile.dedupDistance, minMajor * 1.05f);
        return profile;
    }

    if (!config.cellLumen.legacyDatasetPathInferenceDisabled &&
        (imagePath.find("c.elegans_developing embryo_fluo-n3dh-ce_training") != std::string::npos ||
         imagePath.find("fluo-n3dh-ce") != std::string::npos))
    {
        profile.label = "celegans_embryo";
        profile.minHighSeedVoxels = std::max(profile.minHighSeedVoxels, 14);
        profile.seedMergeDistance = std::max(profile.seedMergeDistance, minMajor * 1.20f);
        profile.seedSplitSeparation = std::max(profile.seedSplitSeparation, minMajor * 1.50f);
        profile.dedupDistance = std::max(profile.dedupDistance, minMajor * 1.20f);
    }
    else if (imagePath.find("original_data") != std::string::npos)
    {
        profile.label = "original_data";
    }

    if (config.cellLumen.minHighSeedVoxels > 0)
    {
        profile.minHighSeedVoxels = config.cellLumen.minHighSeedVoxels;
    }
    if (config.cellLumen.seedMergeDistance > 0.0f)
    {
        profile.seedMergeDistance = config.cellLumen.seedMergeDistance;
    }
    if (config.cellLumen.seedSplitSeparation > 0.0f)
    {
        profile.seedSplitSeparation = config.cellLumen.seedSplitSeparation;
    }
    if (config.cellLumen.dedupDistance > 0.0f)
    {
        profile.dedupDistance = config.cellLumen.dedupDistance;
    }

    return profile;
}

float CellLumen::effectiveZScaling() const
{
    return std::max(1.0f, activeProfile.effectiveZScaling);
}

float CellLumen::estimateBackgroundValue(const std::vector<cv::Mat> &volume) const
{
    return percentileFromValues(collectSampledValues(volume),
                                clampf(config.simulation.post_alignment_black_percentile, 0.0f, 1.0f));
}

int CellLumen::computeMinComponentVoxels() const
{
    if (config.cellLumen.minComponentVoxels > 0)
    {
        return config.cellLumen.minComponentVoxels;
    }

    if (!config.cell)
    {
        return 80;
    }

    const double minMajor = config.cell->minARadius;
    const double minMinor = config.cell->minCRadius;
    const double estimatedMinVolume = (4.0 / 3.0) * M_PI * minMajor * minMajor * minMinor;
    return std::max(80, static_cast<int>(std::lround(estimatedMinVolume * 0.03)));
}

bool CellLumen::componentContainsBrightSeed(
    const EmbryoBrightTracker::Comp3DStat &component,
    const std::vector<EmbryoBrightTracker::Comp3DStat> &highComponents) const
{
    for (const auto &high : highComponents)
    {
        const cv::Point3f ctr = high.center();
        if (ctr.x >= component.x0 && ctr.x <= component.x1 &&
            ctr.y >= component.y0 && ctr.y <= component.y1 &&
            ctr.z >= component.z0 && ctr.z <= component.z1)
        {
            return true;
        }
    }
    return false;
}

CellLumen::DetectedCell CellLumen::makeDetectedCellFromComponent(
    const EmbryoBrightTracker::Comp3DStat &component) const
{
    DetectedCell cell;
    const cv::Point3f weightedCenter = component.center();
    const cv::Point3f geometricCenter = component.voxelCenter();
    const float geometricBlend = cellLumenGeometricCenterBlend(config, activeProfile.label);
    cell.centerScaled = weightedCenter * (1.0f - geometricBlend) + geometricCenter * geometricBlend;
    cell.centerScaled.z *= effectiveZScaling();
    cell.centerScaled.z += config.cellLumen.zCenterOffsetScaled;
    estimateAdaptiveRadii(component, cell.majorRadius, cell.bRadius, cell.minorRadius);
    cell.voxelCount = component.vox;
    cell.meanIntensity = component.meanI();
    cell.component = component;
    return cell;
}

void CellLumen::estimateAdaptiveRadii(const EmbryoBrightTracker::Comp3DStat &component,
                                                   float &majorRadius,
                                                   float &bRadius,
                                                   float &minorRadius) const
{
    const float dx = static_cast<float>(component.x1 - component.x0 + 1);
    const float dy = static_cast<float>(component.y1 - component.y0 + 1);
    const float dz = static_cast<float>(component.z1 - component.z0 + 1) * effectiveZScaling();
    const float xyMaxRadius = 0.5f * std::max(dx, dy);
    const float xyMinRadius = 0.5f * std::min(dx, dy);
    const bool preserveXyOrder = config.cellLumen.preserveOutputXyRadiusOrderEnabled;
    // CellLumen emits zero-rotation ellipsoids, so aRadius is local/image x and
    // bRadius is local/image y. The opt-in branch retains that coordinate order;
    // the default branch deliberately keeps the historical larger/smaller sort.
    const float xyARadius = preserveXyOrder ? 0.5f * dx : xyMaxRadius;
    const float xyBRadius = preserveXyOrder ? 0.5f * dy : xyMinRadius;
    const float zRadius = 0.5f * dz;
    const float volumeScale = config.cellLumen.useScaledVoxelVolumeForRadius
        ? effectiveZScaling()
        : 1.0f;
    const float componentVolume = std::max(1.0f, static_cast<float>(component.vox) * volumeScale);
    const float equivalentRadius = std::cbrt((3.0f * componentVolume) / (4.0f * static_cast<float>(M_PI)));
    const float bboxVolume = std::max(1.0f, dx * dy * dz);
    const float fillRatio = clampf(componentVolume / bboxVolume, 0.0f, 1.0f);

    const auto blendTowardAxis = [&](float axisRadius, float supportFactor) {
        const float safeAxis = std::max(axisRadius, 1e-3f);
        const float safeEquiv = std::max(equivalentRadius, 1e-3f);
        const float agreement = std::min(safeAxis, safeEquiv) / std::max(safeAxis, safeEquiv);
        const float blend = clampf(fillRatio * agreement * supportFactor, 0.0f, 1.0f);
        return equivalentRadius + blend * (axisRadius - equivalentRadius);
    };

    const float minMajor = config.cell ? static_cast<float>(config.cell->minARadius) : 10.0f;
    const float maxMajor = config.cell ? static_cast<float>(config.cell->maxARadius) : 50.0f;
    const float minMinor = config.cell ? static_cast<float>(config.cell->minCRadius) : 5.0f;
    const float maxMinor = config.cell ? static_cast<float>(config.cell->maxCRadius) : 45.0f;
    const float minB = (config.cell && config.cell->maxBRadius > 0.0f)
        ? static_cast<float>(config.cell->minBRadius)
        : minMajor;
    const float maxB = (config.cell && config.cell->maxBRadius > 0.0f)
        ? static_cast<float>(config.cell->maxBRadius)
        : maxMajor;

    const float xyBSupport =
        clampf(xyBRadius / std::max(equivalentRadius, 1e-3f), 0.35f, 1.0f);
    const float zSupport = clampf(zRadius / std::max(equivalentRadius, 1e-3f), 0.10f, 1.0f);

    const float radiusScale = std::max(0.1f, config.cellLumen.radiusInflationScale);
    const float outputMinMajor = config.cellLumen.minOutputMajorRadius > 0.0f
        ? config.cellLumen.minOutputMajorRadius
        : minMajor;
    const float outputMinB = config.cellLumen.minOutputBRadius > 0.0f
        ? config.cellLumen.minOutputBRadius
        : minB;
    const float outputMinMinor = config.cellLumen.minOutputMinorRadius > 0.0f
        ? config.cellLumen.minOutputMinorRadius
        : minMinor;
    const float outputMaxMajor = config.cellLumen.maxOutputMajorRadius > 0.0f
        ? config.cellLumen.maxOutputMajorRadius
        : maxMajor;
    const float outputMaxB = config.cellLumen.maxOutputBRadius > 0.0f
        ? config.cellLumen.maxOutputBRadius
        : maxB;
    const float outputMaxMinor = config.cellLumen.maxOutputMinorRadius > 0.0f
        ? config.cellLumen.maxOutputMinorRadius
        : maxMinor;

    majorRadius = radiusScale * std::max(equivalentRadius, blendTowardAxis(xyARadius, 1.0f));
    bRadius = radiusScale * blendTowardAxis(xyBRadius, xyBSupport);
    minorRadius = radiusScale * blendTowardAxis(zRadius, zSupport * zSupport);

    majorRadius = clampf(majorRadius, outputMinMajor, outputMaxMajor);
    // A y-elongated fixed-axis output legitimately has bRadius > aRadius.
    // Keep the legacy a-axis ceiling unless the explicit coordinate-order
    // switch is enabled; this makes the false branch numerically identical.
    const float bRadiusUpperBound =
        preserveXyOrder ? outputMaxB : std::min(outputMaxB, majorRadius);
    bRadius = clampf(bRadius, outputMinB, bRadiusUpperBound);
    minorRadius = clampf(minorRadius, outputMinMinor, std::min(outputMaxMinor, majorRadius));
}

std::optional<CellLumen::DetectedCell> CellLumen::detectLocalSeededCell(
    const std::vector<cv::Mat> &volume,
    const EmbryoBrightTracker::Comp3DStat &seedComponent,
    float thresholdLow) const
{
    if (volume.empty())
    {
        return std::nullopt;
    }

    const cv::Point3f seedCenter = seedComponent.center();
    const int Z = static_cast<int>(volume.size());
    const int Y = volume[0].rows;
    const int X = volume[0].cols;

    const float minMajor = config.cell ? static_cast<float>(config.cell->minARadius) : 10.0f;
    const float windowDiameter = std::clamp(
        std::max(seedComponent.diamXY() * 2.4f, minMajor * 3.0f),
        minMajor * 3.0f,
        minMajor * 5.0f);

    EmbryoBrightTracker::CellState seedState;
    seedState.id = "seed";
    seedState.center = seedCenter;
    seedState.voxelCount = std::max(seedComponent.vox, 1);
    seedState.bbox = tracker.makeBBoxForAnalysis(seedCenter, windowDiameter, Z, Y, X);
    seedState.alive = true;

    bool ok = false;
    std::vector<EmbryoBrightTracker::Comp3DStat> localComponents;
    EmbryoBrightTracker::CellState tracked = tracker.trackSingleCellByCCInBBoxForAnalysis(
        0, volume, seedState, thresholdLow, ok, &localComponents);

    if (!ok || localComponents.empty())
    {
        return std::nullopt;
    }

    int bestIndex = 0;
    float bestDist2 = std::numeric_limits<float>::max();
    for (int i = 0; i < static_cast<int>(localComponents.size()); ++i)
    {
        const cv::Point3f center = localComponents[i].center();
        const float dx = center.x - tracked.center.x;
        const float dy = center.y - tracked.center.y;
        const float dz = center.z - tracked.center.z;
        const float dist2 = dx * dx + dy * dy + dz * dz;
        if (dist2 < bestDist2)
        {
            bestDist2 = dist2;
            bestIndex = i;
        }
    }

    DetectedCell cell = makeDetectedCellFromComponent(localComponents[bestIndex]);
    cell.centerScaled = cv::Point3f(
        tracked.center.x,
        tracked.center.y,
        tracked.center.z * effectiveZScaling() + config.cellLumen.zCenterOffsetScaled);
    cell.voxelCount = tracked.voxelCount;
    cell.meanIntensity = tracked.meanIntensity;
    return cell;
}

std::vector<EmbryoBrightTracker::Comp3DStat> CellLumen::extractLocalMaximumSeeds(
    const std::vector<cv::Mat> &volume,
    float thresholdHigh,
    const std::vector<EmbryoBrightTracker::Comp3DStat> &componentSeeds) const
{
    if (!config.cellLumen.localMaxSeedEnabled || volume.empty())
    {
        return componentSeeds;
    }

    if (config.cellLumen.localMaxSeedMinStrongSeedCount > 0 &&
        static_cast<int>(componentSeeds.size()) < config.cellLumen.localMaxSeedMinStrongSeedCount)
    {
        return componentSeeds;
    }

    struct Peak
    {
        float value = 0.0f;
        int x = 0;
        int y = 0;
        int z = 0;
    };

    const int Z = static_cast<int>(volume.size());
    const int Y = volume.front().rows;
    const int X = volume.front().cols;
    std::vector<Peak> peaks;
    peaks.reserve(componentSeeds.size() * 2 + 64);

    for (int z = 1; z + 1 < Z; ++z)
    {
        for (int y = 1; y + 1 < Y; ++y)
        {
            const float *row = volume[static_cast<size_t>(z)].ptr<float>(y);
            for (int x = 1; x + 1 < X; ++x)
            {
                const float value = row[x];
                if (value < thresholdHigh)
                {
                    continue;
                }

                bool isLocalMax = true;
                for (int dz = -1; dz <= 1 && isLocalMax; ++dz)
                {
                    const cv::Mat &slice = volume[static_cast<size_t>(z + dz)];
                    for (int dy = -1; dy <= 1 && isLocalMax; ++dy)
                    {
                        const float *neighborRow = slice.ptr<float>(y + dy);
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            if (dx == 0 && dy == 0 && dz == 0)
                            {
                                continue;
                            }
                            if (neighborRow[x + dx] > value)
                            {
                                isLocalMax = false;
                                break;
                            }
                        }
                    }
                }

                if (isLocalMax)
                {
                    peaks.push_back(Peak{value, x, y, z});
                }
            }
        }
    }

    std::sort(peaks.begin(), peaks.end(), [](const Peak &lhs, const Peak &rhs) {
        const std::int64_t lhsValue = stableFloatRank(lhs.value);
        const std::int64_t rhsValue = stableFloatRank(rhs.value);
        if (lhsValue != rhsValue)
        {
            return lhsValue > rhsValue;
        }
        if (lhs.z != rhs.z)
        {
            return lhs.z < rhs.z;
        }
        if (lhs.y != rhs.y)
        {
            return lhs.y < rhs.y;
        }
        return lhs.x < rhs.x;
    });

    const float minDistance = std::max(1.0f, config.cellLumen.localMaxSeedMinDistance);
    const float minDistanceSq = minDistance * minDistance;
    const float zScale = effectiveZScaling();
    const size_t maxSeeds = config.cellLumen.localMaxSeedMaxPerFrameFactor > 0.0f
        ? static_cast<size_t>(std::ceil(config.cellLumen.localMaxSeedMaxPerFrameFactor *
                                        static_cast<float>(std::max<size_t>(componentSeeds.size(), 1))))
        : std::numeric_limits<size_t>::max();

    std::vector<EmbryoBrightTracker::Comp3DStat> seeds;
    seeds.reserve(std::min(peaks.size(), maxSeeds));
    for (const Peak &peak : peaks)
    {
        bool duplicate = false;
        for (const auto &existing : seeds)
        {
            const cv::Point3f center = existing.center();
            const float dx = static_cast<float>(peak.x) - center.x;
            const float dy = static_cast<float>(peak.y) - center.y;
            const float dz = (static_cast<float>(peak.z) - center.z) * zScale;
            if (dx * dx + dy * dy + dz * dz <= minDistanceSq)
            {
                duplicate = true;
                break;
            }
        }
        if (duplicate)
        {
            continue;
        }

        EmbryoBrightTracker::Comp3DStat seed;
        seed.vox = 1;
        seed.sumW = std::max(1.0f, peak.value);
        seed.sx = static_cast<double>(peak.x) * seed.sumW;
        seed.sy = static_cast<double>(peak.y) * seed.sumW;
        seed.sz = static_cast<double>(peak.z) * seed.sumW;
        seed.ux = static_cast<double>(peak.x);
        seed.uy = static_cast<double>(peak.y);
        seed.uz = static_cast<double>(peak.z);
        seed.sumI = peak.value;
        seed.x0 = seed.x1 = peak.x;
        seed.y0 = seed.y1 = peak.y;
        seed.z0 = seed.z1 = peak.z;
        seeds.push_back(seed);

        if (seeds.size() >= maxSeeds)
        {
            break;
        }
    }

    std::cout << "[CellLumen LocalMaxSeeds]"
              << " component_seeds=" << componentSeeds.size()
              << " local_peaks=" << peaks.size()
              << " kept=" << seeds.size()
              << " min_distance=" << minDistance
              << " threshold_high=" << thresholdHigh
              << std::endl;

    return seeds.empty() ? componentSeeds : seeds;
}

std::vector<cv::Mat> CellLumen::buildLocalContrastVolume(
    const std::vector<cv::Mat> &volume,
    float *normalizerOut,
    bool *cropContextAppliedOut) const
{
    if (normalizerOut != nullptr)
    {
        *normalizerOut = 0.0f;
    }
    if (cropContextAppliedOut != nullptr)
    {
        *cropContextAppliedOut = false;
    }

    std::vector<cv::Mat> contrast;
    contrast.reserve(volume.size());
    if (volume.empty())
    {
        return contrast;
    }

    const double signalSigma = std::max(0.0f, config.cellLumen.seededWatershedSignalSigma);
    const double backgroundSigma = std::max(
        signalSigma + 0.5,
        static_cast<double>(std::max(1.0f, config.cellLumen.seededWatershedBackgroundSigma)));

    for (const auto &slice : volume)
    {
        cv::Mat signal;
        if (signalSigma > 0.0)
        {
            cv::GaussianBlur(slice, signal, cv::Size(0, 0), signalSigma, signalSigma, cv::BORDER_REPLICATE);
        }
        else
        {
            signal = slice.clone();
        }

        cv::Mat background;
        cv::GaussianBlur(slice, background, cv::Size(0, 0), backgroundSigma, backgroundSigma, cv::BORDER_REPLICATE);

        cv::Mat local = signal - background;
        cv::max(local, 0.0f, local);
        contrast.push_back(local);
    }

    const CropContextEvidence cropEvidence =
        evaluateCropContextEvidence(volume, config.cellLumen);
    const bool cropContextApplied = cropEvidence.applied;
    if (cropContextAppliedOut != nullptr)
    {
        *cropContextAppliedOut = cropContextApplied;
    }

    const float configuredNormalizerQuantile = cropContextApplied
        ? config.cellLumen.seededWatershedCropContextNormalizerQuantile
        : config.cellLumen.seededWatershedContrastNormalizerQuantile;
    const float normalizerQuantile = clampf(
        configuredNormalizerQuantile,
        0.50f,
        1.0f);
    float normalizer = stackPercentile(contrast, normalizerQuantile, true);
    if (normalizer <= 1e-6f)
    {
        normalizer = std::max(1.0f, stackMaxValue(contrast));
    }
    if (normalizerOut != nullptr)
    {
        *normalizerOut = normalizer;
    }

    for (auto &slice : contrast)
    {
        slice.convertTo(slice, CV_32F, 1.0f / normalizer);
        cv::min(slice, 1.0f, slice);
        cv::max(slice, 0.0f, slice);
    }

    std::cout << "[CellLumen SeededWatershed Contrast]"
              << " signal_sigma=" << signalSigma
              << " background_sigma=" << backgroundSigma
              << " normalizer_quantile=" << normalizerQuantile
              << " normalizer=" << normalizer
              << " crop_context_enabled="
              << config.cellLumen.seededWatershedCropContextAdaptationEnabled
              << " crop_geometry_sides=" << cropEvidence.geometrySides
              << " crop_edge_continuity=" << cropEvidence.bestEdgeContinuity
              << " crop_edge_continuity_min=" << cropEvidence.minimumEdgeContinuity
              << " crop_context_applied=" << cropContextApplied
              << std::endl;
    return contrast;
}

std::vector<cv::Mat> CellLumen::buildFinalMergeGuardContrastVolume(
    const std::vector<cv::Mat> &volume,
    bool keepUnclipped) const
{
    std::vector<cv::Mat> contrast;
    contrast.reserve(volume.size());
    if (volume.empty())
    {
        return contrast;
    }

    // A difference of Gaussian signal makes a dim compact body comparable
    // with a bright body without using any annotated center. This stack is
    // created only behind a default-off merge guard, so established CellLumen
    // paths do no extra work and receive exactly the same raw-volume merge
    // decisions as before.
    const double signalSigma =
        std::max(0.0f, config.cellLumen.finalMergeDistinctPeakSignalSigma);
    const double backgroundSigma = std::max(
        signalSigma + 0.5,
        static_cast<double>(
            std::max(1.0f, config.cellLumen.finalMergeDistinctPeakBackgroundSigma)));
    for (const cv::Mat &slice : volume)
    {
        cv::Mat signal;
        if (signalSigma > 0.0)
        {
            cv::GaussianBlur(
                slice,
                signal,
                cv::Size(0, 0),
                signalSigma,
                signalSigma,
                cv::BORDER_REPLICATE);
        }
        else
        {
            signal = slice.clone();
        }

        cv::Mat background;
        cv::GaussianBlur(
            slice,
            background,
            cv::Size(0, 0),
            backgroundSigma,
            backgroundSigma,
            cv::BORDER_REPLICATE);
        cv::Mat local = signal - background;
        cv::max(local, 0.0f, local);
        contrast.push_back(local);
    }

    const CropContextEvidence cropEvidence =
        evaluateCropContextEvidence(volume, config.cellLumen);
    const float normalizerQuantile = std::clamp(
        cropEvidence.applied
            ? config.cellLumen.seededWatershedCropContextNormalizerQuantile
            : config.cellLumen.seededWatershedContrastNormalizerQuantile,
        0.50f,
        1.0f);
    float normalizer = stackPercentile(contrast, normalizerQuantile, true);
    if (normalizer <= 1e-6f)
    {
        normalizer = std::max(1.0f, stackMaxValue(contrast));
    }
    for (cv::Mat &slice : contrast)
    {
        slice.convertTo(slice, CV_32F, 1.0f / normalizer);
        if (!config.cellLumen.finalMergeDistinctPeakUnclippedContrastEnabled &&
            !keepUnclipped)
        {
            cv::min(slice, 1.0f, slice);
        }
        cv::max(slice, 0.0f, slice);
    }
    std::cout << "[CellLumen FinalMergeGuard Contrast]"
              << " signal_sigma=" << signalSigma
              << " background_sigma=" << backgroundSigma
              << " normalizer_quantile=" << normalizerQuantile
              << " normalizer=" << normalizer
              << " unclipped="
              << (config.cellLumen.finalMergeDistinctPeakUnclippedContrastEnabled ||
                  keepUnclipped)
              << " crop_geometry_sides=" << cropEvidence.geometrySides
              << " crop_edge_continuity=" << cropEvidence.bestEdgeContinuity
              << " crop_context_applied=" << cropEvidence.applied
              << std::endl;
    return contrast;
}

bool CellLumen::shouldPreserveDistinctPeakPair(
    const std::vector<cv::Mat> &contrast,
    const DetectedCell &lhs,
    const DetectedCell &rhs,
    cv::Point3f *leftPeakRaw,
    cv::Point3f *rightPeakRaw,
    float *peakSeparationOut,
    float *peakBalanceOut,
    float *valleyRatioOut,
    float *valleyDropOut) const
{
    if (contrast.empty() || contrast.front().empty())
    {
        return false;
    }

    struct LocalPeak
    {
        cv::Point3f rawPoint{};
        float value = -std::numeric_limits<float>::infinity();
    };

    const int zCount = static_cast<int>(contrast.size());
    const int rows = contrast.front().rows;
    const int cols = contrast.front().cols;
    const int radiusXY =
        std::max(0, config.cellLumen.finalMergeDistinctPeakSearchRadiusXY);
    const int radiusZ =
        std::max(0, config.cellLumen.finalMergeDistinctPeakSearchRadiusZ);
    const float zScale = effectiveZScaling();

    auto candidateRawCenter = [&](const DetectedCell &cell) {
        const float rawZ = std::isfinite(cell.zForCsv)
            ? cell.zForCsv
            : cell.centerScaled.z / std::max(1e-6f, zScale);
        return cv::Point3f(cell.centerScaled.x, cell.centerScaled.y, rawZ);
    };

    const cv::Point3f leftCenterRaw = candidateRawCenter(lhs);
    const cv::Point3f rightCenterRaw = candidateRawCenter(rhs);
    const cv::Point3f leftCenterPhysical(
        leftCenterRaw.x, leftCenterRaw.y, leftCenterRaw.z * zScale);
    const cv::Point3f rightCenterPhysical(
        rightCenterRaw.x, rightCenterRaw.y, rightCenterRaw.z * zScale);
    const cv::Point3f pairAxis = rightCenterPhysical - leftCenterPhysical;
    const float pairAxisLengthSq = pairAxis.dot(pairAxis);
    if (pairAxisLengthSq <= 1e-6f)
    {
        return false;
    }
    const cv::Point3f pairMidpoint =
        (leftCenterPhysical + rightCenterPhysical) * 0.5f;

    auto findPeakNearCandidate = [&](const DetectedCell &cell,
                                     bool selectLeftHalf) {
        LocalPeak peak;
        const int centerX = std::clamp(
            static_cast<int>(std::lround(cell.centerScaled.x)), 0, cols - 1);
        const int centerY = std::clamp(
            static_cast<int>(std::lround(cell.centerScaled.y)), 0, rows - 1);
        const float rawZ = candidateRawCenter(cell).z;
        const int centerZ = std::clamp(
            static_cast<int>(std::lround(rawZ)), 0, zCount - 1);
        const int x0 = std::max(0, centerX - radiusXY);
        const int x1 = std::min(cols - 1, centerX + radiusXY);
        const int y0 = std::max(0, centerY - radiusXY);
        const int y1 = std::min(rows - 1, centerY + radiusXY);
        const int z0 = std::max(0, centerZ - radiusZ);
        const int z1 = std::min(zCount - 1, centerZ + radiusZ);
        for (int z = z0; z <= z1; ++z)
        {
            const cv::Mat &slice = contrast[static_cast<size_t>(z)];
            for (int y = y0; y <= y1; ++y)
            {
                const float *row = slice.ptr<float>(y);
                for (int x = x0; x <= x1; ++x)
                {
                    // The two candidate search boxes often overlap in a dense
                    // frame. Independent maxima from those boxes can therefore
                    // select the same bright voxel and incorrectly report zero
                    // peak separation. Split physical XYZ space at the pair's
                    // perpendicular bisector so each candidate owns one
                    // disjoint half. The strict right-side comparison assigns
                    // bisector voxels only to the left search, which guarantees
                    // that the same image peak cannot satisfy both candidates.
                    const cv::Point3f voxelPhysical(
                        static_cast<float>(x),
                        static_cast<float>(y),
                        static_cast<float>(z) * zScale);
                    const float signedPairPosition =
                        (voxelPhysical - pairMidpoint).dot(pairAxis);
                    if ((selectLeftHalf && signedPairPosition > 0.0f) ||
                        (!selectLeftHalf && signedPairPosition <= 0.0f))
                    {
                        continue;
                    }

                    const float value = row[x];
                    if (std::isfinite(value) && value > peak.value)
                    {
                        peak.value = value;
                        peak.rawPoint = cv::Point3f(
                            static_cast<float>(x),
                            static_cast<float>(y),
                            static_cast<float>(z));
                    }
                }
            }
        }
        return peak;
    };

    const LocalPeak leftPeak = findPeakNearCandidate(lhs, true);
    const LocalPeak rightPeak = findPeakNearCandidate(rhs, false);
    if (!std::isfinite(leftPeak.value) || !std::isfinite(rightPeak.value) ||
        leftPeak.value <= 1e-6f || rightPeak.value <= 1e-6f)
    {
        return false;
    }

    const float dx = rightPeak.rawPoint.x - leftPeak.rawPoint.x;
    const float dy = rightPeak.rawPoint.y - leftPeak.rawPoint.y;
    const float dz =
        (rightPeak.rawPoint.z - leftPeak.rawPoint.z) * zScale;
    const float peakSeparation = std::sqrt(dx * dx + dy * dy + dz * dz);
    const bool separated = peakSeparation >=
        std::max(0.0f, config.cellLumen.finalMergeDistinctPeakMinSeparation);

    const float strongerPeak = std::max(leftPeak.value, rightPeak.value);
    const float weakerPeak = std::min(leftPeak.value, rightPeak.value);
    const float peakBalance = weakerPeak / std::max(1e-6f, strongerPeak);
    const bool balanced = peakBalance >= clampf(
        config.cellLumen.finalMergeDistinctPeakMinPeakBalance,
        0.0f,
        1.0f);

    // Two close candidates are preserved only when the image itself contains
    // two separated peaks and a relative brightness valley between them. The
    // absolute drop is measured on normalized local contrast, while the ratio
    // keeps the check useful across a large within-frame brightness range.
    const float valley = sampleLineMinimum(
        contrast, leftPeak.rawPoint, rightPeak.rawPoint);
    const float valleyRatio = valley / std::max(1e-6f, weakerPeak);
    const float valleyDrop = weakerPeak - valley;
    const bool valleySupported =
        valleyRatio <= clampf(
            config.cellLumen.finalMergeDistinctPeakMaxValleyRatio,
            0.0f,
            1.0f) &&
        valleyDrop >=
            std::max(0.0f, config.cellLumen.finalMergeDistinctPeakMinValleyDrop);
    const bool preserve = separated && balanced && valleySupported;

    if (leftPeakRaw != nullptr)
    {
        *leftPeakRaw = leftPeak.rawPoint;
    }
    if (rightPeakRaw != nullptr)
    {
        *rightPeakRaw = rightPeak.rawPoint;
    }
    if (peakSeparationOut != nullptr)
    {
        *peakSeparationOut = peakSeparation;
    }
    if (peakBalanceOut != nullptr)
    {
        *peakBalanceOut = peakBalance;
    }
    if (valleyRatioOut != nullptr)
    {
        *valleyRatioOut = valleyRatio;
    }
    if (valleyDropOut != nullptr)
    {
        *valleyDropOut = valleyDrop;
    }

    // Detailed measurements are emitted only when the default-off peak guard
    // is explicitly enabled. They make threshold tuning auditable from image
    // evidence without exposing annotations or changing any merge decision.
    std::cout << "[CellLumen DistinctPeakEvidence]"
              << " left_center=(" << lhs.centerScaled.x
              << "," << lhs.centerScaled.y
              << "," << lhs.zForCsv << ")"
              << " right_center=(" << rhs.centerScaled.x
              << "," << rhs.centerScaled.y
              << "," << rhs.zForCsv << ")"
              << " left_peak=(" << leftPeak.rawPoint.x
              << "," << leftPeak.rawPoint.y
              << "," << leftPeak.rawPoint.z << ")"
              << " right_peak=(" << rightPeak.rawPoint.x
              << "," << rightPeak.rawPoint.y
              << "," << rightPeak.rawPoint.z << ")"
              << " peak_separation=" << peakSeparation
              << " peak_balance=" << peakBalance
              << " valley_ratio=" << valleyRatio
              << " valley_drop=" << valleyDrop
              << " separated=" << separated
              << " balanced=" << balanced
              << " valley_supported=" << valleySupported
              << " preserve=" << preserve
              << std::endl;
    return preserve;
}

std::vector<CellLumen::DetectedCell> CellLumen::detectCellsBySeededWatershed(
    const std::vector<cv::Mat> &volume,
    const std::string &frameStem,
    SeededWatershedArtifacts *artifacts) const
{
    if (artifacts != nullptr)
    {
        *artifacts = SeededWatershedArtifacts{};
    }
    if (!config.cellLumen.seededWatershedEnabled || volume.empty())
    {
        return {};
    }

    float contrastNormalizer = 0.0f;
    bool cropContextApplied = false;
    const std::vector<cv::Mat> contrast = buildLocalContrastVolume(
        volume,
        &contrastNormalizer,
        &cropContextApplied);
    if (contrast.empty())
    {
        return {};
    }

    const int Z = static_cast<int>(contrast.size());
    const int Y = contrast[0].rows;
    const int X = contrast[0].cols;
    const float zScale = effectiveZScaling();

    const float seedThreshold = std::max(
        config.cellLumen.seededWatershedSeedThresholdFloor,
        stackPercentile(contrast,
                        clampf(config.cellLumen.seededWatershedSeedPercentile / 100.0f, 0.0f, 1.0f),
                        true));
    const float effectiveMaskPercentile = cropContextApplied
        ? config.cellLumen.seededWatershedCropContextMaskPercentile
        : config.cellLumen.seededWatershedMaskPercentile;
    float maskThreshold = std::max(
        config.cellLumen.seededWatershedMaskThresholdFloor,
        stackPercentile(contrast,
                        clampf(effectiveMaskPercentile / 100.0f, 0.0f, 1.0f),
                        true));
    maskThreshold = std::min(maskThreshold, seedThreshold * 0.95f);
    if (artifacts != nullptr)
    {
        artifacts->zSlices = Z;
        artifacts->rows = Y;
        artifacts->cols = X;
        artifacts->seedThreshold = seedThreshold;
        artifacts->maskThreshold = maskThreshold;
    }

    struct Peak
    {
        float value = 0.0f;
        int x = 0;
        int y = 0;
        int z = 0;
    };

    std::vector<Peak> peaks;
    peaks.reserve(512);
    const bool includeBoundaryPeaks =
        config.cellLumen.seededWatershedIncludeBoundaryPeaksEnabled;
    const bool includeLateralBoundaryPeaks =
        includeBoundaryPeaks ||
        config.cellLumen.seededWatershedIncludeLateralBoundaryPeaksEnabled;
    const int zBegin = includeBoundaryPeaks ? 0 : 1;
    const int zEnd = includeBoundaryPeaks ? Z : Z - 1;
    const int yBegin = includeLateralBoundaryPeaks ? 0 : 1;
    const int yEnd = includeLateralBoundaryPeaks ? Y : Y - 1;
    const int xBegin = includeLateralBoundaryPeaks ? 0 : 1;
    const int xEnd = includeLateralBoundaryPeaks ? X : X - 1;
    for (int z = zBegin; z < zEnd; ++z)
    {
        for (int y = yBegin; y < yEnd; ++y)
        {
            const float *row = contrast[static_cast<size_t>(z)].ptr<float>(y);
            for (int x = xBegin; x < xEnd; ++x)
            {
                const float value = row[x];
                if (value < seedThreshold)
                {
                    continue;
                }

                bool isLocalMaximum = true;
                for (int dz = -1; dz <= 1 && isLocalMaximum; ++dz)
                {
                    const int neighborZ = z + dz;
                    if (neighborZ < 0 || neighborZ >= Z)
                    {
                        continue;
                    }
                    const cv::Mat &neighborSlice = contrast[static_cast<size_t>(neighborZ)];
                    for (int dy = -1; dy <= 1 && isLocalMaximum; ++dy)
                    {
                        const int neighborY = y + dy;
                        if (neighborY < 0 || neighborY >= Y)
                        {
                            continue;
                        }
                        const float *neighborRow = neighborSlice.ptr<float>(neighborY);
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            if (dx == 0 && dy == 0 && dz == 0)
                            {
                                continue;
                            }
                            const int neighborX = x + dx;
                            if (neighborX < 0 || neighborX >= X)
                            {
                                continue;
                            }
                            if (neighborRow[neighborX] > value)
                            {
                                isLocalMaximum = false;
                                break;
                            }
                        }
                    }
                }

                if (isLocalMaximum)
                {
                    peaks.push_back(Peak{value, x, y, z});
                }
            }
        }
    }

    std::sort(peaks.begin(), peaks.end(), [](const Peak &lhs, const Peak &rhs) {
        const std::int64_t lhsValue = stableFloatRank(lhs.value);
        const std::int64_t rhsValue = stableFloatRank(rhs.value);
        if (lhsValue != rhsValue)
        {
            return lhsValue > rhsValue;
        }
        if (lhs.z != rhs.z)
        {
            return lhs.z < rhs.z;
        }
        if (lhs.y != rhs.y)
        {
            return lhs.y < rhs.y;
        }
        return lhs.x < rhs.x;
    });

    const float minSeedDistance = std::max(1.0f, config.cellLumen.seededWatershedMinSeedDistance);
    const float minSeedDistanceSq = minSeedDistance * minSeedDistance;
    const float closeSeedMinDistance = std::max(1.0f, config.cellLumen.seededWatershedCloseSeedMinDistance);
    const float closeSeedMinDistanceSq = closeSeedMinDistance * closeSeedMinDistance;
    const float minValleyDrop = std::max(0.0f, config.cellLumen.seededWatershedMinValleyDrop);
    const size_t maxSeeds = config.cellLumen.seededWatershedMaxSeeds > 0
        ? static_cast<size_t>(config.cellLumen.seededWatershedMaxSeeds)
        : std::numeric_limits<size_t>::max();
    std::vector<Peak> seeds;
    seeds.reserve(std::min(peaks.size(), maxSeeds));

    for (const Peak &peak : peaks)
    {
        bool tooClose = false;
        for (const Peak &seed : seeds)
        {
            const float dx = static_cast<float>(peak.x - seed.x);
            const float dy = static_cast<float>(peak.y - seed.y);
            const float dz = static_cast<float>(peak.z - seed.z) * zScale;
            const float distSq = dx * dx + dy * dy + dz * dz;
            if (distSq <= closeSeedMinDistanceSq)
            {
                tooClose = true;
                break;
            }
            if (distSq <= minSeedDistanceSq)
            {
                const cv::Point3f peakPoint(static_cast<float>(peak.x),
                                            static_cast<float>(peak.y),
                                            static_cast<float>(peak.z));
                const cv::Point3f seedPoint(static_cast<float>(seed.x),
                                            static_cast<float>(seed.y),
                                            static_cast<float>(seed.z));
                const float valley = sampleLineMinimum(contrast, peakPoint, seedPoint);
                const float valleyDrop = std::min(peak.value, seed.value) - valley;
                if (valleyDrop < minValleyDrop)
                {
                    tooClose = true;
                    break;
                }
            }
        }
        if (!tooClose)
        {
            seeds.push_back(peak);
            if (seeds.size() >= maxSeeds)
            {
                break;
            }
        }
    }

    if (seeds.empty())
    {
        std::cout << "[CellLumen SeededWatershed] no_seeds=1"
                  << " peaks=" << peaks.size()
                  << " seed_threshold=" << seedThreshold
                  << " mask_threshold=" << maskThreshold
                  << " raw_seed_threshold=" << seedThreshold * contrastNormalizer
                  << " raw_mask_threshold=" << maskThreshold * contrastNormalizer
                  << " mask_percentile=" << effectiveMaskPercentile
                  << " crop_context_applied=" << cropContextApplied
                  << std::endl;
        return {};
    }

    const auto lin = [Y, X](int z, int y, int x) -> size_t {
        return (static_cast<size_t>(z) * static_cast<size_t>(Y) + static_cast<size_t>(y)) *
               static_cast<size_t>(X) + static_cast<size_t>(x);
    };

    const size_t voxelTotal = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(X);
    std::vector<float> distanceToBoundary;
    size_t foregroundVoxelCount = 0;
    size_t boundaryVoxelCount = 0;
    if (config.cellLumen.seededWatershedUseDistanceTransform)
    {
        std::vector<unsigned char> foreground(voxelTotal, 0);
        for (int z = 0; z < Z; ++z)
        {
            const cv::Mat &slice = contrast[static_cast<size_t>(z)];
            for (int y = 0; y < Y; ++y)
            {
                const float *row = slice.ptr<float>(y);
                for (int x = 0; x < X; ++x)
                {
                    if (row[x] >= maskThreshold)
                    {
                        foreground[lin(z, y, x)] = 1;
                        foregroundVoxelCount++;
                    }
                }
            }
        }

        struct DistanceNode
        {
            float distance = 0.0f;
            int x = 0;
            int y = 0;
            int z = 0;
        };
        struct DistanceNodeCompare
        {
            bool operator()(const DistanceNode &lhs, const DistanceNode &rhs) const
            {
                const std::int64_t lhsDistance = stableFloatRank(lhs.distance);
                const std::int64_t rhsDistance = stableFloatRank(rhs.distance);
                if (lhsDistance != rhsDistance)
                {
                    return lhsDistance > rhsDistance;
                }
                if (lhs.z != rhs.z)
                {
                    return lhs.z > rhs.z;
                }
                if (lhs.y != rhs.y)
                {
                    return lhs.y > rhs.y;
                }
                return lhs.x > rhs.x;
            }
        };
        const std::array<cv::Point3i, 6> distanceNeighbors = {
            cv::Point3i{-1, 0, 0}, cv::Point3i{1, 0, 0},
            cv::Point3i{0, -1, 0}, cv::Point3i{0, 1, 0},
            cv::Point3i{0, 0, -1}, cv::Point3i{0, 0, 1}
        };

        distanceToBoundary.assign(voxelTotal, std::numeric_limits<float>::max());
        std::priority_queue<DistanceNode,
                            std::vector<DistanceNode>,
                            DistanceNodeCompare> distanceQueue;
        for (int z = 0; z < Z; ++z)
        {
            for (int y = 0; y < Y; ++y)
            {
                for (int x = 0; x < X; ++x)
                {
                    const size_t index = lin(z, y, x);
                    if (foreground[index] == 0)
                    {
                        continue;
                    }

                    bool touchesBackground = false;
                    for (const auto &delta : distanceNeighbors)
                    {
                        const int nx = x + delta.x;
                        const int ny = y + delta.y;
                        const int nz = z + delta.z;
                        if (nx < 0 || nx >= X || ny < 0 || ny >= Y || nz < 0 || nz >= Z ||
                            foreground[lin(nz, ny, nx)] == 0)
                        {
                            touchesBackground = true;
                            break;
                        }
                    }

                    if (touchesBackground)
                    {
                        distanceToBoundary[index] = 0.0f;
                        distanceQueue.push(DistanceNode{0.0f, x, y, z});
                        boundaryVoxelCount++;
                    }
                }
            }
        }

        while (!distanceQueue.empty())
        {
            DistanceNode node = distanceQueue.top();
            distanceQueue.pop();
            const size_t index = lin(node.z, node.y, node.x);
            if (node.distance > distanceToBoundary[index] + 1e-4f)
            {
                continue;
            }

            for (const auto &delta : distanceNeighbors)
            {
                const int nx = node.x + delta.x;
                const int ny = node.y + delta.y;
                const int nz = node.z + delta.z;
                if (nx < 0 || nx >= X || ny < 0 || ny >= Y || nz < 0 || nz >= Z)
                {
                    continue;
                }

                const size_t neighborIndex = lin(nz, ny, nx);
                if (foreground[neighborIndex] == 0)
                {
                    continue;
                }

                const float step = delta.z == 0 ? 1.0f : zScale;
                const float nextDistance = node.distance + step;
                if (nextDistance < distanceToBoundary[neighborIndex])
                {
                    distanceToBoundary[neighborIndex] = nextDistance;
                    distanceQueue.push(DistanceNode{nextDistance, nx, ny, nz});
                }
            }
        }

        std::cout << "[CellLumen SeededWatershed DistanceMap]"
                  << " foreground_voxels=" << foregroundVoxelCount
                  << " boundary_voxels=" << boundaryVoxelCount
                  << " z_scale=" << zScale
                  << std::endl;
    }

    const float configuredMaxGrowDistance =
        std::max(1.0f, config.cellLumen.seededWatershedMaxGrowDistance);
    const auto voxelPriority = [&](int z, int y, int x, int seedIndex) -> float {
        const float value = contrast[static_cast<size_t>(z)].ptr<float>(y)[x];
        const Peak &seed = seeds[static_cast<size_t>(seedIndex)];
        const float dx = static_cast<float>(x - seed.x);
        const float dy = static_cast<float>(y - seed.y);
        const float dz = static_cast<float>(z - seed.z) * zScale;
        const float distancePenalty =
            config.cellLumen.seededWatershedSeedDistancePenaltyWeight *
            std::sqrt(dx * dx + dy * dy + dz * dz) /
            configuredMaxGrowDistance;
        if (!distanceToBoundary.empty())
        {
            const float boundaryDistance = distanceToBoundary[lin(z, y, x)];
            const float safeBoundaryDistance =
                std::isfinite(boundaryDistance) ? boundaryDistance : 0.0f;
            return config.cellLumen.seededWatershedDistancePriorityWeight * safeBoundaryDistance +
                   config.cellLumen.seededWatershedContrastPriorityWeight * value -
                   distancePenalty;
        }
        return value - distancePenalty;
    };

    struct GrowNode
    {
        float priority = 0.0f;
        int seedIndex = 0;
        int x = 0;
        int y = 0;
        int z = 0;
    };
    struct GrowNodeCompare
    {
        bool operator()(const GrowNode &lhs, const GrowNode &rhs) const
        {
            const std::int64_t lhsPriority = stableFloatRank(lhs.priority);
            const std::int64_t rhsPriority = stableFloatRank(rhs.priority);
            if (lhsPriority != rhsPriority)
            {
                return lhsPriority < rhsPriority;
            }
            if (lhs.seedIndex != rhs.seedIndex)
            {
                return lhs.seedIndex > rhs.seedIndex;
            }
            if (lhs.z != rhs.z)
            {
                return lhs.z > rhs.z;
            }
            if (lhs.y != rhs.y)
            {
                return lhs.y > rhs.y;
            }
            return lhs.x > rhs.x;
        }
    };

    std::priority_queue<GrowNode, std::vector<GrowNode>, GrowNodeCompare> frontier;
    std::vector<int> labels(voxelTotal, 0);
    std::vector<EmbryoBrightTracker::Comp3DStat> stats(seeds.size());
    const bool distanceCoreCenterEnabled =
        config.cellLumen.seededWatershedUseDistanceTransform &&
        config.cellLumen.seededWatershedDistanceCoreCenterEnabled &&
        !distanceToBoundary.empty();
    const float distanceCoreFraction =
        clampf(config.cellLumen.seededWatershedDistanceCoreFraction, 0.0f, 1.0f);
    const float distanceCoreCenterBlend =
        clampf(config.cellLumen.seededWatershedDistanceCoreCenterBlend, 0.0f, 1.0f);
    // Maxima are accumulated during the existing grow pass. Therefore the
    // compatibility-off path allocates nothing and performs no extra full-volume
    // scan; the opt-in path needs only one later scan to collect its core centroid.
    std::vector<float> maxBoundaryDistanceBySeed;
    if (distanceCoreCenterEnabled)
    {
        maxBoundaryDistanceBySeed.assign(seeds.size(), -1.0f);
    }
    for (auto &stat : stats)
    {
        stat.x0 = X;
        stat.y0 = Y;
        stat.z0 = Z;
        stat.x1 = 0;
        stat.y1 = 0;
        stat.z1 = 0;
    }

    for (int i = 0; i < static_cast<int>(seeds.size()); ++i)
    {
        const Peak &seed = seeds[static_cast<size_t>(i)];
        frontier.push(GrowNode{voxelPriority(seed.z, seed.y, seed.x, i), i, seed.x, seed.y, seed.z});
    }

    const float maxGrowDistance = configuredMaxGrowDistance;
    const float maxGrowDistanceSq = maxGrowDistance * maxGrowDistance;
    const std::array<cv::Point3i, 26> neighbors = {
        cv::Point3i{-1, -1, -1}, cv::Point3i{0, -1, -1}, cv::Point3i{1, -1, -1},
        cv::Point3i{-1, 0, -1}, cv::Point3i{0, 0, -1}, cv::Point3i{1, 0, -1},
        cv::Point3i{-1, 1, -1}, cv::Point3i{0, 1, -1}, cv::Point3i{1, 1, -1},
        cv::Point3i{-1, -1, 0}, cv::Point3i{0, -1, 0}, cv::Point3i{1, -1, 0},
        cv::Point3i{-1, 0, 0}, cv::Point3i{1, 0, 0},
        cv::Point3i{-1, 1, 0}, cv::Point3i{0, 1, 0}, cv::Point3i{1, 1, 0},
        cv::Point3i{-1, -1, 1}, cv::Point3i{0, -1, 1}, cv::Point3i{1, -1, 1},
        cv::Point3i{-1, 0, 1}, cv::Point3i{0, 0, 1}, cv::Point3i{1, 0, 1},
        cv::Point3i{-1, 1, 1}, cv::Point3i{0, 1, 1}, cv::Point3i{1, 1, 1}
    };

    size_t assignedVoxels = 0;
    while (!frontier.empty())
    {
        GrowNode node = frontier.top();
        frontier.pop();

        if (node.x < 0 || node.x >= X || node.y < 0 || node.y >= Y || node.z < 0 || node.z >= Z)
        {
            continue;
        }

        const size_t index = lin(node.z, node.y, node.x);
        if (labels[index] != 0)
        {
            continue;
        }

        const float value = contrast[static_cast<size_t>(node.z)].ptr<float>(node.y)[node.x];
        if (value < maskThreshold)
        {
            continue;
        }

        const Peak &seed = seeds[static_cast<size_t>(node.seedIndex)];
        const float dxSeed = static_cast<float>(node.x - seed.x);
        const float dySeed = static_cast<float>(node.y - seed.y);
        const float dzSeed = static_cast<float>(node.z - seed.z) * zScale;
        const float distSeedSq = dxSeed * dxSeed + dySeed * dySeed + dzSeed * dzSeed;
        if (distSeedSq > maxGrowDistanceSq)
        {
            continue;
        }

        labels[index] = node.seedIndex + 1;
        ++assignedVoxels;

        if (distanceCoreCenterEnabled)
        {
            const float boundaryDistance = distanceToBoundary[index];
            if (std::isfinite(boundaryDistance))
            {
                float &seedMaximum =
                    maxBoundaryDistanceBySeed[static_cast<size_t>(node.seedIndex)];
                seedMaximum = std::max(seedMaximum, boundaryDistance);
            }
        }

        EmbryoBrightTracker::Comp3DStat &stat = stats[static_cast<size_t>(node.seedIndex)];
        const float rawValue = volume[static_cast<size_t>(node.z)].ptr<float>(node.y)[node.x];
        const double weight = static_cast<double>(std::max(1e-4f, value - maskThreshold));
        stat.vox++;
        stat.sumW += weight;
        stat.sx += weight * static_cast<double>(node.x);
        stat.sy += weight * static_cast<double>(node.y);
        stat.sz += weight * static_cast<double>(node.z);
        stat.ux += node.x;
        stat.uy += node.y;
        stat.uz += node.z;
        stat.sumI += rawValue;
        stat.x0 = std::min(stat.x0, node.x);
        stat.x1 = std::max(stat.x1, node.x);
        stat.y0 = std::min(stat.y0, node.y);
        stat.y1 = std::max(stat.y1, node.y);
        stat.z0 = std::min(stat.z0, node.z);
        stat.z1 = std::max(stat.z1, node.z);

        for (const auto &delta : neighbors)
        {
            const int nx = node.x + delta.x;
            const int ny = node.y + delta.y;
            const int nz = node.z + delta.z;
            if (nx < 0 || nx >= X || ny < 0 || ny >= Y || nz < 0 || nz >= Z)
            {
                continue;
            }
            const size_t neighborIndex = lin(nz, ny, nx);
            if (labels[neighborIndex] != 0)
            {
                continue;
            }
            const float neighborValue = contrast[static_cast<size_t>(nz)].ptr<float>(ny)[nx];
            if (neighborValue < maskThreshold)
            {
                continue;
            }

            const float ndx = static_cast<float>(nx - seed.x);
            const float ndy = static_cast<float>(ny - seed.y);
            const float ndz = static_cast<float>(nz - seed.z) * zScale;
            const float ndistSq = ndx * ndx + ndy * ndy + ndz * ndz;
            if (ndistSq > maxGrowDistanceSq)
            {
                continue;
            }

            frontier.push(GrowNode{voxelPriority(nz, ny, nx, node.seedIndex), node.seedIndex, nx, ny, nz});
        }
    }

    std::vector<double> distanceCoreSumX;
    std::vector<double> distanceCoreSumY;
    std::vector<double> distanceCoreSumZ;
    std::vector<size_t> distanceCoreVoxelCounts;
    if (distanceCoreCenterEnabled)
    {
        distanceCoreSumX.assign(seeds.size(), 0.0);
        distanceCoreSumY.assign(seeds.size(), 0.0);
        distanceCoreSumZ.assign(seeds.size(), 0.0);
        distanceCoreVoxelCounts.assign(seeds.size(), 0);

        // Use geometry rather than intensity inside the thickest fraction of
        // each final seed-owned mask. Thin protrusions have low boundary distance,
        // while uneven brightness cannot pull an unweighted core centroid toward
        // an internal hot spot. Labels are final here, after all grow competition.
        for (size_t index = 0; index < voxelTotal; ++index)
        {
            const int label = labels[index];
            if (label <= 0 || label > static_cast<int>(seeds.size()))
            {
                continue;
            }
            const size_t seedIndex = static_cast<size_t>(label - 1);
            const float maximumDistance = maxBoundaryDistanceBySeed[seedIndex];
            const float boundaryDistance = distanceToBoundary[index];
            if (maximumDistance < 0.0f || !std::isfinite(boundaryDistance) ||
                boundaryDistance < distanceCoreFraction * maximumDistance)
            {
                continue;
            }

            const int x = static_cast<int>(index % static_cast<size_t>(X));
            const size_t zy = index / static_cast<size_t>(X);
            const int y = static_cast<int>(zy % static_cast<size_t>(Y));
            const int z = static_cast<int>(zy / static_cast<size_t>(Y));
            distanceCoreSumX[seedIndex] += static_cast<double>(x);
            distanceCoreSumY[seedIndex] += static_cast<double>(y);
            distanceCoreSumZ[seedIndex] += static_cast<double>(z);
            ++distanceCoreVoxelCounts[seedIndex];
        }
    }

    const int configuredMinVoxels = config.cellLumen.seededWatershedMinVoxels > 0
        ? config.cellLumen.seededWatershedMinVoxels
        : computeMinComponentVoxels();
    int defaultQualifiedCells = 0;
    for (const auto &stat : stats)
    {
        if (stat.vox >= configuredMinVoxels && stat.sumW > 1e-9)
        {
            defaultQualifiedCells++;
        }
    }
    int minVoxels = configuredMinVoxels;
    if (config.cellLumen.seededWatershedAdaptiveMinVoxelsEnabled &&
        config.cellLumen.seededWatershedAdaptiveMinVoxelsCellCount > 0 &&
        config.cellLumen.seededWatershedAdaptiveDenseMinVoxels > 0 &&
        configuredMinVoxels > config.cellLumen.seededWatershedAdaptiveDenseMinVoxels &&
        defaultQualifiedCells >= config.cellLumen.seededWatershedAdaptiveMinVoxelsCellCount)
    {
        minVoxels = config.cellLumen.seededWatershedAdaptiveDenseMinVoxels;
    }
    std::vector<DetectedCell> cells;
    cells.reserve(stats.size());
    std::vector<std::uint8_t> qualifiedSeeds(stats.size(), 0);
    int skippedSmall = 0;
    int distanceCoreQualifiedLabels = 0;
    int distanceCoreAdjustedLabels = 0;
    size_t distanceCoreQualifiedVoxels = 0;
    const float centerSeedBlend = clampf(config.cellLumen.seededWatershedCenterSeedBlend, 0.0f, 1.0f);
    for (size_t i = 0; i < stats.size(); ++i)
    {
        const auto &stat = stats[i];
        if (stat.vox < minVoxels || stat.sumW <= 1e-9)
        {
            skippedSmall++;
            continue;
        }
        DetectedCell cell = makeDetectedCellFromComponent(stat);
        if (distanceCoreCenterEnabled && distanceCoreVoxelCounts[i] > 0)
        {
            const float inverseCoreCount =
                1.0f / static_cast<float>(distanceCoreVoxelCounts[i]);
            const cv::Point3f coreCenter(
                static_cast<float>(distanceCoreSumX[i]) * inverseCoreCount,
                static_cast<float>(distanceCoreSumY[i]) * inverseCoreCount,
                static_cast<float>(distanceCoreSumZ[i]) * inverseCoreCount * zScale +
                    config.cellLumen.zCenterOffsetScaled);

            // Blend against makeDetectedCellFromComponent's established center.
            // The existing seed-center blend remains a later, independent policy;
            // configurations that want a pure distance-core center should leave
            // seededWatershedCenterSeedBlend at zero.
            cell.centerScaled.x =
                (1.0f - distanceCoreCenterBlend) * cell.centerScaled.x +
                distanceCoreCenterBlend * coreCenter.x;
            cell.centerScaled.y =
                (1.0f - distanceCoreCenterBlend) * cell.centerScaled.y +
                distanceCoreCenterBlend * coreCenter.y;
            cell.centerScaled.z =
                (1.0f - distanceCoreCenterBlend) * cell.centerScaled.z +
                distanceCoreCenterBlend * coreCenter.z;
            cell.zForCsv = cell.centerScaled.z / zScale;
            ++distanceCoreQualifiedLabels;
            distanceCoreQualifiedVoxels += distanceCoreVoxelCounts[i];
            if (distanceCoreCenterBlend > 0.0f)
            {
                ++distanceCoreAdjustedLabels;
            }
        }
        if (centerSeedBlend > 0.0f)
        {
            const Peak &seed = seeds[i];
            const cv::Point3f seedCenter(static_cast<float>(seed.x),
                                         static_cast<float>(seed.y),
                                         static_cast<float>(seed.z) * zScale +
                                             config.cellLumen.zCenterOffsetScaled);
            cell.centerScaled.x = (1.0f - centerSeedBlend) * cell.centerScaled.x +
                                  centerSeedBlend * seedCenter.x;
            cell.centerScaled.y = (1.0f - centerSeedBlend) * cell.centerScaled.y +
                                  centerSeedBlend * seedCenter.y;
            cell.centerScaled.z = (1.0f - centerSeedBlend) * cell.centerScaled.z +
                                  centerSeedBlend * seedCenter.z;
            cell.zForCsv = cell.centerScaled.z / zScale;
        }
        if (artifacts != nullptr)
        {
            qualifiedSeeds[i] = 1;
            // Save the exact qualified seed candidate before biological priors.
            // The irregular-body path can then replace only seeds belonging to
            // one supported connected group.  No voxel data is copied here and
            // the legacy return value below remains unchanged.
            artifacts->seedCellsBeforePriors.push_back(cell);
            artifacts->seedLabelsBeforePriors.push_back(static_cast<int>(i + 1));
        }
        cells.push_back(cell);
    }

    if (distanceCoreCenterEnabled)
    {
        int labelsWithAssignedVoxels = 0;
        int labelsWithCoreVoxels = 0;
        size_t totalCoreVoxels = 0;
        size_t minCoreVoxels = std::numeric_limits<size_t>::max();
        size_t maxCoreVoxels = 0;
        double totalMaximumDistance = 0.0;
        float minMaximumDistance = std::numeric_limits<float>::max();
        float maxMaximumDistance = 0.0f;
        for (size_t i = 0; i < stats.size(); ++i)
        {
            if (stats[i].vox > 0 && maxBoundaryDistanceBySeed[i] >= 0.0f)
            {
                ++labelsWithAssignedVoxels;
                totalMaximumDistance += maxBoundaryDistanceBySeed[i];
                minMaximumDistance =
                    std::min(minMaximumDistance, maxBoundaryDistanceBySeed[i]);
                maxMaximumDistance =
                    std::max(maxMaximumDistance, maxBoundaryDistanceBySeed[i]);
            }
            if (distanceCoreVoxelCounts[i] > 0)
            {
                ++labelsWithCoreVoxels;
                totalCoreVoxels += distanceCoreVoxelCounts[i];
                minCoreVoxels = std::min(minCoreVoxels, distanceCoreVoxelCounts[i]);
                maxCoreVoxels = std::max(maxCoreVoxels, distanceCoreVoxelCounts[i]);
            }
        }
        const double meanMaximumDistance = labelsWithAssignedVoxels > 0
            ? totalMaximumDistance / static_cast<double>(labelsWithAssignedVoxels)
            : 0.0;
        const double meanCoreVoxels = labelsWithCoreVoxels > 0
            ? static_cast<double>(totalCoreVoxels) /
                  static_cast<double>(labelsWithCoreVoxels)
            : 0.0;

        std::cout << "[CellLumen SeededWatershed DistanceCoreCenter]"
                  << " frame=" << frameStem
                  << " enabled=1"
                  << " fraction=" << distanceCoreFraction
                  << " blend=" << distanceCoreCenterBlend
                  << " labels_with_assigned_voxels=" << labelsWithAssignedVoxels
                  << " labels_with_core_voxels=" << labelsWithCoreVoxels
                  << " qualified_core_labels=" << distanceCoreQualifiedLabels
                  << " adjusted_labels=" << distanceCoreAdjustedLabels
                  << " total_core_voxels=" << totalCoreVoxels
                  << " qualified_core_voxels=" << distanceCoreQualifiedVoxels
                  << " min_core_voxels="
                  << (labelsWithCoreVoxels > 0 ? minCoreVoxels : 0)
                  << " mean_core_voxels=" << meanCoreVoxels
                  << " max_core_voxels=" << maxCoreVoxels
                  << " min_max_boundary_distance="
                  << (labelsWithAssignedVoxels > 0 ? minMaximumDistance : 0.0f)
                  << " mean_max_boundary_distance=" << meanMaximumDistance
                  << " max_max_boundary_distance=" << maxMaximumDistance
                  << std::endl;
    }

    if (artifacts != nullptr)
    {
        const std::array<cv::Point3i, 6> componentNeighbors = {
            cv::Point3i{-1, 0, 0}, cv::Point3i{1, 0, 0},
            cv::Point3i{0, -1, 0}, cv::Point3i{0, 1, 0},
            cv::Point3i{0, 0, -1}, cv::Point3i{0, 0, 1}
        };
        std::queue<size_t> componentQueue;

        // The legacy path intentionally aggregates all voxels owned by one seed.
        // A seed can nevertheless own several disconnected islands after watershed
        // competition. Shadow candidates must each be one connected 3D mask, so
        // relabel those islands without changing the legacy cell returned above.
        artifacts->splitLabels.assign(voxelTotal, 0);
        artifacts->splitSourceSeedLabels.assign(1, 0);
        int splitLabel = 0;
        for (size_t startIndex = 0; startIndex < voxelTotal; ++startIndex)
        {
            const int sourceSeedLabel = labels[startIndex];
            if (sourceSeedLabel <= 0 ||
                sourceSeedLabel > static_cast<int>(qualifiedSeeds.size()) ||
                qualifiedSeeds[static_cast<size_t>(sourceSeedLabel - 1)] == 0 ||
                artifacts->splitLabels[startIndex] != 0)
            {
                continue;
            }

            ++splitLabel;
            EmbryoBrightTracker::Comp3DStat splitStat;
            splitStat.x0 = X;
            splitStat.y0 = Y;
            splitStat.z0 = Z;
            splitStat.x1 = 0;
            splitStat.y1 = 0;
            splitStat.z1 = 0;
            artifacts->splitLabels[startIndex] = splitLabel;
            componentQueue.push(startIndex);

            while (!componentQueue.empty())
            {
                const size_t index = componentQueue.front();
                componentQueue.pop();
                const int x = static_cast<int>(index % static_cast<size_t>(X));
                const size_t zy = index / static_cast<size_t>(X);
                const int y = static_cast<int>(zy % static_cast<size_t>(Y));
                const int z = static_cast<int>(zy / static_cast<size_t>(Y));

                const float rawValue = volume[static_cast<size_t>(z)].ptr<float>(y)[x];
                const float contrastValue = contrast[static_cast<size_t>(z)].ptr<float>(y)[x];
                const double weight = static_cast<double>(
                    std::max(1.0e-4f, contrastValue - maskThreshold));
                splitStat.vox++;
                splitStat.sumW += weight;
                splitStat.sx += weight * static_cast<double>(x);
                splitStat.sy += weight * static_cast<double>(y);
                splitStat.sz += weight * static_cast<double>(z);
                splitStat.ux += x;
                splitStat.uy += y;
                splitStat.uz += z;
                splitStat.sumI += rawValue;
                splitStat.x0 = std::min(splitStat.x0, x);
                splitStat.x1 = std::max(splitStat.x1, x);
                splitStat.y0 = std::min(splitStat.y0, y);
                splitStat.y1 = std::max(splitStat.y1, y);
                splitStat.z0 = std::min(splitStat.z0, z);
                splitStat.z1 = std::max(splitStat.z1, z);

                for (const auto &delta : componentNeighbors)
                {
                    const int nx = x + delta.x;
                    const int ny = y + delta.y;
                    const int nz = z + delta.z;
                    if (nx < 0 || nx >= X || ny < 0 || ny >= Y || nz < 0 || nz >= Z)
                    {
                        continue;
                    }
                    const size_t neighborIndex = lin(nz, ny, nx);
                    if (labels[neighborIndex] != sourceSeedLabel ||
                        artifacts->splitLabels[neighborIndex] != 0)
                    {
                        continue;
                    }
                    artifacts->splitLabels[neighborIndex] = splitLabel;
                    componentQueue.push(neighborIndex);
                }
            }

            DetectedCell splitCell = makeDetectedCellFromComponent(splitStat);
            splitCell.name = frameStem + "_split_" + std::to_string(splitLabel);
            splitCell.zForCsv = splitCell.centerScaled.z / zScale;
            artifacts->splitCells.push_back(std::move(splitCell));
            artifacts->splitSourceSeedLabels.push_back(sourceSeedLabel);
        }

        artifacts->splitIsPrimary.assign(artifacts->splitCells.size() + 1, 0);
        artifacts->splitSourceVoxelFractions.assign(artifacts->splitCells.size() + 1, 0.0f);
        std::vector<int> largestComponentBySeed(stats.size() + 1, 0);
        for (size_t label = 1; label <= artifacts->splitCells.size(); ++label)
        {
            const int sourceSeedLabel = artifacts->splitSourceSeedLabels[label];
            const int sourceVoxels = stats[static_cast<size_t>(sourceSeedLabel - 1)].vox;
            artifacts->splitSourceVoxelFractions[label] =
                static_cast<float>(artifacts->splitCells[label - 1].voxelCount) /
                static_cast<float>(std::max(1, sourceVoxels));
            int &largestLabel = largestComponentBySeed[static_cast<size_t>(sourceSeedLabel)];
            if (largestLabel == 0 ||
                artifacts->splitCells[label - 1].voxelCount >
                    artifacts->splitCells[static_cast<size_t>(largestLabel - 1)].voxelCount)
            {
                largestLabel = static_cast<int>(label);
            }
        }
        for (const int label : largestComponentBySeed)
        {
            if (label > 0)
            {
                artifacts->splitIsPrimary[static_cast<size_t>(label)] = 1;
            }
        }

        artifacts->mergedLabels.assign(voxelTotal, 0);
        artifacts->splitToMerged.assign(artifacts->splitCells.size() + 1, 0);
        int mergedLabel = 0;
        const bool autoBodyShapeEnabled =
            config.cellLumen.seededWatershedConnectedBasinMergeEnabled &&
            config.cellLumen.seededWatershedAutoBodyShapeEnabled;

        for (size_t startIndex = 0; startIndex < voxelTotal; ++startIndex)
        {
            if (artifacts->splitLabels[startIndex] == 0 ||
                artifacts->mergedLabels[startIndex] != 0)
            {
                continue;
            }

            ++mergedLabel;
            EmbryoBrightTracker::Comp3DStat mergedStat;
            mergedStat.x0 = X;
            mergedStat.y0 = Y;
            mergedStat.z0 = Z;
            mergedStat.x1 = 0;
            mergedStat.y1 = 0;
            mergedStat.z1 = 0;
            // These second moments are intentionally local to the opt-in
            // connected-basin path. Comp3DStat is shared by many legacy
            // component builders, so extending it would risk reading fields
            // that older paths never initialize. The existing first moments
            // above and these three values are sufficient for the AutoBodyShape
            // axis ratios without storing the full voxel list.
            double autoShapeWeightedX2 = 0.0;
            double autoShapeWeightedY2 = 0.0;
            double autoShapeWeightedZ2 = 0.0;
            artifacts->mergedLabels[startIndex] = mergedLabel;
            componentQueue.push(startIndex);

            while (!componentQueue.empty())
            {
                const size_t index = componentQueue.front();
                componentQueue.pop();
                const int x = static_cast<int>(index % static_cast<size_t>(X));
                const size_t zy = index / static_cast<size_t>(X);
                const int y = static_cast<int>(zy % static_cast<size_t>(Y));
                const int z = static_cast<int>(zy / static_cast<size_t>(Y));
                const int splitLabel = artifacts->splitLabels[index];
                if (splitLabel > 0 &&
                    splitLabel < static_cast<int>(artifacts->splitToMerged.size()))
                {
                    artifacts->splitToMerged[static_cast<size_t>(splitLabel)] = mergedLabel;
                }

                const float rawValue = volume[static_cast<size_t>(z)].ptr<float>(y)[x];
                const float contrastValue = contrast[static_cast<size_t>(z)].ptr<float>(y)[x];
                const double weight = static_cast<double>(
                    std::max(1.0e-4f, contrastValue - maskThreshold));
                mergedStat.vox++;
                mergedStat.sumW += weight;
                mergedStat.sx += weight * static_cast<double>(x);
                mergedStat.sy += weight * static_cast<double>(y);
                mergedStat.sz += weight * static_cast<double>(z);
                if (autoBodyShapeEnabled)
                {
                    autoShapeWeightedX2 += weight * static_cast<double>(x) * static_cast<double>(x);
                    autoShapeWeightedY2 += weight * static_cast<double>(y) * static_cast<double>(y);
                    autoShapeWeightedZ2 += weight * static_cast<double>(z) * static_cast<double>(z);
                }
                mergedStat.ux += x;
                mergedStat.uy += y;
                mergedStat.uz += z;
                mergedStat.sumI += rawValue;
                mergedStat.x0 = std::min(mergedStat.x0, x);
                mergedStat.x1 = std::max(mergedStat.x1, x);
                mergedStat.y0 = std::min(mergedStat.y0, y);
                mergedStat.y1 = std::max(mergedStat.y1, y);
                mergedStat.z0 = std::min(mergedStat.z0, z);
                mergedStat.z1 = std::max(mergedStat.z1, z);

                for (const auto &delta : componentNeighbors)
                {
                    const int nx = x + delta.x;
                    const int ny = y + delta.y;
                    const int nz = z + delta.z;
                    if (nx < 0 || nx >= X || ny < 0 || ny >= Y || nz < 0 || nz >= Z)
                    {
                        continue;
                    }
                    const size_t neighborIndex = lin(nz, ny, nx);
                    if (artifacts->splitLabels[neighborIndex] == 0 ||
                        artifacts->mergedLabels[neighborIndex] != 0)
                    {
                        continue;
                    }
                    artifacts->mergedLabels[neighborIndex] = mergedLabel;
                    componentQueue.push(neighborIndex);
                }
            }

            DetectedCell mergedCell = makeDetectedCellFromComponent(mergedStat);
            if (autoBodyShapeEnabled)
            {
                const float legacyXRadius = mergedCell.majorRadius;
                const float legacyYRadius = mergedCell.bRadius;
                const float legacyZRadius = mergedCell.minorRadius;
                const int minVoxels = std::max(
                    1, config.cellLumen.seededWatershedAutoBodyShapeMinVoxels);
                const bool touchesVolumeBoundary =
                    mergedStat.x0 <= 0 || mergedStat.x1 >= X - 1 ||
                    mergedStat.y0 <= 0 || mergedStat.y1 >= Y - 1 ||
                    mergedStat.z0 <= 0 || mergedStat.z1 >= Z - 1;
                std::string fallbackReason;

                if (mergedStat.vox < minVoxels)
                {
                    fallbackReason = "insufficient_voxels";
                }
                else if (touchesVolumeBoundary)
                {
                    // A cropped basin has an unknown missing volume. Retaining
                    // the legacy bounded estimate is safer than normalizing a
                    // new ellipsoid to an incomplete mask.
                    fallbackReason = "cropped_component";
                }
                else if (!(mergedStat.sumW > 1.0e-9) || !std::isfinite(mergedStat.sumW))
                {
                    fallbackReason = "invalid_weight_sum";
                }
                else
                {
                    const double inverseWeight = 1.0 / mergedStat.sumW;
                    const double meanX = mergedStat.sx * inverseWeight;
                    const double meanY = mergedStat.sy * inverseWeight;
                    const double meanZ = mergedStat.sz * inverseWeight;
                    const double varianceX =
                        autoShapeWeightedX2 * inverseWeight - meanX * meanX;
                    const double varianceY =
                        autoShapeWeightedY2 * inverseWeight - meanY * meanY;
                    const double varianceZRaw =
                        autoShapeWeightedZ2 * inverseWeight - meanZ * meanZ;
                    const double varianceZScaled =
                        varianceZRaw * static_cast<double>(zScale) * static_cast<double>(zScale);
                    constexpr double varianceFloor = 1.0e-6;

                    if (!std::isfinite(varianceX) || !std::isfinite(varianceY) ||
                        !std::isfinite(varianceZScaled) ||
                        varianceX <= varianceFloor || varianceY <= varianceFloor ||
                        varianceZScaled <= varianceFloor)
                    {
                        fallbackReason = "degenerate_weighted_variance";
                    }
                    else
                    {
                        // A uniformly filled ellipsoid's axis ratios equal the
                        // square roots of its coordinate-variance ratios. Local
                        // contrast weights suppress dim, thin protrusions when
                        // estimating those ratios. The common normalization
                        // below then forces the output volume to equal the
                        // measured foreground volume, so no manual radius or
                        // dataset-sized maximum is needed and genuine growth is
                        // retained from frame to frame.
                        const double ratioX = std::sqrt(varianceX);
                        const double ratioY = std::sqrt(varianceY);
                        const double ratioZ = std::sqrt(varianceZScaled);
                        const double ratioProduct = ratioX * ratioY * ratioZ;
                        const double physicalMaskVolume =
                            static_cast<double>(mergedStat.vox) * static_cast<double>(zScale);
                        const double targetAxisProduct =
                            3.0 * physicalMaskVolume /
                            (4.0 * static_cast<double>(M_PI));
                        const double commonScale =
                            std::cbrt(targetAxisProduct / ratioProduct);
                        const float radiusX = static_cast<float>(commonScale * ratioX);
                        const float radiusY = static_cast<float>(commonScale * ratioY);
                        const float radiusZ = static_cast<float>(commonScale * ratioZ);

                        if (!std::isfinite(commonScale) || !(commonScale > 0.0) ||
                            !std::isfinite(radiusX) || !std::isfinite(radiusY) ||
                            !std::isfinite(radiusZ) ||
                            !(radiusX > 0.0f) || !(radiusY > 0.0f) || !(radiusZ > 0.0f))
                        {
                            fallbackReason = "invalid_normalized_radii";
                        }
                        else
                        {
                            if (config.cellLumen.preserveOutputXyRadiusOrderEnabled)
                            {
                                mergedCell.majorRadius = radiusX;
                                mergedCell.bRadius = radiusY;
                            }
                            else
                            {
                                // Preserve legacy zero-rotation semantics for
                                // configs that still expect majorRadius to be
                                // the larger equatorial value. Z is never mixed
                                // into that historical XY ordering convention.
                                mergedCell.majorRadius = std::max(radiusX, radiusY);
                                mergedCell.bRadius = std::min(radiusX, radiusY);
                            }
                            mergedCell.minorRadius = radiusZ;
                        }
                    }
                }

                std::cout << "[CellLumen SeededWatershed AutoBodyShape]"
                          << " enabled=1"
                          << " merged_label=" << mergedLabel
                          << " voxels=" << mergedStat.vox
                          << " weight_sum=" << mergedStat.sumW
                          << " physical_mask_volume="
                          << (static_cast<double>(mergedStat.vox) * static_cast<double>(zScale))
                          << " legacy_axes=" << legacyXRadius << "/"
                          << legacyYRadius << "/" << legacyZRadius
                          << " output_axes=" << mergedCell.majorRadius << "/"
                          << mergedCell.bRadius << "/" << mergedCell.minorRadius
                          << " selected="
                          << (fallbackReason.empty()
                                  ? "volume_constrained_contrast_moments"
                                  : "legacy_fallback")
                          << " fallback_reason="
                          << (fallbackReason.empty() ? "none" : fallbackReason)
                          << std::endl;
            }
            mergedCell.name = frameStem + "_merged_" + std::to_string(mergedLabel);
            mergedCell.zForCsv = mergedCell.centerScaled.z / zScale;
            artifacts->mergedCells.push_back(std::move(mergedCell));
        }

        for (size_t label = 1; label < artifacts->splitToMerged.size(); ++label)
        {
            if (artifacts->splitToMerged[label] == 0)
            {
                throw std::runtime_error(
                    "CellLumen shadow invariant failed: split candidate has no merged group.");
            }
        }
    }

    cells = applyBiologicalPriors(cells, volume, "seeded_watershed");

    std::sort(cells.begin(), cells.end(), detectedCellCenterYxzLess);

    for (size_t i = 0; i < cells.size(); ++i)
    {
        cells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        cells[i].zForCsv = cells[i].centerScaled.z / effectiveZScaling();
    }

    std::cout << "[CellLumen SeededWatershed]"
              << " peaks=" << peaks.size()
              << " seeds=" << seeds.size()
              << " seed_threshold=" << seedThreshold
              << " mask_threshold=" << maskThreshold
              << " raw_seed_threshold=" << seedThreshold * contrastNormalizer
              << " raw_mask_threshold=" << maskThreshold * contrastNormalizer
              << " mask_percentile=" << effectiveMaskPercentile
              << " crop_context_applied=" << cropContextApplied
              << " min_seed_distance=" << minSeedDistance
              << " close_seed_min_distance=" << closeSeedMinDistance
              << " min_valley_drop=" << minValleyDrop
              << " max_grow_distance=" << maxGrowDistance
              << " distance_transform=" << (distanceToBoundary.empty() ? 0 : 1)
              << " include_boundary_peaks=" << (includeBoundaryPeaks ? 1 : 0)
              << " include_lateral_boundary_peaks=" << (includeLateralBoundaryPeaks ? 1 : 0)
              << " center_seed_blend=" << centerSeedBlend
              << " assigned_voxels=" << assignedVoxels
              << " min_voxels=" << minVoxels
              << " configured_min_voxels=" << configuredMinVoxels
              << " default_qualified_cells=" << defaultQualifiedCells
              << " skipped_small=" << skippedSmall
              << " cells=" << cells.size()
              << std::endl;

    return cells;
}

std::vector<CellLumen::DetectedCell> CellLumen::reconcileIrregularWatershedBodies(
    const std::vector<cv::Mat> &volume,
    const std::string &frameStem,
    const std::vector<DetectedCell> &legacyCells,
    const SeededWatershedArtifacts &artifacts) const
{
    const auto &settings = config.cellLumen;
    if (!settings.irregularBodyReconcileEnabled)
    {
        return legacyCells;
    }

    const size_t expectedVoxels =
        static_cast<size_t>(std::max(0, artifacts.zSlices)) *
        static_cast<size_t>(std::max(0, artifacts.rows)) *
        static_cast<size_t>(std::max(0, artifacts.cols));
    const bool artifactsComplete =
        !volume.empty() &&
        artifacts.zSlices == static_cast<int>(volume.size()) &&
        artifacts.rows == volume.front().rows &&
        artifacts.cols == volume.front().cols &&
        artifacts.splitLabels.size() == expectedVoxels &&
        artifacts.mergedLabels.size() == expectedVoxels &&
        artifacts.splitSourceSeedLabels.size() == artifacts.splitCells.size() + 1 &&
        artifacts.splitIsPrimary.size() == artifacts.splitCells.size() + 1 &&
        artifacts.splitSourceVoxelFractions.size() == artifacts.splitCells.size() + 1 &&
        artifacts.splitToMerged.size() == artifacts.splitCells.size() + 1 &&
        artifacts.seedCellsBeforePriors.size() == artifacts.seedLabelsBeforePriors.size();
    if (!artifactsComplete)
    {
        std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                  << " reason=incomplete_artifacts"
                  << " legacy_cells=" << legacyCells.size()
                  << std::endl;
        return legacyCells;
    }

    const float background = estimateBackgroundValue(volume);
    std::vector<IrregularBodyReconciler::CandidateView> splitCandidates;
    splitCandidates.reserve(artifacts.splitCells.size());
    for (size_t label = 1; label <= artifacts.splitCells.size(); ++label)
    {
        const DetectedCell &cell = artifacts.splitCells[label - 1];
        IrregularBodyReconciler::CandidateView candidate;
        candidate.splitLabel = static_cast<int>(label);
        candidate.sourceSeedLabel = artifacts.splitSourceSeedLabels[label];
        candidate.mergedLabel = artifacts.splitToMerged[label];
        candidate.primary = artifacts.splitIsPrimary[label] != 0;
        candidate.sourceVoxelFraction = artifacts.splitSourceVoxelFractions[label];
        candidate.centerX = cell.centerScaled.x;
        candidate.centerY = cell.centerScaled.y;
        candidate.centerZScaled = cell.centerScaled.z;
        candidate.voxelCount = cell.voxelCount;
        candidate.meanIntensity = cell.meanIntensity;
        candidate.localBackground = background;
        splitCandidates.push_back(candidate);
    }

    std::vector<IrregularBodyReconciler::CandidateView> mergedCandidates;
    mergedCandidates.reserve(artifacts.mergedCells.size());
    for (size_t label = 1; label <= artifacts.mergedCells.size(); ++label)
    {
        const DetectedCell &cell = artifacts.mergedCells[label - 1];
        IrregularBodyReconciler::CandidateView candidate;
        candidate.splitLabel = static_cast<int>(label);
        candidate.mergedLabel = static_cast<int>(label);
        candidate.centerX = cell.centerScaled.x;
        candidate.centerY = cell.centerScaled.y;
        candidate.centerZScaled = cell.centerScaled.z;
        candidate.voxelCount = cell.voxelCount;
        candidate.meanIntensity = cell.meanIntensity;
        candidate.localBackground = background;
        mergedCandidates.push_back(candidate);
    }

    IrregularBodyReconciler::InputView input;
    input.zSlices = artifacts.zSlices;
    input.rows = artifacts.rows;
    input.cols = artifacts.cols;
    input.zScale = effectiveZScaling();
    input.splitLabels = &artifacts.splitLabels;
    input.mergedLabels = &artifacts.mergedLabels;
    input.rawIntensityAt = [&volume](int z, int y, int x) {
        return volume[static_cast<size_t>(z)].ptr<float>(y)[x];
    };
    input.splitCandidates = &splitCandidates;
    input.mergedCandidates = &mergedCandidates;

    IrregularBodyReconciler::Config reconcileConfig;
    reconcileConfig.enabled = settings.irregularBodyReconcileEnabled;
    reconcileConfig.diagnosticOnly = settings.irregularBodyReconcileDiagnosticOnly;
    reconcileConfig.apply = settings.irregularBodyReconcileApply;
    reconcileConfig.minPrimarySeeds = settings.irregularBodyReconcileMinPrimarySeeds;
    reconcileConfig.maxPrimarySeeds = settings.irregularBodyReconcileMaxPrimarySeeds;
    reconcileConfig.minSupportVoxels = settings.irregularBodyReconcileMinSupportVoxels;
    reconcileConfig.maxSupportVoxelsForPath =
        settings.irregularBodyReconcileMaxSupportVoxelsForPath;
    reconcileConfig.rejectBoundaryContact = settings.irregularBodyReconcileRejectBoundaryTouch;
    reconcileConfig.minMergedElongation = settings.irregularBodyReconcileMinMergedElongation;
    reconcileConfig.minSeedAxisAlignment = settings.irregularBodyReconcileMinSeedAxisAlignment;
    reconcileConfig.minPcaVariance = settings.irregularBodyReconcileMinPcaVariance;
    reconcileConfig.bridgeSampleStepPhysical =
        settings.irregularBodyReconcileBridgeSampleStepPhysical;
    reconcileConfig.minBridgeInteriorSamples =
        settings.irregularBodyReconcileMinBridgeInteriorSamples;
    reconcileConfig.bridgeSampleThresholdFraction =
        settings.irregularBodyReconcileBridgeSampleThresholdFraction;
    reconcileConfig.minBridgeContinuity = settings.irregularBodyReconcileMinBridgeContinuity;
    reconcileConfig.minBridgeValleyRatio = settings.irregularBodyReconcileMinBridgeValleyRatio;
    reconcileConfig.maxBridgePathDetourRatio =
        settings.irregularBodyReconcileMaxBridgePathDetourRatio;
    reconcileConfig.softEvidenceV3Enabled =
        settings.irregularBodyReconcileSoftEvidenceV3Enabled;
    reconcileConfig.softEvidenceQuantile =
        settings.irregularBodyReconcileSoftEvidenceQuantile;
    reconcileConfig.softEvidenceMaxWeakBridgeFraction =
        settings.irregularBodyReconcileSoftEvidenceMaxWeakBridgeFraction;
    reconcileConfig.softEvidenceMaxWeakRunFraction =
        settings.irregularBodyReconcileSoftEvidenceMaxWeakRunFraction;
    reconcileConfig.softEvidenceMinSupportVoxelsPerTreeLength =
        settings.irregularBodyReconcileSoftEvidenceMinSupportVoxelsPerTreeLength;
    reconcileConfig.softEvidenceMinBoundingBoxOccupancy =
        settings.irregularBodyReconcileSoftEvidenceMinBoundingBoxOccupancy;
    reconcileConfig.softEvidenceMinGroupScore =
        settings.irregularBodyReconcileSoftEvidenceMinGroupScore;
    reconcileConfig.adaptiveEvidenceV4Enabled =
        settings.irregularBodyReconcileAdaptiveEvidenceV4Enabled;
    reconcileConfig.adaptiveEvidenceBoundaryPenalty =
        settings.irregularBodyReconcileAdaptiveEvidenceBoundaryPenalty;
    reconcileConfig.adaptiveEvidenceShapeAmbiguityWeight =
        settings.irregularBodyReconcileAdaptiveEvidenceShapeAmbiguityWeight;
    reconcileConfig.adaptiveEvidenceAxialCrowdingWeight =
        settings.irregularBodyReconcileAdaptiveEvidenceAxialCrowdingWeight;

    IrregularBodyReconciler::Result result;
    try
    {
        result = IrregularBodyReconciler::evaluate(input, reconcileConfig);
    }
    catch (const std::exception &error)
    {
        // This is an experimental optional repair.  Invalid evidence must never
        // turn a previously successful Cell Lumen frame into a failed frame.
        std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                  << " reason=evaluator_error"
                  << " error=" << error.what()
                  << std::endl;
        return legacyCells;
    }

    for (const auto &decision : result.groups)
    {
        std::cout << "[CellLumen IrregularBody Group]"
                  << " merged_label=" << decision.mergedLabel
                  << " primary_seeds=" << decision.metrics.primarySeedCount
                  << " support_voxels=" << decision.metrics.supportVoxelCount
                  << " boundary=" << decision.metrics.touchesBoundary
                  << " elongation=" << decision.metrics.elongation
                  << " principal_axis_x=" << decision.metrics.principalAxis[0]
                  << " principal_axis_y=" << decision.metrics.principalAxis[1]
                  << " principal_axis_z=" << decision.metrics.principalAxis[2]
                  << " min_seed_axis_alignment=" << decision.metrics.minSeedAxisAlignment
                  << " mean_seed_axis_alignment=" << decision.metrics.meanSeedAxisAlignment
                  << " bridge_continuity=" << decision.metrics.minBridgeContinuity
                  << " bridge_valley_ratio=" << decision.metrics.minBridgeValleyRatio
                  << " max_bridge_detour=" << decision.metrics.maxBridgePathDetourRatio
                  << " evaluated_bridges=" << decision.metrics.evaluatedBridges
                  << " v3=" << settings.irregularBodyReconcileSoftEvidenceV3Enabled
                  << " v4=" << settings.irregularBodyReconcileAdaptiveEvidenceV4Enabled
                  << " bridge_continuity_q="
                  << decision.metrics.bridgeContinuityQuantile
                  << " bridge_valley_q=" << decision.metrics.bridgeValleyQuantile
                  << " bridge_detour_q=" << decision.metrics.bridgeDetourQuantile
                  << " bridge_weak_run_q="
                  << decision.metrics.bridgeWeakRunQuantile
                  << " weak_bridges=" << decision.metrics.weakBridges
                  << " unavailable_bridges="
                  << decision.metrics.unavailableBridges
                  << " catastrophic_bridges="
                  << decision.metrics.catastrophicBridges
                  << " adaptive_reference_bridges="
                  << decision.metrics.adaptiveReferenceBridges
                  << " adaptive_cross_section_bridges="
                  << decision.metrics.adaptiveCrossSectionBridges
                  << " adaptive_cross_section_weak_bridges="
                  << decision.metrics.adaptiveCrossSectionWeakBridges
                  << " adaptive_cross_section_catastrophic_bridges="
                  << decision.metrics.adaptiveCrossSectionCatastrophicBridges
                  << " measured_bridge_fraction="
                  << decision.metrics.measuredBridgeFraction
                  << " bridge_cross_section_lower_tail_q="
                  << decision.metrics.bridgeCrossSectionLowerTailQuantile
                  << " bridge_cross_section_narrow_run_q="
                  << decision.metrics.bridgeCrossSectionNarrowRunQuantile
                  << " selected_bridges=" << decision.metrics.selectedBridges
                  << " support_per_tree_length="
                  << decision.metrics.supportVoxelsPerTreeLength
                  << " bbox_occupancy=" << decision.metrics.boundingBoxOccupancy
                  << " support_density_score="
                  << decision.metrics.supportDensityScore
                  << " local_shell_samples="
                  << decision.metrics.localShellSamples
                  << " local_shell_background="
                  << decision.metrics.localShellBackground
                  << " shape_ambiguity_score="
                  << decision.metrics.shapeAmbiguityScore
                  << " axial_sampling_confidence="
                  << decision.metrics.axialSamplingConfidence
                  << " boundary_contact_fraction="
                  << decision.metrics.boundaryContactFraction
                  << " boundary_evidence_multiplier="
                  << decision.metrics.boundaryEvidenceMultiplier
                  << " group_score=" << decision.metrics.groupEvidenceScore
                  << " mass_center_valid="
                  << decision.metrics.intensityMassCenterValid
                  << " mass_center_x=" << decision.metrics.intensityMassCenter[0]
                  << " mass_center_y=" << decision.metrics.intensityMassCenter[1]
                  << " mass_center_z=" << decision.metrics.intensityMassCenter[2]
                  << " recommended="
                  << (decision.recommendedChoice ==
                              IrregularBodyReconciler::Choice::UseMergedBody
                          ? "merge" : "legacy")
                  << " applied="
                  << (decision.appliedChoice ==
                              IrregularBodyReconciler::Choice::UseMergedBody
                          ? "merge" : "legacy")
                  << " reason_bits=" << decision.reasonBits
                  << std::endl;
    }

    if (result.appliedMergedGroups == 0)
    {
        std::cout << "[CellLumen IrregularBody] enabled=1"
                  << " diagnostic_only=" << settings.irregularBodyReconcileDiagnosticOnly
                  << " apply=" << settings.irregularBodyReconcileApply
                  << " groups=" << result.groups.size()
                  << " recommended_groups=" << result.recommendedMergedGroups
                  << " applied_groups=0"
                  << " selected=legacy"
                  << std::endl;
        return legacyCells;
    }

    std::map<int, bool> selectedMergedLabels;
    std::map<int, const IrregularBodyReconciler::GroupDecision *>
        selectedMergedDecisions;
    for (const auto &decision : result.groups)
    {
        if (decision.appliedChoice == IrregularBodyReconciler::Choice::UseMergedBody)
        {
            selectedMergedLabels[decision.mergedLabel] = true;
            selectedMergedDecisions[decision.mergedLabel] = &decision;
        }
    }
    if (settings.irregularBodyReconcileMaxAppliedGroups > 0 &&
        static_cast<int>(selectedMergedLabels.size()) >
            settings.irregularBodyReconcileMaxAppliedGroups)
    {
        std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                  << " reason=frame_group_limit"
                  << " applied_groups=" << selectedMergedLabels.size()
                  << " max_groups=" << settings.irregularBodyReconcileMaxAppliedGroups
                  << std::endl;
        return legacyCells;
    }

    std::map<int, int> selectedMergedBySeed;
    for (size_t splitLabel = 1; splitLabel < artifacts.splitToMerged.size(); ++splitLabel)
    {
        if (artifacts.splitIsPrimary[splitLabel] == 0)
        {
            continue;
        }
        const int mergedLabel = artifacts.splitToMerged[splitLabel];
        if (selectedMergedLabels.count(mergedLabel) == 0)
        {
            continue;
        }
        const int seedLabel = artifacts.splitSourceSeedLabels[splitLabel];
        const auto inserted = selectedMergedBySeed.emplace(seedLabel, mergedLabel);
        if (!inserted.second && inserted.first->second != mergedLabel)
        {
            std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                      << " reason=seed_maps_to_multiple_groups"
                      << " seed_label=" << seedLabel
                      << std::endl;
            return legacyCells;
        }
    }

    int expectedCenterReduction = 0;
    for (const auto &selected : selectedMergedLabels)
    {
        int sourceSeeds = 0;
        for (const auto &seed : selectedMergedBySeed)
        {
            sourceSeeds += seed.second == selected.first ? 1 : 0;
        }
        if (sourceSeeds < 2)
        {
            std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                      << " reason=selected_group_has_too_few_sources"
                      << " merged_label=" << selected.first
                      << std::endl;
            return legacyCells;
        }
        expectedCenterReduction += sourceSeeds - 1;
    }
    const float expectedReductionFraction =
        static_cast<float>(expectedCenterReduction) /
        static_cast<float>(std::max<size_t>(1, artifacts.seedCellsBeforePriors.size()));
    if (expectedReductionFraction >
        std::max(0.0f, settings.irregularBodyReconcileMaxCenterReductionFraction))
    {
        std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                  << " reason=frame_reduction_limit"
                  << " expected_reduction=" << expectedCenterReduction
                  << " reduction_fraction=" << expectedReductionFraction
                  << " max_fraction="
                  << settings.irregularBodyReconcileMaxCenterReductionFraction
                  << std::endl;
        return legacyCells;
    }

    std::vector<DetectedCell> hybridBeforePriors;
    hybridBeforePriors.reserve(
        artifacts.seedCellsBeforePriors.size() -
        static_cast<size_t>(expectedCenterReduction));
    for (size_t i = 0; i < artifacts.seedCellsBeforePriors.size(); ++i)
    {
        const int seedLabel = artifacts.seedLabelsBeforePriors[i];
        if (selectedMergedBySeed.count(seedLabel) == 0)
        {
            hybridBeforePriors.push_back(artifacts.seedCellsBeforePriors[i]);
        }
    }
    for (const auto &selected : selectedMergedLabels)
    {
        const int mergedLabel = selected.first;
        if (mergedLabel <= 0 ||
            mergedLabel > static_cast<int>(artifacts.mergedCells.size()))
        {
            std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                      << " reason=missing_selected_merged_candidate"
                      << " merged_label=" << mergedLabel
                      << std::endl;
            return legacyCells;
        }
        DetectedCell mergedCell =
            artifacts.mergedCells[static_cast<size_t>(mergedLabel - 1)];
        const auto decisionIt = selectedMergedDecisions.find(mergedLabel);
        if (settings.irregularBodyReconcileSoftEvidenceV3Enabled &&
            decisionIt != selectedMergedDecisions.end() &&
            decisionIt->second->metrics.intensityMassCenterValid)
        {
            // Use the same measured support mask that justified the merge.
            // Positive raw-image mass moves a tadpole toward its large bright
            // head and leaves a uniformly bright long body at its full-body
            // midpoint.  No ellipsoid center constraint is applied here.
            const auto &center =
                decisionIt->second->metrics.intensityMassCenter;
            mergedCell.centerScaled = cv::Point3f(
                static_cast<float>(center[0]),
                static_cast<float>(center[1]),
                static_cast<float>(center[2]));
            mergedCell.zForCsv = mergedCell.centerScaled.z / effectiveZScaling();
        }
        if (settings.irregularBodyReconcileSupportMaskSidecarEnabled)
        {
            auto support = std::make_shared<IrregularSupportMask>();
            support->zSlices = artifacts.zSlices;
            support->rows = artifacts.rows;
            support->cols = artifacts.cols;
            support->mergedLabel = mergedLabel;
            for (int z = 0; z < artifacts.zSlices; ++z)
            {
                for (int y = 0; y < artifacts.rows; ++y)
                {
                    int runStart = -1;
                    for (int x = 0; x < artifacts.cols; ++x)
                    {
                        const size_t linearIndex =
                            (static_cast<size_t>(z) *
                                 static_cast<size_t>(artifacts.rows) +
                             static_cast<size_t>(y)) *
                                static_cast<size_t>(artifacts.cols) +
                            static_cast<size_t>(x);
                        const bool belongs =
                            artifacts.mergedLabels[linearIndex] == mergedLabel;
                        if (belongs && runStart < 0)
                        {
                            runStart = x;
                        }
                        if (runStart >= 0 && (!belongs || x + 1 == artifacts.cols))
                        {
                            const int runEnd = belongs && x + 1 == artifacts.cols
                                ? x : x - 1;
                            support->runs.push_back({z, y, runStart, runEnd});
                            support->voxelCount += runEnd - runStart + 1;
                            runStart = -1;
                        }
                    }
                }
            }
            const int expectedSupportVoxels =
                decisionIt != selectedMergedDecisions.end()
                ? decisionIt->second->metrics.supportVoxelCount
                : mergedCell.voxelCount;
            if (support->voxelCount > 0 &&
                support->voxelCount == expectedSupportVoxels)
            {
                mergedCell.irregularSupportMask = std::move(support);
            }
            else
            {
                // A stale or inconsistent artifact must never be serialized as
                // scientific geometry. Keeping the pointer null makes the
                // downstream FineTopology stage use its established ellipsoid
                // evidence path for this cell.
                std::cout << "[CellLumen IrregularSupport] attached=0"
                          << " merged_label=" << mergedLabel
                          << " measured_voxels=" << support->voxelCount
                          << " expected_voxels=" << expectedSupportVoxels
                          << " reason=support_count_mismatch"
                          << std::endl;
            }
        }
        hybridBeforePriors.push_back(std::move(mergedCell));
    }

    std::vector<DetectedCell> reconciled = applyBiologicalPriors(
        hybridBeforePriors,
        volume,
        "seeded_watershed_irregular_body");
    std::sort(reconciled.begin(), reconciled.end(), detectedCellCenterYxzLess);
    for (size_t i = 0; i < reconciled.size(); ++i)
    {
        reconciled[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        reconciled[i].zForCsv = reconciled[i].centerScaled.z / effectiveZScaling();
    }

    const int actualReduction =
        static_cast<int>(legacyCells.size()) - static_cast<int>(reconciled.size());
    if (actualReduction < 0 || actualReduction > expectedCenterReduction)
    {
        std::cout << "[CellLumen IrregularBody] enabled=1 selected=legacy"
                  << " reason=unexpected_post_prior_count"
                  << " expected_max_reduction=" << expectedCenterReduction
                  << " actual_reduction=" << actualReduction
                  << std::endl;
        return legacyCells;
    }

    std::cout << "[CellLumen IrregularBody] enabled=1"
              << " diagnostic_only=0 apply=1"
              << " groups=" << result.groups.size()
              << " recommended_groups=" << result.recommendedMergedGroups
              << " applied_groups=" << result.appliedMergedGroups
              << " before_cells=" << legacyCells.size()
              << " after_cells=" << reconciled.size()
              << " expected_reduction=" << expectedCenterReduction
              << " actual_reduction=" << actualReduction
              << " center_mode="
              << (settings.irregularBodyReconcileSoftEvidenceV3Enabled
                      ? "support_mask_positive_intensity_mass"
                      : "connected_body_contrast_mass")
              << " selected=hybrid_irregular_body"
              << std::endl;
    return reconciled;
}

std::vector<EmbryoBrightTracker::Comp3DStat> CellLumen::collapseNearbySeeds(
    const std::vector<EmbryoBrightTracker::Comp3DStat> &seeds,
    float mergeDistance) const
{
    if (seeds.empty())
    {
        return {};
    }

    std::vector<EmbryoBrightTracker::Comp3DStat> sortedSeeds = seeds;
    std::sort(sortedSeeds.begin(), sortedSeeds.end(), [](const auto &lhs, const auto &rhs) {
        if (lhs.vox != rhs.vox)
        {
            return lhs.vox > rhs.vox;
        }
        return lhs.meanI() > rhs.meanI();
    });

    const float mergeDistanceSq = mergeDistance * mergeDistance;
    std::vector<EmbryoBrightTracker::Comp3DStat> merged;
    for (const auto &seed : sortedSeeds)
    {
        bool duplicate = false;
        for (const auto &existing : merged)
        {
            const float distXY = std::sqrt(squaredDistanceXY(seed.center(), existing.center()));
            const float zDistanceScale = config.cellLumen.seedMergeUseScaledZ ? effectiveZScaling() : 1.0f;
            const float distZ = absoluteDistanceZ(seed.center(), existing.center()) * zDistanceScale;
            const float sizeRatio = static_cast<float>(std::min(seed.vox, existing.vox)) /
                                    static_cast<float>(std::max(seed.vox, existing.vox));
            const float intensityRatio = std::min(seed.meanI(), existing.meanI()) /
                                         std::max(std::max(seed.meanI(), existing.meanI()), 1e-6f);

            const bool nearlySamePeak =
                distXY * distXY <= (0.40f * mergeDistance) * (0.40f * mergeDistance) &&
                distZ <= mergeDistance;
            const bool likelySatellite =
                distXY * distXY <= mergeDistanceSq &&
                distZ <= mergeDistance * 2.0f &&
                sizeRatio < 0.45f &&
                intensityRatio < 0.95f;

            if (nearlySamePeak || likelySatellite)
            {
                duplicate = true;
                break;
            }
        }

        if (!duplicate)
        {
            merged.push_back(seed);
        }
    }

    return merged;
}

bool CellLumen::shouldSplitCoarseComponent(
    const DetectedCell &coarseCell,
    const std::vector<EmbryoBrightTracker::Comp3DStat> &containedSeeds) const
{
    const float maxAllowedMajor = config.cellLumen.seededSplitMaxMajorRadius > 0.0f
        ? config.cellLumen.seededSplitMaxMajorRadius
        : (config.cell ? static_cast<float>(config.cell->maxARadius) * 1.15f : 46.0f);
    if (coarseCell.majorRadius > maxAllowedMajor && !containedSeeds.empty())
    {
        return true;
    }

    if (containedSeeds.size() <= 1)
    {
        return false;
    }

    float maxSeedSeparationXY = 0.0f;
    float maxSeedSeparation3D = 0.0f;
    float maxSeedSeparationZ = 0.0f;
    const float zScale = effectiveZScaling();
    for (size_t i = 0; i < containedSeeds.size(); ++i)
    {
        for (size_t j = i + 1; j < containedSeeds.size(); ++j)
        {
            const cv::Point3f lhs = containedSeeds[i].center();
            const cv::Point3f rhs = containedSeeds[j].center();
            const float dx = lhs.x - rhs.x;
            const float dy = lhs.y - rhs.y;
            const float dzScaled = (lhs.z - rhs.z) * zScale;
            const float separationXY = std::sqrt(dx * dx + dy * dy);
            const float separation3D = std::sqrt(dx * dx + dy * dy + dzScaled * dzScaled);
            maxSeedSeparationXY = std::max(maxSeedSeparationXY, separationXY);
            maxSeedSeparation3D = std::max(maxSeedSeparation3D, separation3D);
            maxSeedSeparationZ = std::max(maxSeedSeparationZ, std::abs(dzScaled));
        }
    }

    const float dominantSeedVox = static_cast<float>(containedSeeds.front().vox);
    const float secondSeedVox = static_cast<float>(containedSeeds[1].vox);
    const float balance = secondSeedVox / std::max(dominantSeedVox, 1.0f);

    const float softSplitThreshold = std::max(4.0f, coarseCell.majorRadius * 0.45f);
    const float minSeedBalance = config.cellLumen.seededSplitMinSeedBalance;
    if (balance >= minSeedBalance && maxSeedSeparationXY >= softSplitThreshold)
    {
        return true;
    }

    const float configuredHardSplit = config.cellLumen.seededSplitMinSeedSeparation > 0.0f
        ? config.cellLumen.seededSplitMinSeedSeparation
        : activeProfile.seedSplitSeparation;
    const float hardSplitThreshold = std::max(configuredHardSplit, coarseCell.majorRadius * 0.75f);
    if (config.cellLumen.seededSplitUseScaled3DSeparation && balance >= minSeedBalance)
    {
        const float configured3D = config.cellLumen.seededSplitMinScaled3DSeparation > 0.0f
            ? config.cellLumen.seededSplitMinScaled3DSeparation
            : configuredHardSplit;
        const float configuredZ = config.cellLumen.seededSplitMinScaledZSeparation > 0.0f
            ? config.cellLumen.seededSplitMinScaledZSeparation
            : configured3D;
        const float hard3DThreshold = std::max(configured3D, coarseCell.majorRadius * 0.65f);
        if (maxSeedSeparation3D >= hard3DThreshold &&
            maxSeedSeparationZ >= configuredZ)
        {
            return true;
        }
    }
    return maxSeedSeparationXY >= hardSplitThreshold;
}

std::vector<CellLumen::DetectedCell> CellLumen::detectCellsAtPercentile(
    const std::vector<cv::Mat> &volume,
    const std::string &frameStem,
    float percentileHigh) const
{
    if (volume.empty())
    {
        return {};
    }

    const int Z = static_cast<int>(volume.size());
    const int Y = volume[0].rows;
    const int X = volume[0].cols;

    float thresholdHigh = tracker.percentileThresholdForAnalysis(volume, percentileHigh);
    const float maxValue = stackMaxValue(volume);
    const bool unitScaleInput = maxValue <= 1.5f;
    if (unitScaleInput)
    {
        thresholdHigh = clampf(thresholdHigh, 0.05f, 0.95f);
    }
    else
    {
        thresholdHigh = std::clamp(thresholdHigh, 0.0f, maxValue);
    }
    const float thresholdLow = unitScaleInput
        ? clampf(thresholdHigh * 0.50f, 0.02f, 0.95f)
        : std::clamp(thresholdHigh * 0.50f, 0.0f, maxValue);

    std::cout << "[CellLumen Detect] percentileHigh=" << percentileHigh
              << " input_scale=" << (unitScaleInput ? "unit" : "raw")
              << " maxValue=" << maxValue
              << " thresholdHigh=" << thresholdHigh
              << " thresholdLow=" << thresholdLow
              << std::endl;

    std::vector<EmbryoBrightTracker::Comp3DStat> lowComponents =
        tracker.extractConnectedComponents3DForAnalysis(volume, thresholdLow, 0, Z - 1, 0, Y - 1, 0, X - 1, true);

    std::vector<EmbryoBrightTracker::Comp3DStat> highComponents =
        tracker.extractConnectedComponents3DForAnalysis(volume, thresholdHigh, 0, Z - 1, 0, Y - 1, 0, X - 1, true);

    std::vector<EmbryoBrightTracker::Comp3DStat> strongHighComponents;
    strongHighComponents.reserve(highComponents.size());
    for (const auto &component : highComponents)
    {
        if (component.vox >= activeProfile.minHighSeedVoxels)
        {
            strongHighComponents.push_back(component);
        }
    }
    strongHighComponents = extractLocalMaximumSeeds(volume, thresholdHigh, strongHighComponents);

    const int minComponentVoxels = computeMinComponentVoxels();
    std::vector<DetectedCell> cells;
    cells.reserve(lowComponents.size());
    int skippedSmallComponents = 0;
    int skippedNoSeedComponents = 0;
    int splitComponents = 0;
    int refinedSplitCells = 0;
    const bool sparseSeedField =
        activeProfile.label == "celegans_embryo" && strongHighComponents.size() < 80;
    float effectiveSeedMergeDistance = activeProfile.seedMergeDistance;
    if (config.cellLumen.adaptiveSeedMergeEnabled &&
        activeProfile.label == "celegans_embryo")
    {
        const int strongSeedCount = static_cast<int>(strongHighComponents.size());
        if (config.cellLumen.adaptiveSeedMergeDenseHighSeedCount > 0 &&
            strongSeedCount >= config.cellLumen.adaptiveSeedMergeDenseHighSeedCount)
        {
            if (config.cellLumen.adaptiveSeedMergeDenseDistance > 0.0f)
            {
                effectiveSeedMergeDistance = config.cellLumen.adaptiveSeedMergeDenseDistance;
            }
        }
        else if (config.cellLumen.adaptiveSeedMergeModerateHighSeedCount > 0 &&
                 strongSeedCount >= config.cellLumen.adaptiveSeedMergeModerateHighSeedCount)
        {
            if (config.cellLumen.adaptiveSeedMergeModerateDistance > 0.0f)
            {
                effectiveSeedMergeDistance = config.cellLumen.adaptiveSeedMergeModerateDistance;
            }
        }
    }

    for (const auto &component : lowComponents)
    {
        if (component.vox < minComponentVoxels)
        {
            skippedSmallComponents++;
            continue;
        }

        if (!componentContainsBrightSeed(component, strongHighComponents))
        {
            skippedNoSeedComponents++;
            continue;
        }

        std::vector<EmbryoBrightTracker::Comp3DStat> containedSeeds;
        for (const auto &high : strongHighComponents)
        {
            const cv::Point3f ctr = high.center();
            if (ctr.x >= component.x0 && ctr.x <= component.x1 &&
                ctr.y >= component.y0 && ctr.y <= component.y1 &&
                ctr.z >= component.z0 && ctr.z <= component.z1)
            {
                containedSeeds.push_back(high);
            }
        }
        containedSeeds = collapseNearbySeeds(containedSeeds, effectiveSeedMergeDistance);

        DetectedCell coarseCell = makeDetectedCellFromComponent(component);
        const bool needsSeededSplit =
            (!sparseSeedField || config.cellLumen.allowSeededSplitInSparseField) &&
            shouldSplitCoarseComponent(coarseCell, containedSeeds);

        if (needsSeededSplit)
        {
            splitComponents++;
            for (const auto &seed : containedSeeds)
            {
                if (config.cellLumen.useHighSeedCenterForSplitCells)
                {
                    DetectedCell seedCell = makeDetectedCellFromComponent(seed);
                    cells.push_back(seedCell);
                    refinedSplitCells++;
                }
                else
                {
                    std::optional<DetectedCell> refined = detectLocalSeededCell(volume, seed, thresholdLow);
                    if (refined)
                    {
                        cells.push_back(*refined);
                        refinedSplitCells++;
                    }
                }
            }
            continue;
        }

        cells.push_back(coarseCell);
    }

    std::sort(cells.begin(), cells.end(), detectedCellCenterYxzLess);

    for (size_t i = 0; i < cells.size(); ++i)
    {
        cells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        cells[i].zForCsv = cells[i].centerScaled.z / effectiveZScaling();
    }

    float effectiveDedupDistance = activeProfile.dedupDistance;
    float effectiveDedupRadiusScale = config.cellLumen.dedupRadiusScale;
    if (config.cellLumen.adaptiveDedupEnabled &&
        activeProfile.label == "celegans_embryo")
    {
        const int strongSeedCount = static_cast<int>(strongHighComponents.size());
        if (config.cellLumen.adaptiveDedupDenseHighSeedCount > 0 &&
            strongSeedCount >= config.cellLumen.adaptiveDedupDenseHighSeedCount)
        {
            if (config.cellLumen.adaptiveDedupDenseDistance > 0.0f)
            {
                effectiveDedupDistance = config.cellLumen.adaptiveDedupDenseDistance;
            }
            if (config.cellLumen.adaptiveDedupDenseRadiusScale > 0.0f)
            {
                effectiveDedupRadiusScale = config.cellLumen.adaptiveDedupDenseRadiusScale;
            }
        }
        else if (config.cellLumen.adaptiveDedupModerateHighSeedCount > 0 &&
                 strongSeedCount >= config.cellLumen.adaptiveDedupModerateHighSeedCount)
        {
            if (config.cellLumen.adaptiveDedupModerateDistance > 0.0f)
            {
                effectiveDedupDistance = config.cellLumen.adaptiveDedupModerateDistance;
            }
            if (config.cellLumen.adaptiveDedupModerateRadiusScale > 0.0f)
            {
                effectiveDedupRadiusScale = config.cellLumen.adaptiveDedupModerateRadiusScale;
            }
        }
    }

    const size_t beforeDedupCount = cells.size();
    std::vector<DetectedCell> deduped;
    for (const auto &cell : cells)
    {
        bool merged = false;
        for (auto &existing : deduped)
        {
            const float mergeRadius = std::max(effectiveDedupDistance,
                                               effectiveDedupRadiusScale * std::min(existing.majorRadius, cell.majorRadius));
            if (squaredDistanceXY(existing.centerScaled, cell.centerScaled) <= mergeRadius * mergeRadius &&
                absoluteDistanceZ(existing.centerScaled, cell.centerScaled) <= std::max(10.0f, mergeRadius * 2.0f))
            {
                if (cell.voxelCount > existing.voxelCount)
                {
                    existing = cell;
                }
                merged = true;
                break;
            }
        }

        if (!merged)
        {
            deduped.push_back(cell);
        }
    }

    const size_t beforePruneCount = deduped.size();
    deduped = pruneLikelySatelliteCells(deduped);
    const size_t beforeFragmentMergeCount = deduped.size();
    deduped = mergeLikelySameCellFragments(deduped, volume, thresholdLow, thresholdHigh);
    const size_t beforeBiologicalPriorsCount = deduped.size();
    deduped = applyBiologicalPriors(deduped, volume, "post_fragment_merge");
    std::cout << "[CellLumen CCStats] percentileHigh=" << percentileHigh
              << " low_components=" << lowComponents.size()
              << " high_components=" << highComponents.size()
              << " strong_high=" << strongHighComponents.size()
              << " min_component_voxels=" << minComponentVoxels
              << " seed_merge_distance=" << effectiveSeedMergeDistance
              << " dedup_distance=" << effectiveDedupDistance
              << " dedup_radius_scale=" << effectiveDedupRadiusScale
              << " skipped_small=" << skippedSmallComponents
              << " skipped_no_seed=" << skippedNoSeedComponents
              << " sparse_seed_field=" << (sparseSeedField ? 1 : 0)
              << " split_components=" << splitComponents
              << " refined_split_cells=" << refinedSplitCells
              << " before_dedup=" << beforeDedupCount
              << " after_dedup=" << beforePruneCount
              << " after_prune=" << beforeFragmentMergeCount
              << " after_fragment_merge=" << beforeBiologicalPriorsCount
              << " before_bio_priors=" << beforeBiologicalPriorsCount
              << " after_bio_priors=" << deduped.size()
              << std::endl;

    for (size_t i = 0; i < deduped.size(); ++i)
    {
        deduped[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        deduped[i].zForCsv = deduped[i].centerScaled.z / effectiveZScaling();
    }

    return deduped;
}

std::vector<CellLumen::DetectedCell> CellLumen::pruneLikelySatelliteCells(
    const std::vector<DetectedCell> &cells) const
{
    if (cells.empty())
    {
        return {};
    }

    std::vector<int> voxelCounts;
    voxelCounts.reserve(cells.size());
    for (const auto &cell : cells)
    {
        voxelCounts.push_back(cell.voxelCount);
    }
    std::sort(voxelCounts.begin(), voxelCounts.end());
    const float medianVoxelCount = static_cast<float>(voxelCounts[voxelCounts.size() / 2]);
    const float minMinor = config.cell ? static_cast<float>(config.cell->minCRadius) : 5.0f;
    const float minMajor = config.cell ? static_cast<float>(config.cell->minARadius) : 10.0f;
    std::vector<float> majorRadii;
    std::vector<float> meanIntensities;
    majorRadii.reserve(cells.size());
    meanIntensities.reserve(cells.size());
    for (const auto &cell : cells)
    {
        majorRadii.push_back(cell.majorRadius);
        meanIntensities.push_back(cell.meanIntensity);
    }
    std::sort(majorRadii.begin(), majorRadii.end());
    std::sort(meanIntensities.begin(), meanIntensities.end());
    const float medianMajor = majorRadii[majorRadii.size() / 2];
    const float medianMeanIntensity = meanIntensities[meanIntensities.size() / 2];
    const float satelliteVoxelCutoff = std::max(3500.0f, medianVoxelCount * 0.50f);
    const float embryoThinFragmentCutoff = std::max(10000.0f, medianVoxelCount * 0.35f);
    const float smallSatelliteVoxelCutoff = std::max(2200.0f, medianVoxelCount * 0.35f);
    const float smallSatelliteMajorCutoff = std::max(minMajor + 1.0f, medianMajor * 0.82f);
    const float microFragmentVoxelCutoff = std::max(1400.0f, medianVoxelCount * 0.16f);
    const float microFragmentMajorCutoff = std::max(minMajor, medianMajor * 0.62f);
    const float microFragmentIntensityCutoff = std::max(0.08f, medianMeanIntensity * 0.70f);

    std::vector<DetectedCell> filtered;
    filtered.reserve(cells.size());
    for (size_t i = 0; i < cells.size(); ++i)
    {
        const auto &cell = cells[i];
        bool isSatellite = false;
        if (activeProfile.label == "celegans_embryo" &&
            cell.minorRadius <= minMinor + 0.25f &&
            static_cast<float>(cell.voxelCount) < embryoThinFragmentCutoff)
        {
            isSatellite = true;
        }

        if (!isSatellite &&
            cell.minorRadius <= minMinor + 0.25f &&
            static_cast<float>(cell.voxelCount) < satelliteVoxelCutoff)
        {
            for (size_t j = 0; j < cells.size(); ++j)
            {
                if (i == j)
                {
                    continue;
                }

                const auto &other = cells[j];
                if (other.voxelCount < std::max(static_cast<int>(cell.voxelCount * 1.5f),
                                                static_cast<int>(medianVoxelCount * 0.85f)))
                {
                    continue;
                }

                const float nearThreshold = std::max(activeProfile.dedupDistance * 1.50f,
                                                     0.90f * std::max(cell.majorRadius, other.majorRadius));
                if (squaredDistanceXY(cell.centerScaled, other.centerScaled) <= nearThreshold * nearThreshold &&
                    absoluteDistanceZ(cell.centerScaled, other.centerScaled) <= std::max(16.0f, nearThreshold * 2.5f))
                {
                    isSatellite = true;
                    break;
                }
            }
        }

        if (!isSatellite &&
            static_cast<float>(cell.voxelCount) < smallSatelliteVoxelCutoff &&
            cell.majorRadius < smallSatelliteMajorCutoff)
        {
            for (size_t j = 0; j < cells.size(); ++j)
            {
                if (i == j)
                {
                    continue;
                }

                const auto &other = cells[j];
                if (other.voxelCount < std::max(static_cast<int>(cell.voxelCount * 1.8f),
                                                static_cast<int>(medianVoxelCount * 0.90f)))
                {
                    continue;
                }

                const float nearThreshold = std::max(activeProfile.dedupDistance * 1.75f,
                                                     0.95f * std::max(cell.majorRadius, other.majorRadius));
                if (squaredDistanceXY(cell.centerScaled, other.centerScaled) <= nearThreshold * nearThreshold &&
                    absoluteDistanceZ(cell.centerScaled, other.centerScaled) <= std::max(18.0f, nearThreshold * 3.0f))
                {
                    isSatellite = true;
                    break;
                }
            }
        }

        if (!isSatellite &&
            static_cast<float>(cell.voxelCount) < microFragmentVoxelCutoff &&
            cell.majorRadius < microFragmentMajorCutoff &&
            cell.meanIntensity < microFragmentIntensityCutoff)
        {
            for (size_t j = 0; j < cells.size(); ++j)
            {
                if (i == j)
                {
                    continue;
                }

                const auto &other = cells[j];
                const float nearThreshold = std::max(activeProfile.dedupDistance * 2.25f,
                                                     1.10f * std::max(cell.majorRadius, other.majorRadius));
                if (squaredDistanceXY(cell.centerScaled, other.centerScaled) <= nearThreshold * nearThreshold &&
                    absoluteDistanceZ(cell.centerScaled, other.centerScaled) <= std::max(20.0f, nearThreshold * 4.0f))
                {
                    isSatellite = true;
                    break;
                }
            }
        }

        if (!isSatellite)
        {
            filtered.push_back(cell);
        }
    }

    return filtered;
}

void CellLumen::annotateSignalStats(const std::vector<cv::Mat> &volume,
                                                 DetectedCell &cell) const
{
    cell.shellVoxelCount = 0;
    cell.top10Intensity = cell.meanIntensity;
    cell.shellMeanIntensity = 0.0f;
    cell.meanMinusShell = 0.0f;
    cell.top10MinusShell = 0.0f;
    if (!config.cellLumen.signalStatsEnabled || volume.empty())
    {
        return;
    }

    const float zScale = effectiveZScaling();
    const float innerScale = std::max(1.0f, config.cellLumen.shellInnerScale);
    const float outerScale = std::max(innerScale + 0.01f, config.cellLumen.shellOuterScale);
    const float a = std::max(cell.majorRadius, 1e-3f);
    const float b = std::max(cell.bRadius, 1e-3f);
    const float c = std::max(cell.minorRadius, 1e-3f);
    const float maxR = std::max({a, b, c}) * outerScale;

    const int Z = static_cast<int>(volume.size());
    const int Y = volume[0].rows;
    const int X = volume[0].cols;
    const int minX = std::max(0, static_cast<int>(std::floor(cell.centerScaled.x - maxR)));
    const int maxX = std::min(X - 1, static_cast<int>(std::ceil(cell.centerScaled.x + maxR)));
    const int minY = std::max(0, static_cast<int>(std::floor(cell.centerScaled.y - maxR)));
    const int maxY = std::min(Y - 1, static_cast<int>(std::ceil(cell.centerScaled.y + maxR)));
    const int minZ = std::max(0, static_cast<int>(std::floor((cell.centerScaled.z - maxR) / zScale)));
    const int maxZ = std::min(Z - 1, static_cast<int>(std::ceil((cell.centerScaled.z + maxR) / zScale)));
    if (minX > maxX || minY > maxY || minZ > maxZ)
    {
        return;
    }

    std::vector<float> cellValues;
    std::vector<float> shellValues;
    const float invA2 = 1.0f / (a * a);
    const float invB2 = 1.0f / (b * b);
    const float invC2 = 1.0f / (c * c);
    const float inner2 = innerScale * innerScale;
    const float outer2 = outerScale * outerScale;
    for (int z = minZ; z <= maxZ; ++z)
    {
        const float dz = static_cast<float>(z) * zScale - cell.centerScaled.z;
        const cv::Mat &slice = volume[static_cast<size_t>(z)];
        for (int y = minY; y <= maxY; ++y)
        {
            const float dy = static_cast<float>(y) - cell.centerScaled.y;
            const float *row = slice.ptr<float>(y);
            for (int x = minX; x <= maxX; ++x)
            {
                const float dx = static_cast<float>(x) - cell.centerScaled.x;
                const float value = (dx * dx) * invA2 +
                                    (dy * dy) * invB2 +
                                    (dz * dz) * invC2;
                const float pixel = row[x];
                if (!std::isfinite(pixel))
                {
                    continue;
                }
                if (value <= 1.0f)
                {
                    cellValues.push_back(pixel);
                }
                else if (value > inner2 && value <= outer2)
                {
                    shellValues.push_back(pixel);
                }
            }
        }
    }

    if (!cellValues.empty())
    {
        cell.top10Intensity = meanOfTopFraction(cellValues, 0.10f);
        double sum = 0.0;
        for (float value : cellValues)
        {
            sum += value;
        }
        cell.meanIntensity = static_cast<float>(sum / static_cast<double>(cellValues.size()));
    }
    if (!shellValues.empty())
    {
        cell.shellVoxelCount = static_cast<int>(shellValues.size());
        double sum = 0.0;
        for (float value : shellValues)
        {
            sum += value;
        }
        cell.shellMeanIntensity = static_cast<float>(sum / static_cast<double>(shellValues.size()));
    }
    cell.meanMinusShell = cell.meanIntensity - cell.shellMeanIntensity;
    cell.top10MinusShell = cell.top10Intensity - cell.shellMeanIntensity;
}

std::vector<CellLumen::DetectedCell> CellLumen::applyBiologicalPriors(
    const std::vector<DetectedCell> &cells,
    const std::vector<cv::Mat> &volume,
    const std::string &stage) const
{
    if (cells.empty())
    {
        return {};
    }

    std::vector<DetectedCell> filtered;
    filtered.reserve(cells.size());
    int rejectedTiny = 0;
    int rejectedContrast = 0;
    int rejectedZRange = 0;
    for (DetectedCell cell : cells)
    {
        annotateSignalStats(volume, cell);
        const float componentDx = static_cast<float>(cell.component.x1 - cell.component.x0 + 1);
        const float componentDy = static_cast<float>(cell.component.y1 - cell.component.y0 + 1);
        const float componentDz = static_cast<float>(cell.component.z1 - cell.component.z0 + 1) * effectiveZScaling();
        const float componentSpanRadius = 0.5f * std::max({componentDx, componentDy, componentDz});

        bool reject = false;
        if (config.cellLumen.minOutputCenterZScaled >= 0.0f &&
            cell.centerScaled.z < config.cellLumen.minOutputCenterZScaled)
        {
            reject = true;
            rejectedZRange++;
        }
        if (!reject &&
            config.cellLumen.maxOutputCenterZScaled >= 0.0f &&
            cell.centerScaled.z > config.cellLumen.maxOutputCenterZScaled)
        {
            reject = true;
            rejectedZRange++;
        }

        if (!reject && config.cellLumen.rejectTinyBrightArtifacts)
        {
            const bool biologicallyTinyByVoxel =
                config.cellLumen.minBiologicalVoxelCount > 0 &&
                cell.voxelCount < config.cellLumen.minBiologicalVoxelCount;
            const bool biologicallyTinyBySpan =
                config.cellLumen.minBiologicalMajorRadius > 0.0f &&
                componentSpanRadius < config.cellLumen.minBiologicalMajorRadius * 0.70f;
            const bool allowSparseArtifactRule =
                config.cellLumen.smallArtifactSparseMaxCells <= 0 ||
                static_cast<int>(cells.size()) <= config.cellLumen.smallArtifactSparseMaxCells;
            const bool tinyArtifactByConfig =
                allowSparseArtifactRule &&
                config.cellLumen.smallArtifactMaxVoxels > 0 &&
                cell.voxelCount <= config.cellLumen.smallArtifactMaxVoxels &&
                (config.cellLumen.smallArtifactMaxTop10Intensity < 0.0f ||
                 cell.top10Intensity <= config.cellLumen.smallArtifactMaxTop10Intensity) &&
                (config.cellLumen.smallArtifactMaxMeanIntensity < 0.0f ||
                 cell.meanIntensity <= config.cellLumen.smallArtifactMaxMeanIntensity);
            if ((biologicallyTinyByVoxel && biologicallyTinyBySpan) || tinyArtifactByConfig)
            {
                reject = true;
                rejectedTiny++;
            }
        }

        if (!reject && config.cellLumen.signalStatsEnabled)
        {
            if (config.cellLumen.minTop10MinusShell >= 0.0f &&
                cell.top10MinusShell < config.cellLumen.minTop10MinusShell)
            {
                reject = true;
                rejectedContrast++;
            }
            if (!reject &&
                config.cellLumen.minMeanMinusShell > -999999.0f &&
                cell.meanMinusShell < config.cellLumen.minMeanMinusShell)
            {
                reject = true;
                rejectedContrast++;
            }
        }

        if (!reject)
        {
            filtered.push_back(cell);
        }
    }

    int mergedPairs = 0;
    float effectiveMinCenterDistance = config.cellLumen.minBiologicalCenterDistance;
    if (config.cellLumen.adaptiveNearDuplicateMergeEnabled &&
        config.cellLumen.adaptiveNearDuplicateDistance > 0.0f)
    {
        const int cellCount = static_cast<int>(filtered.size());
        const bool aboveMin = config.cellLumen.adaptiveNearDuplicateMinCells <= 0 ||
                              cellCount >= config.cellLumen.adaptiveNearDuplicateMinCells;
        const bool belowMax = config.cellLumen.adaptiveNearDuplicateMaxCells <= 0 ||
                              cellCount <= config.cellLumen.adaptiveNearDuplicateMaxCells;
        bool pairRatioOk = true;
        if (config.cellLumen.adaptiveNearDuplicateMinPairRatio > 0.0f)
        {
            int nearPairs = 0;
            for (size_t i = 0; i < filtered.size(); ++i)
            {
                for (size_t j = i + 1; j < filtered.size(); ++j)
                {
                    const float nearThreshold = std::max(
                        4.0f,
                        0.55f * std::min(filtered[i].majorRadius, filtered[j].majorRadius));
                    if (squaredDistanceXY(filtered[i].centerScaled, filtered[j].centerScaled) <=
                            nearThreshold * nearThreshold &&
                        absoluteDistanceZ(filtered[i].centerScaled, filtered[j].centerScaled) <=
                            std::max(10.0f, nearThreshold * 2.0f))
                    {
                        nearPairs++;
                    }
                }
            }
            const float pairRatio = static_cast<float>(nearPairs) /
                                    static_cast<float>(std::max<int>(1, cellCount));
            pairRatioOk = pairRatio >= config.cellLumen.adaptiveNearDuplicateMinPairRatio;
        }
        if (aboveMin && belowMax && pairRatioOk)
        {
            effectiveMinCenterDistance = std::max(
                effectiveMinCenterDistance,
                config.cellLumen.adaptiveNearDuplicateDistance);
        }
    }
    if (config.cellLumen.biologicalNearDuplicateMergeEnabled &&
        effectiveMinCenterDistance > 0.0f &&
        filtered.size() >= 2)
    {
        std::vector<DetectedCell> merged;
        merged.reserve(filtered.size());
        for (DetectedCell cell : filtered)
        {
            bool absorbed = false;
            for (auto &existing : merged)
            {
                const float dz = cell.centerScaled.z - existing.centerScaled.z;
                const float dx = cell.centerScaled.x - existing.centerScaled.x;
                const float dy = cell.centerScaled.y - existing.centerScaled.y;
                const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (distance > effectiveMinCenterDistance)
                {
                    continue;
                }

                const float leftWeight = std::max(1.0f, static_cast<float>(existing.voxelCount));
                const float rightWeight = std::max(1.0f, static_cast<float>(cell.voxelCount));
                const float totalWeight = leftWeight + rightWeight;
                existing.centerScaled.x = (existing.centerScaled.x * leftWeight + cell.centerScaled.x * rightWeight) / totalWeight;
                existing.centerScaled.y = (existing.centerScaled.y * leftWeight + cell.centerScaled.y * rightWeight) / totalWeight;
                existing.centerScaled.z = (existing.centerScaled.z * leftWeight + cell.centerScaled.z * rightWeight) / totalWeight;
                existing.zForCsv = existing.centerScaled.z / effectiveZScaling();
                existing.majorRadius = std::max(existing.majorRadius, cell.majorRadius);
                existing.bRadius = std::max(existing.bRadius, cell.bRadius);
                existing.minorRadius = std::max(existing.minorRadius, cell.minorRadius);
                existing.voxelCount += cell.voxelCount;
                existing.meanIntensity = (existing.meanIntensity * leftWeight + cell.meanIntensity * rightWeight) / totalWeight;
                existing.component.x0 = std::min(existing.component.x0, cell.component.x0);
                existing.component.x1 = std::max(existing.component.x1, cell.component.x1);
                existing.component.y0 = std::min(existing.component.y0, cell.component.y0);
                existing.component.y1 = std::max(existing.component.y1, cell.component.y1);
                existing.component.z0 = std::min(existing.component.z0, cell.component.z0);
                existing.component.z1 = std::max(existing.component.z1, cell.component.z1);
                annotateSignalStats(volume, existing);
                absorbed = true;
                mergedPairs++;
                break;
            }
            if (!absorbed)
            {
                merged.push_back(cell);
            }
        }
        filtered = std::move(merged);
    }

    std::cout << "[CellLumen BioPriors]"
              << " stage=" << stage
              << " before=" << cells.size()
              << " after=" << filtered.size()
              << " rejected_tiny=" << rejectedTiny
              << " rejected_contrast=" << rejectedContrast
              << " rejected_z_range=" << rejectedZRange
              << " merged_near_duplicates=" << mergedPairs
              << " min_component_voxels=" << config.cellLumen.minComponentVoxels
              << " min_top10_minus_shell=" << config.cellLumen.minTop10MinusShell
              << " min_center_distance=" << effectiveMinCenterDistance
              << std::endl;
    return filtered;
}

std::vector<CellLumen::DetectedCell> CellLumen::filterWeakSatelliteCells(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells) const
{
    if (!config.cellLumen.finalWeakSatelliteFilterEnabled ||
        cells.size() < 2 ||
        volume.empty())
    {
        return cells;
    }

    std::vector<DetectedCell> annotated = cells;
    for (DetectedCell &cell : annotated)
    {
        annotateSignalStats(volume, cell);
    }

    const float neighborDistance =
        std::max(0.0f, config.cellLumen.finalWeakSatelliteNeighborDistance);
    const float neighborDistanceSq = neighborDistance * neighborDistance;
    const int maxVoxels = config.cellLumen.finalWeakSatelliteMaxVoxels;
    const float maxSignal = config.cellLumen.finalWeakSatelliteMaxTop10MinusShell;
    const float maxMinor = config.cellLumen.finalWeakSatelliteMaxMinorRadius;
    const int neighborMinVoxels = config.cellLumen.finalWeakSatelliteNeighborMinVoxels;
    const float neighborVoxelRatio =
        std::max(1.0f, config.cellLumen.finalWeakSatelliteNeighborVoxelRatio);

    std::vector<DetectedCell> filtered;
    filtered.reserve(annotated.size());
    int rejected = 0;
    for (size_t i = 0; i < annotated.size(); ++i)
    {
        const DetectedCell &cell = annotated[i];
        const bool weakSmallCandidate =
            (maxVoxels <= 0 || cell.voxelCount <= maxVoxels) &&
            (maxSignal < 0.0f || cell.top10MinusShell <= maxSignal) &&
            (maxMinor < 0.0f || cell.minorRadius <= maxMinor);

        bool hasDominantNeighbor = false;
        if (weakSmallCandidate && neighborDistance > 0.0f)
        {
            for (size_t j = 0; j < annotated.size(); ++j)
            {
                if (i == j)
                {
                    continue;
                }

                const DetectedCell &neighbor = annotated[j];
                if (neighbor.voxelCount < neighborMinVoxels ||
                    static_cast<float>(neighbor.voxelCount) <
                        neighborVoxelRatio * static_cast<float>(std::max(1, cell.voxelCount)))
                {
                    continue;
                }

                if (squaredDistance(cell.centerScaled, neighbor.centerScaled) <= neighborDistanceSq)
                {
                    hasDominantNeighbor = true;
                    break;
                }
            }
        }

        if (weakSmallCandidate && hasDominantNeighbor)
        {
            rejected++;
            continue;
        }
        filtered.push_back(cell);
    }

    std::cout << "[CellLumen WeakSatelliteFilter]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << filtered.size()
              << " rejected=" << rejected
              << " neighbor_distance=" << neighborDistance
              << " max_voxels=" << maxVoxels
              << " max_top10_minus_shell=" << maxSignal
              << " max_minor_radius=" << maxMinor
              << " neighbor_min_voxels=" << neighborMinVoxels
              << " neighbor_voxel_ratio=" << neighborVoxelRatio
              << std::endl;
    return filtered;
}

std::vector<CellLumen::DetectedCell> CellLumen::mergeLikelySameCellFragments(
    const std::vector<DetectedCell> &cells,
    const std::vector<cv::Mat> &volume,
    float thresholdLow,
    float thresholdHigh) const
{
    if (cells.size() < 2 || volume.empty())
    {
        return cells;
    }

    std::vector<float> majorRadii;
    majorRadii.reserve(cells.size());
    for (const auto &cell : cells)
    {
        majorRadii.push_back(cell.majorRadius);
    }
    std::sort(majorRadii.begin(), majorRadii.end());
    const float medianMajor = majorRadii[majorRadii.size() / 2];
    const float zScale = effectiveZScaling();
    const bool disabledByCellCount =
        config.cellLumen.fragmentMergeMaxInputCells > 0 &&
        static_cast<int>(cells.size()) > config.cellLumen.fragmentMergeMaxInputCells;
    if (shouldDisableCellLumenFragmentMerge() ||
        !config.cellLumen.fragmentMergeEnabled ||
        disabledByCellCount)
    {
        std::cout << "[CellLumen FragmentMerge]"
                  << " before=" << cells.size()
                  << " after=" << cells.size()
                  << " merged_pairs=0"
                  << " median_major=" << medianMajor
                  << " mode="
                  << (shouldDisableCellLumenFragmentMerge()
                          ? "disabled_by_env"
                          : (!config.cellLumen.fragmentMergeEnabled ? "disabled_by_config" : "disabled_by_cell_count"))
                  << std::endl;
        return cells;
    }

    if (activeProfile.label == "celegans_embryo" && cells.size() >= 245)
    {
        std::cout << "[CellLumen FragmentMerge]"
                  << " before=" << cells.size()
                  << " after=" << cells.size()
                  << " merged_pairs=0"
                  << " median_major=" << medianMajor
                  << " mode=dense_skip"
                  << std::endl;
        return cells;
    }

    const bool sparseMode = activeProfile.label == "celegans_embryo" && cells.size() < 90;
    const bool moderateMode = activeProfile.label == "celegans_embryo" && cells.size() < 170;

    auto bridgeLooksContinuous = [&](const DetectedCell &lhs, const DetectedCell &rhs) {
        const cv::Point3f a(lhs.centerScaled.x, lhs.centerScaled.y, lhs.zForCsv);
        const cv::Point3f b(rhs.centerScaled.x, rhs.centerScaled.y, rhs.zForCsv);
        const float dx = b.x - a.x;
        const float dy = b.y - a.y;
        const float dzScaled = (b.z - a.z) * zScale;
        const float distance = std::sqrt(dx * dx + dy * dy + dzScaled * dzScaled);
        const int steps = std::clamp(static_cast<int>(std::ceil(distance / 1.5f)), 8, 48);

        std::vector<float> samples;
        samples.reserve(static_cast<size_t>(steps + 1));
        for (int s = 0; s <= steps; ++s)
        {
            const float t = static_cast<float>(s) / static_cast<float>(steps);
            const int x = static_cast<int>(std::lround(a.x + t * dx));
            const int y = static_cast<int>(std::lround(a.y + t * dy));
            const int z = static_cast<int>(std::lround(a.z + t * (b.z - a.z)));
            if (z < 0 || z >= static_cast<int>(volume.size()))
            {
                continue;
            }
            const cv::Mat &slice = volume[static_cast<size_t>(z)];
            if (y < 0 || y >= slice.rows || x < 0 || x >= slice.cols)
            {
                continue;
            }
            const float value = slice.ptr<float>(y)[x];
            if (std::isfinite(value))
            {
                samples.push_back(value);
            }
        }

        if (samples.size() < 5)
        {
            return false;
        }
        std::sort(samples.begin(), samples.end());
        const float q20 = samples[static_cast<size_t>(0.20f * static_cast<float>(samples.size() - 1))];
        const float q50 = samples[samples.size() / 2];
        const float localSignal = std::max(1.0f, std::min(lhs.meanIntensity, rhs.meanIntensity) - thresholdLow);
        const float bridgeSignal = q20 - thresholdLow;
        const bool highContinuousBridge = q20 >= thresholdHigh * 0.58f;
        const bool lowContinuousBridge = bridgeSignal >= localSignal * 0.30f && q50 >= thresholdLow * 1.12f;
        const bool sparseContinuousBridge =
            sparseMode && q20 >= thresholdLow * 0.52f && q50 >= thresholdLow * 0.82f;
        const bool moderateContinuousBridge =
            moderateMode && q20 >= thresholdLow * 0.70f && q50 >= thresholdLow * 0.95f;
        return highContinuousBridge || lowContinuousBridge ||
               sparseContinuousBridge || moderateContinuousBridge;
    };

    std::vector<int> parent(cells.size());
    for (size_t i = 0; i < parent.size(); ++i)
    {
        parent[i] = static_cast<int>(i);
    }

    int mergedPairs = 0;
    for (size_t i = 0; i < cells.size(); ++i)
    {
        for (size_t j = i + 1; j < cells.size(); ++j)
        {
            const float dzScaled = (cells[i].zForCsv - cells[j].zForCsv) * zScale;
            const float dx = cells[i].centerScaled.x - cells[j].centerScaled.x;
            const float dy = cells[i].centerScaled.y - cells[j].centerScaled.y;
            const float distance = std::sqrt(dx * dx + dy * dy + dzScaled * dzScaled);
            float mergeDistance = std::max({
                13.0f,
                medianMajor * 0.92f,
                0.62f * std::max(cells[i].majorRadius, cells[j].majorRadius)
            });
            if (sparseMode)
            {
                mergeDistance = std::max(
                    mergeDistance,
                    std::max(config.cellLumen.fragmentMergeSparseMinDistance,
                             medianMajor * config.cellLumen.fragmentMergeSparseMajorScale));
            }
            else if (moderateMode)
            {
                mergeDistance = std::max(
                    mergeDistance,
                    std::max(config.cellLumen.fragmentMergeModerateMinDistance,
                             medianMajor * config.cellLumen.fragmentMergeModerateMajorScale));
            }
            if (distance > mergeDistance)
            {
                continue;
            }

            if (bridgeLooksContinuous(cells[i], cells[j]))
            {
                unionRoots(parent, static_cast<int>(i), static_cast<int>(j));
                mergedPairs++;
            }
        }
    }

    std::map<int, std::vector<int>> groups;
    for (size_t i = 0; i < cells.size(); ++i)
    {
        groups[findRoot(parent, static_cast<int>(i))].push_back(static_cast<int>(i));
    }

    std::vector<DetectedCell> merged;
    merged.reserve(groups.size());
    for (const auto &[root, members] : groups)
    {
        if (members.size() == 1)
        {
            merged.push_back(cells[static_cast<size_t>(members.front())]);
            continue;
        }

        DetectedCell cell;
        double totalWeight = 0.0;
        double totalVoxelWeight = 0.0;
        int x0 = std::numeric_limits<int>::max();
        int y0 = std::numeric_limits<int>::max();
        int z0 = std::numeric_limits<int>::max();
        int x1 = std::numeric_limits<int>::min();
        int y1 = std::numeric_limits<int>::min();
        int z1 = std::numeric_limits<int>::min();
        for (int index : members)
        {
            const DetectedCell &part = cells[static_cast<size_t>(index)];
            const double weight = std::max(1.0, static_cast<double>(part.voxelCount) *
                                                  std::max(1.0f, part.meanIntensity));
            totalWeight += weight;
            totalVoxelWeight += static_cast<double>(part.voxelCount);
            cell.centerScaled.x += static_cast<float>(weight * part.centerScaled.x);
            cell.centerScaled.y += static_cast<float>(weight * part.centerScaled.y);
            cell.zForCsv += static_cast<float>(weight * part.zForCsv);
            cell.majorRadius = std::max(cell.majorRadius, part.majorRadius);
            cell.bRadius = std::max(cell.bRadius, part.bRadius);
            cell.minorRadius = std::max(cell.minorRadius, part.minorRadius);
            cell.meanIntensity += static_cast<float>(weight * part.meanIntensity);
            x0 = std::min(x0, part.component.x0);
            x1 = std::max(x1, part.component.x1);
            y0 = std::min(y0, part.component.y0);
            y1 = std::max(y1, part.component.y1);
            z0 = std::min(z0, part.component.z0);
            z1 = std::max(z1, part.component.z1);
        }

        cell.centerScaled.x = static_cast<float>(cell.centerScaled.x / totalWeight);
        cell.centerScaled.y = static_cast<float>(cell.centerScaled.y / totalWeight);
        cell.zForCsv = static_cast<float>(cell.zForCsv / totalWeight);
        cell.centerScaled.z = cell.zForCsv * zScale;
        cell.voxelCount = static_cast<int>(std::lround(totalVoxelWeight));
        cell.meanIntensity = static_cast<float>(cell.meanIntensity / totalWeight);
        cell.component.x0 = x0;
        cell.component.x1 = x1;
        cell.component.y0 = y0;
        cell.component.y1 = y1;
        cell.component.z0 = z0;
        cell.component.z1 = z1;
        cell.component.vox = cell.voxelCount;
        cell.component.sumW = totalVoxelWeight;
        cell.component.sx = static_cast<double>(cell.centerScaled.x) * totalVoxelWeight;
        cell.component.sy = static_cast<double>(cell.centerScaled.y) * totalVoxelWeight;
        cell.component.sz = static_cast<double>(cell.zForCsv) * totalVoxelWeight;
        cell.component.sumI = static_cast<double>(cell.meanIntensity) * totalVoxelWeight;
        merged.push_back(cell);
    }

    std::sort(merged.begin(), merged.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
        if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
        {
            return lhs.centerScaled.y < rhs.centerScaled.y;
        }
        return lhs.centerScaled.x < rhs.centerScaled.x;
    });

    std::cout << "[CellLumen FragmentMerge]"
              << " before=" << cells.size()
              << " after=" << merged.size()
              << " merged_pairs=" << mergedPairs
              << " median_major=" << medianMajor
              << std::endl;

    return merged;
}

void CellLumen::refineCentersByZColumn(const std::vector<cv::Mat> &volume,
                                                    std::vector<DetectedCell> &cells) const
{
    if (!config.cellLumen.finalZColumnRefineEnabled ||
        volume.empty() ||
        cells.empty())
    {
        return;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalZColumnRefineMinCells > 0 &&
         cellCount < config.cellLumen.finalZColumnRefineMinCells) ||
        (config.cellLumen.finalZColumnRefineMaxCells > 0 &&
         cellCount > config.cellLumen.finalZColumnRefineMaxCells))
    {
        std::cout << "[CellLumen FinalZColumnRefine]"
                  << " enabled=1"
                  << " skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells=" << config.cellLumen.finalZColumnRefineMinCells
                  << " max_cells=" << config.cellLumen.finalZColumnRefineMaxCells
                  << std::endl;
        return;
    }

    const float zScale = effectiveZScaling();
    const int Z = static_cast<int>(volume.size());
    const int Y = volume[0].rows;
    const int X = volume[0].cols;
    const float radiusXY = std::max(1.0f, config.cellLumen.finalZColumnRefineRadiusXY);
    const float halfWindowScaled =
        std::max(zScale, config.cellLumen.finalZColumnRefineHalfWindowScaled);
    const float quantile = clampf(config.cellLumen.finalZColumnRefineQuantile, 0.0f, 0.99f);
    const float minScoreFraction =
        clampf(config.cellLumen.finalZColumnRefineMinScoreFraction, 0.0f, 1.0f);
    const float maxMoveScaled =
        std::max(0.0f, config.cellLumen.finalZColumnRefineMaxMoveScaled);
    const float blend = clampf(config.cellLumen.finalZColumnRefineBlend, 0.0f, 1.0f);
    const bool positiveOnly = config.cellLumen.finalZColumnRefinePositiveOnly;
    const bool localLobeEnabled =
        config.cellLumen.finalZColumnRefineLocalLobeEnabled;
    const bool spatialOwnershipEnabled =
        config.cellLumen.finalZColumnRefineSpatialOwnershipEnabled;
    const bool neighborAdaptiveRadiusEnabled =
        config.cellLumen.finalZColumnRefineNeighborAdaptiveRadiusEnabled;
    std::vector<cv::Point3f> ownershipAnchors;
    if (spatialOwnershipEnabled || neighborAdaptiveRadiusEnabled)
    {
        ownershipAnchors.reserve(cells.size());
        for (const DetectedCell &candidate : cells)
        {
            ownershipAnchors.push_back(candidate.centerScaled);
        }
    }
    int refinedCenters = 0;
    int localLobeSelections = 0;
    int ownershipRejectedVoxels = 0;
    int neighborAdaptedCenters = 0;

    for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
    {
        DetectedCell &cell = cells[cellIndex];
        float cellRadiusXY = radiusXY;
        float cellHalfWindowScaled = halfWindowScaled;
        float cellMaxMoveScaled = maxMoveScaled;
        if (neighborAdaptiveRadiusEnabled)
        {
            const float maxNeighborXY = std::max(
                0.0f,
                config.cellLumen.finalZColumnRefineNeighborMaxXYDistance);
            const float minNeighborZ = std::max(
                0.0f,
                config.cellLumen.finalZColumnRefineNeighborMinZSeparationScaled);
            const float maxNeighborZ = std::max(
                minNeighborZ,
                config.cellLumen.finalZColumnRefineNeighborMaxZSeparationScaled);
            const float minRadiusRatio = std::max(
                0.0f,
                config.cellLumen.finalZColumnRefineNeighborMinXYRadiusRatio);
            const float maxRadiusRatio = std::max(
                minRadiusRatio,
                config.cellLumen.finalZColumnRefineNeighborMaxXYRadiusRatio);
            std::optional<size_t> selectedNeighbor;
            float selectedNeighborXY = std::numeric_limits<float>::max();
            float selectedNeighborZ = 0.0f;
            float selectedRadiusRatio = 0.0f;
            for (size_t otherIndex = 0;
                 otherIndex < ownershipAnchors.size();
                 ++otherIndex)
            {
                if (otherIndex == cellIndex)
                {
                    continue;
                }
                const float neighborDx =
                    ownershipAnchors[otherIndex].x - ownershipAnchors[cellIndex].x;
                const float neighborDy =
                    ownershipAnchors[otherIndex].y - ownershipAnchors[cellIndex].y;
                const float neighborXY = std::sqrt(
                    neighborDx * neighborDx + neighborDy * neighborDy);
                const float neighborZ = std::abs(
                    ownershipAnchors[otherIndex].z - ownershipAnchors[cellIndex].z);
                const float currentLateralRadius = std::max(
                    1.0f,
                    std::min(cell.majorRadius, cell.bRadius));
                const float otherLateralRadius = std::max(
                    1.0f,
                    std::min(
                        cells[otherIndex].majorRadius,
                        cells[otherIndex].bRadius));
                const float radiusRatio = neighborXY / std::max(
                    1.0f,
                    std::min(currentLateralRadius, otherLateralRadius));
                if (neighborXY <= maxNeighborXY &&
                    radiusRatio >= minRadiusRatio &&
                    radiusRatio <= maxRadiusRatio &&
                    neighborZ >= minNeighborZ &&
                    neighborZ <= maxNeighborZ)
                {
                    if (!selectedNeighbor ||
                        neighborXY < selectedNeighborXY - 1e-4f)
                    {
                        selectedNeighbor = otherIndex;
                        selectedNeighborXY = neighborXY;
                        selectedNeighborZ = neighborZ;
                        selectedRadiusRatio = radiusRatio;
                    }
                }
            }
            if (selectedNeighbor)
            {
                // Derive both dimensions from the measured candidate pair.
                // A fixed smaller aperture harms isolated cells that need a
                // wide Z search, while this pair-local scale preserves the
                // original values everywhere the overlap geometry is absent.
                const float adaptiveRadiusScale = std::max(
                    0.0f,
                    config.cellLumen.finalZColumnRefineNeighborAdaptiveRadiusScale);
                float adaptiveRadius = std::max(
                    1.0f,
                    selectedNeighborXY * adaptiveRadiusScale);
                const float adaptiveRadiusCap =
                    config.cellLumen.finalZColumnRefineNeighborAdaptiveRadiusXY;
                if (adaptiveRadiusCap > 0.0f)
                {
                    adaptiveRadius = std::min(
                        adaptiveRadius,
                        adaptiveRadiusCap);
                }
                cellRadiusXY = std::min(cellRadiusXY, adaptiveRadius);

                const float halfWindowScale = std::max(
                    0.0f,
                    config.cellLumen.finalZColumnRefineNeighborAdaptiveHalfWindowScale);
                cellHalfWindowScaled = std::min(
                    cellHalfWindowScaled,
                    std::max(zScale, selectedNeighborZ * halfWindowScale));
                cellMaxMoveScaled = std::min(
                    cellMaxMoveScaled,
                    cellHalfWindowScaled);
                neighborAdaptedCenters++;
                std::cout << "[CellLumen NeighborAdaptiveZ]"
                          << " center=(" << ownershipAnchors[cellIndex].x
                          << "," << ownershipAnchors[cellIndex].y
                          << "," << ownershipAnchors[cellIndex].z / zScale
                          << ")"
                          << " neighbor=("
                          << ownershipAnchors[*selectedNeighbor].x
                          << "," << ownershipAnchors[*selectedNeighbor].y
                          << ","
                          << ownershipAnchors[*selectedNeighbor].z / zScale
                          << ")"
                          << " xy_distance=" << selectedNeighborXY
                          << " z_distance_scaled=" << selectedNeighborZ
                          << " xy_radius_ratio=" << selectedRadiusRatio
                          << " radius_xy=" << cellRadiusXY
                          << " half_window_scaled=" << cellHalfWindowScaled
                          << " max_move_scaled=" << cellMaxMoveScaled
                          << std::endl;
            }
        }
        const float cellRadiusXYSq = cellRadiusXY * cellRadiusXY;
        const int minX = std::max(0, static_cast<int>(std::floor(cell.centerScaled.x - cellRadiusXY)));
        const int maxX = std::min(X - 1, static_cast<int>(std::ceil(cell.centerScaled.x + cellRadiusXY)));
        const int minY = std::max(0, static_cast<int>(std::floor(cell.centerScaled.y - cellRadiusXY)));
        const int maxY = std::min(Y - 1, static_cast<int>(std::ceil(cell.centerScaled.y + cellRadiusXY)));
        const int centerZRaw = static_cast<int>(std::lround(cell.centerScaled.z / zScale));
        const int zWindow = std::max(
            1,
            static_cast<int>(std::ceil(cellHalfWindowScaled / zScale)));
        const int minZ = std::max(0, centerZRaw - zWindow);
        const int maxZ = std::min(Z - 1, centerZRaw + zWindow);

        struct SliceScore
        {
            float zScaled = 0.0f;
            float score = 0.0f;
        };
        std::vector<SliceScore> sliceScores;
        sliceScores.reserve(static_cast<size_t>(std::max(0, maxZ - minZ + 1)));
        float bestScore = 0.0f;

        for (int z = minZ; z <= maxZ; ++z)
        {
            std::vector<float> values;
            values.reserve(static_cast<size_t>(
                std::max(1, maxY - minY + 1) *
                std::max(1, maxX - minX + 1)));
            const cv::Mat &slice = volume[static_cast<size_t>(z)];
            for (int y = minY; y <= maxY; ++y)
            {
                const float dy = static_cast<float>(y) - cell.centerScaled.y;
                const float *row = slice.ptr<float>(y);
                for (int x = minX; x <= maxX; ++x)
                {
                    const float dx = static_cast<float>(x) - cell.centerScaled.x;
                    const float value = row[x];
                    if (dx * dx + dy * dy > cellRadiusXYSq ||
                        !std::isfinite(value))
                    {
                        continue;
                    }

                    bool ownedByCurrentCell = true;
                    if (spatialOwnershipEnabled)
                    {
                        const cv::Point3f voxelScaled(
                            static_cast<float>(x),
                            static_cast<float>(y),
                            static_cast<float>(z) * zScale);
                        const cv::Point3f ownDelta =
                            voxelScaled - ownershipAnchors[cellIndex];
                        const float ownDistanceSq = ownDelta.dot(ownDelta);
                        for (size_t otherIndex = 0;
                             otherIndex < ownershipAnchors.size();
                             ++otherIndex)
                        {
                            if (otherIndex == cellIndex)
                            {
                                continue;
                            }
                            const cv::Point3f otherDelta =
                                voxelScaled - ownershipAnchors[otherIndex];
                            const float otherDistanceSq =
                                otherDelta.dot(otherDelta);
                            if (otherDistanceSq < ownDistanceSq - 1e-4f ||
                                (std::abs(otherDistanceSq - ownDistanceSq) <=
                                     1e-4f &&
                                 otherIndex < cellIndex))
                            {
                                ownedByCurrentCell = false;
                                break;
                            }
                        }
                    }
                    if (!ownedByCurrentCell)
                    {
                        ownershipRejectedVoxels++;
                        continue;
                    }
                    values.push_back(value);
                }
            }

            if (values.size() < 12)
            {
                continue;
            }

            const float median = percentileFromValues(values, 0.50f);
            const float highCutoff = percentileFromValues(values, quantile);
            double topSum = 0.0;
            int topCount = 0;
            for (float value : values)
            {
                if (value >= highCutoff)
                {
                    topSum += static_cast<double>(value);
                    topCount++;
                }
            }
            if (topCount == 0)
            {
                continue;
            }

            const float topMean = static_cast<float>(topSum / static_cast<double>(topCount));
            const float score = std::max(0.0f, topMean - median);
            sliceScores.push_back({static_cast<float>(z) * zScale, score});
            bestScore = std::max(bestScore, score);
        }

        if (sliceScores.empty() || bestScore <= 0.0f)
        {
            continue;
        }

        const float scoreFloor = bestScore * minScoreFraction;
        double weightedZ = 0.0;
        double totalWeight = 0.0;
        size_t weightedBegin = 0;
        size_t weightedEnd = sliceScores.size() - 1;
        if (localLobeEnabled)
        {
            std::vector<size_t> qualifiedPeakIndices;
            for (size_t i = 0; i < sliceScores.size(); ++i)
            {
                const float leftScore = i > 0
                    ? sliceScores[i - 1].score
                    : -std::numeric_limits<float>::infinity();
                const float rightScore = i + 1 < sliceScores.size()
                    ? sliceScores[i + 1].score
                    : -std::numeric_limits<float>::infinity();
                if (sliceScores[i].score >= scoreFloor &&
                    sliceScores[i].score >= leftScore &&
                    sliceScores[i].score >= rightScore)
                {
                    qualifiedPeakIndices.push_back(i);
                }
            }

            if (qualifiedPeakIndices.size() >= 2)
            {
                // Restrict the weighted support only when the measured
                // column actually contains multiple qualified axial lobes.
                // With zero or one qualified peak the full legacy support is
                // retained, so enabling this optional mode cannot change an
                // ordinary single-lobe candidate merely by narrowing its
                // brightness profile around the sole maximum.
                size_t selectedPeak = qualifiedPeakIndices.front();
                for (size_t peakIndex : qualifiedPeakIndices)
                {
                    const float selectedDistance = std::abs(
                        sliceScores[selectedPeak].zScaled - cell.centerScaled.z);
                    const float candidateDistance = std::abs(
                        sliceScores[peakIndex].zScaled - cell.centerScaled.z);
                    if (candidateDistance < selectedDistance - 1e-4f ||
                        (std::abs(candidateDistance - selectedDistance) <= 1e-4f &&
                         sliceScores[peakIndex].score >
                             sliceScores[selectedPeak].score))
                    {
                        selectedPeak = peakIndex;
                    }
                }

                weightedBegin = selectedPeak;
                while (weightedBegin > 0 &&
                       sliceScores[weightedBegin - 1].score >= scoreFloor &&
                       sliceScores[weightedBegin].zScaled -
                               sliceScores[weightedBegin - 1].zScaled <=
                           1.5f * zScale)
                {
                    --weightedBegin;
                }
                weightedEnd = selectedPeak;
                while (weightedEnd + 1 < sliceScores.size() &&
                       sliceScores[weightedEnd + 1].score >= scoreFloor &&
                       sliceScores[weightedEnd + 1].zScaled -
                               sliceScores[weightedEnd].zScaled <=
                           1.5f * zScale)
                {
                    ++weightedEnd;
                }

                // If two qualified peaks share an above-floor plateau, split
                // their supports at the lowest intervening slice. This keeps
                // the weighted average on one continuous brightness lobe even
                // when the valley is shallow in a low-contrast stack.
                std::optional<size_t> leftPeak;
                std::optional<size_t> rightPeak;
                for (size_t peakIndex : qualifiedPeakIndices)
                {
                    if (peakIndex < selectedPeak && peakIndex >= weightedBegin)
                    {
                        if (!leftPeak || peakIndex > *leftPeak)
                        {
                            leftPeak = peakIndex;
                        }
                    }
                    if (peakIndex > selectedPeak && peakIndex <= weightedEnd)
                    {
                        if (!rightPeak || peakIndex < *rightPeak)
                        {
                            rightPeak = peakIndex;
                        }
                    }
                }
                if (leftPeak && selectedPeak > *leftPeak + 1)
                {
                    size_t valleyIndex = *leftPeak + 1;
                    for (size_t i = *leftPeak + 2; i < selectedPeak; ++i)
                    {
                        if (sliceScores[i].score < sliceScores[valleyIndex].score)
                        {
                            valleyIndex = i;
                        }
                    }
                    weightedBegin = std::max(weightedBegin, valleyIndex + 1);
                }
                if (rightPeak && *rightPeak > selectedPeak + 1)
                {
                    size_t valleyIndex = selectedPeak + 1;
                    for (size_t i = selectedPeak + 2; i < *rightPeak; ++i)
                    {
                        if (sliceScores[i].score < sliceScores[valleyIndex].score)
                        {
                            valleyIndex = i;
                        }
                    }
                    if (valleyIndex > 0)
                    {
                        weightedEnd = std::min(weightedEnd, valleyIndex - 1);
                    }
                }
                localLobeSelections++;
            }
        }

        for (size_t i = weightedBegin; i <= weightedEnd; ++i)
        {
            const SliceScore &sliceScore = sliceScores[i];
            if (sliceScore.score < scoreFloor)
            {
                continue;
            }
            const double weight = static_cast<double>(sliceScore.score * sliceScore.score);
            weightedZ += weight * static_cast<double>(sliceScore.zScaled);
            totalWeight += weight;
        }

        if (totalWeight <= 0.0)
        {
            continue;
        }

        const float proposedZ = static_cast<float>(weightedZ / totalWeight);
        const float deltaZ = proposedZ - cell.centerScaled.z;
        if (positiveOnly && deltaZ < 0.0f)
        {
            continue;
        }
        if (std::abs(deltaZ) > cellMaxMoveScaled)
        {
            continue;
        }

        const float refinedZ = cell.centerScaled.z + blend * deltaZ;
        if (!std::isfinite(refinedZ))
        {
            continue;
        }

        cell.centerScaled.z = refinedZ;
        cell.zForCsv = cell.centerScaled.z / zScale;
        annotateSignalStats(volume, cell);
        refinedCenters++;
    }

    std::cout << "[CellLumen FinalZColumnRefine]"
              << " enabled=1"
              << " radius_xy=" << radiusXY
              << " half_window_scaled=" << halfWindowScaled
              << " quantile=" << quantile
              << " min_score_fraction=" << minScoreFraction
              << " max_move_scaled=" << maxMoveScaled
              << " blend=" << blend
              << " positive_only=" << positiveOnly
              << " refined_centers=" << refinedCenters
              << " final_cells=" << cells.size();
    if (localLobeEnabled)
    {
        std::cout << " local_lobe=1"
                  << " local_lobe_selections=" << localLobeSelections;
    }
    if (spatialOwnershipEnabled)
    {
        std::cout << " spatial_ownership=1"
                  << " ownership_rejected_voxels="
                  << ownershipRejectedVoxels;
    }
    if (neighborAdaptiveRadiusEnabled)
    {
        std::cout << " neighbor_adaptive_radius=1"
                  << " neighbor_adapted_centers="
                  << neighborAdaptedCenters;
    }
    std::cout << std::endl;
}

void CellLumen::reanchorCentersByDistinctPeaks(
    const std::vector<cv::Mat> &volume,
    std::vector<DetectedCell> &cells) const
{
    if (!config.cellLumen.finalDistinctPeakReanchorEnabled ||
        volume.empty() ||
        cells.size() < 2)
    {
        return;
    }

    const std::vector<cv::Mat> contrast =
        buildFinalMergeGuardContrastVolume(
            volume,
            config.cellLumen.finalDistinctPeakReanchorUnclippedContrastEnabled);
    if (contrast.empty())
    {
        return;
    }

    // Reanchoring is evaluated once per final candidate set. Reset stale copy
    // metadata so only image evidence measured in this pass can protect a pair
    // during the later duplicate cleanup stage.
    for (DetectedCell &cell : cells)
    {
        cell.distinctPeakPairId = -1;
    }

    const float zScale = effectiveZScaling();
    const float maxCandidateDistance = std::max(
        0.0f,
        config.cellLumen.finalDistinctPeakReanchorMaxCandidateDistance);
    const float minPeakSeparation = std::max(
        0.0f,
        config.cellLumen.finalDistinctPeakReanchorMinPeakSeparation);
    const float minSeparationGain = std::max(
        1.0f,
        config.cellLumen.finalDistinctPeakReanchorMinSeparationGain);
    const float minPeakBalance = clampf(
        config.cellLumen.finalDistinctPeakReanchorMinPeakBalance,
        0.0f,
        1.0f);
    const float maxValleyRatio = clampf(
        config.cellLumen.finalDistinctPeakReanchorMaxValleyRatio,
        0.0f,
        1.0f);
    const float hardMaxMove =
        config.cellLumen.finalDistinctPeakReanchorMaxMoveScaled > 0.0f
            ? config.cellLumen.finalDistinctPeakReanchorMaxMoveScaled
            : std::numeric_limits<float>::max();
    const float radiusMoveScale = std::max(
        0.0f,
        config.cellLumen.finalDistinctPeakReanchorMaxMoveRadiusScale);
    const float minOtherDistance = std::max(
        0.0f,
        config.cellLumen.finalDistinctPeakReanchorMinOtherDistance);
    const float blend = clampf(
        config.cellLumen.finalDistinctPeakReanchorBlend,
        0.0f,
        1.0f);

    std::vector<int> nearestIndex(cells.size(), -1);
    std::vector<float> nearestDistance(
        cells.size(),
        std::numeric_limits<float>::max());
    for (size_t i = 0; i < cells.size(); ++i)
    {
        for (size_t j = 0; j < cells.size(); ++j)
        {
            if (i == j)
            {
                continue;
            }
            const float distance = std::sqrt(
                squaredDistance(cells[i].centerScaled, cells[j].centerScaled));
            if (distance < nearestDistance[i])
            {
                nearestDistance[i] = distance;
                nearestIndex[i] = static_cast<int>(j);
            }
        }
    }

    int mutualPairs = 0;
    int evidencePairs = 0;
    int reanchoredPairs = 0;
    int rejectedByMove = 0;
    int rejectedByThirdCandidate = 0;
    int nextDistinctPeakPairId = 0;
    for (size_t i = 0; i < cells.size(); ++i)
    {
        const int jSigned = nearestIndex[i];
        if (jSigned < 0)
        {
            continue;
        }
        const size_t j = static_cast<size_t>(jSigned);
        if (j <= i || nearestIndex[j] != static_cast<int>(i))
        {
            continue;
        }
        const float candidateDistance = nearestDistance[i];
        if (candidateDistance > maxCandidateDistance ||
            candidateDistance <= 1e-4f)
        {
            continue;
        }
        mutualPairs++;

        cv::Point3f leftPeakRaw{};
        cv::Point3f rightPeakRaw{};
        float peakSeparation = 0.0f;
        float peakBalance = 0.0f;
        float valleyRatio = 1.0f;
        float valleyDrop = 0.0f;
        if (!shouldPreserveDistinctPeakPair(
                contrast,
                cells[i],
                cells[j],
                &leftPeakRaw,
                &rightPeakRaw,
                &peakSeparation,
                &peakBalance,
                &valleyRatio,
                &valleyDrop) ||
            peakSeparation < minPeakSeparation ||
            peakSeparation < candidateDistance * minSeparationGain ||
            peakBalance < minPeakBalance ||
            valleyRatio > maxValleyRatio)
        {
            continue;
        }
        evidencePairs++;

        const cv::Point3f leftPeakScaled(
            leftPeakRaw.x,
            leftPeakRaw.y,
            leftPeakRaw.z * zScale);
        const cv::Point3f rightPeakScaled(
            rightPeakRaw.x,
            rightPeakRaw.y,
            rightPeakRaw.z * zScale);
        const float leftMove = std::sqrt(
            squaredDistance(cells[i].centerScaled, leftPeakScaled));
        const float rightMove = std::sqrt(
            squaredDistance(cells[j].centerScaled, rightPeakScaled));
        const float leftEquivalentRadius = std::cbrt(std::max(
            1.0f,
            cells[i].majorRadius * cells[i].bRadius * cells[i].minorRadius));
        const float rightEquivalentRadius = std::cbrt(std::max(
            1.0f,
            cells[j].majorRadius * cells[j].bRadius * cells[j].minorRadius));
        float pairMoveLimit = hardMaxMove;
        if (radiusMoveScale > 0.0f)
        {
            pairMoveLimit = std::min(
                pairMoveLimit,
                radiusMoveScale *
                    std::min(leftEquivalentRadius, rightEquivalentRadius));
        }
        if (leftMove > pairMoveLimit || rightMove > pairMoveLimit)
        {
            rejectedByMove++;
            continue;
        }

        bool thirdCandidateConflict = false;
        if (minOtherDistance > 0.0f)
        {
            const float minOtherDistanceSq =
                minOtherDistance * minOtherDistance;
            for (size_t k = 0; k < cells.size(); ++k)
            {
                if (k == i || k == j)
                {
                    continue;
                }
                if (squaredDistance(cells[k].centerScaled, leftPeakScaled) <
                        minOtherDistanceSq ||
                    squaredDistance(cells[k].centerScaled, rightPeakScaled) <
                        minOtherDistanceSq)
                {
                    thirdCandidateConflict = true;
                    break;
                }
            }
        }
        if (thirdCandidateConflict)
        {
            rejectedByThirdCandidate++;
            continue;
        }

        // Update the pair simultaneously. The measured peaks come only from
        // the TIFF contrast stack; no annotation, expected coordinate, frame
        // number, or expected cell count participates in this decision.
        const cv::Point3f leftOriginal = cells[i].centerScaled;
        const cv::Point3f rightOriginal = cells[j].centerScaled;
        cells[i].centerScaled =
            leftOriginal + blend * (leftPeakScaled - leftOriginal);
        cells[j].centerScaled =
            rightOriginal + blend * (rightPeakScaled - rightOriginal);
        cells[i].zForCsv = cells[i].centerScaled.z / zScale;
        cells[j].zForCsv = cells[j].centerScaled.z / zScale;
        cells[i].distinctPeakPairId = nextDistinctPeakPairId;
        cells[j].distinctPeakPairId = nextDistinctPeakPairId;
        nextDistinctPeakPairId++;
        annotateSignalStats(volume, cells[i]);
        annotateSignalStats(volume, cells[j]);
        reanchoredPairs++;

        std::cout << "[CellLumen DistinctPeakReanchor]"
                  << " left_before=(" << leftOriginal.x
                  << "," << leftOriginal.y
                  << "," << leftOriginal.z / zScale << ")"
                  << " right_before=(" << rightOriginal.x
                  << "," << rightOriginal.y
                  << "," << rightOriginal.z / zScale << ")"
                  << " left_peak=(" << leftPeakRaw.x
                  << "," << leftPeakRaw.y
                  << "," << leftPeakRaw.z << ")"
                  << " right_peak=(" << rightPeakRaw.x
                  << "," << rightPeakRaw.y
                  << "," << rightPeakRaw.z << ")"
                  << " candidate_distance=" << candidateDistance
                  << " peak_separation=" << peakSeparation
                  << " peak_balance=" << peakBalance
                  << " valley_ratio=" << valleyRatio
                  << " valley_drop=" << valleyDrop
                  << " left_move=" << leftMove
                  << " right_move=" << rightMove
                  << " move_limit=" << pairMoveLimit
                  << " blend=" << blend
                  << std::endl;
    }

    std::cout << "[CellLumen DistinctPeakReanchor]"
              << " enabled=1"
              << " mutual_pairs=" << mutualPairs
              << " evidence_pairs=" << evidencePairs
              << " reanchored_pairs=" << reanchoredPairs
              << " rejected_by_move=" << rejectedByMove
              << " rejected_by_third_candidate="
              << rejectedByThirdCandidate
              << " final_cells=" << cells.size()
              << std::endl;
}

std::vector<CellLumen::DetectedCell> CellLumen::splitCellsByLocalZPeaks(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (!config.cellLumen.finalZPeakSplitEnabled ||
        volume.empty() ||
        cells.empty())
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalZPeakSplitMinCells > 0 &&
         cellCount < config.cellLumen.finalZPeakSplitMinCells) ||
        (config.cellLumen.finalZPeakSplitMaxCells > 0 &&
         cellCount > config.cellLumen.finalZPeakSplitMaxCells))
    {
        std::cout << "[CellLumen FinalZPeakSplit]"
                  << " enabled=1"
                  << " skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells=" << config.cellLumen.finalZPeakSplitMinCells
                  << " max_cells=" << config.cellLumen.finalZPeakSplitMaxCells
                  << std::endl;
        return cells;
    }

    struct SlicePeak
    {
        int zRaw = 0;
        float zScaled = 0.0f;
        float score = 0.0f;
        float x = 0.0f;
        float y = 0.0f;
        int topCount = 0;
    };

    const float zScale = effectiveZScaling();
    const int Z = static_cast<int>(volume.size());
    const int Y = volume[0].rows;
    const int X = volume[0].cols;
    const int maxAdded = std::max(0, config.cellLumen.finalZPeakSplitMaxAdded);
    const bool addOnly = config.cellLumen.finalZPeakSplitAddOnlyEnabled;
    const bool addOnlyBestChildOnly =
        addOnly && config.cellLumen.finalZPeakSplitAddOnlyBestChildOnly;
    const float minMajor = std::max(0.0f, config.cellLumen.finalZPeakSplitMinMajorRadius);
    const float radiusXY = std::max(3.0f, config.cellLumen.finalZPeakSplitRadiusXY);
    const float radiusXYSq = radiusXY * radiusXY;
    const float quantile = clampf(config.cellLumen.finalZPeakSplitQuantile, 0.50f, 0.98f);
    const float minPeakFraction =
        clampf(config.cellLumen.finalZPeakSplitMinPeakScoreFraction, 0.05f, 0.95f);
    const float minSeparation = std::max(zScale, config.cellLumen.finalZPeakSplitMinSeparationScaled);
    const float maxSeparation = config.cellLumen.finalZPeakSplitMaxSeparationScaled > 0.0f
        ? config.cellLumen.finalZPeakSplitMaxSeparationScaled
        : std::numeric_limits<float>::max();
    const float maxShiftXY = std::max(0.0f, config.cellLumen.finalZPeakSplitMaxCenterShiftXY);
    const float radiusScale = clampf(config.cellLumen.finalZPeakSplitRadiusScale, 0.30f, 1.0f);
    const bool prioritizeCandidates =
        addOnly && config.cellLumen.finalZPeakSplitPrioritizeCandidates;
    const float priorityMinPeakShift =
        std::max(0.0f, config.cellLumen.finalZPeakSplitPriorityMinPeakShiftScaled);
    const float priorityScoreWeight =
        std::max(0.0f, config.cellLumen.finalZPeakSplitPriorityScoreWeight);
    const int zWindow = std::max(2, static_cast<int>(std::ceil(maxSeparation / zScale)) + 1);
    const bool local3DFallbackEnabled =
        config.cellLumen.finalZPeakSplitLocal3DFallbackEnabled;
    const bool preferLocal3D =
        config.cellLumen.finalZPeakSplitPreferLocal3D;
    const float local3DCentroidRadiusXY =
        std::max(1.0f, config.cellLumen.finalZPeakSplitLocal3DCentroidRadiusXY);
    const float local3DCentroidRadiusXYSq =
        local3DCentroidRadiusXY * local3DCentroidRadiusXY;
    const float local3DCentroidHalfWindowScaled =
        std::max(zScale, config.cellLumen.finalZPeakSplitLocal3DCentroidHalfWindowScaled);
    const int local3DCentroidHalfWindowRaw =
        std::max(1, static_cast<int>(std::ceil(local3DCentroidHalfWindowScaled / zScale)));
    const bool contrastNeighborPriorityEnabled =
        config.cellLumen.finalZPeakSplitContrastNeighborPriorityEnabled;
    std::vector<float> parentContrasts;
    parentContrasts.reserve(cells.size());
    for (const DetectedCell &candidate : cells)
    {
        if (std::isfinite(candidate.top10MinusShell))
        {
            parentContrasts.push_back(std::max(0.0f, candidate.top10MinusShell));
        }
    }
    const float medianParentContrast = parentContrasts.empty()
        ? 0.0f
        : percentileFromValues(parentContrasts, 0.50f);
    const float highNeighborContrast = medianParentContrast * std::max(
        1.0f,
        config.cellLumen.finalZPeakSplitContrastNeighborHighRatio);
    const float contrastNeighborMaxDistanceSq = std::pow(
        std::max(0.0f, config.cellLumen.finalZPeakSplitContrastNeighborMaxDistance),
        2.0f);
    const float contrastNeighborMinPeakDistanceSq = std::pow(
        std::max(0.0f, config.cellLumen.finalZPeakSplitContrastNeighborMinPeakDistance),
        2.0f);

    std::vector<DetectedCell> splitCells;
    splitCells.reserve(cells.size() + static_cast<size_t>(maxAdded));
    struct SplitOption
    {
        DetectedCell lhs;
        DetectedCell rhs;
        float priority = 0.0f;
        bool usedLocal3D = false;
        cv::Point3f parentCenter{};
        float parentMajor = 0.0f;
        float parentContrast = 0.0f;
    };
    std::vector<SplitOption> prioritizedOptions;
    if (prioritizeCandidates)
    {
        prioritizedOptions.reserve(cells.size());
    }
    int considered = 0;
    int splitParents = 0;
    int local3DSplitParents = 0;
    int added = 0;
    int rejectedParentSignal = 0;
    int rejectedNoPeaks = 0;
    int rejectedSeparation = 0;
    int rejectedShift = 0;
    int rejectedPriorityShift = 0;

    const auto minDistanceSqToPublished = [](const DetectedCell &candidate,
                                             const std::vector<DetectedCell> &published) {
        float bestDistanceSq = std::numeric_limits<float>::max();
        for (const DetectedCell &existing : published)
        {
            bestDistanceSq = std::min(
                bestDistanceSq,
                squaredDistance(candidate.centerScaled, existing.centerScaled));
        }
        return bestDistanceSq;
    };

    for (const DetectedCell &cell : cells)
    {
        if ((!prioritizeCandidates && added >= maxAdded) || cell.majorRadius < minMajor)
        {
            splitCells.push_back(cell);
            continue;
        }

        considered++;
        if (config.cellLumen.finalZPeakSplitMaxParentTop10MinusShell >= 0.0f &&
            cell.top10MinusShell > config.cellLumen.finalZPeakSplitMaxParentTop10MinusShell)
        {
            rejectedParentSignal++;
            splitCells.push_back(cell);
            continue;
        }

        const int centerZRaw = static_cast<int>(std::lround(cell.centerScaled.z / zScale));
        const int minZ = std::max(0, centerZRaw - zWindow);
        const int maxZ = std::min(Z - 1, centerZRaw + zWindow);
        const int minX = std::max(0, static_cast<int>(std::floor(cell.centerScaled.x - radiusXY)));
        const int maxX = std::min(X - 1, static_cast<int>(std::ceil(cell.centerScaled.x + radiusXY)));
        const int minY = std::max(0, static_cast<int>(std::floor(cell.centerScaled.y - radiusXY)));
        const int maxY = std::min(Y - 1, static_cast<int>(std::ceil(cell.centerScaled.y + radiusXY)));

        struct BrightVoxel
        {
            int x = 0;
            int y = 0;
            int zRaw = 0;
            float score = 0.0f;
        };

        std::vector<SlicePeak> peaks;
        peaks.reserve(static_cast<size_t>(std::max(0, maxZ - minZ + 1)));
        for (int z = minZ; z <= maxZ; ++z)
        {
            const cv::Mat &slice = volume[static_cast<size_t>(z)];
            std::vector<float> values;
            values.reserve(static_cast<size_t>(
                std::max(1, maxY - minY + 1) *
                std::max(1, maxX - minX + 1)));
            for (int y = minY; y <= maxY; ++y)
            {
                const float dy = static_cast<float>(y) - cell.centerScaled.y;
                const float *row = slice.ptr<float>(y);
                for (int x = minX; x <= maxX; ++x)
                {
                    const float dx = static_cast<float>(x) - cell.centerScaled.x;
                    const float value = row[x];
                    if (dx * dx + dy * dy <= radiusXYSq && std::isfinite(value))
                    {
                        values.push_back(value);
                    }
                }
            }
            if (values.size() < 16)
            {
                continue;
            }

            const float median = percentileFromValues(values, 0.50f);
            const float highCutoff = percentileFromValues(values, quantile);
            double topSum = 0.0;
            double weightSum = 0.0;
            double weightedX = 0.0;
            double weightedY = 0.0;
            int topCount = 0;
            for (int y = minY; y <= maxY; ++y)
            {
                const float dy = static_cast<float>(y) - cell.centerScaled.y;
                const float *row = slice.ptr<float>(y);
                for (int x = minX; x <= maxX; ++x)
                {
                    const float dx = static_cast<float>(x) - cell.centerScaled.x;
                    const float value = row[x];
                    if (dx * dx + dy * dy > radiusXYSq ||
                        !std::isfinite(value) ||
                        value < highCutoff)
                    {
                        continue;
                    }
                    const double weight = std::max(0.001f, value - median);
                    topSum += static_cast<double>(value);
                    weightSum += weight;
                    weightedX += weight * static_cast<double>(x);
                    weightedY += weight * static_cast<double>(y);
                    topCount++;
                }
            }
            if (topCount < 6 || weightSum <= 0.0)
            {
                continue;
            }

            const float topMean = static_cast<float>(topSum / static_cast<double>(topCount));
            const float score = std::max(0.0f, topMean - median);
            if (score <= 0.0f)
            {
                continue;
            }
            peaks.push_back({
                z,
                static_cast<float>(z) * zScale,
                score,
                static_cast<float>(weightedX / weightSum),
                static_cast<float>(weightedY / weightSum),
                topCount
            });
        }

        auto findLocal3DPeakPair = [&]() -> std::optional<std::pair<SlicePeak, SlicePeak>> {
            std::vector<float> values;
            values.reserve(static_cast<size_t>(
                std::max(1, maxZ - minZ + 1) *
                std::max(1, maxY - minY + 1) *
                std::max(1, maxX - minX + 1)));
            for (int z = minZ; z <= maxZ; ++z)
            {
                const cv::Mat &slice = volume[static_cast<size_t>(z)];
                for (int y = minY; y <= maxY; ++y)
                {
                    const float dy = static_cast<float>(y) - cell.centerScaled.y;
                    const float *row = slice.ptr<float>(y);
                    for (int x = minX; x <= maxX; ++x)
                    {
                        const float dx = static_cast<float>(x) - cell.centerScaled.x;
                        const float value = row[x];
                        if (dx * dx + dy * dy <= radiusXYSq && std::isfinite(value))
                        {
                            values.push_back(value);
                        }
                    }
                }
            }
            if (values.size() < 32)
            {
                return std::nullopt;
            }

            const float median = percentileFromValues(values, 0.50f);
            const float highCutoff = percentileFromValues(values, quantile);
            std::vector<BrightVoxel> brightVoxels;
            brightVoxels.reserve(values.size() / 10 + 1);
            for (int z = minZ; z <= maxZ; ++z)
            {
                const cv::Mat &slice = volume[static_cast<size_t>(z)];
                for (int y = minY; y <= maxY; ++y)
                {
                    const float dy = static_cast<float>(y) - cell.centerScaled.y;
                    const float *row = slice.ptr<float>(y);
                    for (int x = minX; x <= maxX; ++x)
                    {
                        const float dx = static_cast<float>(x) - cell.centerScaled.x;
                        const float value = row[x];
                        if (dx * dx + dy * dy > radiusXYSq ||
                            !std::isfinite(value) ||
                            value < highCutoff)
                        {
                            continue;
                        }
                        const float score = std::max(0.0f, value - median);
                        if (score > 0.0f)
                        {
                            brightVoxels.push_back({x, y, z, score});
                        }
                    }
                }
            }
            if (brightVoxels.size() < 12)
            {
                return std::nullopt;
            }

            std::sort(brightVoxels.begin(), brightVoxels.end(), [](const BrightVoxel &lhs,
                                                                    const BrightVoxel &rhs) {
                return lhs.score > rhs.score;
            });
            const BrightVoxel firstVoxel = brightVoxels.front();
            std::optional<BrightVoxel> secondVoxel;
            for (size_t i = 1; i < brightVoxels.size(); ++i)
            {
                const float dx = static_cast<float>(brightVoxels[i].x - firstVoxel.x);
                const float dy = static_cast<float>(brightVoxels[i].y - firstVoxel.y);
                const float dz = static_cast<float>(brightVoxels[i].zRaw - firstVoxel.zRaw) * zScale;
                const float separation = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (separation < minSeparation || separation > maxSeparation)
                {
                    continue;
                }
                if (brightVoxels[i].score < firstVoxel.score * minPeakFraction)
                {
                    continue;
                }
                secondVoxel = brightVoxels[i];
                break;
            }
            if (!secondVoxel)
            {
                return std::nullopt;
            }

            auto centroidAround = [&](const BrightVoxel &peak) -> std::optional<SlicePeak> {
                double topSum = 0.0;
                double weightSum = 0.0;
                double weightedX = 0.0;
                double weightedY = 0.0;
                double weightedZ = 0.0;
                int topCount = 0;
                const int peakMinZ = std::max(minZ, peak.zRaw - local3DCentroidHalfWindowRaw);
                const int peakMaxZ = std::min(maxZ, peak.zRaw + local3DCentroidHalfWindowRaw);
                const int peakMinX = std::max(minX, static_cast<int>(std::floor(peak.x - local3DCentroidRadiusXY)));
                const int peakMaxX = std::min(maxX, static_cast<int>(std::ceil(peak.x + local3DCentroidRadiusXY)));
                const int peakMinY = std::max(minY, static_cast<int>(std::floor(peak.y - local3DCentroidRadiusXY)));
                const int peakMaxY = std::min(maxY, static_cast<int>(std::ceil(peak.y + local3DCentroidRadiusXY)));
                for (int z = peakMinZ; z <= peakMaxZ; ++z)
                {
                    const cv::Mat &slice = volume[static_cast<size_t>(z)];
                    for (int y = peakMinY; y <= peakMaxY; ++y)
                    {
                        const float dy = static_cast<float>(y - peak.y);
                        const float *row = slice.ptr<float>(y);
                        for (int x = peakMinX; x <= peakMaxX; ++x)
                        {
                            const float dx = static_cast<float>(x - peak.x);
                            const float value = row[x];
                            if (dx * dx + dy * dy > local3DCentroidRadiusXYSq ||
                                !std::isfinite(value) ||
                                value < highCutoff)
                            {
                                continue;
                            }
                            const double weight = std::max(0.001f, value - median);
                            topSum += static_cast<double>(value);
                            weightSum += weight;
                            weightedX += weight * static_cast<double>(x);
                            weightedY += weight * static_cast<double>(y);
                            weightedZ += weight * static_cast<double>(z) * static_cast<double>(zScale);
                            topCount++;
                        }
                    }
                }
                if (topCount < 6 || weightSum <= 0.0)
                {
                    return std::nullopt;
                }
                return SlicePeak{
                    peak.zRaw,
                    static_cast<float>(weightedZ / weightSum),
                    std::max(0.0f, static_cast<float>(topSum / static_cast<double>(topCount)) - median),
                    static_cast<float>(weightedX / weightSum),
                    static_cast<float>(weightedY / weightSum),
                    topCount
                };
            };

            auto firstPeak3D = centroidAround(firstVoxel);
            auto secondPeak3D = centroidAround(*secondVoxel);
            if (!firstPeak3D || !secondPeak3D)
            {
                return std::nullopt;
            }
            return std::make_pair(*firstPeak3D, *secondPeak3D);
        };

        SlicePeak firstPeak;
        std::optional<SlicePeak> secondPeak;
        bool usedLocal3D = false;
        bool hadEnoughSlicePeaks = peaks.size() >= 2;
        if (local3DFallbackEnabled && preferLocal3D)
        {
            auto local3DPair = findLocal3DPeakPair();
            if (local3DPair)
            {
                firstPeak = local3DPair->first;
                secondPeak = local3DPair->second;
                usedLocal3D = true;
            }
        }

        if (!secondPeak && hadEnoughSlicePeaks)
        {
            std::sort(peaks.begin(), peaks.end(), [](const SlicePeak &lhs, const SlicePeak &rhs) {
                return lhs.score > rhs.score;
            });
            firstPeak = peaks.front();
            for (size_t i = 1; i < peaks.size(); ++i)
            {
                const float separation = std::abs(peaks[i].zScaled - firstPeak.zScaled);
                if (separation < minSeparation || separation > maxSeparation)
                {
                    continue;
                }
                if (peaks[i].score < firstPeak.score * minPeakFraction)
                {
                    continue;
                }
                secondPeak = peaks[i];
                break;
            }
        }

        if (!secondPeak && local3DFallbackEnabled)
        {
            auto local3DPair = findLocal3DPeakPair();
            if (local3DPair)
            {
                firstPeak = local3DPair->first;
                secondPeak = local3DPair->second;
                usedLocal3D = true;
            }
        }

        if (!secondPeak)
        {
            if (hadEnoughSlicePeaks)
            {
                rejectedSeparation++;
            }
            else
            {
                rejectedNoPeaks++;
            }
            splitCells.push_back(cell);
            continue;
        }

        const auto shiftXY = [&](const SlicePeak &peak) {
            const float dx = peak.x - cell.centerScaled.x;
            const float dy = peak.y - cell.centerScaled.y;
            return std::sqrt(dx * dx + dy * dy);
        };
        if (shiftXY(firstPeak) > maxShiftXY || shiftXY(*secondPeak) > maxShiftXY)
        {
            rejectedShift++;
            splitCells.push_back(cell);
            continue;
        }

        DetectedCell lhs = cell;
        DetectedCell rhs = cell;
        lhs.centerScaled = cv::Point3f(firstPeak.x, firstPeak.y, firstPeak.zScaled);
        rhs.centerScaled = cv::Point3f(secondPeak->x, secondPeak->y, secondPeak->zScaled);
        lhs.zForCsv = lhs.centerScaled.z / zScale;
        rhs.zForCsv = rhs.centerScaled.z / zScale;
        lhs.majorRadius *= radiusScale;
        lhs.bRadius *= radiusScale;
        lhs.minorRadius *= radiusScale;
        rhs.majorRadius *= radiusScale;
        rhs.bRadius *= radiusScale;
        rhs.minorRadius *= radiusScale;
        lhs.voxelCount = std::max(1, cell.voxelCount / 2);
        rhs.voxelCount = std::max(1, cell.voxelCount - lhs.voxelCount);
        annotateSignalStats(volume, lhs);
        annotateSignalStats(volume, rhs);

        bool parentSplitRecorded = false;
        if (addOnly)
        {
            splitCells.push_back(cell);
            if (prioritizeCandidates)
            {
                const auto peakDistance = [&](const DetectedCell &candidate) {
                    const float dx = candidate.centerScaled.x - cell.centerScaled.x;
                    const float dy = candidate.centerScaled.y - cell.centerScaled.y;
                    const float dz = candidate.centerScaled.z - cell.centerScaled.z;
                    return std::sqrt(dx * dx + dy * dy + dz * dz);
                };
                const float peakShift = addOnlyBestChildOnly
                    ? std::sqrt(std::max(
                          minDistanceSqToPublished(lhs, cells),
                          minDistanceSqToPublished(rhs, cells)))
                    : std::max(peakDistance(lhs), peakDistance(rhs));
                if (peakShift < priorityMinPeakShift)
                {
                    rejectedPriorityShift++;
                }
                else
                {
                    const float secondaryScore =
                        std::min(firstPeak.score, secondPeak->score);
                    bool contrastNeighborEvidence = false;
                    if (contrastNeighborPriorityEnabled &&
                        cell.top10MinusShell < highNeighborContrast)
                    {
                        for (const DetectedCell &neighbor : cells)
                        {
                            if (&neighbor == &cell ||
                                neighbor.top10MinusShell < highNeighborContrast ||
                                squaredDistance(cell.centerScaled, neighbor.centerScaled) >
                                    contrastNeighborMaxDistanceSq)
                            {
                                continue;
                            }
                            const bool lhsIndependent =
                                squaredDistance(lhs.centerScaled, neighbor.centerScaled) >=
                                contrastNeighborMinPeakDistanceSq;
                            const bool rhsIndependent =
                                squaredDistance(rhs.centerScaled, neighbor.centerScaled) >=
                                contrastNeighborMinPeakDistanceSq;
                            if (lhsIndependent || rhsIndependent)
                            {
                                contrastNeighborEvidence = true;
                                break;
                            }
                        }
                    }
                    if (contrastNeighborPriorityEnabled &&
                        config.cellLumen.finalZPeakSplitContrastNeighborRequired &&
                        !contrastNeighborEvidence)
                    {
                        rejectedPriorityShift++;
                        continue;
                    }
                    const float priority =
                        peakShift + priorityScoreWeight * secondaryScore +
                        (usedLocal3D ? 3.0f : 0.0f) +
                        (contrastNeighborEvidence
                            ? std::max(
                                  0.0f,
                                  config.cellLumen
                                      .finalZPeakSplitContrastNeighborPriorityBoost)
                            : 0.0f);
                    prioritizedOptions.push_back({
                        lhs,
                        rhs,
                        priority,
                        usedLocal3D,
                        cell.centerScaled,
                        cell.majorRadius,
                        cell.top10MinusShell});
                }
            }
            else if (added < maxAdded)
            {
                const DetectedCell &selected =
                    addOnlyBestChildOnly &&
                            minDistanceSqToPublished(rhs, cells) >
                                minDistanceSqToPublished(lhs, cells)
                        ? rhs
                        : lhs;
                splitCells.push_back(selected);
                added++;
                parentSplitRecorded = true;
            }
            if (!prioritizeCandidates && !addOnlyBestChildOnly && added < maxAdded)
            {
                splitCells.push_back(rhs);
                added++;
                parentSplitRecorded = true;
            }
        }
        else
        {
            splitCells.push_back(lhs);
            splitCells.push_back(rhs);
            added++;
            parentSplitRecorded = true;
        }

        if (parentSplitRecorded)
        {
            splitParents++;
            if (usedLocal3D)
            {
                local3DSplitParents++;
            }
        }
    }

    if (prioritizeCandidates && !prioritizedOptions.empty())
    {
        std::sort(prioritizedOptions.begin(), prioritizedOptions.end(),
                  [](const SplitOption &lhs, const SplitOption &rhs) {
            return lhs.priority > rhs.priority;
        });
        // Keep image evidence visible while tuning the default-off low-quality
        // route. The log contains measured candidates only and never GT data.
        for (size_t optionIndex = 0; optionIndex < prioritizedOptions.size(); ++optionIndex)
        {
            const SplitOption &option = prioritizedOptions[optionIndex];
            std::cout << "[CellLumen FinalZPeakSplit Option]"
                      << " rank=" << (optionIndex + 1)
                      << " priority=" << option.priority
                      << " local3d=" << option.usedLocal3D
                      << " parent=(" << option.parentCenter.x << ","
                      << option.parentCenter.y << ","
                      << option.parentCenter.z << ")"
                      << " parent_major=" << option.parentMajor
                      << " parent_contrast=" << option.parentContrast
                      << " lhs=(" << option.lhs.centerScaled.x << ","
                      << option.lhs.centerScaled.y << ","
                      << option.lhs.centerScaled.z << ")"
                      << " rhs=(" << option.rhs.centerScaled.x << ","
                      << option.rhs.centerScaled.y << ","
                      << option.rhs.centerScaled.z << ")"
                      << std::endl;
        }
        for (const SplitOption &option : prioritizedOptions)
        {
            bool selectedParent = false;
            if (addOnlyBestChildOnly && added < maxAdded)
            {
                const float lhsNovelty =
                    minDistanceSqToPublished(option.lhs, splitCells);
                const float rhsNovelty =
                    minDistanceSqToPublished(option.rhs, splitCells);
                splitCells.push_back(rhsNovelty > lhsNovelty ? option.rhs : option.lhs);
                added++;
                selectedParent = true;
            }
            else if (added < maxAdded)
            {
                splitCells.push_back(option.lhs);
                added++;
                selectedParent = true;
            }
            if (!addOnlyBestChildOnly && added < maxAdded)
            {
                splitCells.push_back(option.rhs);
                added++;
                selectedParent = true;
            }
            if (selectedParent)
            {
                splitParents++;
                if (option.usedLocal3D)
                {
                    local3DSplitParents++;
                }
            }
            if (added >= maxAdded)
            {
                break;
            }
        }
    }

    if (splitParents > 0)
    {
        std::sort(splitCells.begin(), splitCells.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < splitCells.size(); ++i)
        {
            splitCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            splitCells[i].zForCsv = splitCells[i].centerScaled.z / zScale;
        }
    }

    std::cout << "[CellLumen FinalZPeakSplit]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << splitCells.size()
              << " considered=" << considered
              << " split_parents=" << splitParents
              << " local3d_split_parents=" << local3DSplitParents
              << " added=" << added
              << " max_added=" << maxAdded
              << " add_only=" << addOnly
              << " add_only_best_child=" << addOnlyBestChildOnly
              << " prioritize=" << prioritizeCandidates
              << " prioritized_candidates=" << prioritizedOptions.size()
              << " rejected_parent_signal=" << rejectedParentSignal
              << " rejected_no_peaks=" << rejectedNoPeaks
              << " rejected_separation=" << rejectedSeparation
              << " rejected_shift=" << rejectedShift
              << " rejected_priority_shift=" << rejectedPriorityShift
              << " max_parent_top10_minus_shell="
              << config.cellLumen.finalZPeakSplitMaxParentTop10MinusShell
              << " min_major=" << minMajor
              << " radius_xy=" << radiusXY
              << " min_separation_scaled=" << minSeparation
              << " max_separation_scaled=" << maxSeparation
              << std::endl;

    return splitCells;
}

std::vector<CellLumen::DetectedCell> CellLumen::addZProfileRescueCandidates(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (!config.cellLumen.finalZProfileRescueAddEnabled ||
        volume.empty() ||
        cells.empty())
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalZProfileRescueMinCells > 0 &&
         cellCount < config.cellLumen.finalZProfileRescueMinCells) ||
        (config.cellLumen.finalZProfileRescueMaxCells > 0 &&
         cellCount > config.cellLumen.finalZProfileRescueMaxCells))
    {
        std::cout << "[CellLumen ZProfileRescue]"
                  << " enabled=1 skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells=" << config.cellLumen.finalZProfileRescueMinCells
                  << " max_cells=" << config.cellLumen.finalZProfileRescueMaxCells
                  << std::endl;
        return cells;
    }

    struct SliceScore
    {
        float zScaled = 0.0f;
        float score = 0.0f;
    };
    struct PeakPairEvidence
    {
        bool evaluated = false;
        bool candidateLocalMaximum = false;
        bool passed = false;
        int parentZRaw = -1;
        int candidateZRaw = -1;
        int separationSlices = 0;
        float parentScore = 0.0f;
        float candidateScore = 0.0f;
        float valleyScore = 0.0f;
        float peakBalance = 0.0f;
        float valleyProminence = 0.0f;
    };
    struct RescueOption
    {
        DetectedCell cell;
        float priority = 0.0f;
        cv::Point3f parentCenter{};
        float shift = 0.0f;
        float score = 0.0f;
        PeakPairEvidence peakPair{};
        bool xyRefined = false;
        float xyRefineDistance = 0.0f;
    };

    const float zScale = effectiveZScaling();
    const int Z = static_cast<int>(volume.size());
    const int Y = volume[0].rows;
    const int X = volume[0].cols;
    const float radiusXY = std::max(1.0f, config.cellLumen.finalZProfileRescueRadiusXY);
    const float radiusXYSq = radiusXY * radiusXY;
    float peakPairRefineRadiusXY = radiusXY;
    if (config.cellLumen.finalZProfileRescuePeakPairRefineXyRadius > 0.0f)
    {
        peakPairRefineRadiusXY = std::max(
            1.0f,
            config.cellLumen.finalZProfileRescuePeakPairRefineXyRadius);
    }
    const float peakPairRefineRadiusXYSq =
        peakPairRefineRadiusXY * peakPairRefineRadiusXY;
    const float halfWindowScaled =
        std::max(zScale, config.cellLumen.finalZProfileRescueHalfWindowScaled);
    const int zWindow = std::max(1, static_cast<int>(std::ceil(halfWindowScaled / zScale)));
    const float quantile = clampf(config.cellLumen.finalZProfileRescueQuantile, 0.0f, 0.99f);
    const float minScoreFraction =
        clampf(config.cellLumen.finalZProfileRescueMinScoreFraction, 0.05f, 0.99f);
    const float minShift = std::max(0.0f, config.cellLumen.finalZProfileRescueMinShiftScaled);
    const float maxShift = config.cellLumen.finalZProfileRescueMaxShiftScaled > 0.0f
        ? config.cellLumen.finalZProfileRescueMaxShiftScaled
        : std::numeric_limits<float>::max();
    const float minExistingDistance =
        std::max(0.0f, config.cellLumen.finalZProfileRescueMinExistingDistance);
    const float minExistingDistanceSq = minExistingDistance * minExistingDistance;
    const float radiusScale =
        clampf(config.cellLumen.finalZProfileRescueRadiusScale, 0.30f, 1.0f);
    const bool peakPairEvidenceEnabled =
        config.cellLumen.finalZProfileRescuePeakPairEvidenceEnabled;
    const int peakPairMinSliceSeparation = std::max(
        1,
        config.cellLumen.finalZProfileRescuePeakPairMinSliceSeparation);
    const float peakPairParentMaxOffsetScaled = zScale * std::max(
        0.0f,
        config.cellLumen.finalZProfileRescuePeakPairParentMaxOffsetSlices);
    const float peakPairMinPeakBalance = clampf(
        config.cellLumen.finalZProfileRescuePeakPairMinPeakBalance,
        0.0f,
        1.0f);
    const float peakPairMinValleyProminence = clampf(
        config.cellLumen.finalZProfileRescuePeakPairMinValleyProminence,
        0.0f,
        1.0f);
    const int baseMaxAdded = std::max(0, config.cellLumen.finalZProfileRescueMaxAdded);
    int maxAdded = baseMaxAdded;

    std::vector<RescueOption> options;
    options.reserve(cells.size());
    int considered = 0;
    int rejectedNoProfile = 0;
    int rejectedNoUpperPeak = 0;
    int rejectedExistingDistance = 0;
    int rejectedPeakPairEvidence = 0;
    int peakPairCandidatesEvaluated = 0;
    int peakPairCandidatesPassed = 0;
    int peakPairXyRefinedOptions = 0;

    for (const DetectedCell &cell : cells)
    {
        considered++;
        const int minX = std::max(0, static_cast<int>(std::floor(cell.centerScaled.x - radiusXY)));
        const int maxX = std::min(X - 1, static_cast<int>(std::ceil(cell.centerScaled.x + radiusXY)));
        const int minY = std::max(0, static_cast<int>(std::floor(cell.centerScaled.y - radiusXY)));
        const int maxY = std::min(Y - 1, static_cast<int>(std::ceil(cell.centerScaled.y + radiusXY)));
        const int centerZRaw = static_cast<int>(std::lround(cell.centerScaled.z / zScale));
        const int minZ = std::max(0, centerZRaw - zWindow);
        const int maxZ = std::min(Z - 1, centerZRaw + zWindow);

        std::vector<SliceScore> scores;
        scores.reserve(static_cast<size_t>(std::max(0, maxZ - minZ + 1)));
        float bestScore = 0.0f;
        for (int z = minZ; z <= maxZ; ++z)
        {
            std::vector<float> values;
            values.reserve(static_cast<size_t>(
                std::max(1, maxY - minY + 1) *
                std::max(1, maxX - minX + 1)));
            const cv::Mat &slice = volume[static_cast<size_t>(z)];
            for (int y = minY; y <= maxY; ++y)
            {
                const float dy = static_cast<float>(y) - cell.centerScaled.y;
                const float *row = slice.ptr<float>(y);
                for (int x = minX; x <= maxX; ++x)
                {
                    const float dx = static_cast<float>(x) - cell.centerScaled.x;
                    const float value = row[x];
                    if (dx * dx + dy * dy <= radiusXYSq && std::isfinite(value))
                    {
                        values.push_back(value);
                    }
                }
            }
            if (values.size() < 12)
            {
                continue;
            }

            const float median = percentileFromValues(values, 0.50f);
            const float cutoff = percentileFromValues(values, quantile);
            double topSum = 0.0;
            int topCount = 0;
            for (float value : values)
            {
                if (value >= cutoff)
                {
                    topSum += static_cast<double>(value);
                    topCount++;
                }
            }
            if (topCount == 0)
            {
                continue;
            }
            const float topMean = static_cast<float>(topSum / static_cast<double>(topCount));
            const float score = std::max(0.0f, topMean - median);
            scores.push_back({static_cast<float>(z) * zScale, score});
            bestScore = std::max(bestScore, score);
        }

        if (scores.empty() || bestScore <= 0.0f)
        {
            rejectedNoProfile++;
            continue;
        }

        const float scoreFloor = bestScore * minScoreFraction;
        const auto isStrictLocalMaximum = [&scores](size_t index) {
            return index > 0 &&
                   index + 1 < scores.size() &&
                   scores[index].score > scores[index - 1].score &&
                   scores[index].score > scores[index + 1].score;
        };
        const auto evaluatePeakPair = [&](size_t candidateIndex) {
            PeakPairEvidence evidence;
            evidence.evaluated = true;
            evidence.candidateZRaw = static_cast<int>(std::lround(
                scores[candidateIndex].zScaled / zScale));
            evidence.candidateScore = scores[candidateIndex].score;
            evidence.candidateLocalMaximum =
                isStrictLocalMaximum(candidateIndex);
            if (!evidence.candidateLocalMaximum)
            {
                return evidence;
            }

            std::optional<size_t> parentIndex;
            float bestParentOffset = std::numeric_limits<float>::max();
            for (size_t index = 1;
                 index + 1 < candidateIndex;
                 ++index)
            {
                if (!isStrictLocalMaximum(index))
                {
                    continue;
                }
                const int parentZRaw = static_cast<int>(std::lround(
                    scores[index].zScaled / zScale));
                const int separation = evidence.candidateZRaw - parentZRaw;
                if (separation < peakPairMinSliceSeparation)
                {
                    continue;
                }
                const float parentOffset = std::abs(
                    scores[index].zScaled - cell.centerScaled.z);
                if (parentOffset > peakPairParentMaxOffsetScaled + 1.0e-4f)
                {
                    continue;
                }
                if (!parentIndex ||
                    parentOffset < bestParentOffset - 1.0e-4f ||
                    (std::abs(parentOffset - bestParentOffset) <= 1.0e-4f &&
                     scores[index].score > scores[*parentIndex].score))
                {
                    parentIndex = index;
                    bestParentOffset = parentOffset;
                }
            }
            if (!parentIndex)
            {
                return evidence;
            }

            evidence.parentZRaw = static_cast<int>(std::lround(
                scores[*parentIndex].zScaled / zScale));
            evidence.separationSlices =
                evidence.candidateZRaw - evidence.parentZRaw;
            evidence.parentScore = scores[*parentIndex].score;
            float valleyScore = std::numeric_limits<float>::max();
            for (size_t index = *parentIndex + 1;
                 index < candidateIndex;
                 ++index)
            {
                valleyScore = std::min(valleyScore, scores[index].score);
            }
            if (!std::isfinite(valleyScore))
            {
                return evidence;
            }
            evidence.valleyScore = valleyScore;
            const float largerPeak = std::max(
                evidence.parentScore,
                evidence.candidateScore);
            const float smallerPeak = std::min(
                evidence.parentScore,
                evidence.candidateScore);
            if (largerPeak <= 1.0e-6f || smallerPeak <= 1.0e-6f)
            {
                return evidence;
            }
            evidence.peakBalance = smallerPeak / largerPeak;
            evidence.valleyProminence =
                (smallerPeak - valleyScore) / smallerPeak;
            evidence.passed =
                evidence.separationSlices >= peakPairMinSliceSeparation &&
                evidence.peakBalance >= peakPairMinPeakBalance &&
                evidence.valleyProminence >= peakPairMinValleyProminence;
            return evidence;
        };

        std::optional<size_t> bestUpperIndex;
        PeakPairEvidence bestPeakPairEvidence;
        for (size_t index = 0; index < scores.size(); ++index)
        {
            const SliceScore &score = scores[index];
            const float shift = score.zScaled - cell.centerScaled.z;
            if (shift < minShift || shift > maxShift || score.score < scoreFloor)
            {
                continue;
            }
            if (!bestUpperIndex ||
                score.score > scores[*bestUpperIndex].score ||
                (std::abs(score.score - scores[*bestUpperIndex].score) < 1e-3f &&
                 score.zScaled > scores[*bestUpperIndex].zScaled))
            {
                bestUpperIndex = index;
            }
        }
        if (!bestUpperIndex)
        {
            rejectedNoUpperPeak++;
            continue;
        }

        // Preserve the historical candidate-selection contract exactly: the
        // legacy best score chooses the upper slice first, then this opt-in
        // evidence gate may only accept or reject that one slice. It must not
        // search lower-ranked alternatives, because doing so silently expands
        // the detector's candidate population and invalidates held-out audits.
        if (peakPairEvidenceEnabled)
        {
            bestPeakPairEvidence = evaluatePeakPair(*bestUpperIndex);
            peakPairCandidatesEvaluated++;
            if (!bestPeakPairEvidence.passed)
            {
                rejectedPeakPairEvidence++;
                std::cout << "[CellLumen ZProfileRescue PeakPairReject]"
                          << " parent=(" << cell.centerScaled.x
                          << "," << cell.centerScaled.y
                          << "," << cell.centerScaled.z << ")"
                          << " candidate_local_max="
                          << bestPeakPairEvidence.candidateLocalMaximum
                          << " parent_z_raw="
                          << bestPeakPairEvidence.parentZRaw
                          << " candidate_z_raw="
                          << bestPeakPairEvidence.candidateZRaw
                          << " separation_slices="
                          << bestPeakPairEvidence.separationSlices
                          << " parent_score="
                          << bestPeakPairEvidence.parentScore
                          << " candidate_score="
                          << bestPeakPairEvidence.candidateScore
                          << " valley_score="
                          << bestPeakPairEvidence.valleyScore
                          << " peak_balance="
                          << bestPeakPairEvidence.peakBalance
                          << " valley_prominence="
                          << bestPeakPairEvidence.valleyProminence
                          << std::endl;
                continue;
            }
            peakPairCandidatesPassed++;
        }
        const SliceScore &bestUpper = scores[*bestUpperIndex];

        DetectedCell rescue = cell;
        rescue.centerScaled.z = bestUpper.zScaled;
        rescue.zForCsv = rescue.centerScaled.z / zScale;
        rescue.majorRadius *= radiusScale;
        rescue.bRadius *= radiusScale;
        rescue.minorRadius *= radiusScale;
        bool xyRefined = false;
        float xyRefineDistance = 0.0f;
        if (peakPairEvidenceEnabled &&
            bestPeakPairEvidence.passed &&
            config.cellLumen.finalZProfileRescuePeakPairRefineXyEnabled)
        {
            const int candidateZRaw = std::clamp(
                bestPeakPairEvidence.candidateZRaw,
                0,
                Z - 1);
            const int refineMinX = std::max(
                0,
                static_cast<int>(std::floor(
                    cell.centerScaled.x - peakPairRefineRadiusXY)));
            const int refineMaxX = std::min(
                X - 1,
                static_cast<int>(std::ceil(
                    cell.centerScaled.x + peakPairRefineRadiusXY)));
            const int refineMinY = std::max(
                0,
                static_cast<int>(std::floor(
                    cell.centerScaled.y - peakPairRefineRadiusXY)));
            const int refineMaxY = std::min(
                Y - 1,
                static_cast<int>(std::ceil(
                    cell.centerScaled.y + peakPairRefineRadiusXY)));
            std::vector<float> candidateValues;
            candidateValues.reserve(static_cast<size_t>(
                std::max(1, refineMaxY - refineMinY + 1) *
                std::max(1, refineMaxX - refineMinX + 1)));
            const cv::Mat &candidateSlice =
                volume[static_cast<size_t>(candidateZRaw)];
            for (int y = refineMinY; y <= refineMaxY; ++y)
            {
                const float dy = static_cast<float>(y) - cell.centerScaled.y;
                const float *row = candidateSlice.ptr<float>(y);
                for (int x = refineMinX; x <= refineMaxX; ++x)
                {
                    const float dx = static_cast<float>(x) - cell.centerScaled.x;
                    if (dx * dx + dy * dy <= peakPairRefineRadiusXYSq &&
                        std::isfinite(row[x]))
                    {
                        candidateValues.push_back(row[x]);
                    }
                }
            }
            if (candidateValues.size() >= 12)
            {
                const float candidateCutoff = percentileFromValues(
                    candidateValues,
                    quantile);
                double totalWeight = 0.0;
                double sx = 0.0;
                double sy = 0.0;
                for (int y = refineMinY; y <= refineMaxY; ++y)
                {
                    const float dy = static_cast<float>(y) - cell.centerScaled.y;
                    const float *row = candidateSlice.ptr<float>(y);
                    for (int x = refineMinX; x <= refineMaxX; ++x)
                    {
                        const float dx = static_cast<float>(x) - cell.centerScaled.x;
                        const float value = row[x];
                        if (dx * dx + dy * dy > peakPairRefineRadiusXYSq ||
                            !std::isfinite(value) ||
                            value <= candidateCutoff)
                        {
                            continue;
                        }
                        const double weight = static_cast<double>(
                            value - candidateCutoff);
                        totalWeight += weight;
                        sx += weight * static_cast<double>(x);
                        sy += weight * static_cast<double>(y);
                    }
                }
                if (totalWeight > 0.0)
                {
                    float refinedX = static_cast<float>(sx / totalWeight);
                    float refinedY = static_cast<float>(sy / totalWeight);
                    float dx = refinedX - cell.centerScaled.x;
                    float dy = refinedY - cell.centerScaled.y;
                    const float distance = std::sqrt(dx * dx + dy * dy);
                    if (distance > peakPairRefineRadiusXY &&
                        distance > 1.0e-6f)
                    {
                        const float scale = peakPairRefineRadiusXY / distance;
                        dx *= scale;
                        dy *= scale;
                        refinedX = cell.centerScaled.x + dx;
                        refinedY = cell.centerScaled.y + dy;
                    }
                    rescue.centerScaled.x = refinedX;
                    rescue.centerScaled.y = refinedY;
                    xyRefineDistance = std::sqrt(dx * dx + dy * dy);
                    xyRefined = xyRefineDistance > 1.0e-4f;
                }
            }
        }
        annotateSignalStats(volume, rescue);

        bool tooClose = false;
        for (const DetectedCell &existing : cells)
        {
            if (squaredDistance(rescue.centerScaled, existing.centerScaled) < minExistingDistanceSq)
            {
                tooClose = true;
                break;
            }
        }
        if (tooClose)
        {
            rejectedExistingDistance++;
            continue;
        }

        const float shift = rescue.centerScaled.z - cell.centerScaled.z;
        // The original rescue priority rewarded larger z shifts, which could
        // spend the tiny add-back budget on far jumps before a nearer true
        // z-separated peak. Keep the old behavior by default; tuning YAMLs can
        // lower or invert this weight when the local z density evidence should
        // dominate over shift length.
        const float priority = bestUpper.score +
                               config.cellLumen.finalZProfileRescueShiftPriorityWeight * shift;
        RescueOption option;
        option.cell = rescue;
        option.priority = priority;
        option.parentCenter = cell.centerScaled;
        option.shift = shift;
        option.score = bestUpper.score;
        option.peakPair = bestPeakPairEvidence;
        option.xyRefined = xyRefined;
        option.xyRefineDistance = xyRefineDistance;
        options.push_back(option);
        if (xyRefined)
        {
            peakPairXyRefinedOptions++;
        }
    }

    std::sort(options.begin(), options.end(), [](const RescueOption &lhs,
                                                 const RescueOption &rhs) {
        const std::int64_t lhsPriority = stableFloatRank(lhs.priority);
        const std::int64_t rhsPriority = stableFloatRank(rhs.priority);
        if (lhsPriority != rhsPriority)
        {
            return lhsPriority > rhsPriority;
        }
        const std::int64_t lhsScore = stableFloatRank(lhs.score);
        const std::int64_t rhsScore = stableFloatRank(rhs.score);
        if (lhsScore != rhsScore)
        {
            return lhsScore > rhsScore;
        }
        const std::int64_t lhsShift = stableFloatRank(lhs.shift);
        const std::int64_t rhsShift = stableFloatRank(rhs.shift);
        if (lhsShift != rhsShift)
        {
            return lhsShift < rhsShift;
        }
        if (!centerYxzLess(lhs.parentCenter, rhs.parentCenter) &&
            !centerYxzLess(rhs.parentCenter, lhs.parentCenter))
        {
            return centerYxzLess(lhs.cell.centerScaled, rhs.cell.centerScaled);
        }
        return centerYxzLess(lhs.parentCenter, rhs.parentCenter);
    });

    bool evidenceBoost = false;
    int evidenceBoostQualified = 0;
    float evidenceBoostThreshold = 0.0f;
    const int evidenceBoostMaxAdded =
        std::max(0, config.cellLumen.finalZProfileRescueEvidenceBoostMaxAdded);
    const float evidenceBoostMinPriorityRatio =
        clampf(config.cellLumen.finalZProfileRescueEvidenceBoostMinPriorityRatio, 0.0f, 1.0f);
    if (config.cellLumen.finalZProfileRescueEvidenceBoostEnabled &&
        evidenceBoostMaxAdded > maxAdded &&
        static_cast<int>(options.size()) > maxAdded &&
        !options.empty())
    {
        const float topPriority = options.front().priority;
        if (std::isfinite(topPriority) && topPriority > 0.0f)
        {
            evidenceBoostThreshold = topPriority * evidenceBoostMinPriorityRatio;
            const int optionLimit =
                std::min<int>(evidenceBoostMaxAdded, static_cast<int>(options.size()));
            for (int i = 0; i < optionLimit; ++i)
            {
                if (options[static_cast<size_t>(i)].priority >= evidenceBoostThreshold)
                {
                    evidenceBoostQualified = i + 1;
                }
            }
            if (evidenceBoostQualified > maxAdded)
            {
                maxAdded = evidenceBoostQualified;
                evidenceBoost = true;
            }
        }
    }

    // Keep this diagnostic attached to the rescue stage rather than a separate
    // ad hoc script. The whole purpose of this default-off rescue is to recover
    // z-separated doublets without GT, so the runtime log must show which image
    // evidence won the small candidate budget.
    const int debugCount = std::min<int>(static_cast<int>(options.size()), 12);
    for (int i = 0; i < debugCount; ++i)
    {
        const RescueOption &option = options[static_cast<size_t>(i)];
        std::cout << "[CellLumen ZProfileRescue Option]"
                  << " rank=" << (i + 1)
                  << " parent=(" << option.parentCenter.x
                  << "," << option.parentCenter.y
                  << "," << option.parentCenter.z << ")"
                  << " rescue=(" << option.cell.centerScaled.x
                  << "," << option.cell.centerScaled.y
                  << "," << option.cell.centerScaled.z << ")"
                  << " shift=" << option.shift
                  << " score=" << option.score
                  << " priority=" << option.priority;
        if (peakPairEvidenceEnabled)
        {
            std::cout << " peak_pair_pass=" << option.peakPair.passed
                      << " candidate_local_max="
                      << option.peakPair.candidateLocalMaximum
                      << " parent_z_raw=" << option.peakPair.parentZRaw
                      << " candidate_z_raw=" << option.peakPair.candidateZRaw
                      << " separation_slices="
                      << option.peakPair.separationSlices
                      << " parent_score=" << option.peakPair.parentScore
                      << " candidate_score="
                      << option.peakPair.candidateScore
                      << " valley_score=" << option.peakPair.valleyScore
                      << " peak_balance=" << option.peakPair.peakBalance
                      << " valley_prominence="
                      << option.peakPair.valleyProminence
                      << " xy_refined=" << option.xyRefined
                      << " xy_refine_distance="
                      << option.xyRefineDistance;
        }
        std::cout << std::endl;
    }

    std::vector<DetectedCell> output = cells;
    int added = 0;
    int reanchoredParents = 0;
    int addedParentCopies = 0;
    for (const RescueOption &option : options)
    {
        if (added >= maxAdded)
        {
            break;
        }
        bool parentCopyAdded = false;
        if (config.cellLumen.finalZProfileRescuePeakPairAddParentCopyEnabled &&
            option.peakPair.passed &&
            option.peakPair.parentZRaw >= 0)
        {
            for (const DetectedCell &existing : cells)
            {
                if (squaredDistance(existing.centerScaled, option.parentCenter) <= 1.0e-4f)
                {
                    DetectedCell parentCopy = existing;
                    parentCopy.centerScaled.z =
                        static_cast<float>(option.peakPair.parentZRaw) * zScale;
                    parentCopy.zForCsv =
                        static_cast<float>(option.peakPair.parentZRaw);
                    parentCopy.majorRadius *= radiusScale;
                    parentCopy.bRadius *= radiusScale;
                    parentCopy.minorRadius *= radiusScale;
                    annotateSignalStats(volume, parentCopy);
                    output.push_back(parentCopy);
                    parentCopyAdded = true;
                    addedParentCopies++;
                    break;
                }
            }
        }
        else if (config.cellLumen.finalZProfileRescuePeakPairReanchorParentEnabled &&
            option.peakPair.passed &&
            option.peakPair.parentZRaw >= 0)
        {
            for (DetectedCell &existing : output)
            {
                if (squaredDistance(existing.centerScaled, option.parentCenter) <= 1.0e-4f)
                {
                    existing.centerScaled.z =
                        static_cast<float>(option.peakPair.parentZRaw) * zScale;
                    existing.zForCsv = existing.centerScaled.z / zScale;
                    reanchoredParents++;
                    break;
                }
            }
        }
        if (!parentCopyAdded)
        {
            output.push_back(option.cell);
        }
        added++;
    }

    if (added > 0)
    {
        std::sort(output.begin(), output.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < output.size(); ++i)
        {
            output[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            output[i].zForCsv = output[i].centerScaled.z / zScale;
        }
    }

    std::cout << "[CellLumen ZProfileRescue]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << output.size()
              << " considered=" << considered
              << " options=" << options.size()
              << " added=" << added
              << " reanchored_parents=" << reanchoredParents
              << " added_parent_copies=" << addedParentCopies
              << " base_max_added=" << baseMaxAdded
              << " max_added=" << maxAdded
              << " evidence_boost=" << evidenceBoost
              << " evidence_boost_max_added=" << evidenceBoostMaxAdded
              << " evidence_boost_min_priority_ratio=" << evidenceBoostMinPriorityRatio
              << " evidence_boost_threshold=" << evidenceBoostThreshold
              << " evidence_boost_qualified=" << evidenceBoostQualified
              << " min_shift=" << minShift
              << " max_shift=" << maxShift
              << " min_score_fraction=" << minScoreFraction
              << " rejected_no_profile=" << rejectedNoProfile
              << " rejected_no_upper_peak=" << rejectedNoUpperPeak
              << " rejected_existing_distance=" << rejectedExistingDistance;
    if (peakPairEvidenceEnabled)
    {
        std::cout << " peak_pair_evidence=1"
                  << " peak_pair_min_slice_separation="
                  << peakPairMinSliceSeparation
                  << " peak_pair_parent_max_offset_slices="
                  << config.cellLumen
                         .finalZProfileRescuePeakPairParentMaxOffsetSlices
                  << " peak_pair_min_balance=" << peakPairMinPeakBalance
                  << " peak_pair_min_valley_prominence="
                  << peakPairMinValleyProminence
                  << " peak_pair_candidates_evaluated="
                  << peakPairCandidatesEvaluated
                  << " peak_pair_candidates_passed="
                  << peakPairCandidatesPassed
                  << " rejected_peak_pair_evidence="
                  << rejectedPeakPairEvidence
                  << " peak_pair_xy_refine="
                  << config.cellLumen
                         .finalZProfileRescuePeakPairRefineXyEnabled
                  << " peak_pair_xy_refine_radius="
                  << peakPairRefineRadiusXY
                  << " peak_pair_xy_refine_uses_signal_tail_radius="
                  << config.cellLumen
                         .finalZProfileRescuePeakPairRefineXyUseSignalTailRadius
                  << " peak_pair_xy_refined_options="
                  << peakPairXyRefinedOptions;
    }
    std::cout << std::endl;

    return output;
}

std::vector<CellLumen::DetectedCell> CellLumen::rescueBrightPairMidpoints(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (!config.cellLumen.finalBrightPairMidpointRescueEnabled ||
        volume.empty() ||
        cells.size() < 2)
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalBrightPairMidpointRescueMinCells > 0 &&
         cellCount < config.cellLumen.finalBrightPairMidpointRescueMinCells) ||
        (config.cellLumen.finalBrightPairMidpointRescueMaxCells > 0 &&
         cellCount > config.cellLumen.finalBrightPairMidpointRescueMaxCells))
    {
        std::cout << "[CellLumen BrightPairMidpointRescue]"
                  << " enabled=1"
                  << " skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells=" << config.cellLumen.finalBrightPairMidpointRescueMinCells
                  << " max_cells=" << config.cellLumen.finalBrightPairMidpointRescueMaxCells
                  << std::endl;
        return cells;
    }

    struct MidpointCandidate
    {
        DetectedCell cell;
        float pairDistance = 0.0f;
        float signal = 0.0f;
        float nearestExistingDistance = 0.0f;
        size_t lhs = 0;
        size_t rhs = 0;
    };

    const float minDistance =
        std::max(0.0f, config.cellLumen.finalBrightPairMidpointRescueMinDistance);
    const float maxDistance =
        std::max(minDistance, config.cellLumen.finalBrightPairMidpointRescueMaxDistance);
    const float minSignal =
        std::max(0.0f, config.cellLumen.finalBrightPairMidpointRescueMinTop10MinusShell);
    const float radiusScale =
        clampf(config.cellLumen.finalBrightPairMidpointRescueRadiusScale, 0.25f, 1.25f);
    const float minExistingDistance =
        config.cellLumen.finalBrightPairMidpointRescueMinExistingDistance;
    const float minExistingDistanceSq = minExistingDistance * minExistingDistance;
    const bool requireExistingDistance = minExistingDistance > 0.0f;
    const bool sortByExistingDistance =
        config.cellLumen.finalBrightPairMidpointRescueSortByExistingDistance;

    std::vector<MidpointCandidate> candidates;
    int rejectedNearExisting = 0;
    for (size_t i = 0; i < cells.size(); ++i)
    {
        for (size_t j = i + 1; j < cells.size(); ++j)
        {
            const float distance = std::sqrt(squaredDistance(cells[i].centerScaled,
                                                             cells[j].centerScaled));
            if (distance < minDistance || distance > maxDistance)
            {
                continue;
            }

            DetectedCell midpoint = cells[i].top10MinusShell >= cells[j].top10MinusShell
                ? cells[i]
                : cells[j];
            midpoint.centerScaled.x = 0.5f * (cells[i].centerScaled.x + cells[j].centerScaled.x);
            midpoint.centerScaled.y = 0.5f * (cells[i].centerScaled.y + cells[j].centerScaled.y);
            midpoint.centerScaled.z = 0.5f * (cells[i].centerScaled.z + cells[j].centerScaled.z);
            midpoint.zForCsv = midpoint.centerScaled.z / effectiveZScaling();
            midpoint.majorRadius =
                0.5f * (cells[i].majorRadius + cells[j].majorRadius) * radiusScale;
            midpoint.bRadius =
                0.5f * (cells[i].bRadius + cells[j].bRadius) * radiusScale;
            midpoint.minorRadius =
                0.5f * (cells[i].minorRadius + cells[j].minorRadius) * radiusScale;
            midpoint.voxelCount =
                std::max(1, (cells[i].voxelCount + cells[j].voxelCount) / 2);
            annotateSignalStats(volume, midpoint);
            if (midpoint.top10MinusShell < minSignal)
            {
                continue;
            }
            float nearestExistingDistanceSq = std::numeric_limits<float>::max();
            for (const DetectedCell &existing : cells)
            {
                nearestExistingDistanceSq =
                    std::min(nearestExistingDistanceSq,
                             squaredDistance(midpoint.centerScaled,
                                             existing.centerScaled));
            }
            if (requireExistingDistance &&
                nearestExistingDistanceSq < minExistingDistanceSq)
            {
                rejectedNearExisting++;
                continue;
            }
            candidates.push_back({
                midpoint,
                distance,
                midpoint.top10MinusShell,
                std::sqrt(nearestExistingDistanceSq),
                i,
                j
            });
        }
    }

    std::sort(candidates.begin(), candidates.end(), [&](const MidpointCandidate &lhs,
                                                        const MidpointCandidate &rhs) {
        if (sortByExistingDistance &&
            std::abs(lhs.nearestExistingDistance - rhs.nearestExistingDistance) > 1e-3f)
        {
            return lhs.nearestExistingDistance > rhs.nearestExistingDistance;
        }
        if (std::abs(lhs.signal - rhs.signal) > 1e-3f)
        {
            return lhs.signal > rhs.signal;
        }
        return lhs.pairDistance < rhs.pairDistance;
    });

    std::vector<DetectedCell> rescued = cells;
    const int maxAdded = std::max(0, config.cellLumen.finalBrightPairMidpointRescueMaxAdded);
    const float minAddedDistance =
        std::max(0.0f, config.cellLumen.finalBrightPairMidpointRescueMinAddedDistance);
    const float minAddedDistanceSq = minAddedDistance * minAddedDistance;
    int added = 0;
    int rejectedNearAdded = 0;
    for (const MidpointCandidate &candidate : candidates)
    {
        if (added >= maxAdded)
        {
            break;
        }
        bool nearAdded = false;
        for (size_t k = cells.size(); k < rescued.size(); ++k)
        {
            if (squaredDistance(candidate.cell.centerScaled,
                                rescued[k].centerScaled) <= minAddedDistanceSq)
            {
                nearAdded = true;
                break;
            }
        }
        if (nearAdded)
        {
            rejectedNearAdded++;
            continue;
        }
        rescued.push_back(candidate.cell);
        added++;
    }

    if (added > 0)
    {
        std::sort(rescued.begin(), rescued.end(), [](const DetectedCell &lhs,
                                                     const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < rescued.size(); ++i)
        {
            rescued[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            rescued[i].zForCsv = rescued[i].centerScaled.z / effectiveZScaling();
        }
    }

    std::cout << "[CellLumen BrightPairMidpointRescue]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << rescued.size()
              << " candidates=" << candidates.size()
              << " added=" << added
              << " max_added=" << maxAdded
              << " min_distance=" << minDistance
              << " max_distance=" << maxDistance
              << " min_signal=" << minSignal
              << " min_existing_distance=" << minExistingDistance
              << " sort_by_existing_distance=" << sortByExistingDistance
              << " rejected_near_existing=" << rejectedNearExisting
              << " rejected_near_added=" << rejectedNearAdded
              << std::endl;

    return rescued;
}

std::vector<CellLumen::DetectedCell> CellLumen::addClusterCentroidRecallCandidates(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (!config.cellLumen.finalClusterCentroidRecallRescueEnabled ||
        volume.empty() ||
        cells.size() < 2)
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalClusterCentroidRecallRescueMinCells > 0 &&
         cellCount < config.cellLumen.finalClusterCentroidRecallRescueMinCells) ||
        (config.cellLumen.finalClusterCentroidRecallRescueMaxCells > 0 &&
         cellCount > config.cellLumen.finalClusterCentroidRecallRescueMaxCells))
    {
        std::cout << "[CellLumen ClusterCentroidRecallRescue]"
                  << " enabled=1"
                  << " skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells=" << config.cellLumen.finalClusterCentroidRecallRescueMinCells
                  << " max_cells=" << config.cellLumen.finalClusterCentroidRecallRescueMaxCells
                  << std::endl;
        return cells;
    }

    std::vector<DetectedCell> annotated = cells;
    for (DetectedCell &cell : annotated)
    {
        annotateSignalStats(volume, cell);
    }

    const float clusterDistance =
        std::max(1.0f, config.cellLumen.finalClusterCentroidRecallRescueClusterDistance);
    const float clusterDistanceSq = clusterDistance * clusterDistance;
    const int minClusterSize =
        std::max(2, config.cellLumen.finalClusterCentroidRecallRescueMinClusterSize);
    const int maxAdded =
        std::max(0, config.cellLumen.finalClusterCentroidRecallRescueMaxAdded);
    const float minAddedDistance =
        std::max(0.0f, config.cellLumen.finalClusterCentroidRecallRescueMinAddedDistance);
    const float minAddedDistanceSq = minAddedDistance * minAddedDistance;
    const float minSignal =
        config.cellLumen.finalClusterCentroidRecallRescueMinTop10MinusShell;
    const float radiusScale =
        clampf(config.cellLumen.finalClusterCentroidRecallRescueRadiusScale, 0.25f, 1.25f);

    std::vector<int> parent(annotated.size());
    for (size_t i = 0; i < parent.size(); ++i)
    {
        parent[i] = static_cast<int>(i);
    }
    for (size_t i = 0; i < annotated.size(); ++i)
    {
        for (size_t j = i + 1; j < annotated.size(); ++j)
        {
            if (squaredDistance(annotated[i].centerScaled,
                                annotated[j].centerScaled) <= clusterDistanceSq)
            {
                unionRoots(parent, static_cast<int>(i), static_cast<int>(j));
            }
        }
    }

    std::map<int, std::vector<int>> groups;
    for (size_t i = 0; i < annotated.size(); ++i)
    {
        groups[findRoot(parent, static_cast<int>(i))].push_back(static_cast<int>(i));
    }

    struct RecallCandidate
    {
        DetectedCell cell;
        int members = 0;
        float score = 0.0f;
    };

    std::vector<RecallCandidate> candidates;
    int rejectedSmallCluster = 0;
    int rejectedWeakSignal = 0;
    for (const auto &[root, members] : groups)
    {
        (void)root;
        if (static_cast<int>(members.size()) < minClusterSize)
        {
            rejectedSmallCluster++;
            continue;
        }

        const DetectedCell *templateCell = &annotated[static_cast<size_t>(members.front())];
        for (int index : members)
        {
            const DetectedCell &cell = annotated[static_cast<size_t>(index)];
            if (cell.top10MinusShell > templateCell->top10MinusShell ||
                (std::abs(cell.top10MinusShell - templateCell->top10MinusShell) < 1e-3f &&
                 cell.voxelCount > templateCell->voxelCount))
            {
                templateCell = &cell;
            }
        }

        DetectedCell centroid = *templateCell;
        double totalWeight = 0.0;
        double weightedX = 0.0;
        double weightedY = 0.0;
        double weightedZ = 0.0;
        double weightedMean = 0.0;
        double totalVoxels = 0.0;
        int x0 = std::numeric_limits<int>::max();
        int y0 = std::numeric_limits<int>::max();
        int z0 = std::numeric_limits<int>::max();
        int x1 = std::numeric_limits<int>::min();
        int y1 = std::numeric_limits<int>::min();
        int z1 = std::numeric_limits<int>::min();
        float maxMajor = 0.0f;
        float maxB = 0.0f;
        float maxMinor = 0.0f;
        float maxSignal = -std::numeric_limits<float>::max();
        for (int index : members)
        {
            const DetectedCell &cell = annotated[static_cast<size_t>(index)];
            const double signalWeight =
                static_cast<double>(std::max(1.0f, cell.top10MinusShell));
            const double voxelWeight =
                static_cast<double>(std::max(1, cell.voxelCount));
            const double weight = signalWeight * std::sqrt(voxelWeight);
            totalWeight += weight;
            weightedX += weight * static_cast<double>(cell.centerScaled.x);
            weightedY += weight * static_cast<double>(cell.centerScaled.y);
            weightedZ += weight * static_cast<double>(cell.centerScaled.z);
            weightedMean += weight * static_cast<double>(cell.meanIntensity);
            totalVoxels += voxelWeight;
            x0 = std::min(x0, cell.component.x0);
            y0 = std::min(y0, cell.component.y0);
            z0 = std::min(z0, cell.component.z0);
            x1 = std::max(x1, cell.component.x1);
            y1 = std::max(y1, cell.component.y1);
            z1 = std::max(z1, cell.component.z1);
            maxMajor = std::max(maxMajor, cell.majorRadius);
            maxB = std::max(maxB, cell.bRadius);
            maxMinor = std::max(maxMinor, cell.minorRadius);
            maxSignal = std::max(maxSignal, cell.top10MinusShell);
        }
        if (totalWeight <= 0.0)
        {
            rejectedWeakSignal++;
            continue;
        }

        centroid.centerScaled.x = static_cast<float>(weightedX / totalWeight);
        centroid.centerScaled.y = static_cast<float>(weightedY / totalWeight);
        centroid.centerScaled.z = static_cast<float>(weightedZ / totalWeight);
        centroid.zForCsv = centroid.centerScaled.z / effectiveZScaling();
        centroid.majorRadius = std::max(1.0f, maxMajor * radiusScale);
        centroid.bRadius = std::max(1.0f, maxB * radiusScale);
        centroid.minorRadius = std::max(1.0f, maxMinor * radiusScale);
        centroid.voxelCount = std::max(1, static_cast<int>(std::lround(totalVoxels /
                                                                       static_cast<double>(members.size()))));
        centroid.meanIntensity = static_cast<float>(weightedMean / totalWeight);
        centroid.component.x0 = x0;
        centroid.component.y0 = y0;
        centroid.component.z0 = z0;
        centroid.component.x1 = x1;
        centroid.component.y1 = y1;
        centroid.component.z1 = z1;
        centroid.component.vox = centroid.voxelCount;
        centroid.component.sumW = static_cast<double>(centroid.voxelCount);
        centroid.component.sx = static_cast<double>(centroid.centerScaled.x) * centroid.component.sumW;
        centroid.component.sy = static_cast<double>(centroid.centerScaled.y) * centroid.component.sumW;
        centroid.component.sz = static_cast<double>(centroid.zForCsv) * centroid.component.sumW;
        centroid.component.sumI = static_cast<double>(centroid.meanIntensity) * centroid.component.sumW;
        annotateSignalStats(volume, centroid);

        if (minSignal >= 0.0f && centroid.top10MinusShell < minSignal)
        {
            rejectedWeakSignal++;
            continue;
        }

        const float score = centroid.top10MinusShell +
                            25.0f * static_cast<float>(members.size()) +
                            0.002f * maxSignal;
        candidates.push_back({centroid, static_cast<int>(members.size()), score});
    }

    std::sort(candidates.begin(),
              candidates.end(),
              [](const RecallCandidate &lhs, const RecallCandidate &rhs) {
                  if (std::abs(lhs.score - rhs.score) > 1e-3f)
                  {
                      return lhs.score > rhs.score;
                  }
                  return lhs.members > rhs.members;
              });

    std::vector<DetectedCell> rescued = annotated;
    int added = 0;
    int rejectedNearExisting = 0;
    for (const RecallCandidate &candidate : candidates)
    {
        if (added >= maxAdded)
        {
            break;
        }
        bool nearExisting = false;
        if (minAddedDistance > 0.0f)
        {
            for (const DetectedCell &existing : rescued)
            {
                if (squaredDistance(candidate.cell.centerScaled,
                                    existing.centerScaled) <= minAddedDistanceSq)
                {
                    nearExisting = true;
                    break;
                }
            }
        }
        if (nearExisting)
        {
            rejectedNearExisting++;
            continue;
        }
        rescued.push_back(candidate.cell);
        added++;
    }

    if (added > 0)
    {
        std::sort(rescued.begin(), rescued.end(), [](const DetectedCell &lhs,
                                                     const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < rescued.size(); ++i)
        {
            rescued[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            rescued[i].zForCsv = rescued[i].centerScaled.z / effectiveZScaling();
        }
    }

    std::cout << "[CellLumen ClusterCentroidRecallRescue]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << rescued.size()
              << " groups=" << groups.size()
              << " candidates=" << candidates.size()
              << " added=" << added
              << " max_added=" << maxAdded
              << " cluster_distance=" << clusterDistance
              << " min_cluster_size=" << minClusterSize
              << " min_added_distance=" << minAddedDistance
              << " min_signal=" << minSignal
              << " rejected_small_cluster=" << rejectedSmallCluster
              << " rejected_weak_signal=" << rejectedWeakSignal
              << " rejected_near_existing=" << rejectedNearExisting
              << std::endl;

    return rescued;
}

float CellLumen::computeInitialPriorClusterLinkDistance(float fallbackDistance) const
{
    if (!config.cellLumen.initialPriorClusterCollapseEnabled ||
        config.cellLumen.initialPriorCsvPath.empty())
    {
        return fallbackDistance;
    }

    // The initial CSV is a valid runtime prior for Cell Universe. Here we use
    // it only to estimate the embryo's early cell spacing scale, then collapse
    // nearby CellLumen fragments that are much closer than that scale. This
    // avoids hard-coded frame numbers and does not use any current-frame GT.
    try
    {
        const float radiusScale = config.cell ? config.cell->initialRadiusScale : 1.0f;
        const std::vector<InitialCellRecord> records = CsvHandler::loadInitialCells(
            config.cellLumen.initialPriorCsvPath,
            "",
            effectiveZScaling(),
            radiusScale,
            config.simulation.initial_z_space);

        std::vector<cv::Point3f> centers;
        centers.reserve(records.size());
        for (const InitialCellRecord &record : records)
        {
            if (record.isTrash)
            {
                continue;
            }
            centers.emplace_back(record.x, record.y, record.z);
        }

        if (centers.size() < 2)
        {
            std::cout << "[CellLumen InitialPriorClusterScale]"
                      << " enabled=1 skipped=too_few_initial_cells"
                      << " path=" << config.cellLumen.initialPriorCsvPath
                      << " cells=" << centers.size()
                      << " fallback_link_distance=" << fallbackDistance
                      << std::endl;
            return fallbackDistance;
        }

        std::vector<float> nearestDistances;
        nearestDistances.reserve(centers.size());
        for (size_t i = 0; i < centers.size(); ++i)
        {
            float nearest = std::numeric_limits<float>::max();
            for (size_t j = 0; j < centers.size(); ++j)
            {
                if (i == j)
                {
                    continue;
                }
                nearest = std::min(nearest, std::sqrt(squaredDistance(centers[i], centers[j])));
            }
            if (std::isfinite(nearest))
            {
                nearestDistances.push_back(nearest);
            }
        }

        if (nearestDistances.empty())
        {
            return fallbackDistance;
        }

        std::sort(nearestDistances.begin(), nearestDistances.end());
        const float medianNearest =
            nearestDistances[nearestDistances.size() / 2];
        const float scaledLink =
            medianNearest * config.cellLumen.initialPriorClusterCollapseLinkScale;
        const float minLink =
            std::max(1.0f, config.cellLumen.initialPriorClusterCollapseMinLinkDistance);
        const float maxLink =
            std::max(minLink, config.cellLumen.initialPriorClusterCollapseMaxLinkDistance);
        const float linkDistance = clampf(scaledLink, minLink, maxLink);

        std::cout << "[CellLumen InitialPriorClusterScale]"
                  << " enabled=1"
                  << " initial_cells=" << centers.size()
                  << " median_initial_nn=" << medianNearest
                  << " link_scale=" << config.cellLumen.initialPriorClusterCollapseLinkScale
                  << " link_distance=" << linkDistance
                  << " min_link=" << minLink
                  << " max_link=" << maxLink
                  << " path=" << config.cellLumen.initialPriorCsvPath
                  << std::endl;

        return linkDistance;
    }
    catch (const std::exception &e)
    {
        std::cout << "[CellLumen InitialPriorClusterScale]"
                  << " enabled=1 skipped=parse_error"
                  << " path=" << config.cellLumen.initialPriorCsvPath
                  << " error=\"" << e.what() << "\""
                  << " fallback_link_distance=" << fallbackDistance
                  << std::endl;
        return fallbackDistance;
    }
}

float CellLumen::computeImageAdaptiveClusterDistance(
    const std::vector<DetectedCell> &cells,
    float fallbackDistance,
    float configuredMinDistance,
    float configuredMaxDistance,
    float radiusScale,
    float nearestNeighborScale,
    const char *mode) const
{
    if (cells.size() < 2)
    {
        return fallbackDistance;
    }

    // The current image-derived candidates supply both pieces of scale
    // evidence. Equivalent ellipsoid radius describes candidate size, while
    // nearest-neighbor distance describes candidate spacing. No frame number,
    // expected cell count, or annotation enters this calculation.
    std::vector<float> equivalentRadii;
    equivalentRadii.reserve(cells.size());
    for (const DetectedCell &cell : cells)
    {
        if (std::isfinite(cell.majorRadius) && cell.majorRadius > 0.0f &&
            std::isfinite(cell.bRadius) && cell.bRadius > 0.0f &&
            std::isfinite(cell.minorRadius) && cell.minorRadius > 0.0f)
        {
            equivalentRadii.push_back(std::cbrt(
                cell.majorRadius * cell.bRadius * cell.minorRadius));
        }
    }

    std::vector<float> nearestDistances;
    nearestDistances.reserve(cells.size());
    for (size_t i = 0; i < cells.size(); ++i)
    {
        float nearest = std::numeric_limits<float>::max();
        for (size_t j = 0; j < cells.size(); ++j)
        {
            if (i == j)
            {
                continue;
            }
            nearest = std::min(
                nearest,
                std::sqrt(squaredDistance(
                    cells[i].centerScaled, cells[j].centerScaled)));
        }
        if (std::isfinite(nearest))
        {
            nearestDistances.push_back(nearest);
        }
    }

    float medianEquivalentRadius = -1.0f;
    if (!equivalentRadii.empty())
    {
        medianEquivalentRadius = percentileFromValues(equivalentRadii, 0.50f);
    }

    // A nearest-neighbor list measured directly from detector candidates is
    // often contaminated by duplicate basins belonging to one cell. Distances
    // no larger than 1.15 equivalent radii are therefore excluded from the
    // spacing estimate when radius evidence is available. This threshold is
    // intentionally used only for estimating frame scale; it does not itself
    // merge or delete any candidate.
    const float duplicateSpacingCutoff = medianEquivalentRadius > 0.0f
        ? 1.15f * medianEquivalentRadius
        : -1.0f;
    std::vector<float> nonDuplicateNearestDistances;
    nonDuplicateNearestDistances.reserve(nearestDistances.size());
    if (duplicateSpacingCutoff > 0.0f)
    {
        for (float distance : nearestDistances)
        {
            if (distance > duplicateSpacingCutoff)
            {
                nonDuplicateNearestDistances.push_back(distance);
            }
        }
    }

    const float rawMedianNearestDistance = nearestDistances.empty()
        ? -1.0f
        : percentileFromValues(nearestDistances, 0.50f);
    float robustSpacing = -1.0f;
    std::string spacingSource = "unavailable";
    if (!nearestDistances.empty())
    {
        // Require a modest fraction of the frame to survive duplicate
        // filtering before trusting its median. If too few samples survive,
        // the upper quartile of all nearest-neighbor distances is a stable
        // fallback that is less dominated by duplicate basins than the raw
        // median. Small frames automatically reduce the required count.
        const size_t minimumReliableFilteredCount = std::min(
            nearestDistances.size(),
            std::max<size_t>(
                3,
                (nearestDistances.size() + static_cast<size_t>(3)) /
                    static_cast<size_t>(4)));
        if (duplicateSpacingCutoff > 0.0f &&
            nonDuplicateNearestDistances.size() >= minimumReliableFilteredCount)
        {
            robustSpacing = percentileFromValues(
                nonDuplicateNearestDistances, 0.50f);
            spacingSource = "filtered_median";
        }
        else
        {
            robustSpacing = percentileFromValues(nearestDistances, 0.75f);
            spacingSource = duplicateSpacingCutoff > 0.0f
                ? "all_q75_filtered_too_small"
                : "all_q75_no_radius";
        }
    }

    std::vector<float> distanceEstimates;
    if (medianEquivalentRadius > 0.0f)
    {
        distanceEstimates.push_back(
            medianEquivalentRadius *
            std::max(0.0f, radiusScale));
    }
    if (robustSpacing > 0.0f)
    {
        distanceEstimates.push_back(
            robustSpacing *
            std::max(
                0.0f,
                nearestNeighborScale));
    }
    if (distanceEstimates.empty())
    {
        return fallbackDistance;
    }

    // D = min(R * size scale, S * spacing scale). The smaller estimate is
    // deliberately conservative: a final collapse is allowed only at a
    // distance supported by both candidate size and non-duplicate spacing
    // when both measurements exist. YAML still owns the hard safety limits.
    const float estimatedDistance = *std::min_element(
        distanceEstimates.begin(), distanceEstimates.end());
    const float minDistance =
        std::max(1.0f, configuredMinDistance);
    const float maxDistance = std::max(
        minDistance, configuredMaxDistance);
    const float adaptiveDistance =
        clampf(estimatedDistance, minDistance, maxDistance);

    std::cout << "[CellLumen AdaptiveClusterDistance]"
              << " enabled=1"
              << " mode=" << (mode == nullptr ? "unspecified" : mode)
              << " candidates=" << cells.size()
              << " median_equivalent_radius=" << medianEquivalentRadius
              << " duplicate_spacing_cutoff=" << duplicateSpacingCutoff
              << " raw_median_nearest_distance=" << rawMedianNearestDistance
              << " filtered_spacing_samples="
              << nonDuplicateNearestDistances.size()
              << " total_spacing_samples=" << nearestDistances.size()
              << " robust_spacing=" << robustSpacing
              << " spacing_source=" << spacingSource
              << " radius_scale=" << radiusScale
              << " nearest_neighbor_scale=" << nearestNeighborScale
              << " estimated_distance=" << estimatedDistance
              << " min_distance=" << minDistance
              << " max_distance=" << maxDistance
              << " link_distance=" << adaptiveDistance
              << std::endl;
    return adaptiveDistance;
}

float CellLumen::computeAdaptiveFinalClusterDistance(
    const std::vector<DetectedCell> &cells,
    float fallbackDistance) const
{
    if (!config.cellLumen.finalAdaptiveClusterDistanceEnabled)
    {
        return fallbackDistance;
    }
    return computeImageAdaptiveClusterDistance(
        cells,
        fallbackDistance,
        config.cellLumen.finalAdaptiveClusterDistanceMin,
        config.cellLumen.finalAdaptiveClusterDistanceMax,
        config.cellLumen.finalAdaptiveClusterDistanceRadiusScale,
        config.cellLumen.finalAdaptiveClusterDistanceNearestNeighborScale,
        "final");
}

std::optional<CellLumen::ClusterDensityShape> CellLumen::measureClusterDensityShape(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::vector<int> &members) const
{
    if (volume.empty() || members.size() < 2)
    {
        return std::nullopt;
    }

    const int Z = static_cast<int>(volume.size());
    const int Y = volume.front().rows;
    const int X = volume.front().cols;
    if (Z <= 0 || Y <= 0 || X <= 0)
    {
        return std::nullopt;
    }

    const int pad = std::max(
        0,
        static_cast<int>(std::lround(
            std::max(0.0f, config.cellLumen.initialPriorClusterCollapseDensityPadding))));
    int x0 = X - 1;
    int y0 = Y - 1;
    int z0 = Z - 1;
    int x1 = 0;
    int y1 = 0;
    int z1 = 0;
    int firstIndex = members.front();
    int secondIndex = members.back();
    float memberSpan = 0.0f;
    for (size_t a = 0; a < members.size(); ++a)
    {
        const DetectedCell &lhs = cells[static_cast<size_t>(members[a])];
        x0 = std::min(x0, lhs.component.x0);
        y0 = std::min(y0, lhs.component.y0);
        z0 = std::min(z0, lhs.component.z0);
        x1 = std::max(x1, lhs.component.x1);
        y1 = std::max(y1, lhs.component.y1);
        z1 = std::max(z1, lhs.component.z1);
        for (size_t b = a + 1; b < members.size(); ++b)
        {
            const DetectedCell &rhs = cells[static_cast<size_t>(members[b])];
            const float distance = std::sqrt(squaredDistance(lhs.centerScaled, rhs.centerScaled));
            if (distance > memberSpan)
            {
                memberSpan = distance;
                firstIndex = members[a];
                secondIndex = members[b];
            }
        }
    }

    x0 = std::clamp(x0 - pad, 0, X - 1);
    y0 = std::clamp(y0 - pad, 0, Y - 1);
    z0 = std::clamp(z0 - std::max(1, pad / 4), 0, Z - 1);
    x1 = std::clamp(x1 + pad, 0, X - 1);
    y1 = std::clamp(y1 + pad, 0, Y - 1);
    z1 = std::clamp(z1 + std::max(1, pad / 4), 0, Z - 1);
    if (x1 < x0 || y1 < y0 || z1 < z0)
    {
        return std::nullopt;
    }

    std::vector<float> localValues;
    localValues.reserve(static_cast<size_t>(x1 - x0 + 1) *
                        static_cast<size_t>(y1 - y0 + 1) *
                        static_cast<size_t>(z1 - z0 + 1));
    for (int z = z0; z <= z1; ++z)
    {
        const cv::Mat &slice = volume[static_cast<size_t>(z)];
        for (int y = y0; y <= y1; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = x0; x <= x1; ++x)
            {
                const float value = row[x];
                if (std::isfinite(value))
                {
                    localValues.push_back(value);
                }
            }
        }
    }
    if (localValues.empty())
    {
        return std::nullopt;
    }

    const float quantile = clampf(
        config.cellLumen.initialPriorClusterCollapseDensityQuantile,
        0.05f,
        0.95f);
    const float localThreshold = percentileFromValues(localValues, quantile);
    const float threshold = config.cellLumen.initialPriorClusterCollapseDensityUseFrameThreshold
        ? stackPercentile(
              volume,
              clampf(config.cellLumen.initialPriorClusterCollapseDensityFrameQuantile,
                     0.50f,
                     0.995f),
              true)
        : localThreshold;
    const float zScale = effectiveZScaling();

    double totalWeight = 0.0;
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    double sx2 = 0.0;
    double sy2 = 0.0;
    double sz2 = 0.0;
    int supportVoxels = 0;

    const cv::Point3f &a = cells[static_cast<size_t>(firstIndex)].centerScaled;
    const cv::Point3f &b = cells[static_cast<size_t>(secondIndex)].centerScaled;
    cv::Point3f axis(b.x - a.x, b.y - a.y, b.z - a.z);
    const float axisLength = std::max(1e-3f, std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z));
    axis.x /= axisLength;
    axis.y /= axisLength;
    axis.z /= axisLength;
    const auto project = [&](float x, float y, float zScaled) {
        return (x - a.x) * axis.x + (y - a.y) * axis.y + (zScaled - a.z) * axis.z;
    };
    const float endpointA = project(a.x, a.y, a.z);
    const float endpointB = project(b.x, b.y, b.z);
    const float projMin = std::min(endpointA, endpointB);
    const float projMax = std::max(endpointA, endpointB);
    const float projRange = std::max(1.0f, projMax - projMin);
    std::array<double, 17> projectionBins{};
    std::array<double, 17> supportBins{};

    for (int z = z0; z <= z1; ++z)
    {
        const cv::Mat &slice = volume[static_cast<size_t>(z)];
        const float zScaled = static_cast<float>(z) * zScale;
        for (int y = y0; y <= y1; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = x0; x <= x1; ++x)
            {
                const float value = row[x];
                if (!std::isfinite(value) || value < threshold)
                {
                    continue;
                }
                const double weight = std::max(1e-3f, value - threshold + 1.0f);
                totalWeight += weight;
                sx += weight * static_cast<double>(x);
                sy += weight * static_cast<double>(y);
                sz += weight * static_cast<double>(zScaled);
                sx2 += weight * static_cast<double>(x) * static_cast<double>(x);
                sy2 += weight * static_cast<double>(y) * static_cast<double>(y);
                sz2 += weight * static_cast<double>(zScaled) * static_cast<double>(zScaled);
                supportVoxels++;

                const float t = std::clamp((project(static_cast<float>(x),
                                                    static_cast<float>(y),
                                                    zScaled) - projMin) / projRange,
                                           0.0f,
                                           0.999f);
                const int bin = static_cast<int>(t * static_cast<float>(projectionBins.size()));
                projectionBins[static_cast<size_t>(bin)] += weight;
                supportBins[static_cast<size_t>(bin)] += 1.0;
            }
        }
    }

    if (supportVoxels < std::max(1, config.cellLumen.initialPriorClusterCollapseDensityMinVoxels) ||
        totalWeight <= 0.0)
    {
        return std::nullopt;
    }

    ClusterDensityShape stats;
    stats.centroidScaled = cv::Point3f(
        static_cast<float>(sx / totalWeight),
        static_cast<float>(sy / totalWeight),
        static_cast<float>(sz / totalWeight));
    stats.supportVoxels = supportVoxels;
    stats.threshold = threshold;
    stats.memberSpan = memberSpan;
    const auto weightedStd = [totalWeight](double sum, double sumSquares) {
        const double mean = sum / totalWeight;
        const double variance = std::max(0.0, sumSquares / totalWeight - mean * mean);
        return static_cast<float>(std::sqrt(variance));
    };
    const float radiusSigmaScale = std::max(
        0.25f,
        config.cellLumen.initialPriorClusterCollapseDensityRadiusSigmaScale);
    // This is the PCA-like part of the density shape model. A local-peak
    // candidate can be only a tiny fragment, but the above-threshold support
    // cloud gives a better estimate of the full visible cell body.
    stats.radiusX = radiusSigmaScale * weightedStd(sx, sx2);
    stats.radiusY = radiusSigmaScale * weightedStd(sy, sy2);
    stats.radiusZ = radiusSigmaScale * weightedStd(sz, sz2);

    const auto peakInRange = [&](int begin, int end) {
        double peak = 0.0;
        int peakIndex = begin;
        for (int i = begin; i <= end; ++i)
        {
            if (projectionBins[static_cast<size_t>(i)] > peak)
            {
                peak = projectionBins[static_cast<size_t>(i)];
                peakIndex = i;
            }
        }
        return std::make_pair(peak, peakIndex);
    };
    const auto [leftPeak, leftIndex] = peakInRange(0, 7);
    const auto [rightPeak, rightIndex] = peakInRange(9, 16);
    const double minPeak = std::min(leftPeak, rightPeak);
    const double leftSupportPeak = supportBins[static_cast<size_t>(leftIndex)];
    const double rightSupportPeak = supportBins[static_cast<size_t>(rightIndex)];
    const double minSupportPeak = std::min(leftSupportPeak, rightSupportPeak);
    double valley = minPeak;
    double valleySupport = minSupportPeak;
    if (leftIndex + 1 < rightIndex)
    {
        for (int i = leftIndex + 1; i < rightIndex; ++i)
        {
            valley = std::min(valley, projectionBins[static_cast<size_t>(i)]);
            valleySupport = std::min(valleySupport, supportBins[static_cast<size_t>(i)]);
        }
    }
    stats.valleyRatio = static_cast<float>(valley / std::max(1e-6, minPeak));
    stats.valleySupportRatio =
        static_cast<float>(valleySupport / std::max(1e-6, minSupportPeak));
    stats.valleyDrop = static_cast<float>(minPeak - valley);
    stats.twoLobeGuard =
        memberSpan >= std::max(0.0f, config.cellLumen.initialPriorClusterCollapseDensityTwoLobeMinDistance) &&
        stats.valleyRatio <= clampf(
            config.cellLumen.initialPriorClusterCollapseDensityTwoLobeMaxValleyRatio,
            0.05f,
            0.99f) &&
        stats.valleySupportRatio <= clampf(
            config.cellLumen.initialPriorClusterCollapseDensityTwoLobeMaxSupportRatio,
            0.01f,
            0.99f) &&
        stats.valleyDrop >= std::max(
            0.0f,
            config.cellLumen.initialPriorClusterCollapseDensityTwoLobeMinDrop);

    return stats;
}

std::vector<CellLumen::DetectedCell> CellLumen::collapseClusteredCandidates(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    // Keep the old fixed-distance collapse available. The initial-prior mode is
    // default-off and is meant for early sparse frames where one large nucleus
    // often contains several local brightness maxima.
    const bool initialPriorMode =
        config.cellLumen.initialPriorClusterCollapseEnabled;
    if ((!config.cellLumen.finalClusterCentroidCollapseEnabled && !initialPriorMode) ||
        cells.size() < 2)
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    const int minCells = initialPriorMode
        ? config.cellLumen.initialPriorClusterCollapseMinCells
        : config.cellLumen.finalClusterCentroidCollapseMinCells;
    const int maxCells = initialPriorMode
        ? config.cellLumen.initialPriorClusterCollapseMaxCells
        : config.cellLumen.finalClusterCentroidCollapseMaxCells;
    if ((minCells > 0 && cellCount < minCells) ||
        (maxCells > 0 && cellCount > maxCells))
    {
        std::cout << "[CellLumen ClusterCentroidCollapse]"
                  << " enabled=1"
                  << " skipped=count_gate"
                  << " mode=" << (initialPriorMode ? "initial_prior" : "fixed")
                  << " cells=" << cellCount
                  << " min_cells=" << minCells
                  << " max_cells=" << maxCells
                  << std::endl;
        return cells;
    }

    std::vector<DetectedCell> annotated = cells;
    if (!volume.empty())
    {
        for (DetectedCell &cell : annotated)
        {
            annotateSignalStats(volume, cell);
        }
    }

    const float configuredLinkDistance =
        std::max(1.0f, config.cellLumen.finalClusterCentroidCollapseLinkDistance);
    float linkDistance = configuredLinkDistance;
    if (initialPriorMode &&
        config.cellLumen.initialPriorClusterCollapseImageScaleEnabled)
    {
        // Current candidates are the only scale source in this mode. It takes
        // precedence over initialPriorCsvPath so unified configs never depend
        // on a machine path or any externally supplied cell centers.
        linkDistance = computeImageAdaptiveClusterDistance(
            annotated,
            configuredLinkDistance,
            config.cellLumen.initialPriorClusterCollapseMinLinkDistance,
            config.cellLumen.initialPriorClusterCollapseMaxLinkDistance,
            config.cellLumen.initialPriorClusterCollapseImageRadiusScale,
            config.cellLumen.initialPriorClusterCollapseImageNearestNeighborScale,
            "initial_image");
    }
    else if (initialPriorMode)
    {
        linkDistance = computeInitialPriorClusterLinkDistance(
            configuredLinkDistance);
    }
    if (!initialPriorMode && config.cellLumen.finalAdaptiveClusterDistanceEnabled)
    {
        // This opt-in path responds only to candidates in the current image.
        // Existing configs still use the exact fixed distance.
        linkDistance = computeAdaptiveFinalClusterDistance(
            annotated, configuredLinkDistance);
    }
    const float linkDistanceSq = linkDistance * linkDistance;
    const int minClusterSize = std::max(
        2,
        initialPriorMode
            ? config.cellLumen.initialPriorClusterCollapseMinClusterSize
            : config.cellLumen.finalClusterCentroidCollapseMinClusterSize);
    const float radiusScale = clampf(
        initialPriorMode
            ? config.cellLumen.initialPriorClusterCollapseRadiusScale
            : config.cellLumen.finalClusterCentroidCollapseRadiusScale,
        0.25f,
        1.50f);
    const bool useSignalWeights = initialPriorMode
        ? config.cellLumen.initialPriorClusterCollapseUseSignalWeights
        : config.cellLumen.finalClusterCentroidCollapseUseSignalWeights;
    const float maxGroupDiameter = initialPriorMode
        ? config.cellLumen.initialPriorClusterCollapseMaxGroupDiameter
        : -1.0f;
    const bool valleyGuardEnabled =
        initialPriorMode &&
        config.cellLumen.initialPriorClusterCollapseValleyGuardEnabled &&
        !volume.empty();
    const bool slabValleyGuardEnabled =
        initialPriorMode &&
        config.cellLumen.initialPriorClusterCollapseSlabValleyGuardEnabled &&
        !volume.empty();
    const float valleyMaxQ20Ratio = clampf(
        config.cellLumen.initialPriorClusterCollapseValleyMaxQ20Ratio,
        0.05f,
        0.99f);
    const float valleyMinDrop =
        std::max(0.0f, config.cellLumen.initialPriorClusterCollapseValleyMinDrop);
    const float slabValleyMaxRatio = clampf(
        config.cellLumen.initialPriorClusterCollapseSlabValleyMaxRatio,
        0.05f,
        0.99f);
    const float slabValleyMinDrop =
        std::max(0.0f, config.cellLumen.initialPriorClusterCollapseSlabValleyMinDrop);
    const float slabValleyCrossRadius =
        std::max(1.0f, config.cellLumen.initialPriorClusterCollapseSlabValleyCrossRadius);
    const int slabValleyMinVoxelsPerSlab =
        std::max(1, config.cellLumen.initialPriorClusterCollapseSlabValleyMinVoxelsPerSlab);
    const bool densityShapeEnabled =
        initialPriorMode &&
        config.cellLumen.initialPriorClusterCollapseDensityShapeEnabled &&
        !volume.empty();
    const bool densityCentroidEnabled =
        densityShapeEnabled &&
        config.cellLumen.initialPriorClusterCollapseDensityCentroidEnabled;
    const bool densityTwoLobeGuardEnabled =
        densityShapeEnabled &&
        config.cellLumen.initialPriorClusterCollapseDensityTwoLobeGuardEnabled;
    const bool densityMomentRadiiEnabled =
        densityShapeEnabled &&
        config.cellLumen.initialPriorClusterCollapseDensityMomentRadiiEnabled;
    const bool ambiguousAddbackEnabled =
        initialPriorMode &&
        config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackEnabled &&
        (config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMinCells <= 0 ||
         cellCount >= config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMinCells) &&
        (config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMaxCells <= 0 ||
         cellCount <= config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMaxCells);
    const bool finalDistinctPeakGuardEnabled =
        !initialPriorMode &&
        config.cellLumen.finalClusterCollapseDistinctPeakGuardEnabled &&
        !volume.empty();
    const std::vector<cv::Mat> finalMergeGuardContrast =
        finalDistinctPeakGuardEnabled
            ? buildFinalMergeGuardContrastVolume(volume)
            : std::vector<cv::Mat>{};
    const float zScale = effectiveZScaling();
    int slabValleyGuardedPairs = 0;
    auto hasBlockingValley = [&](const DetectedCell &lhs, const DetectedCell &rhs) {
        if (slabValleyGuardEnabled)
        {
            const auto slabProfile = sampleSlabBridgeProfile(
                volume,
                lhs.centerScaled,
                rhs.centerScaled,
                zScale,
                slabValleyCrossRadius,
                slabValleyMinVoxelsPerSlab);
            if (slabProfile)
            {
                const float brighterEdge =
                    std::max(slabProfile->edge1Bright, slabProfile->edge2Bright);
                const float valleyDrop = brighterEdge - slabProfile->gapBright;
                if (slabProfile->valleyFromBright <= slabValleyMaxRatio &&
                    valleyDrop >= slabValleyMinDrop)
                {
                    slabValleyGuardedPairs++;
                    return true;
                }
            }
        }
        if (!valleyGuardEnabled)
        {
            return false;
        }
        const cv::Point3f a(lhs.centerScaled.x, lhs.centerScaled.y, lhs.zForCsv);
        const cv::Point3f b(rhs.centerScaled.x, rhs.centerScaled.y, rhs.zForCsv);
        const auto profile = sampleLineProfile(volume, a, b, zScale);
        if (!profile)
        {
            return false;
        }
        const float edgeLevel = std::max(
            1.0f,
            std::min(lhs.meanIntensity, rhs.meanIntensity));
        const float q20Ratio = profile->q20 / edgeLevel;
        const float valleyDrop = edgeLevel - profile->q20;
        return q20Ratio <= valleyMaxQ20Ratio && valleyDrop >= valleyMinDrop;
    };
    int valleyGuardedPairs = 0;
    int finalDistinctPeakGuardedPairs = 0;
    int finalShallowPeakGuardedPairs = 0;

    std::vector<int> parent(annotated.size());
    for (size_t i = 0; i < parent.size(); ++i)
    {
        parent[i] = static_cast<int>(i);
    }
    for (size_t i = 0; i < annotated.size(); ++i)
    {
        for (size_t j = i + 1; j < annotated.size(); ++j)
        {
            if (squaredDistance(annotated[i].centerScaled,
                                annotated[j].centerScaled) <= linkDistanceSq)
            {
                if (finalDistinctPeakGuardEnabled &&
                    [&]() {
                        cv::Point3f leftPeakRaw{};
                        cv::Point3f rightPeakRaw{};
                        float peakSeparation = 0.0f;
                        float peakBalance = 0.0f;
                        float valleyRatio = 1.0f;
                        float valleyDrop = 0.0f;
                        const bool strictPeakEvidence = shouldPreserveDistinctPeakPair(
                            finalMergeGuardContrast,
                            annotated[i],
                            annotated[j],
                            &leftPeakRaw,
                            &rightPeakRaw,
                            &peakSeparation,
                            &peakBalance,
                            &valleyRatio,
                            &valleyDrop);
                        if (strictPeakEvidence)
                        {
                            return true;
                        }

                        const bool shallowPeakEvidence =
                            config.cellLumen.finalClusterCollapseShallowPeakGuardEnabled &&
                            std::sqrt(squaredDistance(annotated[i].centerScaled,
                                                      annotated[j].centerScaled)) >=
                                std::max(
                                    0.0f,
                                    config.cellLumen
                                        .finalClusterCollapseShallowPeakMinCenterDistance) &&
                            peakSeparation >= std::max(
                                0.0f,
                                config.cellLumen
                                    .finalClusterCollapseShallowPeakMinPeakSeparation) &&
                            peakBalance >= clampf(
                                config.cellLumen.finalMergeDistinctPeakMinPeakBalance,
                                0.0f,
                                1.0f);
                        if (shallowPeakEvidence)
                        {
                            // This exception is deliberately limited to the
                            // cluster edge. Later fitted-ellipsoid ownership
                            // still removes unsupported duplicate basins.
                            finalShallowPeakGuardedPairs++;
                        }
                        return shallowPeakEvidence;
                    }())
                {
                    // A final cluster edge is rejected when the image contains
                    // two genuine lobes. This prevents a single-link chain from
                    // immediately deleting a dim neighboring cell.
                    finalDistinctPeakGuardedPairs++;
                    continue;
                }
                if ((valleyGuardEnabled || slabValleyGuardEnabled) &&
                    hasBlockingValley(annotated[i], annotated[j]))
                {
                    valleyGuardedPairs++;
                    continue;
                }
                unionRoots(parent, static_cast<int>(i), static_cast<int>(j));
            }
        }
    }

    std::map<int, std::vector<int>> groups;
    for (size_t i = 0; i < annotated.size(); ++i)
    {
        groups[findRoot(parent, static_cast<int>(i))].push_back(static_cast<int>(i));
    }

    if (initialPriorMode &&
        config.cellLumen.initialPriorClusterCollapseSkipAboveGroupCount > 0 &&
        static_cast<int>(groups.size()) >
            config.cellLumen.initialPriorClusterCollapseSkipAboveGroupCount)
    {
        // Raw candidate count confuses early over-segmentation with real
        // mid-density frames. Group count is measured after the same local-link
        // clustering collapse would use, so it better reflects whether the
        // frame already contains many separated bodies. In that case, keeping
        // high-recall candidates is safer than compressing real neighbors.
        std::cout << "[CellLumen ClusterCentroidCollapse]"
                  << " enabled=1"
                  << " skipped=group_count_gate"
                  << " mode=initial_prior"
                  << " cells=" << cellCount
                  << " groups=" << groups.size()
                  << " max_groups="
                  << config.cellLumen.initialPriorClusterCollapseSkipAboveGroupCount
                  << " link_distance=" << linkDistance
                  << " valley_guarded_pairs=" << valleyGuardedPairs
                  << " slab_valley_guard=" << slabValleyGuardEnabled
                  << " slab_valley_guarded_pairs=" << slabValleyGuardedPairs
                  << std::endl;
        return annotated;
    }

    const bool diameterSkipWindow =
        initialPriorMode &&
        maxGroupDiameter > 0.0f &&
        config.cellLumen.initialPriorClusterCollapseSkipDiameterGuardMinCells > 0 &&
        cellCount >= config.cellLumen.initialPriorClusterCollapseSkipDiameterGuardMinCells &&
        (config.cellLumen.initialPriorClusterCollapseSkipDiameterGuardMaxCells <= 0 ||
         cellCount <= config.cellLumen.initialPriorClusterCollapseSkipDiameterGuardMaxCells);
    if (diameterSkipWindow)
    {
        bool hasOversizedGroup = false;
        float largestGroupDiameter = 0.0f;
        for (const auto &[root, members] : groups)
        {
            (void)root;
            if (static_cast<int>(members.size()) < minClusterSize)
            {
                continue;
            }
            float groupDiameter = 0.0f;
            for (size_t a = 0; a < members.size(); ++a)
            {
                const DetectedCell &lhs = annotated[static_cast<size_t>(members[a])];
                for (size_t b = a + 1; b < members.size(); ++b)
                {
                    const DetectedCell &rhs = annotated[static_cast<size_t>(members[b])];
                    groupDiameter = std::max(
                        groupDiameter,
                        std::sqrt(squaredDistance(lhs.centerScaled, rhs.centerScaled)));
                }
            }
            largestGroupDiameter = std::max(largestGroupDiameter, groupDiameter);
            if (groupDiameter > maxGroupDiameter)
            {
                hasOversizedGroup = true;
            }
        }
        if (hasOversizedGroup)
        {
            // At moderate density, an oversized linked group usually means the
            // single-link chain crossed a real cell boundary. Keeping the
            // high-recall candidates is safer than collapsing several nearby
            // cells into a shifted centroid.
            std::cout << "[CellLumen ClusterCentroidCollapse]"
                      << " enabled=1"
                      << " skipped=diameter_group_gate"
                      << " mode=initial_prior"
                      << " cells=" << cellCount
                      << " groups=" << groups.size()
                      << " largest_group_diameter=" << largestGroupDiameter
                      << " max_group_diameter=" << maxGroupDiameter
                      << " min_cells="
                      << config.cellLumen.initialPriorClusterCollapseSkipDiameterGuardMinCells
                      << " max_cells="
                      << config.cellLumen.initialPriorClusterCollapseSkipDiameterGuardMaxCells
                      << " link_distance=" << linkDistance
                      << " valley_guarded_pairs=" << valleyGuardedPairs
                      << " slab_valley_guard=" << slabValleyGuardEnabled
                      << " slab_valley_guarded_pairs=" << slabValleyGuardedPairs
                      << std::endl;
            return annotated;
        }
    }

    std::vector<DetectedCell> collapsed;
    collapsed.reserve(groups.size());
    int mergedGroups = 0;
    int mergedCells = 0;
    int singletonGroups = 0;
    int tooSmallGroups = 0;
    int diameterGuardedGroups = 0;
    int diameterGuardedCells = 0;
    int densityGuardedGroups = 0;
    int densityGuardedCells = 0;
    int densityCentroidGroups = 0;
    int densityMomentRadiiGroups = 0;
    int densityMeasuredGroups = 0;
    int ambiguousAddbackGroups = 0;
    int ambiguousAddbackCells = 0;
    int ambiguousAddbackRejectedNear = 0;

    for (const auto &[root, members] : groups)
    {
        (void)root;
        if (static_cast<int>(members.size()) < minClusterSize)
        {
            if (members.size() == 1)
            {
                singletonGroups++;
            }
            else
            {
                tooSmallGroups++;
            }
            for (int index : members)
            {
                collapsed.push_back(annotated[static_cast<size_t>(index)]);
            }
            continue;
        }

        float groupDiameter = 0.0f;
        for (size_t a = 0; a < members.size(); ++a)
        {
            const DetectedCell &lhs = annotated[static_cast<size_t>(members[a])];
            for (size_t b = a + 1; b < members.size(); ++b)
            {
                const DetectedCell &rhs = annotated[static_cast<size_t>(members[b])];
                groupDiameter = std::max(
                    groupDiameter,
                    std::sqrt(squaredDistance(lhs.centerScaled, rhs.centerScaled)));
            }
        }

        if (maxGroupDiameter > 0.0f)
        {
            if (groupDiameter > maxGroupDiameter)
            {
                // Single-link clustering can connect two real cells through a
                // chain of internal fragments. When the group diameter is too
                // large, keeping the original candidates is safer for Cell
                // Universe than collapsing them into one midpoint-like miss.
                diameterGuardedGroups++;
                diameterGuardedCells += static_cast<int>(members.size());
                for (int index : members)
                {
                    collapsed.push_back(annotated[static_cast<size_t>(index)]);
                }
                continue;
            }
        }

        if (!initialPriorMode &&
            config.cellLumen.finalClusterCollapseShallowPeakGuardEnabled)
        {
            // The shallow guard is an explicit diagnostic mode for close
            // nuclei. Listing only groups that would be collapsed makes a
            // single-link chain visible without changing any center.
            std::cout << "[CellLumen ClusterCentroidCollapse Group]"
                      << " members=" << members.size()
                      << " diameter=" << groupDiameter;
            for (int index : members)
            {
                const DetectedCell &member = annotated[static_cast<size_t>(index)];
                std::cout << " center=(" << member.centerScaled.x
                          << "," << member.centerScaled.y
                          << "," << member.centerScaled.z << ")"
                          << " signal=" << member.top10MinusShell;
            }
            std::cout << std::endl;
        }

        std::optional<ClusterDensityShape> densityShape;
        if (densityShapeEnabled)
        {
            densityShape = measureClusterDensityShape(volume, annotated, members);
            if (densityShape)
            {
                densityMeasuredGroups++;
            }
            if (densityTwoLobeGuardEnabled &&
                densityShape &&
                densityShape->twoLobeGuard)
            {
                // A human reviewer separates close daughters when there is a
                // real low-intensity saddle between two bright lobes. This
                // default-off guard gives CellLumen the same group-level check:
                // keep the original candidates instead of collapsing a true
                // two-lobe density body into one midpoint.
                densityGuardedGroups++;
                densityGuardedCells += static_cast<int>(members.size());
                for (int index : members)
                {
                    collapsed.push_back(annotated[static_cast<size_t>(index)]);
                }
                continue;
            }
        }

        const DetectedCell *templateCell = &annotated[static_cast<size_t>(members.front())];
        for (int index : members)
        {
            const DetectedCell &cell = annotated[static_cast<size_t>(index)];
            if (cell.top10MinusShell > templateCell->top10MinusShell ||
                (std::abs(cell.top10MinusShell - templateCell->top10MinusShell) < 1e-3f &&
                 cell.voxelCount > templateCell->voxelCount))
            {
                templateCell = &cell;
            }
        }

        DetectedCell centroid = *templateCell;
        double totalWeight = 0.0;
        double weightedX = 0.0;
        double weightedY = 0.0;
        double weightedZ = 0.0;
        double weightedMean = 0.0;
        double weightedMajor = 0.0;
        double weightedB = 0.0;
        double weightedMinor = 0.0;
        double weightedVoxels = 0.0;
        int x0 = std::numeric_limits<int>::max();
        int y0 = std::numeric_limits<int>::max();
        int z0 = std::numeric_limits<int>::max();
        int x1 = std::numeric_limits<int>::min();
        int y1 = std::numeric_limits<int>::min();
        int z1 = std::numeric_limits<int>::min();
        for (int index : members)
        {
            const DetectedCell &cell = annotated[static_cast<size_t>(index)];
            const double signalWeight =
                static_cast<double>(std::max(1.0f, cell.top10MinusShell));
            const double weight = useSignalWeights ? signalWeight : 1.0;
            totalWeight += weight;
            weightedX += weight * static_cast<double>(cell.centerScaled.x);
            weightedY += weight * static_cast<double>(cell.centerScaled.y);
            weightedZ += weight * static_cast<double>(cell.centerScaled.z);
            weightedMean += weight * static_cast<double>(cell.meanIntensity);
            weightedMajor += weight * static_cast<double>(cell.majorRadius);
            weightedB += weight * static_cast<double>(cell.bRadius);
            weightedMinor += weight * static_cast<double>(cell.minorRadius);
            weightedVoxels += weight * static_cast<double>(std::max(1, cell.voxelCount));
            x0 = std::min(x0, cell.component.x0);
            y0 = std::min(y0, cell.component.y0);
            z0 = std::min(z0, cell.component.z0);
            x1 = std::max(x1, cell.component.x1);
            y1 = std::max(y1, cell.component.y1);
            z1 = std::max(z1, cell.component.z1);
        }
        if (totalWeight <= 0.0)
        {
            for (int index : members)
            {
                collapsed.push_back(annotated[static_cast<size_t>(index)]);
            }
            continue;
        }

        centroid.centerScaled.x = static_cast<float>(weightedX / totalWeight);
        centroid.centerScaled.y = static_cast<float>(weightedY / totalWeight);
        centroid.centerScaled.z = static_cast<float>(weightedZ / totalWeight);
        if (densityCentroidEnabled && densityShape)
        {
            // Distance-only candidate averaging follows the internal seed
            // locations. For large early cells, the brightness-density centroid
            // is closer to how the PCA shape fitter sees one continuous cell.
            centroid.centerScaled = densityShape->centroidScaled;
            densityCentroidGroups++;
        }
        centroid.zForCsv = centroid.centerScaled.z / effectiveZScaling();
        centroid.majorRadius = std::max(1.0f, static_cast<float>(weightedMajor / totalWeight) * radiusScale);
        centroid.bRadius = std::max(1.0f, static_cast<float>(weightedB / totalWeight) * radiusScale);
        centroid.minorRadius = std::max(1.0f, static_cast<float>(weightedMinor / totalWeight) * radiusScale);
        if (densityMomentRadiiEnabled && densityShape &&
            densityShape->radiusX > 0.0f &&
            densityShape->radiusY > 0.0f &&
            densityShape->radiusZ > 0.0f)
        {
            // A group made of several seed fragments should inherit the shape
            // of the full bright-density support, not the average size of the
            // fragments. This stays image-only and is controlled by YAML.
            const float minMajor = config.cell ? static_cast<float>(config.cell->minARadius) : 10.0f;
            const float maxMajor = config.cell ? static_cast<float>(config.cell->maxARadius) : 50.0f;
            const float minMinor = config.cell ? static_cast<float>(config.cell->minCRadius) : 5.0f;
            const float maxMinor = config.cell ? static_cast<float>(config.cell->maxCRadius) : 45.0f;
            const float minB = (config.cell && config.cell->maxBRadius > 0.0f)
                ? static_cast<float>(config.cell->minBRadius)
                : minMajor;
            const float maxB = (config.cell && config.cell->maxBRadius > 0.0f)
                ? static_cast<float>(config.cell->maxBRadius)
                : maxMajor;
            const float outputMinMajor = config.cellLumen.minOutputMajorRadius > 0.0f
                ? config.cellLumen.minOutputMajorRadius
                : minMajor;
            const float outputMinB = config.cellLumen.minOutputBRadius > 0.0f
                ? config.cellLumen.minOutputBRadius
                : minB;
            const float outputMinMinor = config.cellLumen.minOutputMinorRadius > 0.0f
                ? config.cellLumen.minOutputMinorRadius
                : minMinor;
            const float outputMaxMajor = config.cellLumen.maxOutputMajorRadius > 0.0f
                ? config.cellLumen.maxOutputMajorRadius
                : maxMajor;
            const float outputMaxB = config.cellLumen.maxOutputBRadius > 0.0f
                ? config.cellLumen.maxOutputBRadius
                : maxB;
            const float outputMaxMinor = config.cellLumen.maxOutputMinorRadius > 0.0f
                ? config.cellLumen.maxOutputMinorRadius
                : maxMinor;
            const bool preserveXyOrder =
                config.cellLumen.preserveOutputXyRadiusOrderEnabled;
            // Density moments are measured directly in world/image x and y.
            // Preserve them as a=x and b=y only on explicit opt-in; otherwise
            // retain the historical larger/smaller equatorial ordering.
            const float outputARadius = preserveXyOrder
                ? densityShape->radiusX
                : std::max(densityShape->radiusX, densityShape->radiusY);
            const float outputBRadius = preserveXyOrder
                ? densityShape->radiusY
                : std::min(densityShape->radiusX, densityShape->radiusY);
            centroid.majorRadius =
                clampf(radiusScale * outputARadius, outputMinMajor, outputMaxMajor);
            const float bRadiusUpperBound = preserveXyOrder
                ? outputMaxB
                : std::min(outputMaxB, centroid.majorRadius);
            centroid.bRadius =
                clampf(radiusScale * outputBRadius, outputMinB, bRadiusUpperBound);
            centroid.minorRadius = clampf(
                radiusScale * densityShape->radiusZ,
                outputMinMinor,
                std::min(outputMaxMinor, centroid.majorRadius));
            densityMomentRadiiGroups++;
        }
        centroid.voxelCount = std::max(1, static_cast<int>(std::lround(weightedVoxels / totalWeight)));
        centroid.meanIntensity = static_cast<float>(weightedMean / totalWeight);
        centroid.component.x0 = x0;
        centroid.component.y0 = y0;
        centroid.component.z0 = z0;
        centroid.component.x1 = x1;
        centroid.component.y1 = y1;
        centroid.component.z1 = z1;
        centroid.component.vox = centroid.voxelCount;
        centroid.component.sumW = static_cast<double>(centroid.voxelCount);
        centroid.component.sx = static_cast<double>(centroid.centerScaled.x) * centroid.component.sumW;
        centroid.component.sy = static_cast<double>(centroid.centerScaled.y) * centroid.component.sumW;
        centroid.component.sz = static_cast<double>(centroid.zForCsv) * centroid.component.sumW;
        centroid.component.sumI = static_cast<double>(centroid.meanIntensity) * centroid.component.sumW;
        if (!volume.empty())
        {
            annotateSignalStats(volume, centroid);
        }
        collapsed.push_back(centroid);
        mergedGroups++;
        mergedCells += static_cast<int>(members.size());

        if (ambiguousAddbackEnabled &&
            ambiguousAddbackCells < std::max(0, config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMaxAdded) &&
            groupDiameter >= std::max(0.0f, config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMinGroupDiameter))
        {
            struct AddbackCandidate
            {
                float distanceFromCentroid = 0.0f;
                int index = 0;
            };
            std::vector<AddbackCandidate> addbackCandidates;
            addbackCandidates.reserve(members.size());
            for (int index : members)
            {
                const DetectedCell &member = annotated[static_cast<size_t>(index)];
                if (config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell >= 0.0f &&
                    member.top10MinusShell <
                        config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMinTop10MinusShell)
                {
                    continue;
                }
                const float distanceFromCentroid =
                    std::sqrt(squaredDistance(member.centerScaled, centroid.centerScaled));
                if (distanceFromCentroid <
                    std::max(0.0f, config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance))
                {
                    continue;
                }
                addbackCandidates.push_back(AddbackCandidate{distanceFromCentroid, index});
            }
            std::sort(addbackCandidates.begin(),
                      addbackCandidates.end(),
                      [&](const AddbackCandidate &lhs, const AddbackCandidate &rhs) {
                          const DetectedCell &lhsCell = annotated[static_cast<size_t>(lhs.index)];
                          const DetectedCell &rhsCell = annotated[static_cast<size_t>(rhs.index)];
                          if (std::abs(lhs.distanceFromCentroid - rhs.distanceFromCentroid) > 1e-3f)
                          {
                              return lhs.distanceFromCentroid > rhs.distanceFromCentroid;
                          }
                          if (std::abs(lhsCell.top10MinusShell - rhsCell.top10MinusShell) > 1e-3f)
                          {
                              return lhsCell.top10MinusShell > rhsCell.top10MinusShell;
                          }
                          return lhsCell.voxelCount > rhsCell.voxelCount;
                      });

            int addedForGroup = 0;
            const int maxPerGroup = std::max(1, config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMaxPerGroup);
            const int maxTotal = std::max(0, config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMaxAdded);
            const float minAddDistance = std::max(
                0.0f,
                config.cellLumen.initialPriorClusterCollapseAmbiguousAddbackMinCentroidDistance);
            const float minAddDistanceSq = minAddDistance * minAddDistance;
            for (const AddbackCandidate &candidate : addbackCandidates)
            {
                if (addedForGroup >= maxPerGroup || ambiguousAddbackCells >= maxTotal)
                {
                    break;
                }
                const DetectedCell &member = annotated[static_cast<size_t>(candidate.index)];
                bool nearExisting = false;
                for (size_t i = 0; i + 1 < collapsed.size(); ++i)
                {
                    if (squaredDistance(member.centerScaled, collapsed[i].centerScaled) <= minAddDistanceSq)
                    {
                        nearExisting = true;
                        break;
                    }
                }
                if (nearExisting)
                {
                    ambiguousAddbackRejectedNear++;
                    continue;
                }
                collapsed.push_back(member);
                addedForGroup++;
                ambiguousAddbackCells++;
            }
            if (addedForGroup > 0)
            {
                ambiguousAddbackGroups++;
            }
        }
    }

    if (collapsed.size() != cells.size())
    {
        std::sort(collapsed.begin(), collapsed.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < collapsed.size(); ++i)
        {
            collapsed[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            collapsed[i].zForCsv = collapsed[i].centerScaled.z / effectiveZScaling();
        }
    }

    std::cout << "[CellLumen ClusterCentroidCollapse]"
              << " enabled=1"
              << " mode=" << (initialPriorMode ? "initial_prior" : "fixed")
              << " before=" << cells.size()
              << " after=" << collapsed.size()
              << " groups=" << groups.size()
              << " merged_groups=" << mergedGroups
              << " merged_cells=" << mergedCells
              << " singleton_groups=" << singletonGroups
              << " too_small_groups=" << tooSmallGroups
              << " diameter_guarded_groups=" << diameterGuardedGroups
              << " diameter_guarded_cells=" << diameterGuardedCells
              << " density_shape=" << densityShapeEnabled
              << " density_measured_groups=" << densityMeasuredGroups
              << " density_guarded_groups=" << densityGuardedGroups
              << " density_guarded_cells=" << densityGuardedCells
              << " density_centroid_groups=" << densityCentroidGroups
              << " density_moment_radii_groups=" << densityMomentRadiiGroups
              << " ambiguous_addback=" << ambiguousAddbackEnabled
              << " ambiguous_addback_groups=" << ambiguousAddbackGroups
              << " ambiguous_addback_cells=" << ambiguousAddbackCells
              << " ambiguous_addback_rejected_near=" << ambiguousAddbackRejectedNear
              << " valley_guard=" << valleyGuardEnabled
              << " valley_guarded_pairs=" << valleyGuardedPairs
              << " slab_valley_guard=" << slabValleyGuardEnabled
              << " slab_valley_guarded_pairs=" << slabValleyGuardedPairs
              << " link_distance=" << linkDistance
              << " max_group_diameter=" << maxGroupDiameter
              << " min_cluster_size=" << minClusterSize
              << " radius_scale=" << radiusScale
              << " signal_weights=" << useSignalWeights;
    if (!initialPriorMode &&
        (config.cellLumen.finalAdaptiveClusterDistanceEnabled ||
         finalDistinctPeakGuardEnabled))
    {
        std::cout << " adaptive_distance="
                  << config.cellLumen.finalAdaptiveClusterDistanceEnabled
                  << " distinct_peak_guard=" << finalDistinctPeakGuardEnabled
                  << " distinct_peak_guarded_pairs="
                  << finalDistinctPeakGuardedPairs
                  << " shallow_peak_guard="
                  << config.cellLumen.finalClusterCollapseShallowPeakGuardEnabled
                  << " shallow_peak_guarded_pairs="
                  << finalShallowPeakGuardedPairs;
    }
    std::cout << std::endl;

    return collapsed;
}

std::vector<CellLumen::DetectedCell> CellLumen::filterDominatedDuplicateCandidates(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    (void)frameStem;
    if (!config.cellLumen.finalDominatedDuplicateFilterEnabled ||
        cells.size() < 2 ||
        volume.empty())
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalDominatedDuplicateFilterMinCells > 0 &&
         cellCount < config.cellLumen.finalDominatedDuplicateFilterMinCells) ||
        (config.cellLumen.finalDominatedDuplicateFilterMaxCells > 0 &&
         cellCount > config.cellLumen.finalDominatedDuplicateFilterMaxCells))
    {
        std::cout << "[CellLumen DominatedDuplicateFilter]"
                  << " enabled=1"
                  << " skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells=" << config.cellLumen.finalDominatedDuplicateFilterMinCells
                  << " max_cells=" << config.cellLumen.finalDominatedDuplicateFilterMaxCells
                  << std::endl;
        return cells;
    }

    std::vector<DetectedCell> annotated = cells;
    for (DetectedCell &cell : annotated)
    {
        annotateSignalStats(volume, cell);
    }

    const float distance =
        std::max(0.0f, config.cellLumen.finalDominatedDuplicateFilterDistance);
    const float distanceSq = distance * distance;
    const float voxelRatio =
        std::max(1.0f, config.cellLumen.finalDominatedDuplicateFilterMinVoxelRatio);
    const float signalRatio =
        std::max(1.0f, config.cellLumen.finalDominatedDuplicateFilterMinSignalRatio);
    const float radiusRatio =
        std::max(1.0f, config.cellLumen.finalDominatedDuplicateFilterMinRadiusRatio);
    const float maxLoserSignal =
        config.cellLumen.finalDominatedDuplicateFilterMaxLoserTop10MinusShell;
    const bool requireTwoSignals =
        config.cellLumen.finalDominatedDuplicateFilterRequireTwoSignals;

    std::vector<bool> reject(annotated.size(), false);
    int rejected = 0;
    int rejectedVoxelSignal = 0;
    int rejectedVoxelRadius = 0;
    int rejectedSignalRadius = 0;
    for (size_t i = 0; i < annotated.size(); ++i)
    {
        const DetectedCell &cell = annotated[i];
        const bool loserSignalAllowed =
            maxLoserSignal < 0.0f || cell.top10MinusShell <= maxLoserSignal;
        if (!loserSignalAllowed)
        {
            continue;
        }

        for (size_t j = 0; j < annotated.size(); ++j)
        {
            if (i == j)
            {
                continue;
            }
            const DetectedCell &neighbor = annotated[j];
            if (squaredDistance(cell.centerScaled, neighbor.centerScaled) > distanceSq)
            {
                continue;
            }

            const bool voxelDominated =
                static_cast<float>(neighbor.voxelCount) >=
                voxelRatio * static_cast<float>(std::max(1, cell.voxelCount));
            const bool signalDominated =
                neighbor.top10MinusShell >=
                    signalRatio * std::max(1.0f, cell.top10MinusShell) &&
                neighbor.top10MinusShell > cell.top10MinusShell + 5.0f;
            const bool radiusDominated =
                neighbor.majorRadius >= radiusRatio * std::max(1.0f, cell.majorRadius);
            const int evidenceCount =
                static_cast<int>(voxelDominated) +
                static_cast<int>(signalDominated) +
                static_cast<int>(radiusDominated);
            if (evidenceCount < (requireTwoSignals ? 2 : 1))
            {
                continue;
            }

            reject[i] = true;
            rejected++;
            if (voxelDominated && signalDominated)
            {
                rejectedVoxelSignal++;
            }
            else if (voxelDominated && radiusDominated)
            {
                rejectedVoxelRadius++;
            }
            else if (signalDominated && radiusDominated)
            {
                rejectedSignalRadius++;
            }
            break;
        }
    }

    if (rejected == 0)
    {
        std::cout << "[CellLumen DominatedDuplicateFilter]"
                  << " enabled=1"
                  << " before=" << cells.size()
                  << " after=" << cells.size()
                  << " rejected=0"
                  << " distance=" << distance
                  << std::endl;
        return annotated;
    }

    std::vector<DetectedCell> filtered;
    filtered.reserve(annotated.size() - static_cast<size_t>(rejected));
    for (size_t i = 0; i < annotated.size(); ++i)
    {
        if (!reject[i])
        {
            filtered.push_back(annotated[i]);
        }
    }
    std::sort(filtered.begin(), filtered.end(), [](const DetectedCell &lhs,
                                                   const DetectedCell &rhs) {
        if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
        {
            return lhs.centerScaled.y < rhs.centerScaled.y;
        }
        return lhs.centerScaled.x < rhs.centerScaled.x;
    });
    for (size_t i = 0; i < filtered.size(); ++i)
    {
        filtered[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        filtered[i].zForCsv = filtered[i].centerScaled.z / effectiveZScaling();
    }

    std::cout << "[CellLumen DominatedDuplicateFilter]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << filtered.size()
              << " rejected=" << rejected
              << " distance=" << distance
              << " voxel_ratio=" << voxelRatio
              << " signal_ratio=" << signalRatio
              << " radius_ratio=" << radiusRatio
              << " max_loser_signal=" << maxLoserSignal
              << " rejected_voxel_signal=" << rejectedVoxelSignal
              << " rejected_voxel_radius=" << rejectedVoxelRadius
              << " rejected_signal_radius=" << rejectedSignalRadius
              << std::endl;

    return filtered;
}

std::vector<CellLumen::DetectedCell> CellLumen::filterLowDensityArtifacts(
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (!config.cellLumen.finalLowDensityArtifactFilterEnabled ||
        cells.size() < 2)
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalLowDensityArtifactFilterMinCells > 0 &&
         cellCount < config.cellLumen.finalLowDensityArtifactFilterMinCells) ||
        (config.cellLumen.finalLowDensityArtifactFilterMaxCells > 0 &&
         cellCount > config.cellLumen.finalLowDensityArtifactFilterMaxCells))
    {
        std::cout << "[CellLumen LowDensityArtifactFilter]"
                  << " enabled=1 skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells=" << config.cellLumen.finalLowDensityArtifactFilterMinCells
                  << " max_cells=" << config.cellLumen.finalLowDensityArtifactFilterMaxCells
                  << std::endl;
        return cells;
    }

    std::vector<float> meanValues;
    std::vector<float> voxelValues;
    std::vector<float> majorValues;
    std::vector<float> minorValues;
    meanValues.reserve(cells.size());
    voxelValues.reserve(cells.size());
    majorValues.reserve(cells.size());
    minorValues.reserve(cells.size());
    for (const DetectedCell &cell : cells)
    {
        if (std::isfinite(cell.meanIntensity) && cell.meanIntensity > 0.0f)
        {
            meanValues.push_back(cell.meanIntensity);
        }
        if (cell.voxelCount > 0)
        {
            voxelValues.push_back(static_cast<float>(cell.voxelCount));
        }
        if (std::isfinite(cell.majorRadius) && cell.majorRadius > 0.0f)
        {
            majorValues.push_back(cell.majorRadius);
        }
        if (std::isfinite(cell.minorRadius) && cell.minorRadius > 0.0f)
        {
            minorValues.push_back(cell.minorRadius);
        }
    }

    const auto medianOrZero = [](std::vector<float> values) -> float {
        if (values.empty())
        {
            return 0.0f;
        }
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    const float medianMean = medianOrZero(meanValues);
    const float medianVoxels = medianOrZero(voxelValues);
    const float medianMajor = medianOrZero(majorValues);
    const float medianMinor = medianOrZero(minorValues);
    if (medianMean <= 0.0f || medianVoxels <= 0.0f)
    {
        std::cout << "[CellLumen LowDensityArtifactFilter]"
                  << " enabled=1 skipped=missing_reference_stats"
                  << " cells=" << cellCount
                  << " median_mean=" << medianMean
                  << " median_voxels=" << medianVoxels
                  << std::endl;
        return cells;
    }

    const float maxMeanRatio =
        std::max(0.0f, config.cellLumen.finalLowDensityArtifactMaxMeanRatio);
    const float maxVoxelRatio =
        std::max(0.0f, config.cellLumen.finalLowDensityArtifactMaxVoxelRatio);
    const float minNearest =
        std::max(0.0f, config.cellLumen.finalLowDensityArtifactMinNearestDistance);
    const float maxMajorRatio =
        config.cellLumen.finalLowDensityArtifactMaxMajorRadiusRatio;
    const float maxMinorRatio =
        config.cellLumen.finalLowDensityArtifactMaxMinorRadiusRatio;

    std::vector<DetectedCell> filtered;
    filtered.reserve(cells.size());
    int rejected = 0;
    for (size_t i = 0; i < cells.size(); ++i)
    {
        const DetectedCell &cell = cells[i];
        float nearestDistance = std::numeric_limits<float>::max();
        for (size_t j = 0; j < cells.size(); ++j)
        {
            if (i == j)
            {
                continue;
            }
            nearestDistance = std::min(
                nearestDistance,
                std::sqrt(squaredDistance(cell.centerScaled, cells[j].centerScaled)));
        }

        const float meanRatio = cell.meanIntensity / medianMean;
        const float voxelRatio =
            static_cast<float>(std::max(1, cell.voxelCount)) / medianVoxels;
        const bool lowMean = meanRatio <= maxMeanRatio;
        const bool lowVoxelSupport = voxelRatio <= maxVoxelRatio;
        const bool isolated = nearestDistance >= minNearest;
        const bool smallMajorEnough =
            maxMajorRatio <= 0.0f ||
            (medianMajor > 0.0f && cell.majorRadius / medianMajor <= maxMajorRatio);
        const bool smallMinorEnough =
            maxMinorRatio <= 0.0f ||
            (medianMinor > 0.0f && cell.minorRadius / medianMinor <= maxMinorRatio);

        if (lowMean && lowVoxelSupport && isolated &&
            smallMajorEnough && smallMinorEnough)
        {
            rejected++;
            continue;
        }
        filtered.push_back(cell);
    }

    if (rejected > 0)
    {
        std::sort(filtered.begin(), filtered.end(), [](const DetectedCell &lhs,
                                                       const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < filtered.size(); ++i)
        {
            filtered[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            filtered[i].zForCsv = filtered[i].centerScaled.z / effectiveZScaling();
        }
    }

    // This filter targets persistent floating dust spots. Those artifacts can
    // look radius-like after PCA inflation, so the decision uses relative mean
    // intensity and component support plus isolation from the biological field.
    std::cout << "[CellLumen LowDensityArtifactFilter]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << filtered.size()
              << " rejected=" << rejected
              << " median_mean=" << medianMean
              << " median_voxels=" << medianVoxels
              << " max_mean_ratio=" << maxMeanRatio
              << " max_voxel_ratio=" << maxVoxelRatio
              << " min_nearest_distance=" << minNearest
              << " max_major_ratio=" << maxMajorRatio
              << " max_minor_ratio=" << maxMinorRatio
              << std::endl;

    return filtered;
}

float CellLumen::scoreCandidateCells(const std::vector<DetectedCell> &cells,
                                                  int &totalVoxels,
                                                  int &clampedMinorCount,
                                                  int &verySmallCount,
                                                  int &veryLargeCount,
                                                  int &nearDuplicatePairs,
                                                  int &flattenedCount,
                                                  int &tinyFragmentCount) const
{
    totalVoxels = 0;
    clampedMinorCount = 0;
    verySmallCount = 0;
    veryLargeCount = 0;
    nearDuplicatePairs = 0;
    flattenedCount = 0;
    tinyFragmentCount = 0;

    if (cells.empty())
    {
        return -std::numeric_limits<float>::max();
    }

    const float minMinor = config.cell ? static_cast<float>(config.cell->minCRadius) : 5.0f;
    const float minMajor = config.cell ? static_cast<float>(config.cell->minARadius) : 10.0f;
    const float maxMajor = config.cell ? static_cast<float>(config.cell->maxARadius) : 40.0f;

    std::vector<float> majorRadii;
    std::vector<float> top10MinusShellValues;
    std::vector<float> meanMinusShellValues;
    std::vector<int> voxelCounts;
    majorRadii.reserve(cells.size());
    top10MinusShellValues.reserve(cells.size());
    meanMinusShellValues.reserve(cells.size());
    voxelCounts.reserve(cells.size());
    for (const auto &cell : cells)
    {
        totalVoxels += cell.voxelCount;
        majorRadii.push_back(cell.majorRadius);
        top10MinusShellValues.push_back(cell.top10MinusShell);
        meanMinusShellValues.push_back(cell.meanMinusShell);
        voxelCounts.push_back(cell.voxelCount);
        if (cell.minorRadius <= minMinor + 0.25f)
        {
            clampedMinorCount++;
        }
        if (cell.majorRadius <= minMajor + 1.0f)
        {
            verySmallCount++;
        }
        if (cell.majorRadius >= maxMajor * 1.25f)
        {
            veryLargeCount++;
        }
    }

    std::sort(voxelCounts.begin(), voxelCounts.end());
    std::sort(top10MinusShellValues.begin(), top10MinusShellValues.end());
    std::sort(meanMinusShellValues.begin(), meanMinusShellValues.end());
    const float medianTop10MinusShell = top10MinusShellValues[top10MinusShellValues.size() / 2];
    const float medianMeanMinusShell = meanMinusShellValues[meanMinusShellValues.size() / 2];
    for (size_t i = 0; i < cells.size(); ++i)
    {
        for (size_t j = i + 1; j < cells.size(); ++j)
        {
            const float nearThreshold = std::max(4.0f, 0.55f * std::min(cells[i].majorRadius, cells[j].majorRadius));
            if (squaredDistanceXY(cells[i].centerScaled, cells[j].centerScaled) <= nearThreshold * nearThreshold &&
                absoluteDistanceZ(cells[i].centerScaled, cells[j].centerScaled) <= std::max(10.0f, nearThreshold * 2.0f))
            {
                nearDuplicatePairs++;
            }
        }
    }

    std::sort(majorRadii.begin(), majorRadii.end());
    const float medianMajor = majorRadii[majorRadii.size() / 2];
    const float medianVoxelCount = static_cast<float>(voxelCounts[voxelCounts.size() / 2]);
    const float meanVoxelCount = static_cast<float>(totalVoxels) / static_cast<float>(cells.size());
    const float meanVoxelPenalty =
        config.cellLumen.maxCandidateMeanVoxelCount > 0.0f && meanVoxelCount > config.cellLumen.maxCandidateMeanVoxelCount
            ? (meanVoxelCount - config.cellLumen.maxCandidateMeanVoxelCount) /
                  std::max(1.0f, config.cellLumen.maxCandidateMeanVoxelCount)
            : 0.0f;
    const float cellCountWeight = config.cellLumen.candidateCellCountWeight > 0.0f
                                      ? config.cellLumen.candidateCellCountWeight
                                      : 0.16f;
    const float meanVoxelPenaltyWeight = config.cellLumen.candidateMeanVoxelPenaltyWeight > 0.0f
                                             ? config.cellLumen.candidateMeanVoxelPenaltyWeight
                                             : 1.0f;

    for (const auto &cell : cells)
    {
        const float ratio = cell.minorRadius / std::max(cell.majorRadius, 1e-3f);
        if (ratio < 0.72f)
        {
            flattenedCount++;
        }
        if (static_cast<float>(cell.voxelCount) < std::max(1200.0f, medianVoxelCount * 0.25f) &&
            cell.majorRadius < medianMajor * 0.85f)
        {
            tinyFragmentCount++;
        }
    }

    return cellCountWeight * static_cast<float>(cells.size())
           + 0.20f * medianMajor
           + 0.020f * medianTop10MinusShell
           + 0.010f * medianMeanMinusShell
           - 2.50f * static_cast<float>(clampedMinorCount)
           - 1.25f * static_cast<float>(verySmallCount)
           - 3.00f * static_cast<float>(veryLargeCount)
           - config.cellLumen.candidateNearPairPenaltyWeight * static_cast<float>(nearDuplicatePairs)
           - 1.75f * static_cast<float>(flattenedCount)
           - 1.25f * static_cast<float>(tinyFragmentCount)
           - meanVoxelPenaltyWeight * meanVoxelPenalty;
}

std::vector<CellLumen::DetectedCell> CellLumen::filterFinalOutputCenterRange(
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    const bool rangeEnabled =
        config.cellLumen.minOutputCenterX >= 0.0f ||
        config.cellLumen.maxOutputCenterX >= 0.0f ||
        config.cellLumen.minOutputCenterY >= 0.0f ||
        config.cellLumen.maxOutputCenterY >= 0.0f;
    if (!rangeEnabled || cells.empty())
    {
        return cells;
    }

    // This check is deliberately the last count stage. Empty camera areas can
    // contain grouped dust, but removing those candidates earlier would change
    // rescue budgets and could move a valid center in the useful image area.
    std::vector<DetectedCell> filtered;
    filtered.reserve(cells.size());
    int rejected = 0;
    for (const DetectedCell &cell : cells)
    {
        const bool outside =
            (config.cellLumen.minOutputCenterX >= 0.0f &&
             cell.centerScaled.x < config.cellLumen.minOutputCenterX) ||
            (config.cellLumen.maxOutputCenterX >= 0.0f &&
             cell.centerScaled.x > config.cellLumen.maxOutputCenterX) ||
            (config.cellLumen.minOutputCenterY >= 0.0f &&
             cell.centerScaled.y < config.cellLumen.minOutputCenterY) ||
            (config.cellLumen.maxOutputCenterY >= 0.0f &&
             cell.centerScaled.y > config.cellLumen.maxOutputCenterY);
        if (outside)
        {
            rejected++;
        }
        else
        {
            filtered.push_back(cell);
        }
    }

    std::sort(filtered.begin(), filtered.end(), detectedCellCenterYxzLess);
    for (size_t i = 0; i < filtered.size(); ++i)
    {
        filtered[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        filtered[i].zForCsv = filtered[i].centerScaled.z / effectiveZScaling();
    }
    std::cout << "[CellLumen FinalOutputCenterRange]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << filtered.size()
              << " rejected=" << rejected
              << " min_x=" << config.cellLumen.minOutputCenterX
              << " max_x=" << config.cellLumen.maxOutputCenterX
              << " min_y=" << config.cellLumen.minOutputCenterY
              << " max_y=" << config.cellLumen.maxOutputCenterY
              << std::endl;
    return filtered;
}

std::vector<CellLumen::DetectedCell> CellLumen::mergeFinalAxialDuplicateCandidates(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    const int cellCount = static_cast<int>(cells.size());
    if (!config.cellLumen.finalAxialDuplicateMergeEnabled ||
        volume.empty() ||
        volume.front().empty() ||
        cells.size() < 2 ||
        (config.cellLumen.finalAxialDuplicateMergeMinCells > 0 &&
         cellCount < config.cellLumen.finalAxialDuplicateMergeMinCells))
    {
        return cells;
    }

    // Late Pavac frames can place two candidates on one long Z signal. This
    // final pass is intentionally narrow: XY must almost match, Z must differ
    // by only a configured number of raw slices, both searches must find the
    // same smoothed 3D peak, and the bridge between them must stay bright.
    const float maxXyDistance = std::max(
        0.0f,
        config.cellLumen.finalAxialDuplicateMergeMaxXyDistance);
    const float maxXyDistanceSq = maxXyDistance * maxXyDistance;
    const float minZSlices = std::max(
        0.0f,
        config.cellLumen.finalAxialDuplicateMergeMinZSlices);
    const float maxZSlices = std::max(
        minZSlices,
        config.cellLumen.finalAxialDuplicateMergeMaxZSlices);
    const float minBridgeRatio = clampf(
        config.cellLumen.finalAxialDuplicateMergeMinBridgeRatio,
        0.0f,
        1.0f);
    const float minEndpointBalance = clampf(
        config.cellLumen.finalAxialDuplicateMergeMinEndpointBalance,
        0.0f,
        1.0f);
    const int peakRadiusXY = std::clamp(
        config.cellLumen.finalAxialDuplicateMergePeakRadiusXY,
        1,
        std::max(volume.front().cols, volume.front().rows));
    const int peakRadiusZ = std::clamp(
        config.cellLumen.finalAxialDuplicateMergePeakRadiusZ,
        1,
        std::max(1, static_cast<int>(volume.size()) - 1));

    const auto smoothedValue = [&](int x, int y, int z) {
        static constexpr int weights[3] = {1, 2, 1};
        double weightedSum = 0.0;
        int weightSum = 0;
        for (int dz = -1; dz <= 1; ++dz)
        {
            const int sampleZ = std::clamp(
                z + dz,
                0,
                static_cast<int>(volume.size()) - 1);
            const cv::Mat &slice = volume[static_cast<size_t>(sampleZ)];
            for (int dy = -1; dy <= 1; ++dy)
            {
                const int sampleY = std::clamp(y + dy, 0, slice.rows - 1);
                const float *row = slice.ptr<float>(sampleY);
                for (int dx = -1; dx <= 1; ++dx)
                {
                    const int sampleX = std::clamp(x + dx, 0, slice.cols - 1);
                    const float value = row[sampleX];
                    if (!std::isfinite(value))
                    {
                        continue;
                    }
                    const int weight =
                        weights[dx + 1] * weights[dy + 1] * weights[dz + 1];
                    weightedSum += static_cast<double>(weight) * value;
                    weightSum += weight;
                }
            }
        }
        return weightSum > 0
            ? static_cast<float>(weightedSum / static_cast<double>(weightSum))
            : 0.0f;
    };

    struct LocalPeak
    {
        cv::Point3i point{};
        float value = 0.0f;
    };
    std::vector<std::optional<LocalPeak>> peakCache(cells.size());
    const auto localPeak = [&](size_t index) -> const LocalPeak & {
        if (peakCache[index])
        {
            return *peakCache[index];
        }
        const DetectedCell &cell = cells[index];
        const int x0 = std::clamp(
            static_cast<int>(std::floor(cell.centerScaled.x)) - peakRadiusXY,
            0,
            volume.front().cols - 1);
        const int x1 = std::clamp(
            static_cast<int>(std::ceil(cell.centerScaled.x)) + peakRadiusXY,
            0,
            volume.front().cols - 1);
        const int y0 = std::clamp(
            static_cast<int>(std::floor(cell.centerScaled.y)) - peakRadiusXY,
            0,
            volume.front().rows - 1);
        const int y1 = std::clamp(
            static_cast<int>(std::ceil(cell.centerScaled.y)) + peakRadiusXY,
            0,
            volume.front().rows - 1);
        const int z0 = std::clamp(
            static_cast<int>(std::floor(cell.zForCsv)) - peakRadiusZ,
            0,
            static_cast<int>(volume.size()) - 1);
        const int z1 = std::clamp(
            static_cast<int>(std::ceil(cell.zForCsv)) + peakRadiusZ,
            0,
            static_cast<int>(volume.size()) - 1);

        LocalPeak best;
        best.point = cv::Point3i(x0, y0, z0);
        best.value = -std::numeric_limits<float>::infinity();
        for (int z = z0; z <= z1; ++z)
        {
            for (int y = y0; y <= y1; ++y)
            {
                for (int x = x0; x <= x1; ++x)
                {
                    const float value = smoothedValue(x, y, z);
                    if (value > best.value)
                    {
                        best.point = cv::Point3i(x, y, z);
                        best.value = value;
                    }
                }
            }
        }
        peakCache[index] = best;
        return *peakCache[index];
    };

    std::vector<float> centerSupport(
        cells.size(),
        std::numeric_limits<float>::quiet_NaN());
    const auto supportAtCenter = [&](size_t index) {
        if (std::isfinite(centerSupport[index]))
        {
            return centerSupport[index];
        }
        const DetectedCell &cell = cells[index];
        centerSupport[index] = smoothedValue(
            static_cast<int>(std::lround(cell.centerScaled.x)),
            static_cast<int>(std::lround(cell.centerScaled.y)),
            static_cast<int>(std::lround(cell.zForCsv)));
        return centerSupport[index];
    };

    std::vector<int> parent(cells.size());
    std::vector<int> groupSize(cells.size(), 1);
    for (size_t i = 0; i < parent.size(); ++i)
    {
        parent[i] = static_cast<int>(i);
    }

    int geometricPairs = 0;
    int samePeakPairs = 0;
    int endpointBalanceRejectedPairs = 0;
    int bridgeRejectedPairs = 0;
    int chainRejectedPairs = 0;
    int mergedPairs = 0;
    for (size_t i = 0; i < cells.size(); ++i)
    {
        for (size_t j = i + 1; j < cells.size(); ++j)
        {
            const float dx = cells[i].centerScaled.x - cells[j].centerScaled.x;
            const float dy = cells[i].centerScaled.y - cells[j].centerScaled.y;
            const float xyDistanceSq = dx * dx + dy * dy;
            const float zDistanceSlices = std::abs(cells[i].zForCsv - cells[j].zForCsv);
            if (xyDistanceSq > maxXyDistanceSq ||
                zDistanceSlices < minZSlices ||
                zDistanceSlices > maxZSlices)
            {
                continue;
            }
            geometricPairs++;

            const LocalPeak &peakI = localPeak(i);
            const LocalPeak &peakJ = localPeak(j);
            if (peakI.point != peakJ.point)
            {
                continue;
            }
            samePeakPairs++;

            const float supportI = supportAtCenter(i);
            const float supportJ = supportAtCenter(j);
            const float strongerSupport = std::max(supportI, supportJ);
            const float weakerSupport = std::min(supportI, supportJ);
            const float endpointBalance = strongerSupport > 1e-6f
                ? weakerSupport / strongerSupport
                : 0.0f;
            if (endpointBalance < minEndpointBalance)
            {
                endpointBalanceRejectedPairs++;
                continue;
            }
            // The geometric mean is stricter than the weaker endpoint for a
            // bright and dim pair. This matters for Pavac, where two real cells
            // can have very different brightness even when they are close.
            const float edgeReference = std::sqrt(std::max(
                0.0f,
                supportI * supportJ));
            if (edgeReference <= 1e-6f)
            {
                bridgeRejectedPairs++;
                continue;
            }
            const int steps = std::max(
                8,
                static_cast<int>(std::ceil(zDistanceSlices * 4.0f)));
            float bridgeMinimum = std::numeric_limits<float>::infinity();
            for (int step = 0; step <= steps; ++step)
            {
                const float t = static_cast<float>(step) / static_cast<float>(steps);
                const int x = static_cast<int>(std::lround(
                    cells[i].centerScaled.x +
                    t * (cells[j].centerScaled.x - cells[i].centerScaled.x)));
                const int y = static_cast<int>(std::lround(
                    cells[i].centerScaled.y +
                    t * (cells[j].centerScaled.y - cells[i].centerScaled.y)));
                const int z = static_cast<int>(std::lround(
                    cells[i].zForCsv + t * (cells[j].zForCsv - cells[i].zForCsv)));
                bridgeMinimum = std::min(bridgeMinimum, smoothedValue(x, y, z));
            }
            const float bridgeRatio = bridgeMinimum / edgeReference;
            if (!std::isfinite(bridgeRatio) || bridgeRatio < minBridgeRatio)
            {
                bridgeRejectedPairs++;
                continue;
            }
            const int rootI = findRoot(parent, static_cast<int>(i));
            const int rootJ = findRoot(parent, static_cast<int>(j));
            if (rootI == rootJ || groupSize[rootI] > 1 || groupSize[rootJ] > 1)
            {
                // Limit every merge group to one pair. A chain could otherwise
                // join three points whose total Z span exceeds the pair limit.
                chainRejectedPairs++;
                continue;
            }
            parent[rootJ] = rootI;
            groupSize[rootI] += groupSize[rootJ];
            mergedPairs++;
        }
    }

    if (mergedPairs == 0)
    {
        std::cout << "[CellLumen FinalAxialDuplicateMerge]"
                  << " enabled=1"
                  << " before=" << cells.size()
                  << " after=" << cells.size()
                  << " geometric_pairs=" << geometricPairs
                  << " same_peak_pairs=" << samePeakPairs
                  << " endpoint_balance_rejected_pairs=" << endpointBalanceRejectedPairs
                  << " bridge_rejected_pairs=" << bridgeRejectedPairs
                  << " chain_rejected_pairs=" << chainRejectedPairs
                  << " removed=0"
                  << std::endl;
        return cells;
    }

    std::map<int, std::vector<size_t>> groups;
    for (size_t i = 0; i < cells.size(); ++i)
    {
        groups[findRoot(parent, static_cast<int>(i))].push_back(i);
    }

    const float outputZScale =
        config.cellLumen.finalImageShapeRefineEnabled &&
        config.cellLumen.finalImageShapeOutputVoxelZScale > 0.0f
            ? config.cellLumen.finalImageShapeOutputVoxelZScale
            : effectiveZScaling();
    std::vector<DetectedCell> merged;
    merged.reserve(groups.size());
    int mergedGroups = 0;
    for (const auto &[root, members] : groups)
    {
        (void)root;
        size_t bestIndex = members.front();
        for (size_t memberIndex : members)
        {
            const float support = supportAtCenter(memberIndex);
            const float bestSupport = supportAtCenter(bestIndex);
            bool replace = support > bestSupport + 1e-5f;
            if (!replace && std::abs(support - bestSupport) <= 1e-5f)
            {
                const LocalPeak &peak = localPeak(memberIndex);
                const LocalPeak &bestPeak = localPeak(bestIndex);
                const auto peakDistanceSq = [outputZScale](
                    const DetectedCell &cell,
                    const LocalPeak &local) {
                    const float dx = cell.centerScaled.x - static_cast<float>(local.point.x);
                    const float dy = cell.centerScaled.y - static_cast<float>(local.point.y);
                    const float dz =
                        (cell.zForCsv - static_cast<float>(local.point.z)) * outputZScale;
                    return dx * dx + dy * dy + dz * dz;
                };
                const float distance = peakDistanceSq(cells[memberIndex], peak);
                const float bestDistance = peakDistanceSq(cells[bestIndex], bestPeak);
                replace = distance + 1e-5f < bestDistance;
                if (!replace && std::abs(distance - bestDistance) <= 1e-5f)
                {
                    replace = cells[memberIndex].meanIntensity > cells[bestIndex].meanIntensity;
                }
            }
            if (replace)
            {
                bestIndex = memberIndex;
            }
        }
        merged.push_back(cells[bestIndex]);
        if (members.size() > 1)
        {
            mergedGroups++;
        }
    }

    std::sort(merged.begin(), merged.end(), detectedCellCenterYxzLess);
    for (size_t i = 0; i < merged.size(); ++i)
    {
        merged[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        merged[i].zForCsv = merged[i].centerScaled.z / effectiveZScaling();
    }
    std::cout << "[CellLumen FinalAxialDuplicateMerge]"
              << " enabled=1"
              << " before=" << cells.size()
              << " after=" << merged.size()
              << " geometric_pairs=" << geometricPairs
              << " same_peak_pairs=" << samePeakPairs
              << " endpoint_balance_rejected_pairs=" << endpointBalanceRejectedPairs
              << " bridge_rejected_pairs=" << bridgeRejectedPairs
              << " chain_rejected_pairs=" << chainRejectedPairs
              << " merged_pairs=" << mergedPairs
              << " merged_groups=" << mergedGroups
              << " removed=" << (cells.size() - merged.size())
              << std::endl;
    return merged;
}

void CellLumen::refineFinalCellShapesFromImage(
    const std::vector<cv::Mat> &volume,
    std::vector<DetectedCell> &cells,
    bool onlyUnfittedCells,
    bool forceLegacyMode) const
{
    if (!config.cellLumen.finalImageShapeRefineEnabled ||
        volume.empty() ||
        volume.front().empty() ||
        cells.empty())
    {
        return;
    }

    // Centers and cell count are already final here. The fitting mask is owned
    // by the nearest final center, so nearby cells do not lend bright voxels to
    // each other. Only the three radii below are allowed to change.
    const float outputZScale = config.cellLumen.finalImageShapeOutputVoxelZScale > 0.0f
        ? config.cellLumen.finalImageShapeOutputVoxelZScale
        : effectiveZScaling();
    const float maskRadiusScale = std::max(
        0.10f,
        config.cellLumen.finalImageShapeMaskRadiusScale);
    const float thresholdQuantile = clampf(
        config.cellLumen.finalImageShapeThresholdQuantile,
        0.0f,
        1.0f);
    const float weightExponent = std::max(
        0.10f,
        config.cellLumen.finalImageShapeWeightExponent);
    const float radiusSigmaScale = std::max(
        0.10f,
        config.cellLumen.finalImageShapeRadiusSigmaScale);
    const int minVoxels = std::max(3, config.cellLumen.finalImageShapeMinVoxels);
    const float minRadiusRatio = std::max(
        0.01f,
        config.cellLumen.finalImageShapeMinRadiusRatio);
    const float maxRadiusRatio = std::max(
        minRadiusRatio,
        config.cellLumen.finalImageShapeMaxRadiusRatio);
    const bool stableConnectedSupportEnabled =
        config.cellLumen.finalImageShapeStableConnectedSupportEnabled &&
        !forceLegacyMode;
    const bool stableSupportPcaEnabled =
        stableConnectedSupportEnabled &&
        config.cellLumen.finalImageShapeStableSupportPcaEnabled;
    const bool stableSupportPcaLongAxisFirstEnabled =
        stableSupportPcaEnabled &&
        config.cellLumen.finalImageShapeStableSupportPcaLongAxisFirstEnabled;
    const bool stableSupportPcaShortAxisFirstEnabled =
        stableSupportPcaEnabled &&
        config.cellLumen.finalImageShapeStableSupportPcaShortAxisFirstEnabled;
    const bool pcaShortAxisPreserveInPlaneAxesEnabled =
        stableSupportPcaShortAxisFirstEnabled &&
        config.cellLumen.finalImageShapePcaShortAxisPreserveInPlaneAxesEnabled;
    const bool verifiedPeakSeedCentroidEnabled =
        stableConnectedSupportEnabled &&
        config.cellLumen.finalImageShapeVerifiedPeakSeedCentroidEnabled;
    const bool pcaDiagnosticsEnabled =
        stableSupportPcaEnabled &&
        config.cellLumen.finalImageShapePcaDiagnosticsEnabled;
    const float pcaMinAdjacentEigenGapFraction = clampf(
        config.cellLumen.finalImageShapePcaMinAdjacentEigenGapFraction,
        0.0f,
        0.999f);
    const float pcaMinStableAxisDot = clampf(
        config.cellLumen.finalImageShapePcaMinStableAxisDot,
        0.0f,
        1.0f);
    const float pcaLongAxisMinStableLevelFraction = clampf(
        config.cellLumen.finalImageShapePcaLongAxisMinStableLevelFraction,
        0.0f,
        1.0f);
    const float pcaShortAxisMinStableLevelFraction = clampf(
        config.cellLumen.finalImageShapePcaShortAxisMinStableLevelFraction,
        0.0f,
        1.0f);
    const bool supportLevelDiagnosticsEnabled =
        stableConnectedSupportEnabled &&
        config.cellLumen.finalImageShapeSupportLevelDiagnosticsEnabled;
    const bool relativeSeedContrastEnabled =
        stableConnectedSupportEnabled &&
        config.cellLumen.finalImageShapeSupportRelativeSeedContrastEnabled;
    const float relativeSeedContrastFraction = clampf(
        config.cellLumen.finalImageShapeSupportRelativeSeedContrastFraction,
        0.0f,
        1.0f);
    const float supportMaskRadiusScale = std::max(
        0.10f,
        config.cellLumen.finalImageShapeSupportMaskRadiusScale);
    const int supportMinVoxels = std::max(
        3,
        config.cellLumen.finalImageShapeSupportMinVoxels);
    const float supportMinRadiusRatio = std::max(
        0.01f,
        config.cellLumen.finalImageShapeSupportMinRadiusRatio);
    const float supportMaxRadiusRatio = std::max(
        supportMinRadiusRatio,
        config.cellLumen.finalImageShapeSupportMaxRadiusRatio);
    const float supportShellInnerRatio = clampf(
        config.cellLumen.finalImageShapeSupportShellInnerRadiusRatio,
        0.10f,
        0.98f);
    const float supportSeedRadiusRatio = clampf(
        config.cellLumen.finalImageShapeSupportSeedRadiusRatio,
        0.01f,
        1.0f);
    const float supportMinNoiseMultiplier = std::max(
        0.0f,
        config.cellLumen.finalImageShapeSupportMinNoiseMultiplier);
    const float supportMaxNoiseMultiplier = std::max(
        supportMinNoiseMultiplier,
        config.cellLumen.finalImageShapeSupportMaxNoiseMultiplier);
    const int supportThresholdSteps = std::max(
        2,
        config.cellLumen.finalImageShapeSupportThresholdSteps);
    const int pcaMinStableLevels = std::clamp(
        config.cellLumen.finalImageShapePcaMinStableLevels,
        2,
        supportThresholdSteps);
    const float supportMinLargestFraction = clampf(
        config.cellLumen.finalImageShapeSupportMinLargestComponentFraction,
        0.01f,
        1.0f);
    const float supportBoundaryMarginRatio = clampf(
        config.cellLumen.finalImageShapeSupportBoundaryMarginRatio,
        0.0f,
        0.50f);
    const float supportMaxBoundaryFraction = clampf(
        config.cellLumen.finalImageShapeSupportMaxBoundaryFraction,
        0.0f,
        1.0f);
    const float supportMaxStableAxisChange = std::max(
        0.0f,
        config.cellLumen.finalImageShapeSupportMaxStableAxisChange);
    const int supportMinStableLevels = std::clamp(
        config.cellLumen.finalImageShapeSupportMinStableLevels,
        2,
        supportThresholdSteps);
    const float supportMaxCentroidShiftRadiusRatio = std::max(
        0.0f,
        config.cellLumen.finalImageShapeSupportMaxCentroidShiftRadiusRatio);
    const float verifiedPeakSeedMaxCentroidShiftRadiusRatio = std::max(
        supportMaxCentroidShiftRadiusRatio,
        config.cellLumen
            .finalImageShapeVerifiedPeakSeedMaxCentroidShiftRadiusRatio);
    const float supportRadiusSigmaScale = std::max(
        0.10f,
        config.cellLumen.finalImageShapeSupportRadiusSigmaScale);
    const float supportApertureExpansionRatio = std::max(
        1.0f,
        config.cellLumen.finalImageShapeSupportApertureExpansionRatio);
    const int supportMaxApertureRetries = std::max(
        0,
        config.cellLumen.finalImageShapeSupportMaxApertureRetries);
    const bool neighborConstraintEnabled =
        config.cellLumen.finalImageShapeNeighborConstraintEnabled &&
        !forceLegacyMode;
    const float neighborAllowedOverlapFraction = clampf(
        config.cellLumen.finalImageShapeNeighborAllowedOverlapFraction,
        0.0f,
        0.95f);
    const float neighborMinUniformScale = clampf(
        config.cellLumen.finalImageShapeNeighborMinUniformScale,
        0.01f,
        1.0f);
    const bool neighborVolumeRetentionGuardEnabled =
        neighborConstraintEnabled &&
        config.cellLumen.finalImageShapeNeighborVolumeRetentionGuardEnabled;
    const float neighborMinVolumeRetentionFraction = clampf(
        config.cellLumen.finalImageShapeNeighborMinVolumeRetentionFraction,
        0.01f,
        1.0f);
    const bool directionalNeighborConstraintEnabled =
        neighborConstraintEnabled &&
        config.cellLumen.finalImageShapeDirectionalNeighborConstraintEnabled;
    const int directionalNeighborMaxIterations = std::max(
        1,
        config.cellLumen.finalImageShapeDirectionalNeighborMaxIterations);
    const float directionalNeighborTolerance = std::max(
        1.0e-7f,
        config.cellLumen.finalImageShapeDirectionalNeighborTolerance);

    std::vector<cv::Point3f> shapeCenters;
    shapeCenters.reserve(cells.size());
    for (const DetectedCell &cell : cells)
    {
        shapeCenters.emplace_back(
            cell.centerScaled.x,
            cell.centerScaled.y,
            cell.zForCsv * outputZScale);
    }

    struct VerifiedPairWatershedOwnership
    {
        std::array<size_t, 2> members{};
        int x0 = 0;
        int y0 = 0;
        int z0 = 0;
        int sizeX = 0;
        int sizeY = 0;
        int sizeZ = 0;
        std::vector<std::uint8_t> labels;

        int memberLabel(size_t cellIndex) const
        {
            if (members[0] == cellIndex) return 0;
            if (members[1] == cellIndex) return 1;
            return -1;
        }

        int labelAt(int x, int y, int z) const
        {
            const int lx = x - x0;
            const int ly = y - y0;
            const int lz = z - z0;
            if (lx < 0 || lx >= sizeX || ly < 0 || ly >= sizeY ||
                lz < 0 || lz >= sizeZ)
            {
                return -1;
            }
            const size_t flat =
                (static_cast<size_t>(lz) * static_cast<size_t>(sizeY) +
                 static_cast<size_t>(ly)) * static_cast<size_t>(sizeX) +
                static_cast<size_t>(lx);
            const std::uint8_t label = labels[flat];
            return label <= 1 ? static_cast<int>(label) : -1;
        }
    };
    std::vector<VerifiedPairWatershedOwnership> verifiedPairWatersheds;
    if (stableConnectedSupportEnabled &&
        config.cellLumen.finalImageShapeVerifiedPairWatershedOwnershipEnabled)
    {
        std::map<int, std::vector<size_t>> pairMembers;
        for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
        {
            if (cells[cellIndex].verifiedRescuePairId >= 0 &&
                cells[cellIndex].verifiedPeakAnchorValid)
            {
                pairMembers[cells[cellIndex].verifiedRescuePairId].push_back(
                    cellIndex);
            }
        }
        const float watershedRadiusScale = std::max(
            1.0f,
            config.cellLumen.finalImageShapeVerifiedPairWatershedRadiusScale);
        for (const auto &[pairId, members] : pairMembers)
        {
            (void)pairId;
            if (members.size() != 2)
            {
                continue;
            }
            const size_t firstIndex = members[0];
            const size_t secondIndex = members[1];
            const cv::Point3f midpoint = 0.5f *
                (shapeCenters[firstIndex] + shapeCenters[secondIndex]);
            const float centerDistance = std::sqrt(std::max(
                1.0e-12f,
                squaredDistance(shapeCenters[firstIndex],
                                shapeCenters[secondIndex])));
            const float largestPriorRadius = std::max({
                cells[firstIndex].majorRadius,
                cells[firstIndex].bRadius,
                cells[firstIndex].minorRadius,
                cells[secondIndex].majorRadius,
                cells[secondIndex].bRadius,
                cells[secondIndex].minorRadius});
            const float watershedRadius = watershedRadiusScale * std::max(
                largestPriorRadius,
                0.75f * centerDistance);
            VerifiedPairWatershedOwnership ownership;
            ownership.members = {firstIndex, secondIndex};
            ownership.x0 = std::max(
                0, static_cast<int>(std::floor(midpoint.x - watershedRadius)));
            const int x1 = std::min(
                volume.front().cols - 1,
                static_cast<int>(std::ceil(midpoint.x + watershedRadius)));
            ownership.y0 = std::max(
                0, static_cast<int>(std::floor(midpoint.y - watershedRadius)));
            const int y1 = std::min(
                volume.front().rows - 1,
                static_cast<int>(std::ceil(midpoint.y + watershedRadius)));
            ownership.z0 = std::max(
                0,
                static_cast<int>(std::floor(
                    (midpoint.z - watershedRadius) / outputZScale)));
            const int z1 = std::min(
                static_cast<int>(volume.size()) - 1,
                static_cast<int>(std::ceil(
                    (midpoint.z + watershedRadius) / outputZScale)));
            ownership.sizeX = x1 - ownership.x0 + 1;
            ownership.sizeY = y1 - ownership.y0 + 1;
            ownership.sizeZ = z1 - ownership.z0 + 1;
            if (ownership.sizeX <= 0 || ownership.sizeY <= 0 ||
                ownership.sizeZ <= 0)
            {
                continue;
            }
            const size_t voxelCount =
                static_cast<size_t>(ownership.sizeX) *
                static_cast<size_t>(ownership.sizeY) *
                static_cast<size_t>(ownership.sizeZ);
            ownership.labels.assign(voxelCount, 255);
            std::vector<float> bestBottleneck(
                voxelCount, -std::numeric_limits<float>::infinity());
            std::vector<float> bestPathLength(
                voxelCount, std::numeric_limits<float>::infinity());
            struct WatershedNode
            {
                float bottleneck = 0.0f;
                float pathLength = 0.0f;
                size_t flat = 0;
                std::uint8_t label = 0;
            };
            const auto lowerPriority = [](const WatershedNode &lhs,
                                          const WatershedNode &rhs) {
                if (std::abs(lhs.bottleneck - rhs.bottleneck) > 1.0e-6f)
                {
                    return lhs.bottleneck < rhs.bottleneck;
                }
                if (std::abs(lhs.pathLength - rhs.pathLength) > 1.0e-6f)
                {
                    return lhs.pathLength > rhs.pathLength;
                }
                return lhs.label > rhs.label;
            };
            std::priority_queue<
                WatershedNode,
                std::vector<WatershedNode>,
                decltype(lowerPriority)> frontier(lowerPriority);
            const auto flatIndex = [&](int x, int y, int z) {
                return
                    (static_cast<size_t>(z - ownership.z0) *
                         static_cast<size_t>(ownership.sizeY) +
                     static_cast<size_t>(y - ownership.y0)) *
                        static_cast<size_t>(ownership.sizeX) +
                    static_cast<size_t>(x - ownership.x0);
            };
            for (int label = 0; label < 2; ++label)
            {
                const cv::Point3f seed = shapeCenters[
                    ownership.members[static_cast<size_t>(label)]];
                const int sx = std::clamp(
                    static_cast<int>(std::lround(seed.x)), ownership.x0, x1);
                const int sy = std::clamp(
                    static_cast<int>(std::lround(seed.y)), ownership.y0, y1);
                const int sz = std::clamp(
                    static_cast<int>(std::lround(seed.z / outputZScale)),
                    ownership.z0,
                    z1);
                const size_t flat = flatIndex(sx, sy, sz);
                bestBottleneck[flat] = std::numeric_limits<float>::infinity();
                bestPathLength[flat] = 0.0f;
                ownership.labels[flat] = static_cast<std::uint8_t>(label);
                frontier.push({bestBottleneck[flat], 0.0f, flat,
                               static_cast<std::uint8_t>(label)});
            }
            constexpr std::array<std::array<int, 3>, 6> offsets{{
                {{-1, 0, 0}}, {{1, 0, 0}}, {{0, -1, 0}},
                {{0, 1, 0}}, {{0, 0, -1}}, {{0, 0, 1}}
            }};
            while (!frontier.empty())
            {
                const WatershedNode node = frontier.top();
                frontier.pop();
                if (node.bottleneck + 1.0e-6f < bestBottleneck[node.flat] ||
                    node.pathLength > bestPathLength[node.flat] + 1.0e-6f ||
                    ownership.labels[node.flat] != node.label)
                {
                    continue;
                }
                const int lx = static_cast<int>(
                    node.flat % static_cast<size_t>(ownership.sizeX));
                const size_t yz = node.flat /
                    static_cast<size_t>(ownership.sizeX);
                const int ly = static_cast<int>(
                    yz % static_cast<size_t>(ownership.sizeY));
                const int lz = static_cast<int>(
                    yz / static_cast<size_t>(ownership.sizeY));
                const int x = ownership.x0 + lx;
                const int y = ownership.y0 + ly;
                const int z = ownership.z0 + lz;
                for (const auto &offset : offsets)
                {
                    const int nx = x + offset[0];
                    const int ny = y + offset[1];
                    const int nz = z + offset[2];
                    if (nx < ownership.x0 || nx > x1 ||
                        ny < ownership.y0 || ny > y1 ||
                        nz < ownership.z0 || nz > z1)
                    {
                        continue;
                    }
                    const cv::Point3f physicalPoint(
                        static_cast<float>(nx),
                        static_cast<float>(ny),
                        static_cast<float>(nz) * outputZScale);
                    if (squaredDistance(physicalPoint, midpoint) >
                        watershedRadius * watershedRadius)
                    {
                        continue;
                    }
                    const float value =
                        volume[static_cast<size_t>(nz)].ptr<float>(ny)[nx];
                    if (!std::isfinite(value))
                    {
                        continue;
                    }
                    const float candidateBottleneck = std::min(
                        node.bottleneck, value);
                    const float stepLength = offset[2] == 0
                        ? 1.0f
                        : outputZScale;
                    const float candidatePathLength =
                        node.pathLength + stepLength;
                    const size_t neighborFlat = flatIndex(nx, ny, nz);
                    const bool betterBottleneck = candidateBottleneck >
                        bestBottleneck[neighborFlat] + 1.0e-6f;
                    const bool equalBottleneckShorterPath =
                        std::abs(candidateBottleneck -
                                 bestBottleneck[neighborFlat]) <= 1.0e-6f &&
                        candidatePathLength + 1.0e-6f <
                            bestPathLength[neighborFlat];
                    if (!betterBottleneck && !equalBottleneckShorterPath)
                    {
                        continue;
                    }
                    bestBottleneck[neighborFlat] = candidateBottleneck;
                    bestPathLength[neighborFlat] = candidatePathLength;
                    ownership.labels[neighborFlat] = node.label;
                    frontier.push({candidateBottleneck,
                                   candidatePathLength,
                                   neighborFlat,
                                   node.label});
                }
            }
            std::cout << "[CellLumen VerifiedPairWatershedOwnership]"
                      << " pair_members=(" << firstIndex << ','
                      << secondIndex << ')'
                      << " roi_voxels=" << voxelCount
                      << " radius=" << watershedRadius
                      << std::endl;
            verifiedPairWatersheds.push_back(std::move(ownership));
        }
    }

    struct ShapeSample
    {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float value = 0.0f;
        float centerDistanceSq = 0.0f;
        int gridX = 0;
        int gridY = 0;
        int gridZ = 0;
    };

    int fittedCells = 0;
    int fallbackCells = 0;
    int preservedFittedCells = 0;
    int stableSupportFittedCells = 0;
    int stableSupportFallbackCells = 0;
    int stableSupportBoundaryRejectedCells = 0;
    int pcaAcceptedCells = 0;
    int pcaFullBasisAcceptedCells = 0;
    int pcaLongAxisOnlyAcceptedCells = 0;
    int pcaShortAxisOnlyAcceptedCells = 0;
    int pcaRejectedCells = 0;
    std::vector<float> volumeRatios;
    volumeRatios.reserve(cells.size());
    std::vector<bool> fittedThisCall(cells.size(), false);
    std::vector<float> oldVolumeProducts(cells.size(), 0.0f);
    std::vector<cv::Point3f> verifiedPeakSupportCentroids(
        cells.size(), cv::Point3f());
    std::vector<bool> verifiedPeakSupportCentroidValid(cells.size(), false);
    for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
    {
        DetectedCell &cell = cells[cellIndex];
        // A connected-body merge marks only its newly created representative
        // as unfitted. Repeating the covariance fit on every untouched cell
        // makes the fit non-idempotent because the second aperture is derived
        // from already shrunken axes. This opt-in mode preserves the first fit
        // and measures only the cells whose center or membership really changed.
        if (onlyUnfittedCells && cell.finalImageShapeFitted)
        {
            ++preservedFittedCells;
            continue;
        }
        cell.finalImageShapeFitted = false;
        const float oldA = std::max(0.01f, cell.majorRadius);
        const float oldB = std::max(0.01f, cell.bRadius);
        const float oldC = std::max(0.01f, cell.minorRadius);
        oldVolumeProducts[cellIndex] = oldA * oldB * oldC;
        const float legacyBaseMaskRadius =
            maskRadiusScale * std::max({oldA, oldB, oldC});
        const float supportBaseMaskRadius =
            supportMaskRadiusScale * std::max({oldA, oldB, oldC});
        const float baseMaskRadius = stableConnectedSupportEnabled
            ? supportBaseMaskRadius
            : legacyBaseMaskRadius;
        const cv::Point3f center = shapeCenters[cellIndex];
        std::vector<ShapeSample> samples;
        int gridSizeX = 0;
        int gridSizeY = 0;
        int gridSizeZ = 0;
        bool gridClippedXLow = false;
        bool gridClippedXHigh = false;
        bool gridClippedYLow = false;
        bool gridClippedYHigh = false;
        bool gridClippedZLow = false;
        bool gridClippedZHigh = false;

        const auto collectOwnedSamples = [&](float maskRadius) {
            const float maskRadiusSq = maskRadius * maskRadius;
            gridClippedXLow = center.x - maskRadius < 0.0f;
            gridClippedXHigh = center.x + maskRadius >
                static_cast<float>(volume.front().cols - 1);
            gridClippedYLow = center.y - maskRadius < 0.0f;
            gridClippedYHigh = center.y + maskRadius >
                static_cast<float>(volume.front().rows - 1);
            gridClippedZLow = center.z - maskRadius < 0.0f;
            gridClippedZHigh = center.z + maskRadius >
                static_cast<float>(volume.size() - 1) * outputZScale;
            std::vector<size_t> nearbyCenters;
            nearbyCenters.reserve(16);
            const float neighborLimitSq = 4.0f * maskRadiusSq;
            for (size_t otherIndex = 0; otherIndex < shapeCenters.size(); ++otherIndex)
            {
                if (otherIndex != cellIndex &&
                    squaredDistance(center, shapeCenters[otherIndex]) <= neighborLimitSq)
                {
                    nearbyCenters.push_back(otherIndex);
                }
            }
            const VerifiedPairWatershedOwnership *pairWatershed = nullptr;
            int pairWatershedLabel = -1;
            for (const VerifiedPairWatershedOwnership &candidate :
                 verifiedPairWatersheds)
            {
                const int label = candidate.memberLabel(cellIndex);
                if (label >= 0)
                {
                    pairWatershed = &candidate;
                    pairWatershedLabel = label;
                    break;
                }
            }

            const int x0 = std::max(
                0, static_cast<int>(std::floor(center.x - maskRadius)));
            const int x1 = std::min(
                volume.front().cols - 1,
                static_cast<int>(std::ceil(center.x + maskRadius)));
            const int y0 = std::max(
                0, static_cast<int>(std::floor(center.y - maskRadius)));
            const int y1 = std::min(
                volume.front().rows - 1,
                static_cast<int>(std::ceil(center.y + maskRadius)));
            const int z0 = std::max(
                0,
                static_cast<int>(std::floor((center.z - maskRadius) / outputZScale)));
            const int z1 = std::min(
                static_cast<int>(volume.size()) - 1,
                static_cast<int>(std::ceil((center.z + maskRadius) / outputZScale)));

            gridSizeX = std::max(0, x1 - x0 + 1);
            gridSizeY = std::max(0, y1 - y0 + 1);
            gridSizeZ = std::max(0, z1 - z0 + 1);
            samples.clear();
            samples.reserve(static_cast<size_t>(gridSizeX) *
                            static_cast<size_t>(gridSizeY) *
                            static_cast<size_t>(gridSizeZ));
            for (int z = z0; z <= z1; ++z)
            {
                const cv::Mat &slice = volume[static_cast<size_t>(z)];
                const float physicalZ = static_cast<float>(z) * outputZScale;
                for (int y = y0; y <= y1; ++y)
                {
                    const float *row = slice.ptr<float>(y);
                    for (int x = x0; x <= x1; ++x)
                    {
                        const cv::Point3f point(
                            static_cast<float>(x),
                            static_cast<float>(y),
                            physicalZ);
                        const float ownDistanceSq = squaredDistance(point, center);
                        if (ownDistanceSq > maskRadiusSq)
                        {
                            continue;
                        }

                        bool owned = true;
                        for (size_t otherIndex : nearbyCenters)
                        {
                            if (pairWatershed != nullptr &&
                                pairWatershed->memberLabel(otherIndex) >= 0)
                            {
                                const int watershedLabel =
                                    pairWatershed->labelAt(x, y, z);
                                if (watershedLabel >= 0 &&
                                    watershedLabel != pairWatershedLabel)
                                {
                                    owned = false;
                                    break;
                                }
                                // A valid marker-watershed label replaces the
                                // Euclidean bisector only for this verified
                                // pair. Other final centers retain the exact
                                // historical nearest-center ownership below.
                                if (watershedLabel >= 0)
                                {
                                    continue;
                                }
                            }
                            const float otherDistanceSq = squaredDistance(
                                point, shapeCenters[otherIndex]);
                            if (otherDistanceSq + 1e-5f < ownDistanceSq ||
                                (std::abs(otherDistanceSq - ownDistanceSq) <= 1e-5f &&
                                 otherIndex < cellIndex))
                            {
                                owned = false;
                                break;
                            }
                        }
                        const float value = row[x];
                        if (owned && std::isfinite(value))
                        {
                            samples.push_back({point.x,
                                               point.y,
                                               point.z,
                                               value,
                                               ownDistanceSq,
                                               x - x0,
                                               y - y0,
                                               z - z0});
                        }
                    }
                }
            }
        };

        // This lambda deliberately preserves the historical percentile and
        // intensity-weighted covariance calculation. It is the complete path
        // while the new switch is false and the safe fallback when normalized
        // connected support has no stable boundary.
        const auto fitLegacyCovariance = [&](float &fittedA,
                                             float &fittedB,
                                             float &fittedC) {
            if (static_cast<int>(samples.size()) < minVoxels)
            {
                return false;
            }
            std::vector<float> intensities;
            intensities.reserve(samples.size());
            for (const ShapeSample &sample : samples)
            {
                intensities.push_back(sample.value);
            }
            const float localThreshold = percentileFromValues(
                std::move(intensities), thresholdQuantile);

            double weightSum = 0.0;
            double weightedX = 0.0;
            double weightedY = 0.0;
            double weightedZ = 0.0;
            int supportVoxels = 0;
            for (const ShapeSample &sample : samples)
            {
                const float excess = std::max(0.0f, sample.value - localThreshold);
                if (excess <= 0.0f)
                {
                    continue;
                }
                const double weight = std::abs(weightExponent - 1.0f) < 1e-5f
                    ? static_cast<double>(excess)
                    : std::pow(static_cast<double>(excess),
                               static_cast<double>(weightExponent));
                weightSum += weight;
                weightedX += weight * static_cast<double>(sample.x);
                weightedY += weight * static_cast<double>(sample.y);
                weightedZ += weight * static_cast<double>(sample.z);
                ++supportVoxels;
            }
            if (supportVoxels < minVoxels || weightSum <= 1e-8)
            {
                return false;
            }

            const double meanX = weightedX / weightSum;
            const double meanY = weightedY / weightSum;
            const double meanZ = weightedZ / weightSum;
            double varianceX = 0.0;
            double varianceY = 0.0;
            double varianceZ = 0.0;
            for (const ShapeSample &sample : samples)
            {
                const float excess = std::max(0.0f, sample.value - localThreshold);
                if (excess <= 0.0f)
                {
                    continue;
                }
                const double weight = std::abs(weightExponent - 1.0f) < 1e-5f
                    ? static_cast<double>(excess)
                    : std::pow(static_cast<double>(excess),
                               static_cast<double>(weightExponent));
                const double dx = static_cast<double>(sample.x) - meanX;
                const double dy = static_cast<double>(sample.y) - meanY;
                const double dz = static_cast<double>(sample.z) - meanZ;
                varianceX += weight * dx * dx;
                varianceY += weight * dy * dy;
                varianceZ += weight * dz * dz;
            }

            fittedA = radiusSigmaScale * static_cast<float>(
                std::sqrt(std::max(0.0, varianceX / weightSum)));
            fittedB = radiusSigmaScale * static_cast<float>(
                std::sqrt(std::max(0.0, varianceY / weightSum)));
            fittedC = radiusSigmaScale * static_cast<float>(
                std::sqrt(std::max(0.0, varianceZ / weightSum)));
            return std::isfinite(fittedA) &&
                   std::isfinite(fittedB) &&
                   std::isfinite(fittedC);
        };

        float fittedA = 0.0f;
        float fittedB = 0.0f;
        float fittedC = 0.0f;
        bool fitAvailable = false;
        bool usedStableSupport = false;
        bool boundaryRejectedForCell = false;
        int acceptedSupportLevel = -1;
        int acceptedSupportVoxels = 0;
        float acceptedNoiseMultiplier = 0.0f;
        float acceptedSeedNoiseRatio =
            std::numeric_limits<float>::quiet_NaN();
        float acceptedTargetNoiseMultiplier =
            std::numeric_limits<float>::quiet_NaN();
        cv::Point3f acceptedSupportCentroid;
        int acceptedApertureAttempt = 0;
        bool pcaAcceptedForCell = false;
        bool pcaFullBasisAcceptedForCell = false;
        bool pcaLongAxisOnlyAcceptedForCell = false;
        bool pcaShortAxisOnlyAcceptedForCell = false;
        float acceptedPcaGap01 = 0.0f;
        float acceptedPcaGap12 = 0.0f;
        float acceptedPcaMinAxisDot = 0.0f;
        int acceptedPcaStableLevels = 0;
        float acceptedPcaMinLongAxisDot = 0.0f;
        int acceptedPcaLongAxisValidLevels = 0;
        int acceptedPcaLongAxisStableLevels = 0;
        float acceptedPcaLongAxisStableLevelFraction = 0.0f;
        float acceptedPcaMinShortAxisDot = 1.0f;
        int acceptedPcaShortAxisValidLevels = 0;
        int acceptedPcaShortAxisStableLevels = 0;
        float acceptedPcaShortAxisStableLevelFraction = 0.0f;
        cv::Matx33d acceptedPcaRotation = cv::Matx33d::eye();

        if (stableConnectedSupportEnabled)
        {
            struct SupportLevelFit
            {
                bool valid = false;
                float noiseMultiplier = 0.0f;
                float radiusA = 0.0f;
                float radiusB = 0.0f;
                float radiusC = 0.0f;
                // The legacy stable-run selector continues to use the three
                // world-axis radii above. Full covariance is recorded beside
                // it only for the default-off PCA decision, so support choice
                // remains byte compatible when PCA is disabled.
                bool pcaValid = false;
                cv::Vec3d pcaEigenvalues{0.0, 0.0, 0.0};
                cv::Matx33d pcaRotation = cv::Matx33d::eye();
                float centroidX = 0.0f;
                float centroidY = 0.0f;
                float centroidZ = 0.0f;
                float centroidShift = 0.0f;
                float diagnosticRadiusA =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticRadiusB =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticRadiusC =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticCentroidShift =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticCentroidX =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticCentroidY =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticCentroidZ =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticBoundaryFraction =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticBoundaryGradientMedian =
                    std::numeric_limits<float>::quiet_NaN();
                float diagnosticBoundaryGradientNoiseRatio =
                    std::numeric_limits<float>::quiet_NaN();
                int voxels = 0;
            };

            for (int apertureAttempt = 0;
                 apertureAttempt <= supportMaxApertureRetries;
                 ++apertureAttempt)
            {
                const float apertureScale = std::pow(
                    supportApertureExpansionRatio,
                    static_cast<float>(apertureAttempt));
                const float maskRadius = baseMaskRadius * apertureScale;
                collectOwnedSamples(maskRadius);
                if (static_cast<int>(samples.size()) < supportMinVoxels)
                {
                    if (apertureAttempt < supportMaxApertureRetries)
                    {
                        continue;
                    }
                    break;
                }

                std::vector<float> shellValues;
                const float shellInnerRadiusSq =
                    supportShellInnerRatio * supportShellInnerRatio *
                    maskRadius * maskRadius;
                for (const ShapeSample &sample : samples)
                {
                    if (sample.centerDistanceSq >= shellInnerRadiusSq)
                    {
                        shellValues.push_back(sample.value);
                    }
                }
                if (shellValues.size() < 16)
                {
                    if (apertureAttempt < supportMaxApertureRetries)
                    {
                        continue;
                    }
                    break;
                }

                const float localBackground = percentileFromValues(shellValues, 0.50f);
                std::vector<float> absoluteDeviations;
                absoluteDeviations.reserve(shellValues.size());
                for (float value : shellValues)
                {
                    absoluteDeviations.push_back(std::abs(value - localBackground));
                }
                const float madNoise = 1.4826f * percentileFromValues(
                    std::move(absoluteDeviations), 0.50f);
                const float q1 = percentileFromValues(shellValues, 0.25f);
                const float q3 = percentileFromValues(std::move(shellValues), 0.75f);
                const float iqrNoise = std::max(0.0f, q3 - q1) / 1.349f;
                // MAD is stable for a clean shell while IQR is safer when a
                // cell edge contaminates part of it. Taking the larger robust
                // estimate avoids turning a tiny nonzero MAD into an overly
                // permissive threshold.
                const float localNoise = std::max(madNoise, iqrNoise);
                if (!std::isfinite(localNoise) || localNoise <= 1.0e-7f)
                {
                    if (apertureAttempt < supportMaxApertureRetries)
                    {
                        continue;
                    }
                    break;
                }

                const size_t gridVoxelCount =
                    static_cast<size_t>(gridSizeX) *
                    static_cast<size_t>(gridSizeY) *
                    static_cast<size_t>(gridSizeZ);
                std::vector<int> sampleAtGrid(gridVoxelCount, -1);
                const auto flatGridIndex = [&](int gx, int gy, int gz) {
                    return (static_cast<size_t>(gz) *
                                static_cast<size_t>(gridSizeY) +
                            static_cast<size_t>(gy)) *
                                static_cast<size_t>(gridSizeX) +
                            static_cast<size_t>(gx);
                };
                for (size_t sampleIndex = 0; sampleIndex < samples.size(); ++sampleIndex)
                {
                    const ShapeSample &sample = samples[sampleIndex];
                    sampleAtGrid[flatGridIndex(
                        sample.gridX, sample.gridY, sample.gridZ)] =
                        static_cast<int>(sampleIndex);
                }

                const float seedRadiusSq =
                    supportSeedRadiusRatio * supportSeedRadiusRatio *
                    maskRadius * maskRadius;
                int seedSampleIndex = -1;
                for (size_t sampleIndex = 0; sampleIndex < samples.size(); ++sampleIndex)
                {
                    const ShapeSample &sample = samples[sampleIndex];
                    if (sample.centerDistanceSq > seedRadiusSq)
                    {
                        continue;
                    }
                    if (seedSampleIndex < 0 ||
                        sample.value > samples[static_cast<size_t>(seedSampleIndex)].value ||
                        (sample.value == samples[static_cast<size_t>(seedSampleIndex)].value &&
                         sample.centerDistanceSq <
                             samples[static_cast<size_t>(seedSampleIndex)].centerDistanceSq))
                    {
                        seedSampleIndex = static_cast<int>(sampleIndex);
                    }
                }
                if (seedSampleIndex < 0)
                {
                    if (apertureAttempt < supportMaxApertureRetries)
                    {
                        continue;
                    }
                    break;
                }

                const float seedValue =
                    samples[static_cast<size_t>(seedSampleIndex)].value;
                const float seedNoiseRatio =
                    (seedValue - localBackground) / localNoise;
                const float targetNoiseMultiplier = clampf(
                    relativeSeedContrastFraction * seedNoiseRatio,
                    supportMinNoiseMultiplier,
                    supportMaxNoiseMultiplier);

                std::vector<SupportLevelFit> levelFits(
                    static_cast<size_t>(supportThresholdSteps));
                bool boundaryRejectedThisAttempt = false;
                int firstBoundaryRejectedLevel = -1;
                constexpr std::array<std::array<int, 3>, 6> neighborOffsets{{
                    {{-1, 0, 0}}, {{1, 0, 0}}, {{0, -1, 0}},
                    {{0, 1, 0}}, {{0, 0, -1}}, {{0, 0, 1}}
                }};
                for (int level = 0; level < supportThresholdSteps; ++level)
                {
                    const float levelFraction = supportThresholdSteps == 1
                        ? 0.0f
                        : static_cast<float>(level) /
                              static_cast<float>(supportThresholdSteps - 1);
                    const float noiseMultiplier = supportMaxNoiseMultiplier -
                        levelFraction *
                            (supportMaxNoiseMultiplier - supportMinNoiseMultiplier);
                    const float threshold =
                        localBackground + noiseMultiplier * localNoise;
                    SupportLevelFit &levelFit =
                        levelFits[static_cast<size_t>(level)];
                    levelFit.noiseMultiplier = noiseMultiplier;
                    if (samples[static_cast<size_t>(seedSampleIndex)].value < threshold)
                    {
                        continue;
                    }

                    int allAboveThreshold = 0;
                    for (const ShapeSample &sample : samples)
                    {
                        if (sample.value >= threshold)
                        {
                            ++allAboveThreshold;
                        }
                    }
                    if (allAboveThreshold < supportMinVoxels)
                    {
                        continue;
                    }

                    std::vector<std::uint8_t> visited(samples.size(), 0);
                    std::queue<int> supportQueue;
                    supportQueue.push(seedSampleIndex);
                    visited[static_cast<size_t>(seedSampleIndex)] = 1;
                    std::vector<int> component;
                    component.reserve(static_cast<size_t>(allAboveThreshold));
                    while (!supportQueue.empty())
                    {
                        const int currentIndex = supportQueue.front();
                        supportQueue.pop();
                        component.push_back(currentIndex);
                        const ShapeSample &current =
                            samples[static_cast<size_t>(currentIndex)];
                        for (const auto &offset : neighborOffsets)
                        {
                            const int nx = current.gridX + offset[0];
                            const int ny = current.gridY + offset[1];
                            const int nz = current.gridZ + offset[2];
                            if (nx < 0 || nx >= gridSizeX ||
                                ny < 0 || ny >= gridSizeY ||
                                nz < 0 || nz >= gridSizeZ)
                            {
                                continue;
                            }
                            const int neighborSample = sampleAtGrid[
                                flatGridIndex(nx, ny, nz)];
                            if (neighborSample < 0 ||
                                visited[static_cast<size_t>(neighborSample)] ||
                                samples[static_cast<size_t>(neighborSample)].value < threshold)
                            {
                                continue;
                            }
                            visited[static_cast<size_t>(neighborSample)] = 1;
                            supportQueue.push(neighborSample);
                        }
                    }

                    levelFit.voxels = static_cast<int>(component.size());
                    if (supportLevelDiagnosticsEnabled && !component.empty())
                    {
                        // Diagnostics deliberately repeat the geometry work in
                        // an isolated branch. The default-off path keeps the
                        // established stable-support selection byte compatible.
                        std::vector<std::uint8_t> componentMembership(
                            samples.size(), 0);
                        double diagnosticXSum = 0.0;
                        double diagnosticYSum = 0.0;
                        double diagnosticZSum = 0.0;
                        for (int componentSampleIndex : component)
                        {
                            componentMembership[static_cast<size_t>(
                                componentSampleIndex)] = 1;
                            const ShapeSample &sample = samples[static_cast<size_t>(
                                componentSampleIndex)];
                            diagnosticXSum += static_cast<double>(sample.x);
                            diagnosticYSum += static_cast<double>(sample.y);
                            diagnosticZSum += static_cast<double>(sample.z);
                        }

                        const double diagnosticComponentSize =
                            static_cast<double>(component.size());
                        const double diagnosticMeanX =
                            diagnosticXSum / diagnosticComponentSize;
                        const double diagnosticMeanY =
                            diagnosticYSum / diagnosticComponentSize;
                        const double diagnosticMeanZ =
                            diagnosticZSum / diagnosticComponentSize;
                        levelFit.diagnosticCentroidX =
                            static_cast<float>(diagnosticMeanX);
                        levelFit.diagnosticCentroidY =
                            static_cast<float>(diagnosticMeanY);
                        levelFit.diagnosticCentroidZ =
                            static_cast<float>(diagnosticMeanZ);
                        const double diagnosticCentroidDx =
                            diagnosticMeanX - static_cast<double>(center.x);
                        const double diagnosticCentroidDy =
                            diagnosticMeanY - static_cast<double>(center.y);
                        const double diagnosticCentroidDz =
                            diagnosticMeanZ - static_cast<double>(center.z);
                        levelFit.diagnosticCentroidShift = static_cast<float>(
                            std::sqrt(
                                diagnosticCentroidDx * diagnosticCentroidDx +
                                diagnosticCentroidDy * diagnosticCentroidDy +
                                diagnosticCentroidDz * diagnosticCentroidDz));

                        const float diagnosticBoundaryRadius =
                            maskRadius * (1.0f - supportBoundaryMarginRatio);
                        const float diagnosticBoundaryRadiusSq =
                            diagnosticBoundaryRadius * diagnosticBoundaryRadius;
                        int diagnosticBoundaryVoxels = 0;
                        double diagnosticSquaredXSum = 0.0;
                        double diagnosticSquaredYSum = 0.0;
                        double diagnosticSquaredZSum = 0.0;
                        std::vector<float> boundaryIntensityDifferences;
                        boundaryIntensityDifferences.reserve(
                            component.size() * 2);
                        for (int componentSampleIndex : component)
                        {
                            const ShapeSample &sample = samples[static_cast<size_t>(
                                componentSampleIndex)];
                            const bool touchesCroppedImageBoundary =
                                (gridClippedXLow && sample.gridX == 0) ||
                                (gridClippedXHigh && sample.gridX == gridSizeX - 1) ||
                                (gridClippedYLow && sample.gridY == 0) ||
                                (gridClippedYHigh && sample.gridY == gridSizeY - 1) ||
                                (gridClippedZLow && sample.gridZ == 0) ||
                                (gridClippedZHigh && sample.gridZ == gridSizeZ - 1);
                            if (sample.centerDistanceSq >= diagnosticBoundaryRadiusSq ||
                                touchesCroppedImageBoundary)
                            {
                                ++diagnosticBoundaryVoxels;
                            }

                            const double dx =
                                static_cast<double>(sample.x) - diagnosticMeanX;
                            const double dy =
                                static_cast<double>(sample.y) - diagnosticMeanY;
                            const double dz =
                                static_cast<double>(sample.z) - diagnosticMeanZ;
                            diagnosticSquaredXSum += dx * dx;
                            diagnosticSquaredYSum += dy * dy;
                            diagnosticSquaredZSum += dz * dz;

                            for (const auto &offset : neighborOffsets)
                            {
                                const int nx = sample.gridX + offset[0];
                                const int ny = sample.gridY + offset[1];
                                const int nz = sample.gridZ + offset[2];
                                if (nx < 0 || nx >= gridSizeX ||
                                    ny < 0 || ny >= gridSizeY ||
                                    nz < 0 || nz >= gridSizeZ)
                                {
                                    continue;
                                }
                                const int neighborSampleIndex = sampleAtGrid[
                                    flatGridIndex(nx, ny, nz)];
                                if (neighborSampleIndex < 0 ||
                                    componentMembership[static_cast<size_t>(
                                        neighborSampleIndex)])
                                {
                                    continue;
                                }
                                boundaryIntensityDifferences.push_back(
                                    sample.value - samples[static_cast<size_t>(
                                        neighborSampleIndex)].value);
                            }
                        }

                        levelFit.diagnosticBoundaryFraction =
                            static_cast<float>(diagnosticBoundaryVoxels) /
                            static_cast<float>(component.size());
                        constexpr double diagnosticXyVoxelVariance = 1.0 / 12.0;
                        const double diagnosticZVoxelVariance =
                            static_cast<double>(outputZScale) *
                            static_cast<double>(outputZScale) / 12.0;
                        levelFit.diagnosticRadiusA = supportRadiusSigmaScale *
                            static_cast<float>(std::sqrt(std::max(
                                0.0,
                                diagnosticSquaredXSum / diagnosticComponentSize +
                                    diagnosticXyVoxelVariance)));
                        levelFit.diagnosticRadiusB = supportRadiusSigmaScale *
                            static_cast<float>(std::sqrt(std::max(
                                0.0,
                                diagnosticSquaredYSum / diagnosticComponentSize +
                                    diagnosticXyVoxelVariance)));
                        levelFit.diagnosticRadiusC = supportRadiusSigmaScale *
                            static_cast<float>(std::sqrt(std::max(
                                0.0,
                                diagnosticSquaredZSum / diagnosticComponentSize +
                                    diagnosticZVoxelVariance)));
                        if (!boundaryIntensityDifferences.empty())
                        {
                            levelFit.diagnosticBoundaryGradientMedian =
                                percentileFromValues(
                                    std::move(boundaryIntensityDifferences), 0.50f);
                            levelFit.diagnosticBoundaryGradientNoiseRatio =
                                levelFit.diagnosticBoundaryGradientMedian /
                                localNoise;
                        }
                    }

                    if (static_cast<int>(component.size()) < supportMinVoxels)
                    {
                        continue;
                    }

                    int largestComponentVoxels =
                        static_cast<int>(component.size());
                    for (size_t remainingIndex = 0;
                         remainingIndex < samples.size();
                         ++remainingIndex)
                    {
                        if (visited[remainingIndex] ||
                            samples[remainingIndex].value < threshold)
                        {
                            continue;
                        }
                        int otherComponentVoxels = 0;
                        std::queue<int> otherQueue;
                        otherQueue.push(static_cast<int>(remainingIndex));
                        visited[remainingIndex] = 1;
                        while (!otherQueue.empty())
                        {
                            const int currentIndex = otherQueue.front();
                            otherQueue.pop();
                            ++otherComponentVoxels;
                            const ShapeSample &current =
                                samples[static_cast<size_t>(currentIndex)];
                            for (const auto &offset : neighborOffsets)
                            {
                                const int nx = current.gridX + offset[0];
                                const int ny = current.gridY + offset[1];
                                const int nz = current.gridZ + offset[2];
                                if (nx < 0 || nx >= gridSizeX ||
                                    ny < 0 || ny >= gridSizeY ||
                                    nz < 0 || nz >= gridSizeZ)
                                {
                                    continue;
                                }
                                const int neighborSample = sampleAtGrid[
                                    flatGridIndex(nx, ny, nz)];
                                if (neighborSample < 0 ||
                                    visited[static_cast<size_t>(neighborSample)] ||
                                    samples[static_cast<size_t>(neighborSample)].value < threshold)
                                {
                                    continue;
                                }
                                visited[static_cast<size_t>(neighborSample)] = 1;
                                otherQueue.push(neighborSample);
                            }
                        }
                        largestComponentVoxels = std::max(
                            largestComponentVoxels, otherComponentVoxels);
                    }
                    const float componentFraction =
                        static_cast<float>(component.size()) /
                        static_cast<float>(std::max(1, largestComponentVoxels));
                    if (componentFraction + 1.0e-6f < supportMinLargestFraction)
                    {
                        continue;
                    }

                    const float boundaryRadius =
                        maskRadius * (1.0f - supportBoundaryMarginRatio);
                    const float boundaryRadiusSq = boundaryRadius * boundaryRadius;
                    int boundaryVoxels = 0;
                    double xSum = 0.0;
                    double ySum = 0.0;
                    double zSum = 0.0;
                    for (int componentSampleIndex : component)
                    {
                        const ShapeSample &sample =
                            samples[static_cast<size_t>(componentSampleIndex)];
                        xSum += static_cast<double>(sample.x);
                        ySum += static_cast<double>(sample.y);
                        zSum += static_cast<double>(sample.z);
                    }
                    const double componentSize =
                        static_cast<double>(component.size());
                    const double componentMeanX = xSum / componentSize;
                    const double componentMeanY = ySum / componentSize;
                    const double componentMeanZ = zSum / componentSize;
                    levelFit.centroidX = static_cast<float>(componentMeanX);
                    levelFit.centroidY = static_cast<float>(componentMeanY);
                    levelFit.centroidZ = static_cast<float>(componentMeanZ);
                    const double centroidDx = componentMeanX -
                        static_cast<double>(center.x);
                    const double centroidDy = componentMeanY -
                        static_cast<double>(center.y);
                    const double centroidDz = componentMeanZ -
                        static_cast<double>(center.z);
                    levelFit.centroidShift = static_cast<float>(std::sqrt(
                        centroidDx * centroidDx +
                        centroidDy * centroidDy +
                        centroidDz * centroidDz));
                    const bool verifiedPeakSeed =
                        verifiedPeakSeedCentroidEnabled &&
                        cell.verifiedRescuePairId >= 0 &&
                        cell.verifiedPeakAnchorValid;
                    const float allowedCentroidShiftRadiusRatio =
                        verifiedPeakSeed
                            ? verifiedPeakSeedMaxCentroidShiftRadiusRatio
                            : supportMaxCentroidShiftRadiusRatio;
                    if (levelFit.centroidShift >
                        allowedCentroidShiftRadiusRatio * maskRadius + 1.0e-6f)
                    {
                        continue;
                    }

                    double squaredXSum = 0.0;
                    double squaredYSum = 0.0;
                    double squaredZSum = 0.0;
                    double crossXySum = 0.0;
                    double crossXzSum = 0.0;
                    double crossYzSum = 0.0;
                    for (int componentSampleIndex : component)
                    {
                        const ShapeSample &sample =
                            samples[static_cast<size_t>(componentSampleIndex)];
                        const bool touchesCroppedImageBoundary =
                            (gridClippedXLow && sample.gridX == 0) ||
                            (gridClippedXHigh && sample.gridX == gridSizeX - 1) ||
                            (gridClippedYLow && sample.gridY == 0) ||
                            (gridClippedYHigh && sample.gridY == gridSizeY - 1) ||
                            (gridClippedZLow && sample.gridZ == 0) ||
                            (gridClippedZHigh && sample.gridZ == gridSizeZ - 1);
                        if (sample.centerDistanceSq >= boundaryRadiusSq ||
                            touchesCroppedImageBoundary)
                        {
                            ++boundaryVoxels;
                        }
                        const double dx = static_cast<double>(sample.x) - componentMeanX;
                        const double dy = static_cast<double>(sample.y) - componentMeanY;
                        const double dz = static_cast<double>(sample.z) - componentMeanZ;
                        squaredXSum += dx * dx;
                        squaredYSum += dy * dy;
                        squaredZSum += dz * dz;
                        if (stableSupportPcaEnabled)
                        {
                            crossXySum += dx * dy;
                            crossXzSum += dx * dz;
                            crossYzSum += dy * dz;
                        }
                    }
                    const float boundaryFraction =
                        static_cast<float>(boundaryVoxels) /
                        static_cast<float>(component.size());
                    if (boundaryFraction > supportMaxBoundaryFraction + 1.0e-6f)
                    {
                        boundaryRejectedThisAttempt = true;
                        if (firstBoundaryRejectedLevel < 0)
                        {
                            firstBoundaryRejectedLevel = level;
                        }
                        continue;
                    }

                    // A sampled voxel is a small box, not a point. Adding the
                    // box variance prevents a one-slice component, especially
                    // along Pavac's coarse Z spacing, from collapsing its axis.
                    constexpr double xyVoxelVariance = 1.0 / 12.0;
                    const double zVoxelVariance =
                        static_cast<double>(outputZScale) *
                        static_cast<double>(outputZScale) / 12.0;
                    levelFit.radiusA = supportRadiusSigmaScale * static_cast<float>(
                        std::sqrt(std::max(
                            0.0, squaredXSum / componentSize + xyVoxelVariance)));
                    levelFit.radiusB = supportRadiusSigmaScale * static_cast<float>(
                        std::sqrt(std::max(
                            0.0, squaredYSum / componentSize + xyVoxelVariance)));
                    levelFit.radiusC = supportRadiusSigmaScale * static_cast<float>(
                        std::sqrt(std::max(
                            0.0, squaredZSum / componentSize + zVoxelVariance)));
                    if (stableSupportPcaEnabled)
                    {
                        // The accepted connected component is already
                        // background normalized and center owned. PCA only
                        // describes that same evidence with a full covariance;
                        // it does not change the component or its center.
                        const cv::Matx33d covariance(
                            squaredXSum / componentSize + xyVoxelVariance,
                            crossXySum / componentSize,
                            crossXzSum / componentSize,
                            crossXySum / componentSize,
                            squaredYSum / componentSize + xyVoxelVariance,
                            crossYzSum / componentSize,
                            crossXzSum / componentSize,
                            crossYzSum / componentSize,
                            squaredZSum / componentSize + zVoxelVariance);
                        cv::Vec3d eigenvalues;
                        cv::Matx33d eigenvectors;
                        cv::eigen(covariance, eigenvalues, eigenvectors);
                        const bool finiteEigenvalues =
                            std::isfinite(eigenvalues[0]) &&
                            std::isfinite(eigenvalues[1]) &&
                            std::isfinite(eigenvalues[2]);
                        if (finiteEigenvalues && eigenvalues[2] > 1.0e-12)
                        {
                            // OpenCV stores eigenvectors in rows. The rest of
                            // Cell Universe uses a world-from-local matrix, so
                            // the three ranked PCA axes become matrix columns.
                            levelFit.pcaEigenvalues = eigenvalues;
                            levelFit.pcaRotation = cv::Matx33d(
                                eigenvectors(0, 0), eigenvectors(1, 0), eigenvectors(2, 0),
                                eigenvectors(0, 1), eigenvectors(1, 1), eigenvectors(2, 1),
                                eigenvectors(0, 2), eigenvectors(1, 2), eigenvectors(2, 2));
                            levelFit.pcaValid = true;
                        }
                    }
                    levelFit.voxels = static_cast<int>(component.size());
                    levelFit.valid = std::isfinite(levelFit.radiusA) &&
                        std::isfinite(levelFit.radiusB) &&
                        std::isfinite(levelFit.radiusC);
                }

                if (supportLevelDiagnosticsEnabled)
                {
                    constexpr double fourThirdsPi = 4.1887902047863905;
                    const double oldEllipsoidPhysicalVolume =
                        fourThirdsPi * static_cast<double>(oldA) *
                        static_cast<double>(oldB) * static_cast<double>(oldC);
                    for (int level = 0; level < supportThresholdSteps; ++level)
                    {
                        const SupportLevelFit &levelFit =
                            levelFits[static_cast<size_t>(level)];
                        const float diagnosticA = levelFit.valid
                            ? levelFit.radiusA
                            : levelFit.diagnosticRadiusA;
                        const float diagnosticB = levelFit.valid
                            ? levelFit.radiusB
                            : levelFit.diagnosticRadiusB;
                        const float diagnosticC = levelFit.valid
                            ? levelFit.radiusC
                            : levelFit.diagnosticRadiusC;
                        const float diagnosticCentroidShift = levelFit.valid
                            ? levelFit.centroidShift
                            : levelFit.diagnosticCentroidShift;
                        const double componentPhysicalVolume =
                            static_cast<double>(levelFit.voxels) *
                            static_cast<double>(outputZScale);
                        const double componentOverOldVolume =
                            oldEllipsoidPhysicalVolume > 1.0e-12
                                ? componentPhysicalVolume /
                                      oldEllipsoidPhysicalVolume
                                : std::numeric_limits<double>::quiet_NaN();
                        const float threshold =
                            localBackground +
                            levelFit.noiseMultiplier * localNoise;
                        std::cout
                            << "[CellLumen StableShapeLevel]"
                            << " cell_index=" << cellIndex
                            << " aperture_attempt=" << apertureAttempt
                            << " level=" << level
                            << " noise_multiplier=" << levelFit.noiseMultiplier
                            << " threshold=" << threshold
                            << " valid=" << levelFit.valid
                            << " component_voxels=" << levelFit.voxels
                            << " fitted_a=" << diagnosticA
                            << " fitted_b=" << diagnosticB
                            << " fitted_c=" << diagnosticC
                            << " centroid_shift=" << diagnosticCentroidShift
                            << " centroid_x="
                            << (levelFit.valid
                                    ? levelFit.centroidX
                                    : levelFit.diagnosticCentroidX)
                            << " centroid_y="
                            << (levelFit.valid
                                    ? levelFit.centroidY
                                    : levelFit.diagnosticCentroidY)
                            << " centroid_z="
                            << (levelFit.valid
                                    ? levelFit.centroidZ
                                    : levelFit.diagnosticCentroidZ)
                            << " boundary_fraction="
                            << levelFit.diagnosticBoundaryFraction
                            << " boundary_gradient_median="
                            << levelFit.diagnosticBoundaryGradientMedian
                            << " boundary_gradient_noise_ratio="
                            << levelFit.diagnosticBoundaryGradientNoiseRatio
                            << " local_background=" << localBackground
                            << " local_noise=" << localNoise
                            << " seed_value=" << seedValue
                            << " seed_noise_ratio=" << seedNoiseRatio
                            << " old_a=" << oldA
                            << " old_b=" << oldB
                            << " old_c=" << oldC
                            << " old_ellipsoid_physical_volume="
                            << oldEllipsoidPhysicalVolume
                            << " component_physical_volume="
                            << componentPhysicalVolume
                            << " component_over_old_volume="
                            << componentOverOldVolume
                            << '\n';
                    }
                }

                int bestRunStart = -1;
                int bestRunEnd = -1;
                int currentRunStart = -1;
                for (int level = 1; level < supportThresholdSteps; ++level)
                {
                    const SupportLevelFit &previous =
                        levelFits[static_cast<size_t>(level - 1)];
                    const SupportLevelFit &current =
                        levelFits[static_cast<size_t>(level)];
                    float maxAxisChange = std::numeric_limits<float>::infinity();
                    if (previous.valid && current.valid)
                    {
                        const auto relativeChange = [](float lhs, float rhs) {
                            return std::abs(lhs - rhs) /
                                std::max(1.0e-6f, std::max(lhs, rhs));
                        };
                        maxAxisChange = std::max({
                            relativeChange(previous.radiusA, current.radiusA),
                            relativeChange(previous.radiusB, current.radiusB),
                            relativeChange(previous.radiusC, current.radiusC)});
                        const float centroidDx =
                            current.centroidX - previous.centroidX;
                        const float centroidDy =
                            current.centroidY - previous.centroidY;
                        const float centroidDz =
                            current.centroidZ - previous.centroidZ;
                        const float centroidChange = std::sqrt(
                            centroidDx * centroidDx +
                            centroidDy * centroidDy +
                            centroidDz * centroidDz);
                        const float meanRadius = std::max(
                            1.0e-6f,
                            (previous.radiusA + previous.radiusB + previous.radiusC +
                             current.radiusA + current.radiusB + current.radiusC) /
                                6.0f);
                        maxAxisChange = std::max(
                            maxAxisChange, centroidChange / meanRadius);
                    }
                    if (maxAxisChange <= supportMaxStableAxisChange + 1.0e-6f)
                    {
                        if (currentRunStart < 0)
                        {
                            currentRunStart = level - 1;
                        }
                        if (bestRunStart < 0 ||
                            level - currentRunStart > bestRunEnd - bestRunStart)
                        {
                            bestRunStart = currentRunStart;
                            bestRunEnd = level;
                        }
                    }
                    else
                    {
                        currentRunStart = -1;
                    }
                }

                const int bestRunLevels = bestRunStart >= 0
                    ? bestRunEnd - bestRunStart + 1
                    : 0;
                if (supportLevelDiagnosticsEnabled && bestRunLevels >= 2)
                {
                    // These diagnostics expose two independent signs of a
                    // threshold leak without changing the selected level.
                    // A future selector may act only when component growth and
                    // normalized centroid motion agree on the same transition.
                    for (int level = bestRunStart + 1;
                         level <= bestRunEnd;
                         ++level)
                    {
                        const SupportLevelFit &previous =
                            levelFits[static_cast<size_t>(level - 1)];
                        const SupportLevelFit &current =
                            levelFits[static_cast<size_t>(level)];
                        const float noiseStep = std::max(
                            1.0e-6f,
                            previous.noiseMultiplier - current.noiseMultiplier);
                        const float growthPerNoise =
                            previous.voxels > 0 && current.voxels > 0
                                ? std::log(
                                      static_cast<float>(current.voxels) /
                                      static_cast<float>(previous.voxels)) /
                                      noiseStep
                                : std::numeric_limits<float>::quiet_NaN();
                        const float previousGeometricRadius = std::cbrt(
                            std::max(
                                1.0e-12f,
                                previous.radiusA * previous.radiusB *
                                    previous.radiusC));
                        const float currentGeometricRadius = std::cbrt(
                            std::max(
                                1.0e-12f,
                                current.radiusA * current.radiusB *
                                    current.radiusC));
                        const float meanGeometricRadius = std::max(
                            1.0e-6f,
                            0.5f *
                                (previousGeometricRadius + currentGeometricRadius));
                        const float centroidDx =
                            current.centroidX - previous.centroidX;
                        const float centroidDy =
                            current.centroidY - previous.centroidY;
                        const float centroidDz =
                            current.centroidZ - previous.centroidZ;
                        const float centroidMotionPerRadiusPerNoise =
                            std::sqrt(
                                centroidDx * centroidDx +
                                centroidDy * centroidDy +
                                centroidDz * centroidDz) /
                            (meanGeometricRadius * noiseStep);
                        std::cout
                            << "[CellLumen StableShapeTransition]"
                            << " cell_index=" << cellIndex
                            << " aperture_attempt=" << apertureAttempt
                            << " stable_run_start=" << bestRunStart
                            << " stable_run_end=" << bestRunEnd
                            << " from_level=" << level - 1
                            << " to_level=" << level
                            << " from_noise_multiplier="
                            << previous.noiseMultiplier
                            << " to_noise_multiplier="
                            << current.noiseMultiplier
                            << " from_voxels=" << previous.voxels
                            << " to_voxels=" << current.voxels
                            << " growth_per_noise=" << growthPerNoise
                            << " centroid_motion_per_radius_per_noise="
                            << centroidMotionPerRadiusPerNoise
                            << '\n';
                    }
                }
                const bool stableRunImmediatelyMeetsBoundary =
                    bestRunStart >= 0 &&
                    firstBoundaryRejectedLevel == bestRunEnd + 1;
                boundaryRejectedForCell =
                    boundaryRejectedForCell || boundaryRejectedThisAttempt;
                if (bestRunLevels >= supportMinStableLevels &&
                    stableRunImmediatelyMeetsBoundary &&
                    apertureAttempt < supportMaxApertureRetries)
                {
                    // A stable bright core is not enough when the next lower
                    // threshold is already clipped. Expand the relative
                    // aperture once before accepting that apparent plateau.
                    boundaryRejectedForCell = true;
                    continue;
                }

                if (bestRunLevels >= supportMinStableLevels)
                {
                    // Taking the middle of the longest stable threshold run
                    // avoids selecting one visually convenient brightness gate.
                    // Ties remain at the earlier, higher-noise threshold run.
                    acceptedSupportLevel = (bestRunStart + bestRunEnd) / 2;
                    if (relativeSeedContrastEnabled)
                    {
                        // The local seed contrast supplies a brightness-relative
                        // target, but it cannot bypass image-shape safeguards.
                        // Selection stays inside the longest stable run, whose
                        // levels already passed connectivity, ownership,
                        // boundary, centroid, and axis-change checks.
                        float smallestTargetDistance =
                            std::numeric_limits<float>::infinity();
                        for (int level = bestRunStart;
                             level <= bestRunEnd;
                             ++level)
                        {
                            const SupportLevelFit &candidate =
                                levelFits[static_cast<size_t>(level)];
                            if (!candidate.valid)
                            {
                                continue;
                            }
                            const float targetDistance = std::abs(
                                candidate.noiseMultiplier -
                                targetNoiseMultiplier);
                            if (targetDistance <
                                smallestTargetDistance - 1.0e-6f)
                            {
                                smallestTargetDistance = targetDistance;
                                acceptedSupportLevel = level;
                            }
                        }
                    }
                    const SupportLevelFit &accepted =
                        levelFits[static_cast<size_t>(acceptedSupportLevel)];
                    fittedA = accepted.radiusA;
                    fittedB = accepted.radiusB;
                    fittedC = accepted.radiusC;
                    if (stableSupportPcaEnabled)
                    {
                        const auto gapFraction = [](double larger,
                                                    double smaller) {
                            return static_cast<float>(
                                std::max(0.0, larger - smaller) /
                                std::max(1.0e-12, larger));
                        };
                        if (accepted.pcaValid)
                        {
                            acceptedPcaGap01 = gapFraction(
                                accepted.pcaEigenvalues[0],
                                accepted.pcaEigenvalues[1]);
                            acceptedPcaGap12 = gapFraction(
                                accepted.pcaEigenvalues[1],
                                accepted.pcaEigenvalues[2]);
                            acceptedPcaMinAxisDot = 1.0f;
                            acceptedPcaMinLongAxisDot = 1.0f;
                            for (int level = bestRunStart;
                                 level <= bestRunEnd;
                                 ++level)
                            {
                                const SupportLevelFit &candidate =
                                    levelFits[static_cast<size_t>(level)];
                                if (!candidate.pcaValid)
                                {
                                    continue;
                                }
                                if (stableSupportPcaLongAxisFirstEnabled)
                                {
                                    ++acceptedPcaLongAxisValidLevels;
                                }
                                if (stableSupportPcaShortAxisFirstEnabled)
                                {
                                    ++acceptedPcaShortAxisValidLevels;
                                }
                                const bool candidateLongAxisSeparated =
                                    gapFraction(candidate.pcaEigenvalues[0],
                                                candidate.pcaEigenvalues[1]) +
                                        1.0e-6f >=
                                    pcaMinAdjacentEigenGapFraction;
                                if (stableSupportPcaLongAxisFirstEnabled &&
                                    candidateLongAxisSeparated)
                                {
                                    const float longAxisDot =
                                        static_cast<float>(
                                            cellLumenAbsoluteAxisDot(
                                                accepted.pcaRotation,
                                                candidate.pcaRotation,
                                                0));
                                    acceptedPcaMinLongAxisDot = std::min(
                                        acceptedPcaMinLongAxisDot,
                                        longAxisDot);
                                    if (longAxisDot + 1.0e-6f >=
                                        pcaMinStableAxisDot)
                                    {
                                        ++acceptedPcaLongAxisStableLevels;
                                    }
                                }
                                const bool candidateShortAxisSeparated =
                                    gapFraction(candidate.pcaEigenvalues[1],
                                                candidate.pcaEigenvalues[2]) +
                                        1.0e-6f >=
                                    pcaMinAdjacentEigenGapFraction;
                                if (stableSupportPcaShortAxisFirstEnabled &&
                                    candidateShortAxisSeparated)
                                {
                                    const float shortAxisDot =
                                        static_cast<float>(
                                            cellLumenAbsoluteAxisDot(
                                                accepted.pcaRotation,
                                                candidate.pcaRotation,
                                                2));
                                    acceptedPcaMinShortAxisDot = std::min(
                                        acceptedPcaMinShortAxisDot,
                                        shortAxisDot);
                                    if (shortAxisDot + 1.0e-6f >=
                                        pcaMinStableAxisDot)
                                    {
                                        ++acceptedPcaShortAxisStableLevels;
                                    }
                                }
                                if (!candidateLongAxisSeparated ||
                                    gapFraction(candidate.pcaEigenvalues[1],
                                                candidate.pcaEigenvalues[2]) +
                                            1.0e-6f <
                                        pcaMinAdjacentEigenGapFraction)
                                {
                                    continue;
                                }
                                ++acceptedPcaStableLevels;
                                for (int axis = 0; axis < 3; ++axis)
                                {
                                    acceptedPcaMinAxisDot = std::min(
                                        acceptedPcaMinAxisDot,
                                        static_cast<float>(
                                            cellLumenAbsoluteAxisDot(
                                                accepted.pcaRotation,
                                                candidate.pcaRotation,
                                                axis)));
                                }
                            }
                            if (stableSupportPcaLongAxisFirstEnabled &&
                                acceptedPcaLongAxisValidLevels > 0)
                            {
                                acceptedPcaLongAxisStableLevelFraction =
                                    static_cast<float>(
                                        acceptedPcaLongAxisStableLevels) /
                                    static_cast<float>(
                                        acceptedPcaLongAxisValidLevels);
                            }
                            if (stableSupportPcaShortAxisFirstEnabled &&
                                acceptedPcaShortAxisValidLevels > 0)
                            {
                                acceptedPcaShortAxisStableLevelFraction =
                                    static_cast<float>(
                                        acceptedPcaShortAxisStableLevels) /
                                    static_cast<float>(
                                        acceptedPcaShortAxisValidLevels);
                            }
                            const bool separatedEigenvalues =
                                acceptedPcaGap01 + 1.0e-6f >=
                                    pcaMinAdjacentEigenGapFraction &&
                                acceptedPcaGap12 + 1.0e-6f >=
                                    pcaMinAdjacentEigenGapFraction;
                            const bool stableEigenbasis =
                                acceptedPcaStableLevels >= pcaMinStableLevels &&
                                acceptedPcaMinAxisDot + 1.0e-6f >=
                                    pcaMinStableAxisDot;
                            if (separatedEigenvalues && stableEigenbasis)
                            {
                                fittedA = supportRadiusSigmaScale *
                                    static_cast<float>(std::sqrt(
                                        accepted.pcaEigenvalues[0]));
                                fittedB = supportRadiusSigmaScale *
                                    static_cast<float>(std::sqrt(
                                        accepted.pcaEigenvalues[1]));
                                fittedC = supportRadiusSigmaScale *
                                    static_cast<float>(std::sqrt(
                                        accepted.pcaEigenvalues[2]));

                                // Eigenvector signs are mathematically
                                // arbitrary. Align them with the cell's prior
                                // basis before Euler conversion to avoid
                                // equivalent 180 degree preview jumps.
                                acceptedPcaRotation = accepted.pcaRotation;
                                const cv::Matx33d priorRotation =
                                    cellLumenEulerZYXToRotation(
                                        cell.thetaX,
                                        cell.thetaY,
                                        cell.thetaZ);
                                for (int axis = 0; axis < 3; ++axis)
                                {
                                    double signedDot = 0.0;
                                    for (int row = 0; row < 3; ++row)
                                    {
                                        signedDot +=
                                            acceptedPcaRotation(row, axis) *
                                            priorRotation(row, axis);
                                    }
                                    if (signedDot < 0.0)
                                    {
                                        for (int row = 0; row < 3; ++row)
                                        {
                                            acceptedPcaRotation(row, axis) *= -1.0;
                                        }
                                    }
                                }
                                if (cv::determinant(acceptedPcaRotation) < 0.0)
                                {
                                    for (int row = 0; row < 3; ++row)
                                    {
                                        acceptedPcaRotation(row, 2) *= -1.0;
                                    }
                                }
                                pcaAcceptedForCell = true;
                                pcaFullBasisAcceptedForCell = true;
                            }
                            else if (stableSupportPcaShortAxisFirstEnabled &&
                                     acceptedPcaGap12 + 1.0e-6f >=
                                         pcaMinAdjacentEigenGapFraction &&
                                     acceptedPcaShortAxisStableLevels >=
                                         pcaMinStableLevels &&
                                     acceptedPcaShortAxisStableLevelFraction +
                                             1.0e-6f >=
                                         pcaShortAxisMinStableLevelFraction)
                            {
                                const double inPlaneVariance = std::sqrt(
                                    std::max(0.0,
                                             accepted.pcaEigenvalues[0] *
                                                 accepted.pcaEigenvalues[1]));
                                const float inPlaneRadius =
                                    supportRadiusSigmaScale *
                                    static_cast<float>(std::sqrt(
                                        inPlaneVariance));
                                fittedA = pcaShortAxisPreserveInPlaneAxesEnabled
                                    ? supportRadiusSigmaScale *
                                          static_cast<float>(std::sqrt(
                                              accepted.pcaEigenvalues[0]))
                                    : inPlaneRadius;
                                fittedB = pcaShortAxisPreserveInPlaneAxesEnabled
                                    ? supportRadiusSigmaScale *
                                          static_cast<float>(std::sqrt(
                                              accepted.pcaEigenvalues[1]))
                                    : inPlaneRadius;
                                fittedC = supportRadiusSigmaScale *
                                    static_cast<float>(std::sqrt(
                                        accepted.pcaEigenvalues[2]));

                                // The established fallback trusts only the
                                // pancake normal and therefore keeps the two
                                // in-plane radii equal. The optional Pavac
                                // extension below retains the accepted-level
                                // in-plane PCA axes as image measurements; the
                                // stable normal remains the admission gate.
                                cv::Vec3d shortAxis(
                                    accepted.pcaRotation(0, 2),
                                    accepted.pcaRotation(1, 2),
                                    accepted.pcaRotation(2, 2));
                                const double shortNorm = cv::norm(shortAxis);
                                const cv::Matx33d priorRotation =
                                    cellLumenEulerZYXToRotation(
                                        cell.thetaX, cell.thetaY, cell.thetaZ);
                                if (shortNorm > 1.0e-12)
                                {
                                    shortAxis *= 1.0 / shortNorm;
                                    cv::Vec3d reference =
                                        pcaShortAxisPreserveInPlaneAxesEnabled
                                            ? cv::Vec3d(
                                                  accepted.pcaRotation(0, 0),
                                                  accepted.pcaRotation(1, 0),
                                                  accepted.pcaRotation(2, 0))
                                            : cv::Vec3d(
                                                  priorRotation(0, 0),
                                                  priorRotation(1, 0),
                                                  priorRotation(2, 0));
                                    if (shortAxis.dot(cv::Vec3d(
                                            priorRotation(0, 2),
                                            priorRotation(1, 2),
                                            priorRotation(2, 2))) < 0.0)
                                    {
                                        shortAxis *= -1.0;
                                    }
                                    reference -= shortAxis *
                                        reference.dot(shortAxis);
                                    if (cv::norm(reference) <= 1.0e-12)
                                    {
                                        reference = cv::Vec3d(
                                            priorRotation(0, 1),
                                            priorRotation(1, 1),
                                            priorRotation(2, 1));
                                        reference -= shortAxis *
                                            reference.dot(shortAxis);
                                    }
                                    const double referenceNorm =
                                        cv::norm(reference);
                                    if (referenceNorm > 1.0e-12)
                                    {
                                        reference *= 1.0 / referenceNorm;
                                        if (pcaShortAxisPreserveInPlaneAxesEnabled &&
                                            reference.dot(cv::Vec3d(
                                                priorRotation(0, 0),
                                                priorRotation(1, 0),
                                                priorRotation(2, 0))) < 0.0)
                                        {
                                            reference *= -1.0;
                                        }
                                        cv::Vec3d secondAxis =
                                            shortAxis.cross(reference);
                                        const double secondNorm =
                                            cv::norm(secondAxis);
                                        if (secondNorm > 1.0e-12)
                                        {
                                            secondAxis *= 1.0 / secondNorm;
                                            reference =
                                                secondAxis.cross(shortAxis);
                                            acceptedPcaRotation = cv::Matx33d(
                                                reference[0], secondAxis[0], shortAxis[0],
                                                reference[1], secondAxis[1], shortAxis[1],
                                                reference[2], secondAxis[2], shortAxis[2]);
                                            pcaAcceptedForCell = true;
                                            pcaShortAxisOnlyAcceptedForCell = true;
                                        }
                                    }
                                }
                            }
                            else if (stableSupportPcaLongAxisFirstEnabled)
                            {
                                const bool separatedLongAxis =
                                    acceptedPcaGap01 + 1.0e-6f >=
                                    pcaMinAdjacentEigenGapFraction;
                                const bool stableLongAxis =
                                    acceptedPcaLongAxisStableLevels >=
                                        pcaMinStableLevels &&
                                    acceptedPcaLongAxisStableLevelFraction +
                                            1.0e-6f >=
                                        pcaLongAxisMinStableLevelFraction;
                                if (separatedLongAxis && stableLongAxis)
                                {
                                    fittedA = supportRadiusSigmaScale *
                                        static_cast<float>(std::sqrt(
                                            accepted.pcaEigenvalues[0]));
                                    const double transverseVariance = std::sqrt(
                                        std::max(
                                            0.0,
                                            accepted.pcaEigenvalues[1] *
                                                accepted.pcaEigenvalues[2]));
                                    const float transverseRadius =
                                        supportRadiusSigmaScale *
                                        static_cast<float>(std::sqrt(
                                            transverseVariance));
                                    fittedB = transverseRadius;
                                    fittedC = transverseRadius;

                                    // Only the principal direction is trusted
                                    // in this fallback. Build a deterministic
                                    // right-handed transverse basis from the
                                    // prior basis and make the transverse radii
                                    // equal. The geometric-mean radius preserves
                                    // the full PCA ellipsoid's volume, while the
                                    // equal cross-section makes rotation about
                                    // the long axis physically irrelevant.
                                    const cv::Matx33d priorRotation =
                                        cellLumenEulerZYXToRotation(
                                            cell.thetaX,
                                            cell.thetaY,
                                            cell.thetaZ);
                                    cv::Vec3d longAxis(
                                        accepted.pcaRotation(0, 0),
                                        accepted.pcaRotation(1, 0),
                                        accepted.pcaRotation(2, 0));
                                    const double longAxisNorm = cv::norm(longAxis);
                                    if (longAxisNorm > 1.0e-12)
                                    {
                                        longAxis *= 1.0 / longAxisNorm;
                                        double strongestAlignment = -1.0;
                                        double signedAlignment = 0.0;
                                        for (int axis = 0; axis < 3; ++axis)
                                        {
                                            const cv::Vec3d priorAxis(
                                                priorRotation(0, axis),
                                                priorRotation(1, axis),
                                                priorRotation(2, axis));
                                            const double alignment =
                                                longAxis.dot(priorAxis);
                                            if (std::abs(alignment) >
                                                strongestAlignment)
                                            {
                                                strongestAlignment =
                                                    std::abs(alignment);
                                                signedAlignment = alignment;
                                            }
                                        }
                                        if (signedAlignment < 0.0)
                                        {
                                            longAxis *= -1.0;
                                        }

                                        double bestProjectionNormSq = -1.0;
                                        cv::Vec3d transverseReference;
                                        for (int axis = 0; axis < 3; ++axis)
                                        {
                                            const cv::Vec3d priorAxis(
                                                priorRotation(0, axis),
                                                priorRotation(1, axis),
                                                priorRotation(2, axis));
                                            const double alignment =
                                                longAxis.dot(priorAxis);
                                            const double projectionNormSq =
                                                std::max(
                                                    0.0,
                                                    1.0 - alignment * alignment);
                                            if (projectionNormSq >
                                                bestProjectionNormSq)
                                            {
                                                bestProjectionNormSq =
                                                    projectionNormSq;
                                                transverseReference = priorAxis;
                                            }
                                        }
                                        cv::Vec3d transverseAxis =
                                            transverseReference -
                                            longAxis * longAxis.dot(
                                                transverseReference);
                                        const double transverseNorm =
                                            cv::norm(transverseAxis);
                                        if (transverseNorm > 1.0e-12)
                                        {
                                            transverseAxis *=
                                                1.0 / transverseNorm;
                                            cv::Vec3d thirdAxis =
                                                longAxis.cross(transverseAxis);
                                            const double thirdNorm =
                                                cv::norm(thirdAxis);
                                            if (thirdNorm > 1.0e-12)
                                            {
                                                thirdAxis *= 1.0 / thirdNorm;
                                                transverseAxis =
                                                    thirdAxis.cross(longAxis);
                                                acceptedPcaRotation = cv::Matx33d(
                                                    longAxis[0], transverseAxis[0], thirdAxis[0],
                                                    longAxis[1], transverseAxis[1], thirdAxis[1],
                                                    longAxis[2], transverseAxis[2], thirdAxis[2]);
                                                pcaAcceptedForCell = true;
                                                pcaLongAxisOnlyAcceptedForCell = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (pcaAcceptedForCell)
                        {
                            ++pcaAcceptedCells;
                            if (pcaFullBasisAcceptedForCell)
                            {
                                ++pcaFullBasisAcceptedCells;
                            }
                            if (pcaLongAxisOnlyAcceptedForCell)
                            {
                                ++pcaLongAxisOnlyAcceptedCells;
                            }
                            if (pcaShortAxisOnlyAcceptedForCell)
                            {
                                ++pcaShortAxisOnlyAcceptedCells;
                            }
                        }
                        else
                        {
                            ++pcaRejectedCells;
                        }
                        if (pcaDiagnosticsEnabled)
                        {
                            std::cout
                                << "[CellLumen StableShapePCA]"
                                << " cell_index=" << cellIndex
                                << " accepted=" << pcaAcceptedForCell
                                << " threshold_level=" << acceptedSupportLevel
                                << " gap_01=" << acceptedPcaGap01
                                << " gap_12=" << acceptedPcaGap12
                                << " stable_levels="
                                << acceptedPcaStableLevels
                                << " min_axis_dot="
                                << acceptedPcaMinAxisDot
                                << " long_axis_mode_enabled="
                                << stableSupportPcaLongAxisFirstEnabled
                                << " long_axis_stable_levels="
                                << acceptedPcaLongAxisStableLevels
                                << " long_axis_valid_levels="
                                << acceptedPcaLongAxisValidLevels
                                << " long_axis_stable_fraction="
                                << acceptedPcaLongAxisStableLevelFraction
                                << " long_axis_required_fraction="
                                << pcaLongAxisMinStableLevelFraction
                                << " min_long_axis_dot="
                                << acceptedPcaMinLongAxisDot
                                << " acceptance_mode="
                                << (pcaFullBasisAcceptedForCell
                                        ? "full_basis"
                                        : (pcaShortAxisOnlyAcceptedForCell
                                                ? "short_axis_only"
                                        : (pcaLongAxisOnlyAcceptedForCell
                                                ? "long_axis_only"
                                                : "rejected")))
                                << '\n';
                        }
                    }
                    acceptedSupportVoxels = accepted.voxels;
                    acceptedSupportCentroid = cv::Point3f(
                        accepted.centroidX,
                        accepted.centroidY,
                        accepted.centroidZ);
                    acceptedNoiseMultiplier = accepted.noiseMultiplier;
                    acceptedSeedNoiseRatio = seedNoiseRatio;
                    acceptedTargetNoiseMultiplier = targetNoiseMultiplier;
                    acceptedApertureAttempt = apertureAttempt;
                    fitAvailable = true;
                    usedStableSupport = true;
                    ++stableSupportFittedCells;
                    break;
                }

                boundaryRejectedForCell =
                    boundaryRejectedForCell || boundaryRejectedThisAttempt;
                if (!boundaryRejectedThisAttempt ||
                    apertureAttempt >= supportMaxApertureRetries)
                {
                    break;
                }
            }

            if (!fitAvailable)
            {
                ++stableSupportFallbackCells;
                if (boundaryRejectedForCell)
                {
                    ++stableSupportBoundaryRejectedCells;
                }
                // Always use the historical aperture for fallback. A failed
                // expanded search must not silently change legacy fitting.
                collectOwnedSamples(legacyBaseMaskRadius);
                fitAvailable = fitLegacyCovariance(fittedA, fittedB, fittedC);
            }
        }
        else
        {
            collectOwnedSamples(baseMaskRadius);
            fitAvailable = fitLegacyCovariance(fittedA, fittedB, fittedC);
        }

        if (!fitAvailable)
        {
            ++fallbackCells;
            continue;
        }
        if (boundaryRejectedForCell && usedStableSupport)
        {
            ++stableSupportBoundaryRejectedCells;
        }

        // Historical CellLumen output sorts the two XY radii by size, while
        // this final zero-rotation fit measures the image X and Y directions.
        // A shared XY clamp avoids incorrectly pairing fitted X with the old
        // larger radius and fitted Y with the old smaller radius. Configs that
        // explicitly preserve XY order can still use the tighter axis bounds.
        const bool oldXyOrderIsPreserved =
            config.cellLumen.preserveOutputXyRadiusOrderEnabled;
        const float fitMinRadiusRatio = usedStableSupport
            ? supportMinRadiusRatio
            : minRadiusRatio;
        const float fitMaxRadiusRatio = usedStableSupport
            ? supportMaxRadiusRatio
            : maxRadiusRatio;
        if (pcaAcceptedForCell)
        {
            // PCA slots are eigenvalue ranks rather than fixed world axes.
            // Clamp them against the same ranked old radii so a tilted cell is
            // not penalized merely because its longest axis used to project
            // mostly onto Y or Z.
            std::array<float, 3> rankedOldRadii{oldA, oldB, oldC};
            std::sort(
                rankedOldRadii.begin(),
                rankedOldRadii.end(),
                std::greater<float>());
            cell.majorRadius = std::clamp(
                fittedA,
                rankedOldRadii[0] * fitMinRadiusRatio,
                rankedOldRadii[0] * fitMaxRadiusRatio);
            if (pcaShortAxisOnlyAcceptedForCell &&
                !pcaShortAxisPreserveInPlaneAxesEnabled)
            {
                const float oldInPlaneRadius = std::sqrt(
                    rankedOldRadii[0] * rankedOldRadii[1]);
                const float inPlaneRadius = std::clamp(
                    fittedA,
                    oldInPlaneRadius * fitMinRadiusRatio,
                    oldInPlaneRadius * fitMaxRadiusRatio);
                cell.majorRadius = inPlaneRadius;
                cell.bRadius = inPlaneRadius;
                cell.minorRadius = std::clamp(
                    fittedC,
                    rankedOldRadii[2] * fitMinRadiusRatio,
                    rankedOldRadii[2] * fitMaxRadiusRatio);
            }
            else if (pcaShortAxisOnlyAcceptedForCell)
            {
                cell.bRadius = std::clamp(
                    fittedB,
                    rankedOldRadii[1] * fitMinRadiusRatio,
                    rankedOldRadii[1] * fitMaxRadiusRatio);
                cell.minorRadius = std::clamp(
                    fittedC,
                    rankedOldRadii[2] * fitMinRadiusRatio,
                    rankedOldRadii[2] * fitMaxRadiusRatio);
            }
            else if (pcaLongAxisOnlyAcceptedForCell)
            {
                // Preserve the axisymmetric cross-section after clamping. A
                // geometric-mean prior transverse radius is the ranked-radius
                // analogue of the volume-preserving PCA construction above.
                const float oldTransverseRadius = std::sqrt(
                    rankedOldRadii[1] * rankedOldRadii[2]);
                const float transverseRadius = std::clamp(
                    fittedB,
                    oldTransverseRadius * fitMinRadiusRatio,
                    oldTransverseRadius * fitMaxRadiusRatio);
                cell.bRadius = transverseRadius;
                cell.minorRadius = transverseRadius;
            }
            else
            {
                cell.bRadius = std::clamp(
                    fittedB,
                    rankedOldRadii[1] * fitMinRadiusRatio,
                    rankedOldRadii[1] * fitMaxRadiusRatio);
                cell.minorRadius = std::clamp(
                    fittedC,
                    rankedOldRadii[2] * fitMinRadiusRatio,
                    rankedOldRadii[2] * fitMaxRadiusRatio);
            }
            cellLumenRotationToEulerZYX(
                acceptedPcaRotation,
                cell.thetaX,
                cell.thetaY,
                cell.thetaZ);
        }
        else
        {
            const float sharedXyLower =
                std::min(oldA, oldB) * fitMinRadiusRatio;
            const float sharedXyUpper =
                std::max(oldA, oldB) * fitMaxRadiusRatio;
            cell.majorRadius = std::clamp(
                fittedA,
                oldXyOrderIsPreserved ? oldA * fitMinRadiusRatio : sharedXyLower,
                oldXyOrderIsPreserved ? oldA * fitMaxRadiusRatio : sharedXyUpper);
            cell.bRadius = std::clamp(
                fittedB,
                oldXyOrderIsPreserved ? oldB * fitMinRadiusRatio : sharedXyLower,
                oldXyOrderIsPreserved ? oldB * fitMaxRadiusRatio : sharedXyUpper);
            cell.minorRadius = std::clamp(
                fittedC,
                oldC * fitMinRadiusRatio,
                oldC * fitMaxRadiusRatio);
            if (stableSupportPcaEnabled)
            {
                // A rejected eigenbasis must not leave a stale orientation on
                // newly measured axis-aligned radii.
                cell.thetaX = 0.0f;
                cell.thetaY = 0.0f;
                cell.thetaZ = 0.0f;
            }
        }
        cell.finalImageShapeFitted = true;
        fittedThisCall[cellIndex] = true;
        if (verifiedPeakSeedCentroidEnabled &&
            usedStableSupport &&
            cell.verifiedRescuePairId >= 0 &&
            cell.verifiedPeakAnchorValid)
        {
            verifiedPeakSupportCentroids[cellIndex] =
                acceptedSupportCentroid;
            verifiedPeakSupportCentroidValid[cellIndex] = true;
        }
        if (stableConnectedSupportEnabled)
        {
            std::cout << "[CellLumen StableShapeSupport]"
                      << " cell_index=" << cellIndex
                      << " status="
                      << (usedStableSupport ? "stable_support" : "legacy_fallback")
                      << " threshold_level=" << acceptedSupportLevel
                      << " noise_multiplier=" << acceptedNoiseMultiplier
                      << " relative_seed_selector="
                      << relativeSeedContrastEnabled
                      << " seed_noise_ratio=" << acceptedSeedNoiseRatio
                      << " target_noise_multiplier="
                      << acceptedTargetNoiseMultiplier
                      << " support_voxels=" << acceptedSupportVoxels
                      << " aperture_attempt=" << acceptedApertureAttempt
                      << " boundary_retry=" << boundaryRejectedForCell
                      << " fitted_a=" << cell.majorRadius
                      << " fitted_b=" << cell.bRadius
                      << " fitted_c=" << cell.minorRadius
                      << " pca_accepted=" << pcaAcceptedForCell
                      << " pca_acceptance_mode="
                      << (pcaFullBasisAcceptedForCell
                              ? "full_basis"
                              : (pcaShortAxisOnlyAcceptedForCell
                                      ? "short_axis_only"
                              : (pcaLongAxisOnlyAcceptedForCell
                                      ? "long_axis_only"
                                      : "rejected")))
                      << " theta_x=" << cell.thetaX
                      << " theta_y=" << cell.thetaY
                      << " theta_z=" << cell.thetaZ
                      << std::endl;
        }
        ++fittedCells;
    }

    int verifiedPeakCentroidCandidatePairs = 0;
    int verifiedPeakCentroidMovedPairs = 0;
    if (verifiedPeakSeedCentroidEnabled)
    {
        std::map<int, std::vector<size_t>> pairMembers;
        for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
        {
            if (cells[cellIndex].verifiedRescuePairId >= 0)
            {
                pairMembers[cells[cellIndex].verifiedRescuePairId].push_back(
                    cellIndex);
            }
        }
        verifiedPeakCentroidCandidatePairs =
            static_cast<int>(pairMembers.size());
        for (const auto &[pairId, members] : pairMembers)
        {
            (void)pairId;
            if (members.size() != 2 ||
                !verifiedPeakSupportCentroidValid[members[0]] ||
                !verifiedPeakSupportCentroidValid[members[1]])
            {
                continue;
            }
            for (size_t cellIndex : members)
            {
                DetectedCell &cell = cells[cellIndex];
                cell.centerScaled =
                    verifiedPeakSupportCentroids[cellIndex];
                cell.zForCsv = cell.centerScaled.z / outputZScale;
                shapeCenters[cellIndex] = cell.centerScaled;
                annotateSignalStats(volume, cell);
            }
            ++verifiedPeakCentroidMovedPairs;
        }
        std::cout << "[CellLumen VerifiedPeakSupportCentroid]"
                  << " candidate_pairs="
                  << verifiedPeakCentroidCandidatePairs
                  << " moved_pairs=" << verifiedPeakCentroidMovedPairs
                  << " max_shift_radius_ratio="
                  << verifiedPeakSeedMaxCentroidShiftRadiusRatio
                  << std::endl;
    }

    int verifiedPairValleyAxisCandidatePairs = 0;
    int verifiedPairValleyAxisAppliedPairs = 0;
    if (verifiedPeakSeedCentroidEnabled &&
        config.cellLumen.finalImageShapeVerifiedPairValleyAxisEnabled)
    {
        const float maxAngleRadians = clampf(
            config.cellLumen.finalImageShapeVerifiedPairValleyAxisMaxAngleDegrees,
            0.0f,
            89.0f) * static_cast<float>(CV_PI / 180.0);
        const float halfProminenceFraction = clampf(
            config.cellLumen
                .finalImageShapeVerifiedPairValleyAxisHalfProminenceFraction,
            0.05f,
            0.95f);
        const float searchRadiusScale = std::max(
            1.05f,
            config.cellLumen
                .finalImageShapeVerifiedPairValleyAxisSearchRadiusScale);
        const float minDropFraction = clampf(
            config.cellLumen.finalImageShapeVerifiedPairValleyAxisMinDropFraction,
            0.0f,
            1.0f);
        const float minPeakBalance = clampf(
            config.cellLumen.finalImageShapeVerifiedPairValleyAxisMinPeakBalance,
            0.0f,
            1.0f);
        const float minCenterAlignment = clampf(
            config.cellLumen
                .finalImageShapeVerifiedPairValleyAxisMinCenterAlignment,
            0.0f,
            1.0f);
        const bool useWatershedCenterAxis =
            config.cellLumen
                .finalImageShapeVerifiedPairValleyAxisUseWatershedCenters;
        const float valleySheetDarkRiseFraction = clampf(
            config.cellLumen
                .finalImageShapeVerifiedPairValleySheetDarkRiseFraction,
            0.0f,
            1.0f);
        const float valleySheetCrossRadiusScale = std::max(
            0.25f,
            config.cellLumen
                .finalImageShapeVerifiedPairValleySheetCrossRadiusScale);
        const float valleySheetMinElongation = std::max(
            1.0f,
            config.cellLumen
                .finalImageShapeVerifiedPairValleySheetMinElongation);
        const float valleySheetMinContinuity = clampf(
            config.cellLumen
                .finalImageShapeVerifiedPairValleySheetMinContinuity,
            0.0f,
            1.0f);
        const float valleySheetMinSpanToGapRatio = std::max(
            1.0f,
            config.cellLumen
                .finalImageShapeVerifiedPairValleySheetMinSpanToGapRatio);
        const float valleySheetFlankContrastFraction = clampf(
            config.cellLumen
                .finalImageShapeVerifiedPairValleySheetFlankContrastFraction,
            0.0f,
            1.0f);

        const auto samplePhysical = [&](const cv::Point3f &point) {
            const float rawZ = point.z / outputZScale;
            if (point.x < 0.0f || point.y < 0.0f || rawZ < 0.0f ||
                point.x > static_cast<float>(volume.front().cols - 1) ||
                point.y > static_cast<float>(volume.front().rows - 1) ||
                rawZ > static_cast<float>(volume.size() - 1))
            {
                return std::numeric_limits<float>::quiet_NaN();
            }
            const int x0 = static_cast<int>(std::floor(point.x));
            const int y0 = static_cast<int>(std::floor(point.y));
            const int z0 = static_cast<int>(std::floor(rawZ));
            const int x1 = std::min(x0 + 1, volume.front().cols - 1);
            const int y1 = std::min(y0 + 1, volume.front().rows - 1);
            const int z1 = std::min(z0 + 1, static_cast<int>(volume.size()) - 1);
            const float tx = point.x - static_cast<float>(x0);
            const float ty = point.y - static_cast<float>(y0);
            const float tz = rawZ - static_cast<float>(z0);
            const auto sampleAt = [&](int z, int y, int x) {
                return volume[static_cast<size_t>(z)].ptr<float>(y)[x];
            };
            const float c000 = sampleAt(z0, y0, x0);
            const float c100 = sampleAt(z0, y0, x1);
            const float c010 = sampleAt(z0, y1, x0);
            const float c110 = sampleAt(z0, y1, x1);
            const float c001 = sampleAt(z1, y0, x0);
            const float c101 = sampleAt(z1, y0, x1);
            const float c011 = sampleAt(z1, y1, x0);
            const float c111 = sampleAt(z1, y1, x1);
            const float c00 = c000 + tx * (c100 - c000);
            const float c10 = c010 + tx * (c110 - c010);
            const float c01 = c001 + tx * (c101 - c001);
            const float c11 = c011 + tx * (c111 - c011);
            const float c0 = c00 + ty * (c10 - c00);
            const float c1 = c01 + ty * (c11 - c01);
            return c0 + tz * (c1 - c0);
        };

        struct ValleyAxisMeasurement
        {
            bool valid = false;
            cv::Point3f direction;
            float score = 0.0f;
            float dropFraction = 0.0f;
            float peakBalance = 0.0f;
            float leftRadius = 0.0f;
            float rightRadius = 0.0f;
            float gapWidth = 0.0f;
            float sheetMajorSpan = 0.0f;
            float sheetMinorSpan = 0.0f;
            float sheetElongation = 0.0f;
            float sheetContinuity = 0.0f;
            float sheetSpanToGapRatio = 0.0f;
        };
        std::map<int, std::vector<size_t>> pairMembers;
        for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
        {
            if (cells[cellIndex].verifiedRescuePairId >= 0)
            {
                pairMembers[cells[cellIndex].verifiedRescuePairId].push_back(
                    cellIndex);
            }
        }
        for (const auto &[pairId, members] : pairMembers)
        {
            (void)pairId;
            if (members.size() != 2 ||
                !cells[members[0]].verifiedPreAnchorCenterValid ||
                !cells[members[1]].verifiedPreAnchorCenterValid ||
                !verifiedPeakSupportCentroidValid[members[0]] ||
                !verifiedPeakSupportCentroidValid[members[1]])
            {
                continue;
            }
            ++verifiedPairValleyAxisCandidatePairs;
            const size_t firstIndex = members[0];
            const size_t secondIndex = members[1];
            cv::Point3f coarseDirection =
                cells[secondIndex].verifiedPreAnchorCenterScaled -
                cells[firstIndex].verifiedPreAnchorCenterScaled;
            float coarseNorm = std::sqrt(
                coarseDirection.dot(coarseDirection));
            if (coarseNorm <= 1.0e-5f)
            {
                coarseDirection = shapeCenters[secondIndex] -
                    shapeCenters[firstIndex];
                coarseNorm = std::sqrt(coarseDirection.dot(coarseDirection));
            }
            if (coarseNorm <= 1.0e-5f)
            {
                continue;
            }
            coarseDirection *= 1.0f / coarseNorm;
            cv::Point3f reference = std::abs(coarseDirection.z) < 0.80f
                ? cv::Point3f(0.0f, 0.0f, 1.0f)
                : cv::Point3f(0.0f, 1.0f, 0.0f);
            cv::Point3f basisU = coarseDirection.cross(reference);
            const float basisUNorm = std::sqrt(basisU.dot(basisU));
            if (basisUNorm <= 1.0e-5f)
            {
                continue;
            }
            basisU *= 1.0f / basisUNorm;
            cv::Point3f basisV = coarseDirection.cross(basisU);
            basisV *= 1.0f / std::sqrt(std::max(1.0e-12f, basisV.dot(basisV)));
            const cv::Point3f midpoint =
                0.5f * (shapeCenters[firstIndex] + shapeCenters[secondIndex]);
            const float centerDistance = std::sqrt(std::max(
                1.0e-12f,
                squaredDistance(shapeCenters[firstIndex],
                                shapeCenters[secondIndex])));
            cv::Point3f measuredCenterDirection =
                shapeCenters[secondIndex] - shapeCenters[firstIndex];
            measuredCenterDirection *= 1.0f / centerDistance;
            const float searchRadius = searchRadiusScale * std::max(
                centerDistance,
                0.5f * (cells[firstIndex].majorRadius +
                        cells[secondIndex].majorRadius));
            // Half-voxel sampling makes the measured crossing substantially
            // less sensitive to Pavac's narrow one-voxel dark slit. The cone
            // grid is a numerical search, not a biological threshold.
            const int profileSteps = std::clamp(
                static_cast<int>(std::ceil(4.0f * searchRadius)), 48, 256);
            ValleyAxisMeasurement bestMeasurement;
            int valleySheetEvaluatedDirections = 0;
            float maximumObservedSheetElongation = 0.0f;
            float maximumObservedSheetContinuity = 0.0f;
            constexpr int polarSteps = 6;
            constexpr int azimuthSteps = 24;
            for (int polarIndex = 0; polarIndex <= polarSteps; ++polarIndex)
            {
                if (useWatershedCenterAxis && polarIndex > 0)
                {
                    continue;
                }
                const float polarAngle = maxAngleRadians *
                    static_cast<float>(polarIndex) /
                    static_cast<float>(polarSteps);
                const int ringAzimuthSteps = polarIndex == 0
                    ? 1
                    : azimuthSteps;
                for (int azimuthIndex = 0;
                     azimuthIndex < ringAzimuthSteps;
                     ++azimuthIndex)
                {
                    const float azimuth = 2.0f * static_cast<float>(CV_PI) *
                        static_cast<float>(azimuthIndex) /
                        static_cast<float>(ringAzimuthSteps);
                    cv::Point3f direction = useWatershedCenterAxis
                        ? measuredCenterDirection
                        : std::cos(polarAngle) * coarseDirection +
                              std::sin(polarAngle) *
                                  (std::cos(azimuth) * basisU +
                                   std::sin(azimuth) * basisV);
                    direction *= 1.0f / std::sqrt(std::max(
                        1.0e-12f, direction.dot(direction)));
                    const float centerAlignment = std::abs(
                        direction.dot(measuredCenterDirection));
                    if (centerAlignment + 1.0e-6f < minCenterAlignment)
                    {
                        continue;
                    }
                    std::vector<float> profile(
                        static_cast<size_t>(profileSteps + 1),
                        std::numeric_limits<float>::quiet_NaN());
                    for (int stepIndex = 0;
                         stepIndex <= profileSteps;
                         ++stepIndex)
                    {
                        const float t = -searchRadius +
                            2.0f * searchRadius *
                                static_cast<float>(stepIndex) /
                                static_cast<float>(profileSteps);
                        profile[static_cast<size_t>(stepIndex)] =
                            samplePhysical(midpoint + t * direction);
                    }
                    std::vector<float> finiteProfile;
                    for (float value : profile)
                    {
                        if (std::isfinite(value))
                        {
                            finiteProfile.push_back(value);
                        }
                    }
                    if (finiteProfile.size() < 16)
                    {
                        continue;
                    }
                    const float background = percentileFromValues(
                        finiteProfile, 0.10f);
                    const int middleIndex = profileSteps / 2;
                    const int centralExclusion = std::max(
                        1,
                        static_cast<int>(std::floor(
                            0.08f * centerDistance *
                            static_cast<float>(profileSteps) /
                            (2.0f * searchRadius))));
                    int leftPeakIndex = -1;
                    int rightPeakIndex = -1;
                    for (int index = 1;
                         index < middleIndex - centralExclusion;
                         ++index)
                    {
                        if (std::isfinite(profile[static_cast<size_t>(index)]) &&
                            (leftPeakIndex < 0 ||
                             profile[static_cast<size_t>(index)] >
                                 profile[static_cast<size_t>(leftPeakIndex)]))
                        {
                            leftPeakIndex = index;
                        }
                    }
                    for (int index = middleIndex + centralExclusion;
                         index < profileSteps;
                         ++index)
                    {
                        if (std::isfinite(profile[static_cast<size_t>(index)]) &&
                            (rightPeakIndex < 0 ||
                             profile[static_cast<size_t>(index)] >
                                 profile[static_cast<size_t>(rightPeakIndex)]))
                        {
                            rightPeakIndex = index;
                        }
                    }
                    if (leftPeakIndex < 0 || rightPeakIndex < 0 ||
                        rightPeakIndex - leftPeakIndex < 4)
                    {
                        continue;
                    }
                    int valleyIndex = leftPeakIndex + 1;
                    for (int index = leftPeakIndex + 1;
                         index < rightPeakIndex;
                         ++index)
                    {
                        if (profile[static_cast<size_t>(index)] <
                            profile[static_cast<size_t>(valleyIndex)])
                        {
                            valleyIndex = index;
                        }
                    }
                    const float leftContrast =
                        profile[static_cast<size_t>(leftPeakIndex)] - background;
                    const float rightContrast =
                        profile[static_cast<size_t>(rightPeakIndex)] - background;
                    const float weakerContrast = std::min(
                        leftContrast, rightContrast);
                    const float strongerContrast = std::max(
                        leftContrast, rightContrast);
                    if (weakerContrast <= 1.0e-6f ||
                        strongerContrast <= 1.0e-6f)
                    {
                        continue;
                    }
                    const float peakBalance = weakerContrast / strongerContrast;
                    const float valleyAboveBackground = std::max(
                        0.0f,
                        profile[static_cast<size_t>(valleyIndex)] - background);
                    const float dropFraction = clampf(
                        (weakerContrast - valleyAboveBackground) /
                            weakerContrast,
                        0.0f,
                        1.0f);
                    if (supportLevelDiagnosticsEnabled)
                    {
                        std::cout << "[CellLumen ValleyAxisLineAudit]"
                                  << " direction=(" << direction.x << ','
                                  << direction.y << ',' << direction.z << ')'
                                  << " drop_fraction=" << dropFraction
                                  << " peak_balance=" << peakBalance
                                  << " left_contrast=" << leftContrast
                                  << " right_contrast=" << rightContrast
                                  << '\n';
                    }
                    if (peakBalance + 1.0e-6f < minPeakBalance ||
                        dropFraction + 1.0e-6f < minDropFraction)
                    {
                        continue;
                    }
                    const float stepLength = 2.0f * searchRadius /
                        static_cast<float>(profileSteps);
                    const auto measureRadius = [&](int peakIndex,
                                                   int lowerLimit,
                                                   int upperLimit,
                                                   float peakContrast) {
                        const float threshold = background +
                            halfProminenceFraction * peakContrast;
                        int lower = peakIndex;
                        int upper = peakIndex;
                        while (lower > lowerLimit &&
                               profile[static_cast<size_t>(lower - 1)] >= threshold)
                        {
                            --lower;
                        }
                        while (upper < upperLimit &&
                               profile[static_cast<size_t>(upper + 1)] >= threshold)
                        {
                            ++upper;
                        }
                        return 0.5f * static_cast<float>(upper - lower + 1) *
                            stepLength;
                    };
                    const float leftRadius = measureRadius(
                        leftPeakIndex, 0, valleyIndex, leftContrast);
                    const float rightRadius = measureRadius(
                        rightPeakIndex, valleyIndex, profileSteps, rightContrast);
                    if (leftRadius <= 0.5f || rightRadius <= 0.5f)
                    {
                        continue;
                    }
                    const float gapWidth = std::max(
                        stepLength,
                        static_cast<float>(rightPeakIndex - leftPeakIndex) *
                            stepLength - leftRadius - rightRadius);
                    const float valleyT = -searchRadius +
                        static_cast<float>(valleyIndex) * stepLength;
                    const float leftPeakT = -searchRadius +
                        static_cast<float>(leftPeakIndex) * stepLength;
                    const float rightPeakT = -searchRadius +
                        static_cast<float>(rightPeakIndex) * stepLength;
                    const cv::Point3f valleyPoint =
                        midpoint + valleyT * direction;
                    const float weakerPeak = background + weakerContrast;
                    const float darkThreshold =
                        profile[static_cast<size_t>(valleyIndex)] +
                        valleySheetDarkRiseFraction *
                            (weakerPeak -
                             profile[static_cast<size_t>(valleyIndex)]);
                    const float sheetCrossRadius =
                        valleySheetCrossRadiusScale * 0.5f *
                        (std::min(cells[firstIndex].majorRadius,
                                  cells[firstIndex].bRadius) +
                         std::min(cells[secondIndex].majorRadius,
                                  cells[secondIndex].bRadius));
                    const auto valleySheet = sampleValleySheetMorphology(
                        volume,
                        valleyPoint - direction,
                        valleyPoint + direction,
                        outputZScale,
                        sheetCrossRadius,
                        valleySheetDarkRiseFraction,
                        16,
                        darkThreshold,
                        valleyPoint,
                        valleyT - leftPeakT,
                        rightPeakT - valleyT,
                        background + valleySheetFlankContrastFraction *
                            leftContrast,
                        background + valleySheetFlankContrastFraction *
                            rightContrast);
                    if (valleySheet)
                    {
                        ++valleySheetEvaluatedDirections;
                        maximumObservedSheetElongation = std::max(
                            maximumObservedSheetElongation,
                            valleySheet->elongation);
                        maximumObservedSheetContinuity = std::max(
                            maximumObservedSheetContinuity,
                            valleySheet->continuity);
                        if (supportLevelDiagnosticsEnabled)
                        {
                            std::cout << "[CellLumen ValleyAxisSheetAudit]"
                                      << " direction=(" << direction.x << ','
                                      << direction.y << ',' << direction.z << ')'
                                      << " elongation="
                                      << valleySheet->elongation
                                      << " continuity="
                                      << valleySheet->continuity
                                      << " major_span="
                                      << valleySheet->majorSpan
                                      << " minor_span="
                                      << valleySheet->minorSpan
                                      << " gap_width=" << gapWidth
                                      << " span_to_gap_ratio="
                                      << valleySheet->majorSpan / gapWidth
                                      << '\n';
                        }
                    }
                    if (!valleySheet ||
                        valleySheet->elongation + 1.0e-6f <
                            valleySheetMinElongation ||
                        valleySheet->continuity + 1.0e-6f <
                            valleySheetMinContinuity ||
                        valleySheet->majorSpan / gapWidth + 1.0e-6f <
                            valleySheetMinSpanToGapRatio)
                    {
                        continue;
                    }
                    const float spanToGapRatio =
                        valleySheet->majorSpan / gapWidth;
                    const float normalizedSheetElongation = std::min(
                        2.0f,
                        valleySheet->elongation /
                            std::max(1.0f, valleySheetMinElongation));
                    const float score = dropFraction *
                        std::sqrt(peakBalance) *
                        std::sqrt(normalizedSheetElongation) *
                        std::sqrt(std::min(
                            2.0f,
                            spanToGapRatio / valleySheetMinSpanToGapRatio)) *
                        valleySheet->continuity;
                    if (supportLevelDiagnosticsEnabled)
                    {
                        std::cout << "[CellLumen ValleyAxisCandidate]"
                                  << " direction=(" << direction.x << ','
                                  << direction.y << ',' << direction.z << ')'
                                  << " score=" << score
                                  << " drop_fraction=" << dropFraction
                                  << " peak_balance=" << peakBalance
                                  << " left_radius=" << leftRadius
                                  << " right_radius=" << rightRadius
                                  << " gap_width=" << gapWidth
                                  << " sheet_major_span="
                                  << valleySheet->majorSpan
                                  << " sheet_minor_span="
                                  << valleySheet->minorSpan
                                  << " sheet_elongation="
                                  << valleySheet->elongation
                                  << " sheet_continuity="
                                  << valleySheet->continuity
                                  << " sheet_span_to_gap_ratio="
                                  << spanToGapRatio
                                  << '\n';
                    }
                    if (!bestMeasurement.valid ||
                        score > bestMeasurement.score + 1.0e-6f)
                    {
                        bestMeasurement.valid = true;
                        bestMeasurement.direction = direction;
                        bestMeasurement.score = score;
                        bestMeasurement.dropFraction = dropFraction;
                        bestMeasurement.peakBalance = peakBalance;
                        bestMeasurement.leftRadius = leftRadius;
                        bestMeasurement.rightRadius = rightRadius;
                        bestMeasurement.gapWidth = gapWidth;
                        bestMeasurement.sheetMajorSpan =
                            valleySheet->majorSpan;
                        bestMeasurement.sheetMinorSpan =
                            valleySheet->minorSpan;
                        bestMeasurement.sheetElongation =
                            valleySheet->elongation;
                        bestMeasurement.sheetContinuity =
                            valleySheet->continuity;
                        bestMeasurement.sheetSpanToGapRatio =
                            spanToGapRatio;
                    }
                }
            }
            if (!bestMeasurement.valid)
            {
                std::cout << "[CellLumen VerifiedPairValleyAxis]"
                          << " applied=0"
                          << " reason=no_joint_line_sheet_evidence"
                          << " sheet_evaluated_directions="
                          << valleySheetEvaluatedDirections
                          << " max_sheet_elongation="
                          << maximumObservedSheetElongation
                          << " max_sheet_continuity="
                          << maximumObservedSheetContinuity
                          << std::endl;
                continue;
            }
            const float firstProjection = shapeCenters[firstIndex].dot(
                bestMeasurement.direction);
            const float secondProjection = shapeCenters[secondIndex].dot(
                bestMeasurement.direction);
            const size_t leftIndex = firstProjection <= secondProjection
                ? firstIndex
                : secondIndex;
            const size_t rightIndex = firstProjection <= secondProjection
                ? secondIndex
                : firstIndex;
            const std::array<std::pair<size_t, float>, 2> measuredRadii{{
                {leftIndex, bestMeasurement.leftRadius},
                {rightIndex, bestMeasurement.rightRadius}
            }};
            bool radiiArePancakeNormals = true;
            for (const auto &[cellIndex, measuredRadius] : measuredRadii)
            {
                if (measuredRadius >=
                    std::min(cells[cellIndex].majorRadius,
                             cells[cellIndex].bRadius))
                {
                    radiiArePancakeNormals = false;
                    break;
                }
            }
            if (!radiiArePancakeNormals)
            {
                continue;
            }
            for (const auto &[cellIndex, measuredRadius] : measuredRadii)
            {
                DetectedCell &cell = cells[cellIndex];
                cv::Vec3d normal(
                    bestMeasurement.direction.x,
                    bestMeasurement.direction.y,
                    bestMeasurement.direction.z);
                const cv::Matx33d priorRotation = cellLumenEulerZYXToRotation(
                    cell.thetaX, cell.thetaY, cell.thetaZ);
                cv::Vec3d longAxis(
                    priorRotation(0, 0),
                    priorRotation(1, 0),
                    priorRotation(2, 0));
                longAxis -= normal * normal.dot(longAxis);
                if (cv::norm(longAxis) <= 1.0e-8)
                {
                    const cv::Vec3d fallback = std::abs(normal[2]) < 0.80
                        ? cv::Vec3d(0.0, 0.0, 1.0)
                        : cv::Vec3d(0.0, 1.0, 0.0);
                    longAxis = fallback - normal * normal.dot(fallback);
                }
                longAxis *= 1.0 / std::max(1.0e-12, cv::norm(longAxis));
                cv::Vec3d middleAxis = normal.cross(longAxis);
                middleAxis *= 1.0 /
                    std::max(1.0e-12, cv::norm(middleAxis));
                const cv::Matx33d valleyRotation(
                    longAxis[0], middleAxis[0], normal[0],
                    longAxis[1], middleAxis[1], normal[1],
                    longAxis[2], middleAxis[2], normal[2]);
                cell.minorRadius = measuredRadius;
                cellLumenRotationToEulerZYX(
                    valleyRotation,
                    cell.thetaX,
                    cell.thetaY,
                    cell.thetaZ);
            }
            ++verifiedPairValleyAxisAppliedPairs;
            std::cout << "[CellLumen VerifiedPairValleyAxis]"
                      << " applied=1"
                      << " score=" << bestMeasurement.score
                      << " drop_fraction=" << bestMeasurement.dropFraction
                      << " peak_balance=" << bestMeasurement.peakBalance
                      << " left_radius=" << bestMeasurement.leftRadius
                      << " right_radius=" << bestMeasurement.rightRadius
                      << " gap_width=" << bestMeasurement.gapWidth
                      << " sheet_major_span="
                      << bestMeasurement.sheetMajorSpan
                      << " sheet_minor_span="
                      << bestMeasurement.sheetMinorSpan
                      << " sheet_elongation="
                      << bestMeasurement.sheetElongation
                      << " sheet_continuity="
                      << bestMeasurement.sheetContinuity
                      << " sheet_span_to_gap_ratio="
                      << bestMeasurement.sheetSpanToGapRatio
                      << " direction=(" << bestMeasurement.direction.x
                      << ',' << bestMeasurement.direction.y
                      << ',' << bestMeasurement.direction.z << ')'
                      << std::endl;
        }
    }

    int neighborGeometryPairs = 0;
    int neighborConstrainedCells = 0;
    int neighborUnresolvedPairs = 0;
    int neighborDirectionalIterations = 0;
    int neighborDirectionalFallbacks = 0;
    int neighborVolumeRetentionGuardedCells = 0;
    if (neighborConstraintEnabled && cells.size() > 1)
    {
        // Pair limits are accumulated first and applied once. This makes the
        // result independent of cell iteration order and preserves each fitted
        // ellipsoid's axis ratios. In a merged-only second pass, an untouched
        // neighbor remains a fixed physical obstacle and only the new fit moves.
        std::vector<float> uniformScales(cells.size(), 1.0f);
        const float retainedSeparationFraction =
            1.0f - neighborAllowedOverlapFraction;
        using ShapeAxes = std::array<double, 3>;
        std::vector<ShapeAxes> baseAxes(cells.size());
        for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
        {
            baseAxes[cellIndex] = {
                std::max(1.0e-6, static_cast<double>(cells[cellIndex].majorRadius)),
                std::max(1.0e-6, static_cast<double>(cells[cellIndex].bRadius)),
                std::max(1.0e-6, static_cast<double>(cells[cellIndex].minorRadius))};
        }
        const auto centerLineRadiusFromAxes = [](
            const ShapeAxes &axes,
            const DetectedCell &cell,
            const cv::Point3f &unitDirection) {
            const cv::Vec3d localDirection =
                cellLumenDirectionInLocalAxes(cell, unitDirection);
            const double x = localDirection[0] / axes[0];
            const double y = localDirection[1] / axes[1];
            const double z = localDirection[2] / axes[2];
            return 1.0 / std::sqrt(
                std::max(1.0e-18, x * x + y * y + z * z));
        };
        const auto centerLineRadius = [](const DetectedCell &cell,
                                         const cv::Point3f &unitDirection) {
            const cv::Vec3d localDirection =
                cellLumenDirectionInLocalAxes(cell, unitDirection);
            const double x = localDirection[0] /
                std::max(1.0e-6, static_cast<double>(cell.majorRadius));
            const double y = localDirection[1] /
                std::max(1.0e-6, static_cast<double>(cell.bRadius));
            const double z = localDirection[2] /
                std::max(1.0e-6, static_cast<double>(cell.minorRadius));
            return static_cast<float>(1.0 / std::sqrt(
                std::max(1.0e-12, x * x + y * y + z * z)));
        };
        struct DirectionalNeighborPair
        {
            size_t i = 0;
            size_t j = 0;
            cv::Point3f direction;
            double centerDistance = 0.0;
            double baseRadiusI = 0.0;
            double baseRadiusJ = 0.0;
            double relaxedTargetRadiusSum = 0.0;
            bool adjustableI = false;
            bool adjustableJ = false;
        };
        std::vector<DirectionalNeighborPair> directionalPairs;
        for (size_t i = 0; i < cells.size(); ++i)
        {
            for (size_t j = i + 1; j < cells.size(); ++j)
            {
                const bool adjustableI = fittedThisCall[i];
                const bool adjustableJ = fittedThisCall[j];
                if ((!adjustableI && !adjustableJ) ||
                    !cells[i].finalImageShapeFitted ||
                    !cells[j].finalImageShapeFitted)
                {
                    continue;
                }

                cv::Point3f direction = shapeCenters[j] - shapeCenters[i];
                const float centerDistance = std::sqrt(
                    direction.x * direction.x +
                    direction.y * direction.y +
                    direction.z * direction.z);
                if (centerDistance <= 1.0e-6f)
                {
                    continue;
                }
                direction *= 1.0f / centerDistance;
                const float radiusI = centerLineRadius(cells[i], direction);
                const float radiusJ = centerLineRadius(cells[j], direction);
                const float requiredDistance =
                    retainedSeparationFraction * (radiusI + radiusJ);
                if (centerDistance + 1.0e-6f >= requiredDistance)
                {
                    continue;
                }
                ++neighborGeometryPairs;

                if (directionalNeighborConstraintEnabled)
                {
                    const double physicalRadiusLimit =
                        static_cast<double>(centerDistance) /
                        std::max(1.0e-6,
                                 static_cast<double>(retainedSeparationFraction));
                    const double minimumRadiusI = adjustableI
                        ? static_cast<double>(neighborMinUniformScale) * radiusI
                        : radiusI;
                    const double minimumRadiusJ = adjustableJ
                        ? static_cast<double>(neighborMinUniformScale) * radiusJ
                        : radiusJ;
                    // A pair can be too close to satisfy the requested overlap
                    // even when every adjustable axis reaches its scale floor.
                    // The relaxed target keeps the projection numerically
                    // feasible; the final physical audit still reports that
                    // floor-limited pair as unresolved.
                    const double relaxedTarget = std::max(
                        physicalRadiusLimit,
                        (minimumRadiusI + minimumRadiusJ) * (1.0 + 1.0e-6));
                    directionalPairs.push_back({
                        i,
                        j,
                        direction,
                        centerDistance,
                        radiusI,
                        radiusJ,
                        relaxedTarget,
                        adjustableI,
                        adjustableJ});
                }

                if (adjustableI && adjustableJ)
                {
                    const float pairScale = centerDistance /
                        std::max(1.0e-6f, requiredDistance);
                    uniformScales[i] = std::min(uniformScales[i], pairScale);
                    uniformScales[j] = std::min(uniformScales[j], pairScale);
                }
                else if (adjustableI)
                {
                    const float allowedRadiusI =
                        centerDistance / retainedSeparationFraction - radiusJ;
                    uniformScales[i] = std::min(
                        uniformScales[i],
                        allowedRadiusI / std::max(1.0e-6f, radiusI));
                }
                else
                {
                    const float allowedRadiusJ =
                        centerDistance / retainedSeparationFraction - radiusI;
                    uniformScales[j] = std::min(
                        uniformScales[j],
                        allowedRadiusJ / std::max(1.0e-6f, radiusJ));
                }
            }
        }

        bool directionalProjectionSucceeded = false;
        std::vector<ShapeAxes> directionalLogScales(
            cells.size(), ShapeAxes{0.0, 0.0, 0.0});
        if (directionalNeighborConstraintEnabled && !directionalPairs.empty())
        {
            const double logScaleFloor = std::log(
                std::max(1.0e-6,
                         static_cast<double>(neighborMinUniformScale)));
            const auto scaledAxes = [&](size_t cellIndex) {
                ShapeAxes axes = baseAxes[cellIndex];
                if (fittedThisCall[cellIndex])
                {
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        axes[static_cast<size_t>(axis)] *= std::exp(
                            directionalLogScales[cellIndex]
                                                       [static_cast<size_t>(axis)]);
                    }
                }
                return axes;
            };
            const auto pairViolation = [&](const DirectionalNeighborPair &pair) {
                return centerLineRadiusFromAxes(
                           scaledAxes(pair.i), cells[pair.i], pair.direction) +
                       centerLineRadiusFromAxes(
                           scaledAxes(pair.j), cells[pair.j], pair.direction) -
                       pair.relaxedTargetRadiusSum;
            };

            bool projectionFailed = false;
            bool allPairsSatisfied = false;
            for (int iteration = 0;
                 iteration < directionalNeighborMaxIterations;
                 ++iteration)
            {
                ++neighborDirectionalIterations;
                std::vector<std::pair<double, size_t>> violations;
                violations.reserve(directionalPairs.size());
                for (size_t pairIndex = 0;
                     pairIndex < directionalPairs.size();
                     ++pairIndex)
                {
                    violations.emplace_back(
                        pairViolation(directionalPairs[pairIndex]), pairIndex);
                }
                std::stable_sort(
                    violations.begin(),
                    violations.end(),
                    [](const auto &lhs, const auto &rhs) {
                        return lhs.first > rhs.first;
                    });
                if (violations.empty() ||
                    violations.front().first <= directionalNeighborTolerance)
                {
                    allPairsSatisfied = true;
                    break;
                }

                for (const auto &[recordedViolation, pairIndex] : violations)
                {
                    (void)recordedViolation;
                    const DirectionalNeighborPair &pair =
                        directionalPairs[pairIndex];
                    if (pairViolation(pair) <= directionalNeighborTolerance)
                    {
                        continue;
                    }

                    const ShapeAxes axesI = scaledAxes(pair.i);
                    const ShapeAxes axesJ = scaledAxes(pair.j);
                    const double radiusI = centerLineRadiusFromAxes(
                        axesI, cells[pair.i], pair.direction);
                    const double radiusJ = centerLineRadiusFromAxes(
                        axesJ, cells[pair.j], pair.direction);
                    // Each rotated ellipsoid has a different local view of the
                    // same world-space center line. The projection gradient
                    // must therefore use one squared local direction per cell.
                    const cv::Vec3d localDirectionI =
                        cellLumenDirectionInLocalAxes(
                            cells[pair.i], pair.direction);
                    const cv::Vec3d localDirectionJ =
                        cellLumenDirectionInLocalAxes(
                            cells[pair.j], pair.direction);
                    ShapeAxes gradientI{0.0, 0.0, 0.0};
                    ShapeAxes gradientJ{0.0, 0.0, 0.0};
                    double gradientNormSquared = 0.0;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const size_t axisIndex = static_cast<size_t>(axis);
                        if (pair.adjustableI)
                        {
                            gradientI[axisIndex] =
                                radiusI * radiusI * radiusI *
                                localDirectionI[axis] * localDirectionI[axis] /
                                (axesI[axisIndex] * axesI[axisIndex]);
                            gradientNormSquared +=
                                gradientI[axisIndex] * gradientI[axisIndex];
                        }
                        if (pair.adjustableJ)
                        {
                            gradientJ[axisIndex] =
                                radiusJ * radiusJ * radiusJ *
                                localDirectionJ[axis] * localDirectionJ[axis] /
                                (axesJ[axisIndex] * axesJ[axisIndex]);
                            gradientNormSquared +=
                                gradientJ[axisIndex] * gradientJ[axisIndex];
                        }
                    }
                    if (gradientNormSquared <= 1.0e-18)
                    {
                        projectionFailed = true;
                        break;
                    }

                    const ShapeAxes oldLogI = directionalLogScales[pair.i];
                    const ShapeAxes oldLogJ = directionalLogScales[pair.j];
                    ShapeAxes candidateLogI = oldLogI;
                    ShapeAxes candidateLogJ = oldLogJ;
                    const auto violationAtStep = [&](double step) {
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            const size_t axisIndex = static_cast<size_t>(axis);
                            candidateLogI[axisIndex] = pair.adjustableI
                                ? std::max(
                                      logScaleFloor,
                                      oldLogI[axisIndex] -
                                          step * gradientI[axisIndex])
                                : oldLogI[axisIndex];
                            candidateLogJ[axisIndex] = pair.adjustableJ
                                ? std::max(
                                      logScaleFloor,
                                      oldLogJ[axisIndex] -
                                          step * gradientJ[axisIndex])
                                : oldLogJ[axisIndex];
                        }
                        ShapeAxes candidateAxesI = baseAxes[pair.i];
                        ShapeAxes candidateAxesJ = baseAxes[pair.j];
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            const size_t axisIndex = static_cast<size_t>(axis);
                            if (pair.adjustableI)
                            {
                                candidateAxesI[axisIndex] *=
                                    std::exp(candidateLogI[axisIndex]);
                            }
                            if (pair.adjustableJ)
                            {
                                candidateAxesJ[axisIndex] *=
                                    std::exp(candidateLogJ[axisIndex]);
                            }
                        }
                        return centerLineRadiusFromAxes(
                                   candidateAxesI,
                                   cells[pair.i],
                                   pair.direction) +
                               centerLineRadiusFromAxes(
                                   candidateAxesJ,
                                   cells[pair.j],
                                   pair.direction) -
                               pair.relaxedTargetRadiusSum;
                    };

                    double highStep = 1.0;
                    double highViolation = violationAtStep(highStep);
                    while (highViolation > directionalNeighborTolerance &&
                           highStep < 1.0e8)
                    {
                        highStep *= 2.0;
                        highViolation = violationAtStep(highStep);
                    }
                    if (highViolation > directionalNeighborTolerance)
                    {
                        projectionFailed = true;
                        break;
                    }
                    double lowStep = 0.0;
                    for (int binaryIteration = 0;
                         binaryIteration < 52;
                         ++binaryIteration)
                    {
                        const double middleStep =
                            0.5 * (lowStep + highStep);
                        if (violationAtStep(middleStep) >
                            directionalNeighborTolerance)
                        {
                            lowStep = middleStep;
                        }
                        else
                        {
                            highStep = middleStep;
                        }
                    }
                    violationAtStep(highStep);
                    directionalLogScales[pair.i] = candidateLogI;
                    directionalLogScales[pair.j] = candidateLogJ;
                }
                if (projectionFailed)
                {
                    break;
                }
            }
            if (!projectionFailed && !allPairsSatisfied)
            {
                allPairsSatisfied = true;
                for (const DirectionalNeighborPair &pair : directionalPairs)
                {
                    if (pairViolation(pair) >
                        5.0 * directionalNeighborTolerance)
                    {
                        allPairsSatisfied = false;
                        break;
                    }
                }
            }
            directionalProjectionSucceeded =
                !projectionFailed && allPairsSatisfied;
            if (!directionalProjectionSucceeded)
            {
                ++neighborDirectionalFallbacks;
            }
        }

        for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
        {
            bool constrained = false;
            bool volumeRetentionGuarded = false;
            float proposedScaleA = 1.0f;
            float proposedScaleB = 1.0f;
            float proposedScaleC = 1.0f;
            float appliedScaleA = 1.0f;
            float appliedScaleB = 1.0f;
            float appliedScaleC = 1.0f;
            if (directionalNeighborConstraintEnabled &&
                directionalProjectionSucceeded)
            {
                const ShapeAxes &logScales = directionalLogScales[cellIndex];
                proposedScaleA = static_cast<float>(std::exp(logScales[0]));
                proposedScaleB = static_cast<float>(std::exp(logScales[1]));
                proposedScaleC = static_cast<float>(std::exp(logScales[2]));
                appliedScaleA = proposedScaleA;
                appliedScaleB = proposedScaleB;
                appliedScaleC = proposedScaleC;
                const double proposedLogVolumeScale =
                    logScales[0] + logScales[1] + logScales[2];
                const double minimumLogVolumeScale = std::log(
                    std::max(1.0e-9,
                             static_cast<double>(
                                 neighborMinVolumeRetentionFraction)));
                if (neighborVolumeRetentionGuardEnabled &&
                    proposedLogVolumeScale < minimumLogVolumeScale - 1.0e-12)
                {
                    // Pull the directional proposal toward the image fit in log
                    // scale space. This preserves its axis preference while the
                    // product of the three scales reaches the configured volume
                    // floor exactly. Remaining overlap is reported below instead
                    // of inventing a tiny ellipsoid to repair duplicate centers.
                    const double retentionBlend = std::clamp(
                        minimumLogVolumeScale /
                            std::min(-1.0e-12, proposedLogVolumeScale),
                        0.0,
                        1.0);
                    appliedScaleA = static_cast<float>(
                        std::exp(logScales[0] * retentionBlend));
                    appliedScaleB = static_cast<float>(
                        std::exp(logScales[1] * retentionBlend));
                    appliedScaleC = static_cast<float>(
                        std::exp(logScales[2] * retentionBlend));
                    volumeRetentionGuarded = true;
                }
                constrained = appliedScaleA < 1.0f - 1.0e-6f ||
                    appliedScaleB < 1.0f - 1.0e-6f ||
                    appliedScaleC < 1.0f - 1.0e-6f;
                cells[cellIndex].majorRadius *= appliedScaleA;
                cells[cellIndex].bRadius *= appliedScaleB;
                cells[cellIndex].minorRadius *= appliedScaleC;
            }
            else
            {
                // This is the complete historical path. It also provides a
                // deterministic fallback if the optional projection cannot
                // satisfy every relaxed pair within its iteration budget.
                const float proposedScale = std::clamp(
                    uniformScales[cellIndex], neighborMinUniformScale, 1.0f);
                float appliedScale = proposedScale;
                if (neighborVolumeRetentionGuardEnabled)
                {
                    const float minimumLinearScale = std::cbrt(
                        neighborMinVolumeRetentionFraction);
                    if (appliedScale < minimumLinearScale - 1.0e-6f)
                    {
                        appliedScale = minimumLinearScale;
                        volumeRetentionGuarded = true;
                    }
                }
                proposedScaleA = proposedScale;
                proposedScaleB = proposedScale;
                proposedScaleC = proposedScale;
                appliedScaleA = appliedScale;
                appliedScaleB = appliedScale;
                appliedScaleC = appliedScale;
                constrained = appliedScale < 1.0f - 1.0e-6f;
                cells[cellIndex].majorRadius *= appliedScale;
                cells[cellIndex].bRadius *= appliedScale;
                cells[cellIndex].minorRadius *= appliedScale;
            }
            if (constrained)
            {
                ++neighborConstrainedCells;
            }
            if (volumeRetentionGuarded)
            {
                ++neighborVolumeRetentionGuardedCells;
            }
            if (neighborVolumeRetentionGuardEnabled &&
                (constrained || volumeRetentionGuarded))
            {
                std::cout << "[CellLumen ShapeNeighborConstraint]"
                          << " cell_index=" << cellIndex
                          << " proposed_scale_a=" << proposedScaleA
                          << " proposed_scale_b=" << proposedScaleB
                          << " proposed_scale_c=" << proposedScaleC
                          << " proposed_volume_scale="
                          << proposedScaleA * proposedScaleB * proposedScaleC
                          << " applied_scale_a=" << appliedScaleA
                          << " applied_scale_b=" << appliedScaleB
                          << " applied_scale_c=" << appliedScaleC
                          << " applied_volume_scale="
                          << appliedScaleA * appliedScaleB * appliedScaleC
                          << " volume_retention_guarded="
                          << volumeRetentionGuarded
                          << std::endl;
            }
        }

        // Recount after the simultaneous update. A remaining violation means
        // the configured minimum scale protected a cell from excessive shrink.
        for (size_t i = 0; i < cells.size(); ++i)
        {
            for (size_t j = i + 1; j < cells.size(); ++j)
            {
                const bool consideredI = fittedThisCall[i];
                const bool consideredJ = fittedThisCall[j];
                if ((!consideredI && !consideredJ) ||
                    !cells[i].finalImageShapeFitted ||
                    !cells[j].finalImageShapeFitted)
                {
                    continue;
                }
                cv::Point3f direction = shapeCenters[j] - shapeCenters[i];
                const float centerDistance = std::sqrt(
                    direction.x * direction.x +
                    direction.y * direction.y +
                    direction.z * direction.z);
                if (centerDistance <= 1.0e-6f)
                {
                    continue;
                }
                direction *= 1.0f / centerDistance;
                const float remainingRequiredDistance =
                    retainedSeparationFraction *
                    (centerLineRadius(cells[i], direction) +
                     centerLineRadius(cells[j], direction));
                if (centerDistance + 1.0e-5f < remainingRequiredDistance)
                {
                    ++neighborUnresolvedPairs;
                }
            }
        }
    }

    for (size_t cellIndex = 0; cellIndex < cells.size(); ++cellIndex)
    {
        if (!fittedThisCall[cellIndex] || oldVolumeProducts[cellIndex] <= 0.0f)
        {
            continue;
        }
        volumeRatios.push_back(
            (cells[cellIndex].majorRadius *
             cells[cellIndex].bRadius *
             cells[cellIndex].minorRadius) /
            oldVolumeProducts[cellIndex]);
    }

    const float medianVolumeRatio = volumeRatios.empty()
        ? 1.0f
        : percentileFromValues(std::move(volumeRatios), 0.50f);
    std::cout << "[CellLumen FinalImageShapeRefine]"
              << " enabled=1"
              << " fitted=" << fittedCells
              << " fallback=" << fallbackCells
              << " preserved_fitted=" << preservedFittedCells
              << " only_unfitted=" << onlyUnfittedCells
              << " output_z_scale=" << outputZScale
              << " mask_scale=" << maskRadiusScale
              << " threshold_quantile=" << thresholdQuantile
              << " radius_sigma_scale=" << radiusSigmaScale
              << " median_volume_ratio=" << medianVolumeRatio
              << " mode="
              << (stableConnectedSupportEnabled
                      ? "stable_connected_support_with_legacy_fallback"
                      : "axis_aligned_brightness_covariance")
              << " stable_support_fitted=" << stableSupportFittedCells
              << " stable_support_fallback=" << stableSupportFallbackCells
              << " stable_support_boundary_rejected="
              << stableSupportBoundaryRejectedCells
              << " pca_long_axis_mode="
              << stableSupportPcaLongAxisFirstEnabled
              << " pca_short_axis_mode="
              << stableSupportPcaShortAxisFirstEnabled
              << " pca_accepted=" << pcaAcceptedCells
              << " pca_full_basis_accepted="
              << pcaFullBasisAcceptedCells
              << " pca_long_axis_only_accepted="
              << pcaLongAxisOnlyAcceptedCells
              << " pca_short_axis_only_accepted="
              << pcaShortAxisOnlyAcceptedCells
              << " pca_rejected=" << pcaRejectedCells
              << " relative_seed_selector=" << relativeSeedContrastEnabled
              << " relative_seed_fraction=" << relativeSeedContrastFraction
              << " neighbor_constraint=" << neighborConstraintEnabled
              << " neighbor_volume_retention_guard="
              << neighborVolumeRetentionGuardEnabled
              << " neighbor_min_volume_retention="
              << neighborMinVolumeRetentionFraction
              << " neighbor_volume_retention_guarded_cells="
              << neighborVolumeRetentionGuardedCells
              << " directional_neighbor_constraint="
              << directionalNeighborConstraintEnabled
              << " neighbor_geometry_pairs=" << neighborGeometryPairs
              << " neighbor_constrained_cells=" << neighborConstrainedCells
              << " neighbor_unresolved_pairs=" << neighborUnresolvedPairs
              << " directional_neighbor_iterations="
              << neighborDirectionalIterations
              << " directional_neighbor_fallbacks="
              << neighborDirectionalFallbacks
              << " verified_peak_centroid_pairs="
              << verifiedPeakCentroidMovedPairs
              << " verified_valley_axis_pairs="
              << verifiedPairValleyAxisAppliedPairs
              << " centers_changed="
              << (verifiedPeakCentroidMovedPairs > 0)
              << std::endl;
}

std::vector<CellLumen::DetectedCell> CellLumen::mergeFinalConnectedImageBodies(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (!config.cellLumen.finalConnectedBodyMergeEnabled ||
        volume.empty() || volume.front().empty() || cells.size() < 2)
    {
        return cells;
    }

    const int Z = static_cast<int>(volume.size());
    const int Y = volume.front().rows;
    const int X = volume.front().cols;
    const float outputZScale =
        config.cellLumen.finalImageShapeOutputVoxelZScale > 0.0f
            ? config.cellLumen.finalImageShapeOutputVoxelZScale
            : effectiveZScaling();

    // Recompute the same raw occupancy statistic used by the density adapter.
    // A blend value alone cannot separate sparse frame 25 from frame 50, so
    // this pass has its own default-disabled ratio gate against lowFraction.
    std::uint64_t finiteVoxels = 0;
    std::uint64_t brightVoxels = 0;
    int x0 = 0;
    int x1 = X;
    int y0 = 0;
    int y1 = Y;
    if (config.cellLumen.minOutputCenterX >= 0.0f)
        x0 = std::clamp(static_cast<int>(std::ceil(config.cellLumen.minOutputCenterX)), 0, X);
    if (config.cellLumen.maxOutputCenterX >= 0.0f)
        x1 = std::clamp(static_cast<int>(std::floor(config.cellLumen.maxOutputCenterX)) + 1, 0, X);
    if (config.cellLumen.minOutputCenterY >= 0.0f)
        y0 = std::clamp(static_cast<int>(std::ceil(config.cellLumen.minOutputCenterY)), 0, Y);
    if (config.cellLumen.maxOutputCenterY >= 0.0f)
        y1 = std::clamp(static_cast<int>(std::floor(config.cellLumen.maxOutputCenterY)) + 1, 0, Y);
    for (const cv::Mat &slice : volume)
    {
        for (int y = y0; y < y1; ++y)
        {
            const float *row = slice.ptr<float>(y);
            for (int x = x0; x < x1; ++x)
            {
                const float value = row[x];
                if (!std::isfinite(value)) continue;
                ++finiteVoxels;
                if (value >= config.cellLumen.signalDensityIntensityThreshold)
                    ++brightVoxels;
            }
        }
    }
    const float brightFraction = finiteVoxels > 0
        ? static_cast<float>(static_cast<double>(brightVoxels) /
                             static_cast<double>(finiteVoxels))
        : 0.0f;
    const bool rawDensityRatioValid =
        finiteVoxels > 0 &&
        std::isfinite(config.cellLumen.signalDensityLowFraction) &&
        config.cellLumen.signalDensityLowFraction > 0.0f;
    const float rawDensityRatio = rawDensityRatioValid
        ? brightFraction / config.cellLumen.signalDensityLowFraction
        : 0.0f;
    const float maxLowDensityRatio =
        config.cellLumen.finalConnectedBodyMergeMaxLowDensityFractionRatio;
    if (maxLowDensityRatio >= 0.0f &&
        (finiteVoxels == 0 ||
         !std::isfinite(config.cellLumen.signalDensityLowFraction) ||
         config.cellLumen.signalDensityLowFraction <= 0.0f ||
         !std::isfinite(config.cellLumen.signalDensityIntensityThreshold) ||
         config.cellLumen.signalDensityIntensityThreshold < 0.0f))
    {
        // An enabled density guard must fail closed. Otherwise a malformed
        // profile could accidentally run sparse-only merging on an unmeasured
        // or empty frame and remove valid dense detections.
        std::cout << "[CellLumen FinalConnectedBodyMerge] enabled=1"
                  << " skipped=invalid_raw_density_gate_prerequisites"
                  << " finite_voxels=" << finiteVoxels
                  << " low_fraction="
                  << config.cellLumen.signalDensityLowFraction
                  << " intensity_threshold="
                  << config.cellLumen.signalDensityIntensityThreshold
                  << std::endl;
        return cells;
    }
    if (maxLowDensityRatio >= 0.0f &&
        config.cellLumen.signalDensityLowFraction > 0.0f &&
        brightFraction >
            config.cellLumen.signalDensityLowFraction * maxLowDensityRatio)
    {
        std::cout << "[CellLumen FinalConnectedBodyMerge] enabled=1"
                  << " skipped=raw_density_gate"
                  << " bright_fraction=" << brightFraction
                  << " max_bright_fraction="
                  << config.cellLumen.signalDensityLowFraction * maxLowDensityRatio
                  << std::endl;
        return cells;
    }

    // Same-body evidence intentionally uses a low-frequency raw signal rather
    // than the existing DoG peak guard. DoG can manufacture a dark ring inside
    // one broad Pavac cell and would therefore repeat the original over-split.
    std::vector<cv::Mat> xySmoothed;
    xySmoothed.reserve(volume.size());
    const double sigmaXY = std::max(
        0.0f, config.cellLumen.finalConnectedBodyMergeSignalSigmaXY);
    for (const cv::Mat &slice : volume)
    {
        cv::Mat smoothed;
        if (sigmaXY > 0.0)
            cv::GaussianBlur(slice, smoothed, cv::Size(0, 0), sigmaXY, sigmaXY,
                             cv::BORDER_REPLICATE);
        else
            smoothed = slice.clone();
        xySmoothed.push_back(std::move(smoothed));
    }
    std::vector<cv::Mat> bodySignal;
    bodySignal.reserve(volume.size());
    const float sigmaZ = std::max(
        0.0f, config.cellLumen.finalConnectedBodyMergeSignalSigmaZ);
    const int zRadius = sigmaZ > 0.0f
        ? std::max(1, static_cast<int>(std::ceil(3.0f * sigmaZ)))
        : 0;
    std::vector<float> zWeights(static_cast<size_t>(2 * zRadius + 1), 1.0f);
    float zWeightSum = 1.0f;
    if (zRadius > 0)
    {
        zWeightSum = 0.0f;
        for (int dz = -zRadius; dz <= zRadius; ++dz)
        {
            const float w = std::exp(-0.5f *
                static_cast<float>(dz * dz) / std::max(1.0e-6f, sigmaZ * sigmaZ));
            zWeights[static_cast<size_t>(dz + zRadius)] = w;
            zWeightSum += w;
        }
    }
    for (int z = 0; z < Z; ++z)
    {
        cv::Mat smoothed = cv::Mat::zeros(Y, X, CV_32F);
        for (int dz = -zRadius; dz <= zRadius; ++dz)
        {
            const int sourceZ = std::clamp(z + dz, 0, Z - 1);
            smoothed += xySmoothed[static_cast<size_t>(sourceZ)] *
                (zWeights[static_cast<size_t>(dz + zRadius)] / zWeightSum);
        }
        bodySignal.push_back(std::move(smoothed));
    }
    const float maxCenterRatio = std::max(
        0.0f, config.cellLumen.finalConnectedBodyMergeMaxCenterDistanceRatio);
    const float maxDirectionalRatio = std::max(
        0.0f, config.cellLumen.finalConnectedBodyMergeMaxDirectionalDistanceRatio);
    const float ownershipTolerance = std::max(
        0.1f, config.cellLumen.finalConnectedBodyMergePeakOwnershipTolerance);
    const float connectivityRatio = clampf(
        config.cellLumen.finalConnectedBodyMergeConnectivityRatio, 0.0f, 1.0f);
    const int minBridgeVoxels = std::max(
        1, config.cellLumen.finalConnectedBodyMergeMinBridgeVoxels);
    const bool adaptiveBridgeGateEnabled =
        config.cellLumen.finalConnectedBodyMergeAdaptiveBridgeGateEnabled;
    const float minBridgeAreaToSeparationRatio = std::max(
        0.0f,
        config.cellLumen.finalConnectedBodyMergeMinBridgeAreaToSeparationRatio);
    const float vetoMinRawDensityRatio =
        config.cellLumen.finalConnectedBodyMergeVetoMinRawDensityRatio;
    const float vetoMaxRawDensityRatio =
        config.cellLumen.finalConnectedBodyMergeVetoMaxRawDensityRatio;
    const bool densityBandConfigured =
        vetoMinRawDensityRatio >= 0.0f || vetoMaxRawDensityRatio >= 0.0f;
    const bool vetoDensityPass =
        !densityBandConfigured ||
        (rawDensityRatioValid &&
         (vetoMinRawDensityRatio < 0.0f ||
          rawDensityRatio + 1.0e-6f >= vetoMinRawDensityRatio) &&
         (vetoMaxRawDensityRatio < 0.0f ||
          rawDensityRatio <= vetoMaxRawDensityRatio + 1.0e-6f));
    const float lowDensityOwnedValleyMaxRatio = std::max(
        0.0f,
        config.cellLumen
            .finalConnectedBodyMergeLowDensityOwnedValleyMaxRawDensityRatio);
    const bool lowDensityOwnedValleyMode =
        config.cellLumen
            .finalConnectedBodyMergeLowDensityOwnedValleyModeEnabled &&
        rawDensityRatioValid &&
        rawDensityRatio <= lowDensityOwnedValleyMaxRatio + 1.0e-6f;
    const bool lowDensityOwnedValleyVetoPass =
        lowDensityOwnedValleyMode &&
        config.cellLumen
            .finalConnectedBodyMergeLowDensityOwnedValleyVetoEnabled &&
        rawDensityRatio + 1.0e-6f >=
            std::max(0.0f,
                config.cellLumen
                    .finalConnectedBodyMergeLowDensityOwnedValleyVetoMinRawDensityRatio);
    // A low-occupancy broad cell may contain several independent brightness
    // maxima even though there is no physical valley between them. Only this
    // opt-in measured-density mode replaces the broad peak veto. At higher
    // occupancy the established distinct-peak protection remains exact.
    const bool distinctPeakVetoEnabled =
        config.cellLumen.finalConnectedBodyMergeDistinctPeakVetoEnabled &&
        !lowDensityOwnedValleyMode;
    const bool ownedPeakValleyVetoEnabled =
        config.cellLumen.finalConnectedBodyMergeOwnedPeakValleyVetoEnabled ||
        lowDensityOwnedValleyMode;
    const float ownedPeakValleyMaxRatio = clampf(
        config.cellLumen.finalConnectedBodyMergeOwnedPeakValleyMaxRatio,
        0.0f,
        1.0f);
    const float ownedPeakValleyMinNormalizedSeparation = std::max(
        0.0f,
        config.cellLumen
            .finalConnectedBodyMergeOwnedPeakValleyMinNormalizedSeparation);
    const std::vector<cv::Mat> distinctPeakContrast =
        distinctPeakVetoEnabled && vetoDensityPass
            ? buildFinalMergeGuardContrastVolume(volume)
            : std::vector<cv::Mat>{};

    auto physicalCenter = [outputZScale](const DetectedCell &cell) {
        return cv::Point3f(cell.centerScaled.x,
                           cell.centerScaled.y,
                           cell.zForCsv * outputZScale);
    };
    auto insideConfiguredOutputRange = [&](const cv::Point3f &pointPhysical) {
        const float zScaled = pointPhysical.z /
            std::max(1.0e-6f, outputZScale) * effectiveZScaling();
        return !(
            (config.cellLumen.minOutputCenterX >= 0.0f &&
             pointPhysical.x < config.cellLumen.minOutputCenterX) ||
            (config.cellLumen.maxOutputCenterX >= 0.0f &&
             pointPhysical.x > config.cellLumen.maxOutputCenterX) ||
            (config.cellLumen.minOutputCenterY >= 0.0f &&
             pointPhysical.y < config.cellLumen.minOutputCenterY) ||
            (config.cellLumen.maxOutputCenterY >= 0.0f &&
             pointPhysical.y > config.cellLumen.maxOutputCenterY) ||
            (config.cellLumen.minOutputCenterZScaled >= 0.0f &&
             zScaled < config.cellLumen.minOutputCenterZScaled) ||
            (config.cellLumen.maxOutputCenterZScaled >= 0.0f &&
             zScaled > config.cellLumen.maxOutputCenterZScaled));
    };
    auto insideEllipsoid = [outputZScale, ownershipTolerance](
        const DetectedCell &cell, int x, int y, int z) {
        const float dx = (static_cast<float>(x) - cell.centerScaled.x) /
            std::max(1.0e-3f, cell.majorRadius);
        const float dy = (static_cast<float>(y) - cell.centerScaled.y) /
            std::max(1.0e-3f, cell.bRadius);
        const float dz = ((static_cast<float>(z) - cell.zForCsv) * outputZScale) /
            std::max(1.0e-3f, cell.minorRadius);
        return dx * dx + dy * dy + dz * dz <=
            ownershipTolerance * ownershipTolerance;
    };
    auto directionalRadius = [](const DetectedCell &cell,
                                const cv::Point3f &unit) {
        const float denominator =
            unit.x * unit.x /
                std::max(1.0e-6f, cell.majorRadius * cell.majorRadius) +
            unit.y * unit.y /
                std::max(1.0e-6f, cell.bRadius * cell.bRadius) +
            unit.z * unit.z /
                std::max(1.0e-6f, cell.minorRadius * cell.minorRadius);
        return 1.0f / std::sqrt(std::max(1.0e-6f, denominator));
    };

    struct PairEvidence
    {
        bool sameBody = false;
        cv::Point3i leftPeak{};
        cv::Point3i rightPeak{};
        float localBackground = 0.0f;
        float weakerPeak = 0.0f;
        float threshold = 0.0f;
        int bridgeVoxels = 0;
        float normalizedSeparation = 0.0f;
        float bridgeAreaRatio = 0.0f;
        float requiredBridgeAreaRatio = 0.0f;
        float ownedPeakSeparation = 0.0f;
        float ownedPeakBalance = 0.0f;
        float ownedPeakValleyRatio = 1.0f;
        float ownedPeakValleyDrop = 0.0f;
        bool distinctPeakVeto = false;
        bool ownedPeakValleyVeto = false;
    };
    std::vector<std::vector<PairEvidence>> evidence(
        cells.size(), std::vector<PairEvidence>(cells.size()));
    int geometryPairs = 0;
    int connectedPairs = 0;

    for (size_t i = 0; i < cells.size(); ++i)
    {
        for (size_t j = i + 1; j < cells.size(); ++j)
        {
            if (!cells[i].finalImageShapeFitted || !cells[j].finalImageShapeFitted)
                continue;
            const cv::Point3f a = physicalCenter(cells[i]);
            const cv::Point3f b = physicalCenter(cells[j]);
            cv::Point3f axis = b - a;
            const float distance = static_cast<float>(cv::norm(axis));
            if (distance <= 1.0e-4f) continue;
            axis *= 1.0f / distance;
            const float eqI = std::cbrt(std::max(
                1.0e-6f, cells[i].majorRadius * cells[i].bRadius * cells[i].minorRadius));
            const float eqJ = std::cbrt(std::max(
                1.0e-6f, cells[j].majorRadius * cells[j].bRadius * cells[j].minorRadius));
            if (distance / std::max(1.0e-6f, eqI + eqJ) > maxCenterRatio)
                continue;
            const float directionalRadiusSum =
                directionalRadius(cells[i], axis) +
                directionalRadius(cells[j], axis);
            const float normalizedSeparation =
                distance / std::max(1.0e-6f, directionalRadiusSum);
            if (normalizedSeparation > maxDirectionalRatio)
                continue;
            ++geometryPairs;

            const cv::Point3f midpoint = (a + b) * 0.5f;
            auto ownedPeak = [&](size_t index, bool leftSide) {
                cv::Point3i best(-1, -1, -1);
                float bestValue = -std::numeric_limits<float>::infinity();
                const DetectedCell &cell = cells[index];
                const int rx = static_cast<int>(std::ceil(cell.majorRadius * ownershipTolerance));
                const int ry = static_cast<int>(std::ceil(cell.bRadius * ownershipTolerance));
                const int rz = static_cast<int>(std::ceil(
                    cell.minorRadius * ownershipTolerance / std::max(1.0e-6f, outputZScale)));
                const int cx = static_cast<int>(std::lround(cell.centerScaled.x));
                const int cy = static_cast<int>(std::lround(cell.centerScaled.y));
                const int cz = static_cast<int>(std::lround(cell.zForCsv));
                for (int z = std::max(0, cz - rz); z <= std::min(Z - 1, cz + rz); ++z)
                    for (int y = std::max(0, cy - ry); y <= std::min(Y - 1, cy + ry); ++y)
                        for (int x = std::max(0, cx - rx); x <= std::min(X - 1, cx + rx); ++x)
                        {
                            if (!insideEllipsoid(cell, x, y, z)) continue;
                            const cv::Point3f p(static_cast<float>(x),
                                                static_cast<float>(y),
                                                static_cast<float>(z) * outputZScale);
                            const float side = (p - midpoint).dot(axis);
                            if ((leftSide && side > 0.0f) || (!leftSide && side <= 0.0f))
                                continue;
                            const float value = bodySignal[static_cast<size_t>(z)].ptr<float>(y)[x];
                            if (std::isfinite(value) && value > bestValue)
                            {
                                bestValue = value;
                                best = cv::Point3i(x, y, z);
                            }
                        }
                return std::make_pair(best, bestValue);
            };
            const auto left = ownedPeak(i, true);
            const auto right = ownedPeak(j, false);
            if (left.first.x < 0 || right.first.x < 0 ||
                left.second <= 1.0e-6f || right.second <= 1.0e-6f)
                continue;
            const int pad = 1;
            const int bx0 = std::max(0, static_cast<int>(std::floor(
                std::min(a.x - cells[i].majorRadius * ownershipTolerance,
                         b.x - cells[j].majorRadius * ownershipTolerance) - pad)));
            const int bx1 = std::min(X - 1, static_cast<int>(std::ceil(
                std::max(a.x + cells[i].majorRadius * ownershipTolerance,
                         b.x + cells[j].majorRadius * ownershipTolerance) + pad)));
            const int by0 = std::max(0, static_cast<int>(std::floor(
                std::min(a.y - cells[i].bRadius * ownershipTolerance,
                         b.y - cells[j].bRadius * ownershipTolerance) - pad)));
            const int by1 = std::min(Y - 1, static_cast<int>(std::ceil(
                std::max(a.y + cells[i].bRadius * ownershipTolerance,
                         b.y + cells[j].bRadius * ownershipTolerance) + pad)));
            const int bz0 = std::max(0, static_cast<int>(std::floor(
                std::min(cells[i].zForCsv -
                             cells[i].minorRadius * ownershipTolerance / outputZScale,
                         cells[j].zForCsv -
                             cells[j].minorRadius * ownershipTolerance / outputZScale) - pad)));
            const int bz1 = std::min(Z - 1, static_cast<int>(std::ceil(
                std::max(cells[i].zForCsv +
                             cells[i].minorRadius * ownershipTolerance / outputZScale,
                         cells[j].zForCsv +
                             cells[j].minorRadius * ownershipTolerance / outputZScale) + pad)));
            const int sx = bx1 - bx0 + 1;
            const int sy = by1 - by0 + 1;
            const int sz = bz1 - bz0 + 1;
            if (sx <= 0 || sy <= 0 || sz <= 0) continue;
            std::vector<float> localSignal;
            localSignal.reserve(static_cast<size_t>(sx) * sy * sz);
            for (int z = bz0; z <= bz1; ++z)
                for (int y = by0; y <= by1; ++y)
                    for (int x = bx0; x <= bx1; ++x)
                    {
                        if (!insideEllipsoid(cells[i], x, y, z) &&
                            !insideEllipsoid(cells[j], x, y, z)) continue;
                        const float value =
                            bodySignal[static_cast<size_t>(z)].ptr<float>(y)[x];
                        if (std::isfinite(value)) localSignal.push_back(value);
                    }
            if (localSignal.empty()) continue;
            const float localBackground = percentileFromValues(
                std::move(localSignal),
                clampf(config.cellLumen.finalConnectedBodyMergeBackgroundQuantile,
                       0.0f, 1.0f));
            const float weakerPeak = std::min(left.second, right.second);
            if (weakerPeak <= localBackground + 1.0e-6f) continue;
            const float threshold = localBackground + connectivityRatio *
                (weakerPeak - localBackground);
            auto linear = [=](int x, int y, int z) {
                return ((z - bz0) * sy + (y - by0)) * sx + (x - bx0);
            };
            std::vector<std::uint8_t> seen(
                static_cast<size_t>(sx) * sy * sz, 0);
            std::queue<cv::Point3i> queue;
            queue.push(left.first);
            seen[static_cast<size_t>(linear(left.first.x, left.first.y, left.first.z))] = 1;
            bool reached = false;
            std::array<int, 3> bridgeCrossSections{};
            const float bridgeHalfWidth = std::max(0.75f, distance / 12.0f);
            const std::array<float, 3> bridgeCenters{
                -0.25f * distance, 0.0f, 0.25f * distance};
            while (!queue.empty())
            {
                const cv::Point3i p = queue.front();
                queue.pop();
                if (p == right.first) reached = true;
                const cv::Point3f pp(static_cast<float>(p.x),
                                     static_cast<float>(p.y),
                                     static_cast<float>(p.z) * outputZScale);
                const float axialPosition = (pp - midpoint).dot(axis);
                for (size_t section = 0; section < bridgeCenters.size(); ++section)
                    if (std::abs(axialPosition - bridgeCenters[section]) <=
                        bridgeHalfWidth)
                        ++bridgeCrossSections[section];
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            const int nx = p.x + dx;
                            const int ny = p.y + dy;
                            const int nz = p.z + dz;
                            if (nx < bx0 || nx > bx1 || ny < by0 || ny > by1 ||
                                nz < bz0 || nz > bz1) continue;
                            const size_t li = static_cast<size_t>(linear(nx, ny, nz));
                            if (seen[li]) continue;
                            if (!insideEllipsoid(cells[i], nx, ny, nz) &&
                                !insideEllipsoid(cells[j], nx, ny, nz)) continue;
                            const float value = bodySignal[static_cast<size_t>(nz)].ptr<float>(ny)[nx];
                            if (!std::isfinite(value) || value < threshold) continue;
                            seen[li] = 1;
                            queue.emplace(nx, ny, nz);
                        }
            }
            const int bridgeVoxels = *std::min_element(
                bridgeCrossSections.begin(), bridgeCrossSections.end());
            // Convert the bridge slab count into a dimensionless local shape
            // ratio. A fixed voxel count changes meaning with cell size, Z
            // calibration, and microscope resolution. The expected count is
            // the smaller fitted ellipsoid cross section perpendicular to the
            // center line, multiplied by the physical slab width and divided
            // by the physical voxel volume. Farther candidate centers require
            // proportionally stronger bridge support than nearly coincident
            // fragments from one broad cell.
            const auto centralCrossSectionArea = [&](const DetectedCell &cell) {
                constexpr float pi = 3.14159265358979323846f;
                const float aRadius = std::max(1.0e-3f, cell.majorRadius);
                const float bRadius = std::max(1.0e-3f, cell.bRadius);
                const float cRadius = std::max(1.0e-3f, cell.minorRadius);
                const float directionalScale = std::sqrt(std::max(
                    1.0e-6f,
                    axis.x * axis.x * aRadius * aRadius +
                    axis.y * axis.y * bRadius * bRadius +
                    axis.z * axis.z * cRadius * cRadius));
                return pi * aRadius * bRadius * cRadius / directionalScale;
            };
            const float expectedBridgeSlabVoxels =
                std::min(centralCrossSectionArea(cells[i]),
                         centralCrossSectionArea(cells[j])) *
                (2.0f * bridgeHalfWidth) /
                std::max(1.0e-6f, outputZScale);
            const float bridgeAreaRatio =
                static_cast<float>(bridgeVoxels) /
                std::max(1.0f, expectedBridgeSlabVoxels);
            const float requiredBridgeAreaRatio =
                minBridgeAreaToSeparationRatio * normalizedSeparation;
            const bool adaptiveBridgePass =
                !adaptiveBridgeGateEnabled ||
                bridgeAreaRatio + 1.0e-6f >= requiredBridgeAreaRatio;
            const cv::Point3f leftPeakRaw(
                static_cast<float>(left.first.x),
                static_cast<float>(left.first.y),
                static_cast<float>(left.first.z));
            const cv::Point3f rightPeakRaw(
                static_cast<float>(right.first.x),
                static_cast<float>(right.first.y),
                static_cast<float>(right.first.z));
            const float peakDx = rightPeakRaw.x - leftPeakRaw.x;
            const float peakDy = rightPeakRaw.y - leftPeakRaw.y;
            const float peakDz =
                (rightPeakRaw.z - leftPeakRaw.z) * outputZScale;
            const float ownedPeakSeparation = std::sqrt(
                peakDx * peakDx + peakDy * peakDy + peakDz * peakDz);
            const float strongerPeak = std::max(left.second, right.second);
            const float weakerPeakExcess = std::max(
                0.0f, weakerPeak - localBackground);
            const float strongerPeakExcess = std::max(
                0.0f, strongerPeak - localBackground);
            const float ownedPeakBalance = weakerPeakExcess /
                std::max(1.0e-6f, strongerPeakExcess);
            const float valley = sampleLineMinimum(
                bodySignal, leftPeakRaw, rightPeakRaw);
            const float valleyExcess = std::max(
                0.0f, valley - localBackground);
            const float ownedPeakValleyRatio = valleyExcess /
                std::max(1.0e-6f, weakerPeakExcess);
            const float ownedPeakValleyDrop =
                weakerPeakExcess - valleyExcess;
            // Broad Pavac halos can form a thick low-frequency connection even
            // when two compact cell cores remain independently visible. This
            // optional veto reuses the established local contrast peak and
            // dark-valley evidence before accepting a connected-body merge.
            // It is controlled by a new default-off switch, so every existing
            // dataset keeps its historical decisions unless its YAML opts in.
            const bool distinctPeakVeto =
                distinctPeakVetoEnabled &&
                vetoDensityPass &&
                reached &&
                bridgeVoxels >= minBridgeVoxels &&
                adaptiveBridgePass &&
                shouldPreserveDistinctPeakPair(
                    distinctPeakContrast, cells[i], cells[j]);
            // At moderate raw image density, two independently owned peaks
            // separated by a real low-frequency valley are more consistent
            // with neighboring cells than fragments of one body. The density
            // band and normalized separation keep this default-off veto from
            // protecting early broad-cell fragments or dense duplicate basins.
            const bool ownedPeakValleyVeto =
                ownedPeakValleyVetoEnabled &&
                (vetoDensityPass || lowDensityOwnedValleyVetoPass) &&
                reached &&
                bridgeVoxels >= minBridgeVoxels &&
                adaptiveBridgePass &&
                normalizedSeparation + 1.0e-6f >=
                    ownedPeakValleyMinNormalizedSeparation &&
                    ownedPeakValleyRatio <= ownedPeakValleyMaxRatio + 1.0e-6f;
            const bool reanchoredPairVeto =
                config.cellLumen
                    .finalConnectedBodyMergePreserveReanchoredPairs &&
                ((cells[i].distinctPeakPairId >= 0 &&
                  cells[i].distinctPeakPairId == cells[j].distinctPeakPairId) ||
                 (cells[i].verifiedRescuePairId >= 0 &&
                  cells[i].verifiedRescuePairId ==
                      cells[j].verifiedRescuePairId));
            PairEvidence pair;
            pair.sameBody = reached &&
                bridgeVoxels >= minBridgeVoxels &&
                adaptiveBridgePass &&
                !distinctPeakVeto &&
                !ownedPeakValleyVeto &&
                !reanchoredPairVeto;
            pair.leftPeak = left.first;
            pair.rightPeak = right.first;
            pair.localBackground = localBackground;
            pair.weakerPeak = weakerPeak;
            pair.threshold = threshold;
            pair.bridgeVoxels = bridgeVoxels;
            pair.normalizedSeparation = normalizedSeparation;
            pair.bridgeAreaRatio = bridgeAreaRatio;
            pair.requiredBridgeAreaRatio = requiredBridgeAreaRatio;
            pair.ownedPeakSeparation = ownedPeakSeparation;
            pair.ownedPeakBalance = ownedPeakBalance;
            pair.ownedPeakValleyRatio = ownedPeakValleyRatio;
            pair.ownedPeakValleyDrop = ownedPeakValleyDrop;
            pair.distinctPeakVeto = distinctPeakVeto;
            pair.ownedPeakValleyVeto = ownedPeakValleyVeto;
            evidence[i][j] = pair;
            evidence[j][i] = pair;
            if (pair.sameBody) ++connectedPairs;
            std::cout << "[CellLumen FinalConnectedBodyPair]"
                      << " i=" << i << " j=" << j
                      << " reached=" << reached
                      << " minimum_cross_section_voxels=" << bridgeVoxels
                      << " normalized_separation=" << normalizedSeparation
                      << " bridge_area_ratio=" << bridgeAreaRatio
                      << " required_bridge_area_ratio="
                      << requiredBridgeAreaRatio
                      << " adaptive_bridge_pass=" << adaptiveBridgePass
                      << " owned_peak_separation=" << ownedPeakSeparation
                      << " owned_peak_balance=" << ownedPeakBalance
                      << " owned_peak_valley_ratio="
                      << ownedPeakValleyRatio
                      << " owned_peak_valley_drop="
                      << ownedPeakValleyDrop
                      << " distinct_peak_veto=" << distinctPeakVeto
                      << " owned_peak_valley_veto="
                      << ownedPeakValleyVeto
                      << " reanchored_pair_veto="
                      << reanchoredPairVeto
                      << " raw_density_ratio=" << rawDensityRatio
                      << " veto_density_pass=" << vetoDensityPass
                      << " low_density_owned_valley_mode="
                      << lowDensityOwnedValleyMode
                      << " low_density_owned_valley_veto_pass="
                      << lowDensityOwnedValleyVetoPass
                      << " local_background=" << localBackground
                      << " threshold=" << threshold
                      << " connectivity_test=fixed_relative_threshold_26_neighbor"
                      << " same_body=" << pair.sameBody << std::endl;
        }
    }

    // The connected-body pass examines a broad clipped contrast volume before
    // fitted centers and ellipsoids are changed. When either its broad local
    // peak test or its independently owned peak test has already found two
    // separated peaks with a real valley, carry only that pair identity into
    // the later duplicate pass. This avoids recomputing the decision inside a
    // narrower fitted ellipsoid that may no longer contain the second peak.
    // No annotation, frame number, or target count participates in this tag.
    std::vector<DetectedCell> taggedCells = cells;
    int nextConnectedBodyDistinctPeakPairId = 0;
    const bool preserveConnectedBodyDistinctPeakPairs =
        config.cellLumen
            .finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs;
    const bool preserveConnectedBodyOwnedValleyPairs =
        config.cellLumen
            .finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs;
    const float ownedValleyMinRawDensityRatio = std::max(
        0.0f,
        config.cellLumen
            .finalMutualEllipsoidDuplicateOwnedValleyMinRawDensityRatio);
    if (preserveConnectedBodyDistinctPeakPairs ||
        preserveConnectedBodyOwnedValleyPairs)
    {
        for (size_t i = 0; i < cells.size(); ++i)
        {
            for (size_t j = i + 1; j < cells.size(); ++j)
            {
                const bool preserveDistinctPeak =
                    preserveConnectedBodyDistinctPeakPairs &&
                    evidence[i][j].distinctPeakVeto;
                // Sparse broad cells can have several owned texture peaks.
                // Transfer that evidence only when the image itself reports a
                // dense foreground occupancy, which is the regime where true
                // neighboring cells commonly share a broad Pavac halo.
                const bool preserveOwnedValley =
                    preserveConnectedBodyOwnedValleyPairs &&
                    rawDensityRatio + 1.0e-6f >=
                        ownedValleyMinRawDensityRatio &&
                    evidence[i][j].ownedPeakValleyVeto;
                if (!preserveDistinctPeak && !preserveOwnedValley)
                {
                    continue;
                }
                taggedCells[i].connectedBodyDistinctPeakPairIds.push_back(
                    nextConnectedBodyDistinctPeakPairId);
                taggedCells[j].connectedBodyDistinctPeakPairIds.push_back(
                    nextConnectedBodyDistinctPeakPairId);
                ++nextConnectedBodyDistinctPeakPairId;
            }
        }
    }

    // Build each group once with complete-link membership. A chain of pairwise
    // overlaps cannot pull two endpoints together unless every pair has its
    // own thick 3D image connection.
    std::vector<std::vector<size_t>> groups;
    std::vector<bool> assigned(cells.size(), false);
    for (size_t seed = 0; seed < cells.size(); ++seed)
    {
        if (assigned[seed]) continue;
        std::vector<size_t> group{seed};
        for (size_t candidate = seed + 1; candidate < cells.size(); ++candidate)
        {
            if (assigned[candidate]) continue;
            bool complete = true;
            for (size_t member : group)
                if (!evidence[member][candidate].sameBody)
                {
                    complete = false;
                    break;
                }
            if (complete) group.push_back(candidate);
        }
        for (size_t member : group) assigned[member] = true;
        groups.push_back(std::move(group));
    }

    int proposedMerges = 0;
    for (const auto &group : groups)
        if (group.size() > 1) proposedMerges += static_cast<int>(group.size() - 1);
    const bool diagnosticOnly =
        config.cellLumen.finalConnectedBodyMergeDiagnosticOnly;
    if (proposedMerges == 0)
    {
        std::cout << "[CellLumen FinalConnectedBodyMerge] enabled=1"
                  << " diagnostic_only=" << diagnosticOnly
                  << " bright_fraction=" << brightFraction
                  << " raw_density_ratio=" << rawDensityRatio
                  << " veto_density_pass=" << vetoDensityPass
                  << " geometry_pairs=" << geometryPairs
                  << " connected_pairs=" << connectedPairs
                  << " proposed_removed=" << proposedMerges
                  << " before=" << cells.size()
                  << " after=" << cells.size() << std::endl;
        return taggedCells;
    }

    std::vector<DetectedCell> merged;
    merged.reserve(cells.size());
    int appliedMerges = 0;
    int rejectedGroups = 0;
    const float centroidRatio = clampf(
        config.cellLumen.finalConnectedBodyMergeCentroidThresholdRatio, 0.0f, 1.0f);
    for (const std::vector<size_t> &group : groups)
    {
        if (group.size() == 1)
        {
            merged.push_back(taggedCells[group.front()]);
            continue;
        }
        size_t representative = group.front();
        for (size_t member : group)
            if (cells[member].top10MinusShell > cells[representative].top10MinusShell)
                representative = member;
        DetectedCell cell = taggedCells[representative];
        int inheritedVerifiedRescuePairId = -1;
        bool conflictingVerifiedRescuePairIds = false;
        for (size_t member : group)
        {
            cell.connectedBodyDistinctPeakPairIds.insert(
                cell.connectedBodyDistinctPeakPairIds.end(),
                taggedCells[member].connectedBodyDistinctPeakPairIds.begin(),
                taggedCells[member].connectedBodyDistinctPeakPairIds.end());
            const int memberPairId = taggedCells[member].verifiedRescuePairId;
            if (memberPairId >= 0)
            {
                if (inheritedVerifiedRescuePairId < 0)
                {
                    inheritedVerifiedRescuePairId = memberPairId;
                }
                else if (inheritedVerifiedRescuePairId != memberPairId)
                {
                    conflictingVerifiedRescuePairIds = true;
                }
            }
        }
        // Complete-link grouping has already prevented the two members of one
        // protected rescue pair from entering this same group. Preserve its
        // identity when ordinary fragments merge into either member so the
        // later ellipsoid cleanup cannot erase the pair indirectly.
        cell.verifiedRescuePairId = conflictingVerifiedRescuePairIds
            ? -1
            : inheritedVerifiedRescuePairId;
        if (!conflictingVerifiedRescuePairIds &&
            inheritedVerifiedRescuePairId >= 0)
        {
            for (size_t member : group)
            {
                const DetectedCell &source = taggedCells[member];
                if (source.verifiedRescuePairId ==
                        inheritedVerifiedRescuePairId &&
                    source.verifiedPeakAnchorValid)
                {
                    cell.verifiedPeakAnchorValid = true;
                    cell.verifiedPeakAnchorScaled =
                        source.verifiedPeakAnchorScaled;
                    break;
                }
            }
        }
        std::sort(cell.connectedBodyDistinctPeakPairIds.begin(),
                  cell.connectedBodyDistinctPeakPairIds.end());
        cell.connectedBodyDistinctPeakPairIds.erase(
            std::unique(cell.connectedBodyDistinctPeakPairIds.begin(),
                        cell.connectedBodyDistinctPeakPairIds.end()),
            cell.connectedBodyDistinctPeakPairIds.end());
        // Recompute the component threshold as a relative signal threshold.
        // Scaling the absolute pair threshold also scales its background term
        // and can disconnect a valid body for reasons unrelated to contrast.
        float groupThreshold = -std::numeric_limits<float>::infinity();
        for (size_t aIndex = 0; aIndex < group.size(); ++aIndex)
            for (size_t bIndex = aIndex + 1; bIndex < group.size(); ++bIndex)
            {
                const PairEvidence &pair = evidence[group[aIndex]][group[bIndex]];
                const float pairCentroidThreshold = pair.localBackground +
                    centroidRatio * (pair.weakerPeak - pair.localBackground);
                groupThreshold = std::max(groupThreshold, pairCentroidThreshold);
            }

        double weightSum = 0.0;
        double weightedX = 0.0;
        double weightedY = 0.0;
        double weightedZ = 0.0;
        int gx0 = X - 1, gx1 = 0, gy0 = Y - 1, gy1 = 0, gz0 = Z - 1, gz1 = 0;
        for (size_t member : group)
        {
            gx0 = std::min(gx0, std::max(0, static_cast<int>(std::floor(
                cells[member].centerScaled.x - cells[member].majorRadius * ownershipTolerance))));
            gx1 = std::max(gx1, std::min(X - 1, static_cast<int>(std::ceil(
                cells[member].centerScaled.x + cells[member].majorRadius * ownershipTolerance))));
            gy0 = std::min(gy0, std::max(0, static_cast<int>(std::floor(
                cells[member].centerScaled.y - cells[member].bRadius * ownershipTolerance))));
            gy1 = std::max(gy1, std::min(Y - 1, static_cast<int>(std::ceil(
                cells[member].centerScaled.y + cells[member].bRadius * ownershipTolerance))));
            gz0 = std::min(gz0, std::max(0, static_cast<int>(std::floor(
                cells[member].zForCsv - cells[member].minorRadius * ownershipTolerance /
                    std::max(1.0e-6f, outputZScale)))));
            gz1 = std::max(gz1, std::min(Z - 1, static_cast<int>(std::ceil(
                cells[member].zForCsv + cells[member].minorRadius * ownershipTolerance /
                    std::max(1.0e-6f, outputZScale)))));
        }
        const int gsx = gx1 - gx0 + 1;
        const int gsy = gy1 - gy0 + 1;
        const int gsz = gz1 - gz0 + 1;
        auto groupLinear = [=](int x, int y, int z) {
            return ((z - gz0) * gsy + (y - gy0)) * gsx + (x - gx0);
        };
        auto insideGroupBody = [&](int x, int y, int z) {
            for (size_t member : group)
                if (insideEllipsoid(cells[member], x, y, z)) return true;
            return false;
        };
        const PairEvidence &seedEvidence = evidence[group[0]][group[1]];
        std::queue<cv::Point3i> bodyQueue;
        std::vector<std::uint8_t> bodySeen(
            static_cast<size_t>(gsx) * gsy * gsz, 0);
        const float seedSignal = bodySignal[static_cast<size_t>(
            seedEvidence.leftPeak.z)].ptr<float>(seedEvidence.leftPeak.y)[
                seedEvidence.leftPeak.x];
        if (std::isfinite(seedSignal) && seedSignal >= groupThreshold)
        {
            bodyQueue.push(seedEvidence.leftPeak);
            bodySeen[static_cast<size_t>(groupLinear(seedEvidence.leftPeak.x,
                                                    seedEvidence.leftPeak.y,
                                                    seedEvidence.leftPeak.z))] = 1;
        }
        while (!bodyQueue.empty())
        {
            const cv::Point3i p = bodyQueue.front();
            bodyQueue.pop();
            const float value = bodySignal[static_cast<size_t>(p.z)].ptr<float>(p.y)[p.x];
            const double weight = std::max(
                1.0e-6, static_cast<double>(value - groupThreshold));
            weightSum += weight;
            weightedX += weight * p.x;
            weightedY += weight * p.y;
            weightedZ += weight * p.z;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        const int nx = p.x + dx;
                        const int ny = p.y + dy;
                        const int nz = p.z + dz;
                        if (nx < gx0 || nx > gx1 || ny < gy0 || ny > gy1 ||
                            nz < gz0 || nz > gz1) continue;
                        const size_t li = static_cast<size_t>(groupLinear(nx, ny, nz));
                        if (bodySeen[li] || !insideGroupBody(nx, ny, nz)) continue;
                        const float nextValue =
                            bodySignal[static_cast<size_t>(nz)].ptr<float>(ny)[nx];
                        if (!std::isfinite(nextValue) || nextValue < groupThreshold) continue;
                        bodySeen[li] = 1;
                        bodyQueue.emplace(nx, ny, nz);
                    }
        }

        // Complete-link pairing is established at the merge threshold. The
        // center pass can use a stricter threshold, so every member peak must
        // be checked again before any detections are removed. This prevents a
        // centroid from being computed from only one lobe of a multi-cell
        // group when the stricter component has split apart.
        std::vector<cv::Point3i> memberPeaks;
        memberPeaks.reserve(group.size());
        memberPeaks.push_back(seedEvidence.leftPeak);
        for (size_t memberIndex = 1; memberIndex < group.size(); ++memberIndex)
        {
            const PairEvidence &anchorEvidence =
                evidence[group.front()][group[memberIndex]];
            memberPeaks.push_back(anchorEvidence.rightPeak);
        }
        bool allMemberPeaksConnected = true;
        for (const cv::Point3i &peak : memberPeaks)
        {
            if (peak.x < gx0 || peak.x > gx1 ||
                peak.y < gy0 || peak.y > gy1 ||
                peak.z < gz0 || peak.z > gz1 ||
                !bodySeen[static_cast<size_t>(groupLinear(peak.x, peak.y, peak.z))])
            {
                allMemberPeaksConnected = false;
                break;
            }
        }
        if (!allMemberPeaksConnected)
        {
            ++rejectedGroups;
            std::cout << "[CellLumen FinalConnectedBodyGroup] members=";
            for (size_t member : group) std::cout << member << ",";
            std::cout << " rejected=member_peak_disconnected_at_centroid_threshold"
                      << " group_threshold=" << groupThreshold
                      << " diagnostic_only=" << diagnosticOnly << std::endl;
            for (size_t member : group) merged.push_back(taggedCells[member]);
            continue;
        }
        cv::Point3f proposedPhysical = physicalCenter(cell);
        if (weightSum > 1.0e-8)
        {
            proposedPhysical = cv::Point3f(
                static_cast<float>(weightedX / weightSum),
                static_cast<float>(weightedY / weightSum),
                static_cast<float>(weightedZ / weightSum) * outputZScale);
        }

        double referenceWeight = 0.0;
        cv::Point3f referencePhysical{};
        float maximumGroupRadius = 0.0f;
        for (size_t member : group)
        {
            const double memberWeight = std::max(1, cells[member].voxelCount);
            referencePhysical += physicalCenter(cells[member]) *
                static_cast<float>(memberWeight);
            referenceWeight += memberWeight;
            maximumGroupRadius = std::max(
                maximumGroupRadius,
                std::cbrt(std::max(
                    1.0e-6f,
                    cells[member].majorRadius * cells[member].bRadius *
                        cells[member].minorRadius)));
        }
        referencePhysical *= static_cast<float>(1.0 / std::max(1.0, referenceWeight));
        const float maxCenterMove = std::max(
            0.0f,
            config.cellLumen.finalConnectedBodyMergeMaxCenterMoveRadiusRatio) *
            maximumGroupRadius;
        if (static_cast<float>(cv::norm(proposedPhysical - referencePhysical)) >
            maxCenterMove)
        {
            proposedPhysical = referencePhysical;
        }

        // The weighted centroid can fall between voxels or just outside a
        // curved body. Prefer the nearest image-supported voxel, but never let
        // this final snap bypass the configured movement limit. If the body
        // has no voxel inside that limit, retain the already-clamped floating
        // point instead of silently making an excessive center jump.
        cv::Point3i snapped = seedEvidence.leftPeak;
        float bestSnapDistanceSq = std::numeric_limits<float>::infinity();
        bool snappedToBody = false;
        for (int z = gz0; z <= gz1; ++z)
            for (int y = gy0; y <= gy1; ++y)
                for (int x = gx0; x <= gx1; ++x)
                {
                    if (!bodySeen[static_cast<size_t>(groupLinear(x, y, z))]) continue;
                    const cv::Point3f pointPhysical(
                        static_cast<float>(x), static_cast<float>(y),
                        static_cast<float>(z) * outputZScale);
                    if (!insideConfiguredOutputRange(pointPhysical)) continue;
                    if (static_cast<float>(cv::norm(
                            pointPhysical - referencePhysical)) >
                        maxCenterMove + 1.0e-5f)
                        continue;
                    const float distanceSq = squaredDistance(
                        pointPhysical, proposedPhysical);
                    if (distanceSq < bestSnapDistanceSq)
                    {
                        bestSnapDistanceSq = distanceSq;
                        snapped = cv::Point3i(x, y, z);
                        snappedToBody = true;
                    }
                }
        const cv::Point3f finalPhysical = snappedToBody
            ? cv::Point3f(static_cast<float>(snapped.x),
                          static_cast<float>(snapped.y),
                          static_cast<float>(snapped.z) * outputZScale)
            : proposedPhysical;
        if (!insideConfiguredOutputRange(finalPhysical))
        {
            ++rejectedGroups;
            std::cout << "[CellLumen FinalConnectedBodyGroup] members=";
            for (size_t member : group) std::cout << member << ",";
            std::cout << " rejected=center_outside_output_range"
                      << " diagnostic_only=" << diagnosticOnly << std::endl;
            for (size_t member : group) merged.push_back(taggedCells[member]);
            continue;
        }
        appliedMerges += static_cast<int>(group.size() - 1);
        cell.centerScaled.x = finalPhysical.x;
        cell.centerScaled.y = finalPhysical.y;
        cell.zForCsv = finalPhysical.z / std::max(1.0e-6f, outputZScale);
        cell.centerScaled.z = cell.zForCsv * effectiveZScaling();
        const float finalMove = static_cast<float>(cv::norm(
            cv::Point3f(cell.centerScaled.x, cell.centerScaled.y,
                        cell.zForCsv * outputZScale) - referencePhysical));

        std::cout << "[CellLumen FinalConnectedBodyGroup] members=";
        for (size_t member : group) std::cout << member << ",";
        std::cout << " proposed_center=(" << proposedPhysical.x << ","
                  << proposedPhysical.y << ","
                  << proposedPhysical.z / std::max(1.0e-6f, outputZScale) << ")"
                  << " snapped_center=(" << cell.centerScaled.x << ","
                  << cell.centerScaled.y << "," << cell.zForCsv << ")"
                  << " reference_center=(" << referencePhysical.x << ","
                  << referencePhysical.y << ","
                  << referencePhysical.z / std::max(1.0e-6f, outputZScale) << ")"
                  << " final_move=" << finalMove
                  << " max_move=" << maxCenterMove
                  << " center_support="
                  << (snappedToBody ? "component_voxel" : "clamped_centroid")
                  << " diagnostic_only=" << diagnosticOnly << std::endl;
        for (size_t member : group)
        {
            cell.majorRadius = std::max(cell.majorRadius, cells[member].majorRadius);
            cell.bRadius = std::max(cell.bRadius, cells[member].bRadius);
            cell.minorRadius = std::max(cell.minorRadius, cells[member].minorRadius);
            cell.component.x0 = std::min(cell.component.x0, cells[member].component.x0);
            cell.component.x1 = std::max(cell.component.x1, cells[member].component.x1);
            cell.component.y0 = std::min(cell.component.y0, cells[member].component.y0);
            cell.component.y1 = std::max(cell.component.y1, cells[member].component.y1);
            cell.component.z0 = std::min(cell.component.z0, cells[member].component.z0);
            cell.component.z1 = std::max(cell.component.z1, cells[member].component.z1);
        }
        cell.distinctPeakPairId = -1;
        cell.finalImageShapeFitted = false;
        annotateSignalStats(volume, cell);
        merged.push_back(std::move(cell));
    }
    std::sort(merged.begin(), merged.end(), detectedCellCenterYxzLess);
    for (size_t i = 0; i < merged.size(); ++i)
    {
        merged[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        merged[i].zForCsv = merged[i].centerScaled.z / effectiveZScaling();
    }
    std::cout << "[CellLumen FinalConnectedBodyMerge] enabled=1"
              << " diagnostic_only=" << diagnosticOnly
              << " bright_fraction=" << brightFraction
              << " raw_density_ratio=" << rawDensityRatio
              << " veto_density_pass=" << vetoDensityPass
              << " low_density_owned_valley_mode="
              << lowDensityOwnedValleyMode
              << " geometry_pairs=" << geometryPairs
              << " connected_pairs=" << connectedPairs
              << " proposed_removed=" << proposedMerges
              << " removed=" << appliedMerges
              << " rejected_groups=" << rejectedGroups
              << " before=" << cells.size()
              << " after="
              << (diagnosticOnly ? cells.size() : cells.size() - appliedMerges)
              << " center_mode=connected_body_restricted_weighted_centroid"
              << std::endl;
    return diagnosticOnly ? taggedCells : merged;
}

std::vector<CellLumen::DetectedCell> CellLumen::filterMutuallyContainedEllipsoidDuplicates(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (!config.cellLumen.finalMutualEllipsoidDuplicateFilterEnabled ||
        cells.size() < 2)
    {
        return cells;
    }

    const int cellCount = static_cast<int>(cells.size());
    if ((config.cellLumen.finalMutualEllipsoidDuplicateFilterMinCells > 0 &&
         cellCount < config.cellLumen.finalMutualEllipsoidDuplicateFilterMinCells) ||
        (config.cellLumen.finalMutualEllipsoidDuplicateFilterMaxCells > 0 &&
         cellCount > config.cellLumen.finalMutualEllipsoidDuplicateFilterMaxCells))
    {
        std::cout << "[CellLumen MutualEllipsoidDuplicateFilter]"
                  << " enabled=1"
                  << " skipped=count_gate"
                  << " cells=" << cellCount
                  << " min_cells="
                  << config.cellLumen.finalMutualEllipsoidDuplicateFilterMinCells
                  << " max_cells="
                  << config.cellLumen.finalMutualEllipsoidDuplicateFilterMaxCells
                  << std::endl;
        return cells;
    }

    const float maxContainment = std::max(
        0.0f,
        config.cellLumen.finalMutualEllipsoidDuplicateMaxContainment);
    const bool deepOverlapEnabled =
        config.cellLumen.finalMutualEllipsoidDuplicateDeepOverlapEnabled;
    const float deepOverlapMaxDistanceRatio = std::max(
        0.0f,
        config.cellLumen.finalMutualEllipsoidDuplicateDeepOverlapMaxDistanceRatio);
    const float outputZScale =
        config.cellLumen.finalMutualEllipsoidDuplicateOutputVoxelZScale > 0.0f
        ? config.cellLumen.finalMutualEllipsoidDuplicateOutputVoxelZScale
        : (config.cellLumen.finalImageShapeOutputVoxelZScale > 0.0f
               ? config.cellLumen.finalImageShapeOutputVoxelZScale
               : effectiveZScaling());

    auto containmentFromCenter = [outputZScale](const DetectedCell &container,
                                                 const DetectedCell &pointCell) {
        const float radiusX = std::max(1.0e-3f, container.majorRadius);
        const float radiusY = std::max(1.0e-3f, container.bRadius);
        const float radiusZ = std::max(1.0e-3f, container.minorRadius);
        const float dx = (pointCell.centerScaled.x - container.centerScaled.x) / radiusX;
        const float dy = (pointCell.centerScaled.y - container.centerScaled.y) / radiusY;
        // zForCsv remains in raw TIFF slice units, while the fitted Z radius is
        // expressed in the configured output coordinate system.
        const float dz =
            ((pointCell.zForCsv - container.zForCsv) * outputZScale) / radiusZ;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    const bool requireImageFitted =
        config.cellLumen.finalMutualEllipsoidDuplicateRequireImageFitted;
    const bool preserveReanchoredPairs =
        config.cellLumen.finalMutualEllipsoidDuplicatePreserveReanchoredPairs;
    const bool preserveConnectedBodyDistinctPeakPairs =
        config.cellLumen
            .finalMutualEllipsoidDuplicatePreserveConnectedBodyDistinctPeakPairs;
    const bool preserveConnectedBodyOwnedValleyPairs =
        config.cellLumen
            .finalMutualEllipsoidDuplicatePreserveConnectedBodyOwnedValleyPairs;
    const bool preserveConnectedBodySeparationPairs =
        preserveConnectedBodyDistinctPeakPairs ||
        preserveConnectedBodyOwnedValleyPairs;
    const bool distinctPeakGuardEnabled =
        config.cellLumen.finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled &&
        !volume.empty();
    const std::vector<cv::Mat> contrast = distinctPeakGuardEnabled
        ? buildFinalMergeGuardContrastVolume(
              volume,
              config.cellLumen.finalMutualEllipsoidDuplicateUnclippedContrastEnabled)
        : std::vector<cv::Mat>{};

    std::map<int, int> reanchoredPairOccurrences;
    if (preserveReanchoredPairs)
    {
        for (const DetectedCell &cell : cells)
        {
            if (cell.distinctPeakPairId >= 0)
            {
                reanchoredPairOccurrences[cell.distinctPeakPairId]++;
            }
        }
    }
    std::map<int, int> connectedBodyDistinctPeakPairOccurrences;
    if (preserveConnectedBodySeparationPairs)
    {
        for (const DetectedCell &cell : cells)
        {
            for (int pairId : cell.connectedBodyDistinctPeakPairIds)
            {
                connectedBodyDistinctPeakPairOccurrences[pairId]++;
            }
        }
    }

    // Cache every geometric decision once. The same table is reused for the
    // survivor edge and all complete-link checks, so group membership cannot
    // depend on candidate iteration order or repeated image peak searches.
    std::vector<std::vector<std::uint8_t>> eligible(
        cells.size(),
        std::vector<std::uint8_t>(cells.size(), 0));
    int evaluatedPairs = 0;
    int containedPairs = 0;
    int deepOverlapPairs = 0;
    int deepOverlapOnlyPairs = 0;
    int invalidPairs = 0;
    int skippedUnfittedPairs = 0;
    int protectedReanchoredPairs = 0;
    int protectedConnectedBodyDistinctPeakPairs = 0;
    int protectedDistinctPeakPairs = 0;
    int rejectedDistinctPeakOwnershipPairs = 0;
    int rejectedDistinctPeakCenterSupportPairs = 0;
    std::vector<float> distinctPeakCenterSupportPenalty(cells.size(), 0.0f);
    for (size_t i = 0; i < cells.size(); ++i)
    {
        for (size_t j = i + 1; j < cells.size(); ++j)
        {
            evaluatedPairs++;
            if (requireImageFitted &&
                (!cells[i].finalImageShapeFitted || !cells[j].finalImageShapeFitted))
            {
                skippedUnfittedPairs++;
                continue;
            }

            const float mutualContainment = std::max(
                containmentFromCenter(cells[i], cells[j]),
                containmentFromCenter(cells[j], cells[i]));
            if (!std::isfinite(mutualContainment))
            {
                invalidPairs++;
                continue;
            }
            const bool mutuallyContained = mutualContainment <= maxContainment;

            float deepOverlapDistanceRatio =
                std::numeric_limits<float>::infinity();
            bool deeplyOverlapping = false;
            if (deepOverlapEnabled)
            {
                const float dx =
                    cells[j].centerScaled.x - cells[i].centerScaled.x;
                const float dy =
                    cells[j].centerScaled.y - cells[i].centerScaled.y;
                const float dz =
                    (cells[j].zForCsv - cells[i].zForCsv) * outputZScale;
                const float physicalCenterDistance =
                    std::sqrt(dx * dx + dy * dy + dz * dz);
                const auto equivalentRadius = [](const DetectedCell &cell) {
                    const float volumeProduct =
                        std::max(1.0e-9f,
                                 cell.majorRadius * cell.bRadius * cell.minorRadius);
                    return std::cbrt(volumeProduct);
                };
                const float radiusSum =
                    equivalentRadius(cells[i]) + equivalentRadius(cells[j]);
                deepOverlapDistanceRatio =
                    physicalCenterDistance / std::max(1.0e-6f, radiusSum);
                deeplyOverlapping =
                    std::isfinite(deepOverlapDistanceRatio) &&
                    deepOverlapDistanceRatio <= deepOverlapMaxDistanceRatio;
            }

            if (!mutuallyContained && !deeplyOverlapping)
            {
                continue;
            }
            if (mutuallyContained)
            {
                containedPairs++;
            }
            if (deeplyOverlapping)
            {
                deepOverlapPairs++;
                if (!mutuallyContained)
                {
                    deepOverlapOnlyPairs++;
                }
            }

            const int pairId = cells[i].distinctPeakPairId;
            if (preserveReanchoredPairs &&
                pairId >= 0 &&
                pairId == cells[j].distinctPeakPairId)
            {
                const auto occurrence = reanchoredPairOccurrences.find(pairId);
                if (occurrence != reanchoredPairOccurrences.end() &&
                    occurrence->second == 2)
                {
                    protectedReanchoredPairs++;
                    continue;
                }
            }
            if (preserveReanchoredPairs &&
                cells[i].verifiedRescuePairId >= 0 &&
                cells[i].verifiedRescuePairId ==
                    cells[j].verifiedRescuePairId)
            {
                protectedReanchoredPairs++;
                continue;
            }

            if (preserveConnectedBodySeparationPairs)
            {
                bool protectedByConnectedBodyEvidence = false;
                for (int pairId : cells[i].connectedBodyDistinctPeakPairIds)
                {
                    const auto occurrence =
                        connectedBodyDistinctPeakPairOccurrences.find(pairId);
                    if (occurrence ==
                            connectedBodyDistinctPeakPairOccurrences.end() ||
                        occurrence->second != 2)
                    {
                        continue;
                    }
                    if (std::find(
                            cells[j].connectedBodyDistinctPeakPairIds.begin(),
                            cells[j].connectedBodyDistinctPeakPairIds.end(),
                            pairId) !=
                        cells[j].connectedBodyDistinctPeakPairIds.end())
                    {
                        protectedByConnectedBodyEvidence = true;
                        break;
                    }
                }
                if (protectedByConnectedBodyEvidence)
                {
                    ++protectedConnectedBodyDistinctPeakPairs;
                    continue;
                }
            }

            bool preserveDistinctPeakPair = false;
            cv::Point3f leftPeakRaw{};
            cv::Point3f rightPeakRaw{};
            float peakSeparation = 0.0f;
            float peakBalance = 0.0f;
            float valleyRatio = 1.0f;
            float valleyDrop = 0.0f;
            float leftCenterToPeakDistance = 0.0f;
            float rightCenterToPeakDistance = 0.0f;
            if (distinctPeakGuardEnabled)
            {
                const bool basePeakEvidence = shouldPreserveDistinctPeakPair(
                    contrast,
                    cells[i],
                    cells[j],
                    &leftPeakRaw,
                    &rightPeakRaw,
                    &peakSeparation,
                    &peakBalance,
                    &valleyRatio,
                    &valleyDrop);
                preserveDistinctPeakPair =
                    basePeakEvidence &&
                    peakSeparation >= std::max(
                        0.0f,
                        config.cellLumen
                            .finalMutualEllipsoidDuplicateDistinctPeakMinSeparation) &&
                    peakBalance >= clampf(
                        config.cellLumen
                            .finalMutualEllipsoidDuplicateDistinctPeakMinBalance,
                        0.0f,
                        1.0f) &&
                    valleyRatio <= clampf(
                        config.cellLumen
                            .finalMutualEllipsoidDuplicateDistinctPeakMaxValleyRatio,
                        0.0f,
                        1.0f) &&
                    valleyDrop >= std::max(
                        0.0f,
                        config.cellLumen
                            .finalMutualEllipsoidDuplicateDistinctPeakMinValleyDrop);

                if (preserveDistinctPeakPair &&
                    config.cellLumen
                        .finalMutualEllipsoidDuplicateDistinctPeakRequireOwnEllipsoidEnabled)
                {
                    // Search boxes can overlap far beyond a small fitted body.
                    // Require the left and right image peaks to be owned by
                    // their respective ellipsoids, using the same output Z
                    // scale as the mutual containment decision above. This is
                    // deliberately limited to the final fitted ellipsoid stage;
                    // earlier merge guards keep their established behavior.
                    const float ownEllipsoidTolerance = std::max(
                        1.0f,
                        config.cellLumen
                            .finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance);
                    const auto peakInsideOwnEllipsoid = [outputZScale,
                                                         ownEllipsoidTolerance](
                        const DetectedCell &cell,
                        const cv::Point3f &peakRaw) {
                        if (!cell.finalImageShapeFitted)
                        {
                            return false;
                        }
                        const float radiusX = std::max(1.0e-3f, cell.majorRadius);
                        const float radiusY = std::max(1.0e-3f, cell.bRadius);
                        const float radiusZ = std::max(1.0e-3f, cell.minorRadius);
                        const float dx =
                            (peakRaw.x - cell.centerScaled.x) / radiusX;
                        const float dy =
                            (peakRaw.y - cell.centerScaled.y) / radiusY;
                        const float dz =
                            ((peakRaw.z - cell.zForCsv) * outputZScale) / radiusZ;
                        const float normalizedRadius =
                            std::sqrt(dx * dx + dy * dy + dz * dz);
                        return std::isfinite(normalizedRadius) &&
                               normalizedRadius <= ownEllipsoidTolerance + 1.0e-4f;
                    };
                    if (!peakInsideOwnEllipsoid(cells[i], leftPeakRaw) ||
                        !peakInsideOwnEllipsoid(cells[j], rightPeakRaw))
                    {
                        preserveDistinctPeakPair = false;
                        rejectedDistinctPeakOwnershipPairs++;
                    }
                }

                const float maxCenterToPeakDistance =
                    config.cellLumen
                        .finalMutualEllipsoidDuplicateDistinctPeakMaxCenterToPeakDistance;
                if (preserveDistinctPeakPair && maxCenterToPeakDistance > 0.0f)
                {
                    const auto centerToPeakDistance = [outputZScale](
                        const DetectedCell &cell,
                        const cv::Point3f &peakRaw) {
                        const float dx = peakRaw.x - cell.centerScaled.x;
                        const float dy = peakRaw.y - cell.centerScaled.y;
                        const float dz =
                            (peakRaw.z - cell.zForCsv) * outputZScale;
                        return std::sqrt(dx * dx + dy * dy + dz * dz);
                    };
                    leftCenterToPeakDistance =
                        centerToPeakDistance(cells[i], leftPeakRaw);
                    rightCenterToPeakDistance =
                        centerToPeakDistance(cells[j], rightPeakRaw);
                    if (leftCenterToPeakDistance > maxCenterToPeakDistance ||
                        rightCenterToPeakDistance > maxCenterToPeakDistance)
                    {
                        // When two fitted basins compete for the same image
                        // body, the candidate that stays close to its claimed
                        // peak is the safer survivor. Record only the excess
                        // distance here; the ordinary signal ranking remains
                        // unchanged for every candidate without a violation.
                        distinctPeakCenterSupportPenalty[i] = std::max(
                            distinctPeakCenterSupportPenalty[i],
                            std::max(0.0f,
                                     leftCenterToPeakDistance -
                                         maxCenterToPeakDistance));
                        distinctPeakCenterSupportPenalty[j] = std::max(
                            distinctPeakCenterSupportPenalty[j],
                            std::max(0.0f,
                                     rightCenterToPeakDistance -
                                         maxCenterToPeakDistance));
                        preserveDistinctPeakPair = false;
                        rejectedDistinctPeakCenterSupportPairs++;
                    }
                }

                // A pair cannot claim a peak that already has a third final
                // candidate sitting on it. This local ownership check prevents
                // two duplicate basins from borrowing a neighboring cell's
                // peak merely because their search boxes overlap.
                const float minOtherDistance = std::max(
                    0.0f,
                    config.cellLumen
                        .finalMutualEllipsoidDuplicateDistinctPeakMinOtherDistance);
                if (preserveDistinctPeakPair && minOtherDistance > 0.0f)
                {
                    const float zScale = effectiveZScaling();
                    const cv::Point3f leftPeakScaled(
                        leftPeakRaw.x,
                        leftPeakRaw.y,
                        leftPeakRaw.z * zScale);
                    const cv::Point3f rightPeakScaled(
                        rightPeakRaw.x,
                        rightPeakRaw.y,
                        rightPeakRaw.z * zScale);
                    const float minOtherDistanceSq =
                        minOtherDistance * minOtherDistance;
                    for (size_t k = 0; k < cells.size(); ++k)
                    {
                        if (k == i || k == j)
                        {
                            continue;
                        }
                        if (squaredDistance(cells[k].centerScaled, leftPeakScaled) <
                                minOtherDistanceSq ||
                            squaredDistance(cells[k].centerScaled, rightPeakScaled) <
                                minOtherDistanceSq)
                        {
                            preserveDistinctPeakPair = false;
                            break;
                        }
                    }
                }
            }
            if (preserveDistinctPeakPair)
            {
                std::cout << "[CellLumen MutualEllipsoid DistinctPeakProtected]"
                          << " left_center=(" << cells[i].centerScaled.x
                          << "," << cells[i].centerScaled.y
                          << "," << cells[i].zForCsv << ")"
                          << " right_center=(" << cells[j].centerScaled.x
                          << "," << cells[j].centerScaled.y
                          << "," << cells[j].zForCsv << ")"
                          << " center_distance="
                          << std::sqrt(squaredDistance(cells[i].centerScaled,
                                                      cells[j].centerScaled))
                          << " left_peak=(" << leftPeakRaw.x
                          << "," << leftPeakRaw.y
                          << "," << leftPeakRaw.z << ")"
                          << " right_peak=(" << rightPeakRaw.x
                          << "," << rightPeakRaw.y
                          << "," << rightPeakRaw.z << ")"
                          << " peak_separation=" << peakSeparation
                          << " peak_balance=" << peakBalance
                          << " valley_ratio=" << valleyRatio
                          << " valley_drop=" << valleyDrop
                          << " left_center_to_peak="
                          << leftCenterToPeakDistance
                          << " right_center_to_peak="
                          << rightCenterToPeakDistance
                          << std::endl;
                protectedDistinctPeakPairs++;
                continue;
            }

            eligible[i][j] = 1;
            eligible[j][i] = 1;
        }
    }

    // Rank complete candidates first, then let each survivor remove only lower
    // ranked candidates. In safe complete-link mode, every additional loser
    // must also overlap every earlier loser in that survivor group. A broad
    // midpoint can therefore never delete two real neighbors unless those real
    // neighbors themselves satisfy the same strict mutual containment rule.
    std::vector<size_t> rank(cells.size());
    std::iota(rank.begin(), rank.end(), 0);
    const bool preferSupportMass =
        config.cellLumen.finalMutualEllipsoidDuplicatePreferSupportMass;
    std::stable_sort(rank.begin(), rank.end(),
                     [&cells,
                      &distinctPeakCenterSupportPenalty,
                      preferSupportMass](size_t lhs, size_t rhs) {
        const float leftCenterSupportPenalty =
            distinctPeakCenterSupportPenalty[lhs];
        const float rightCenterSupportPenalty =
            distinctPeakCenterSupportPenalty[rhs];
        if (std::abs(leftCenterSupportPenalty - rightCenterSupportPenalty) >
            1.0e-5f)
        {
            return leftCenterSupportPenalty < rightCenterSupportPenalty;
        }
        const DetectedCell &left = cells[lhs];
        const DetectedCell &right = cells[rhs];
        if (preferSupportMass)
        {
            const auto supportMass = [](const DetectedCell &cell) {
                const double spatialVolume =
                    static_cast<double>(std::max(1.0f, cell.majorRadius)) *
                    static_cast<double>(std::max(1.0f, cell.bRadius)) *
                    static_cast<double>(std::max(1.0f, cell.minorRadius));
                const double signal = std::max(
                    1.0,
                    static_cast<double>(std::isfinite(cell.meanIntensity)
                        ? cell.meanIntensity
                        : 1.0f));
                return spatialVolume * signal;
            };
            const double leftMass = supportMass(left);
            const double rightMass = supportMass(right);
            const double massScale = std::max({1.0, leftMass, rightMass});
            if (std::abs(leftMass - rightMass) > 1.0e-9 * massScale)
            {
                return leftMass > rightMass;
            }
        }
        const float leftMean = std::isfinite(left.meanIntensity)
            ? left.meanIntensity
            : -std::numeric_limits<float>::infinity();
        const float rightMean = std::isfinite(right.meanIntensity)
            ? right.meanIntensity
            : -std::numeric_limits<float>::infinity();
        if (std::abs(leftMean - rightMean) > 1.0e-5f)
        {
            return leftMean > rightMean;
        }
        const float leftTop = std::isfinite(left.top10MinusShell)
            ? left.top10MinusShell
            : -std::numeric_limits<float>::infinity();
        const float rightTop = std::isfinite(right.top10MinusShell)
            ? right.top10MinusShell
            : -std::numeric_limits<float>::infinity();
        if (std::abs(leftTop - rightTop) > 1.0e-5f)
        {
            return leftTop > rightTop;
        }
        if (left.voxelCount != right.voxelCount)
        {
            return left.voxelCount > right.voxelCount;
        }
        return lhs < rhs;
    });

    std::vector<bool> rejected(cells.size(), false);
    int removed = 0;
    const bool completeLinkEnabled =
        config.cellLumen.finalMutualEllipsoidDuplicateCompleteLinkEnabled;
    for (size_t survivorRank = 0; survivorRank < rank.size(); ++survivorRank)
    {
        const size_t survivorIndex = rank[survivorRank];
        if (rejected[survivorIndex])
        {
            continue;
        }

        std::vector<size_t> survivorGroup{survivorIndex};
        for (size_t candidateRank = survivorRank + 1;
             candidateRank < rank.size();
             ++candidateRank)
        {
            const size_t candidateIndex = rank[candidateRank];
            if (rejected[candidateIndex] || !eligible[survivorIndex][candidateIndex])
            {
                continue;
            }

            bool completeLinkAccepted = true;
            if (completeLinkEnabled)
            {
                for (size_t memberIndex : survivorGroup)
                {
                    if (!eligible[memberIndex][candidateIndex])
                    {
                        completeLinkAccepted = false;
                        break;
                    }
                }
            }
            if (!completeLinkAccepted)
            {
                continue;
            }

            rejected[candidateIndex] = true;
            survivorGroup.push_back(candidateIndex);
            removed++;
        }
    }

    if (removed == 0)
    {
        std::cout << "[CellLumen MutualEllipsoidDuplicateFilter]"
                  << " enabled=1"
                  << " frame=" << frameStem
                  << " before=" << cells.size()
                  << " after=" << cells.size()
                  << " removed=0"
                  << " evaluated_pairs=" << evaluatedPairs
                  << " contained_pairs=" << containedPairs
                  << " deep_overlap_enabled=" << deepOverlapEnabled
                  << " deep_overlap_pairs=" << deepOverlapPairs
                  << " deep_overlap_only_pairs=" << deepOverlapOnlyPairs
                  << " deep_overlap_max_distance_ratio="
                  << deepOverlapMaxDistanceRatio
                  << " invalid_pairs=" << invalidPairs
                  << " skipped_unfitted_pairs=" << skippedUnfittedPairs
                  << " protected_reanchored_pairs=" << protectedReanchoredPairs
                  << " protected_connected_body_distinct_peak_pairs="
                  << protectedConnectedBodyDistinctPeakPairs
                  << " protected_distinct_peak_pairs=" << protectedDistinctPeakPairs
                  << " rejected_distinct_peak_ownership_pairs="
                  << rejectedDistinctPeakOwnershipPairs
                  << " max_containment=" << maxContainment
                  << " output_z_scale=" << outputZScale
                  << std::endl;
        return cells;
    }

    std::vector<DetectedCell> filtered;
    filtered.reserve(cells.size() - static_cast<size_t>(removed));
    for (size_t i = 0; i < cells.size(); ++i)
    {
        if (!rejected[i])
        {
            filtered.push_back(cells[i]);
        }
    }
    std::sort(filtered.begin(), filtered.end(), detectedCellCenterYxzLess);
    for (size_t i = 0; i < filtered.size(); ++i)
    {
        filtered[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        filtered[i].zForCsv = filtered[i].centerScaled.z / effectiveZScaling();
    }

    std::cout << "[CellLumen MutualEllipsoidDuplicateFilter]"
              << " enabled=1"
              << " frame=" << frameStem
              << " before=" << cells.size()
              << " after=" << filtered.size()
              << " removed=" << removed
              << " evaluated_pairs=" << evaluatedPairs
              << " contained_pairs=" << containedPairs
              << " deep_overlap_enabled=" << deepOverlapEnabled
              << " deep_overlap_pairs=" << deepOverlapPairs
              << " deep_overlap_only_pairs=" << deepOverlapOnlyPairs
              << " deep_overlap_max_distance_ratio="
              << deepOverlapMaxDistanceRatio
              << " invalid_pairs=" << invalidPairs
              << " skipped_unfitted_pairs=" << skippedUnfittedPairs
              << " protected_reanchored_pairs=" << protectedReanchoredPairs
              << " protected_connected_body_distinct_peak_pairs="
              << protectedConnectedBodyDistinctPeakPairs
              << " protected_distinct_peak_pairs=" << protectedDistinctPeakPairs
              << " rejected_distinct_peak_ownership_pairs="
              << rejectedDistinctPeakOwnershipPairs
              << " rejected_distinct_peak_center_support_pairs="
              << rejectedDistinctPeakCenterSupportPairs
              << " own_ellipsoid_tolerance="
              << config.cellLumen
                     .finalMutualEllipsoidDuplicateDistinctPeakOwnEllipsoidTolerance
              << " max_containment=" << maxContainment
              << " output_z_scale=" << outputZScale
              << " prefer_support_mass=" << preferSupportMass
              << " mode="
              << (completeLinkEnabled
                      ? "greedy_complete_link_survivor"
                      : "greedy_non_transitive_survivor")
              << std::endl;
    return filtered;
}

std::vector<CellLumen::DetectedCell> CellLumen::addFinalFinePeakRescueCandidates(
    const std::vector<cv::Mat> &volume,
    const std::vector<DetectedCell> &cells,
    const std::string &frameStem) const
{
    if (volume.empty() || volume.front().empty())
    {
        return cells;
    }

    const int Z = static_cast<int>(volume.size());
    const int Y = volume.front().rows;
    const int X = volume.front().cols;
    // Compare candidates and established cells in the same physical output
    // space used by final PCA and validation. TIFF metadata scaling may differ
    // from this calibrated output scale and must not inflate axial distance.
    const float zScale =
        config.cellLumen.finalImageShapeOutputVoxelZScale > 0.0f
            ? config.cellLumen.finalImageShapeOutputVoxelZScale
            : effectiveZScaling();
    const double signalSigma = std::max(
        0.0f, config.cellLumen.finalFinePeakRescueSignalSigma);
    const double backgroundSigma = std::max(
        signalSigma + 0.5,
        static_cast<double>(std::max(
            1.0f, config.cellLumen.finalFinePeakRescueBackgroundSigma)));
    std::vector<cv::Mat> contrast;
    contrast.reserve(volume.size());
    std::vector<float> positiveValues;
    for (const cv::Mat &slice : volume)
    {
        cv::Mat signal;
        if (signalSigma > 0.0)
            cv::GaussianBlur(slice, signal, cv::Size(0, 0), signalSigma,
                             signalSigma, cv::BORDER_REPLICATE);
        else
            signal = slice.clone();
        cv::Mat background;
        cv::GaussianBlur(slice, background, cv::Size(0, 0), backgroundSigma,
                         backgroundSigma, cv::BORDER_REPLICATE);
        cv::Mat local = signal - background;
        cv::max(local, 0.0f, local);
        for (int y = 0; y < local.rows; ++y)
        {
            const float *row = local.ptr<float>(y);
            for (int x = 0; x < local.cols; ++x)
                if (std::isfinite(row[x]) && row[x] > 0.0f)
                    positiveValues.push_back(row[x]);
        }
        contrast.push_back(std::move(local));
    }
    if (positiveValues.empty())
    {
        return cells;
    }
    const float peakThreshold = percentileFromValues(
        std::move(positiveValues),
        clampf(config.cellLumen.finalFinePeakRescuePeakPercentile / 100.0f,
               0.0f, 1.0f));
    const float requiredContrast = peakThreshold * std::max(
        1.0f, config.cellLumen.finalFinePeakRescueMinContrastThresholdRatio);

    struct Peak
    {
        int x = 0;
        int y = 0;
        int z = 0;
        float value = 0.0f;
    };
    std::vector<Peak> peaks;
    for (int z = 0; z < Z; ++z)
    {
        for (int y = 1; y + 1 < Y; ++y)
        {
            const float *row = contrast[static_cast<size_t>(z)].ptr<float>(y);
            for (int x = 1; x + 1 < X; ++x)
            {
                const float value = row[x];
                if (!std::isfinite(value) || value + 1.0e-6f < requiredContrast)
                    continue;
                bool maximum = true;
                for (int dz = -1; dz <= 1 && maximum; ++dz)
                {
                    const int nz = z + dz;
                    if (nz < 0 || nz >= Z) continue;
                    for (int dy = -1; dy <= 1 && maximum; ++dy)
                    {
                        const float *neighborRow =
                            contrast[static_cast<size_t>(nz)].ptr<float>(y + dy);
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            const float neighbor = neighborRow[x + dx];
                            if (neighbor > value + 1.0e-6f ||
                                (std::abs(neighbor - value) <= 1.0e-6f &&
                                 std::tuple<int, int, int>(nz, y + dy, x + dx) <
                                     std::tuple<int, int, int>(z, y, x)))
                            {
                                maximum = false;
                                break;
                            }
                        }
                    }
                }
                if (maximum) peaks.push_back(Peak{x, y, z, value});
            }
        }
    }
    std::sort(peaks.begin(), peaks.end(),
              [](const Peak &lhs, const Peak &rhs) {
                  return lhs.value > rhs.value;
              });

    const int apertureXy = std::max(
        2, config.cellLumen.finalFinePeakRescueApertureRadiusXy);
    const int apertureZ = std::max(
        1, config.cellLumen.finalFinePeakRescueApertureRadiusZ);
    const float shellInner = std::max(
        0.0f, config.cellLumen.finalFinePeakRescueShellInnerRadius);
    const float shellOuter = std::max(
        shellInner + 1.0f,
        config.cellLumen.finalFinePeakRescueShellOuterRadius);
    const float supportNoiseMultiplier = std::max(
        0.0f, config.cellLumen.finalFinePeakRescueSupportNoiseMultiplier);
    const int minSupport = std::max(
        1, config.cellLumen.finalFinePeakRescueMinSupportVoxels);
    const int maxSupport = std::max(
        minSupport, config.cellLumen.finalFinePeakRescueMaxSupportVoxels);
    const float minCenterDistance = std::max(
        0.0f, config.cellLumen.finalFinePeakRescueMinCenterDistance);
    const float minCenterDistanceSq = minCenterDistance * minCenterDistance;
    const float nmsDistance = std::max(
        0.0f, config.cellLumen.finalFinePeakRescueNmsDistance);
    const float nmsDistanceSq = nmsDistance * nmsDistance;
    const int maxAdded = std::max(
        0, config.cellLumen.finalFinePeakRescueMaxAdded);
    std::vector<DetectedCell> result = cells;
    std::vector<cv::Point3f> nmsPeaks;
    int rejectedNear = 0;
    int rejectedSnr = 0;
    int rejectedSupport = 0;
    int rejectedBoundary = 0;
    int rejectedSpan = 0;

    for (const Peak &peak : peaks)
    {
        if (static_cast<int>(result.size() - cells.size()) >= maxAdded) break;
        const cv::Point3f peakPhysical(
            static_cast<float>(peak.x), static_cast<float>(peak.y),
            static_cast<float>(peak.z) * zScale);
        bool nmsSuppressed = false;
        for (const cv::Point3f &existingPeak : nmsPeaks)
        {
            if (squaredDistance(peakPhysical, existingPeak) <= nmsDistanceSq)
            {
                nmsSuppressed = true;
                break;
            }
        }
        if (nmsSuppressed) continue;

        bool nearExisting = false;
        for (const DetectedCell &cell : result)
        {
            const cv::Point3f existingPhysical(
                cell.centerScaled.x,
                cell.centerScaled.y,
                cell.zForCsv * zScale);
            if (squaredDistance(peakPhysical, existingPhysical) <
                minCenterDistanceSq)
            {
                nearExisting = true;
                break;
            }
        }
        if (nearExisting)
        {
            ++rejectedNear;
            std::cout << "[CellLumen FinePeakRescue Rejected]"
                      << " peak=(" << peak.x << "," << peak.y << "," << peak.z << ")"
                      << " reason=near_existing_center" << std::endl;
            continue;
        }
        if ((config.cellLumen.minOutputCenterX >= 0.0f &&
             peakPhysical.x < config.cellLumen.minOutputCenterX) ||
            (config.cellLumen.maxOutputCenterX >= 0.0f &&
             peakPhysical.x > config.cellLumen.maxOutputCenterX) ||
            (config.cellLumen.minOutputCenterY >= 0.0f &&
             peakPhysical.y < config.cellLumen.minOutputCenterY) ||
            (config.cellLumen.maxOutputCenterY >= 0.0f &&
             peakPhysical.y > config.cellLumen.maxOutputCenterY) ||
            (config.cellLumen.minOutputCenterZScaled >= 0.0f &&
             peakPhysical.z < config.cellLumen.minOutputCenterZScaled) ||
            (config.cellLumen.maxOutputCenterZScaled >= 0.0f &&
             peakPhysical.z > config.cellLumen.maxOutputCenterZScaled))
        {
            continue;
        }

        const int x0 = std::max(0, peak.x - apertureXy);
        const int x1 = std::min(X - 1, peak.x + apertureXy);
        const int y0 = std::max(0, peak.y - apertureXy);
        const int y1 = std::min(Y - 1, peak.y + apertureXy);
        const int z0 = std::max(0, peak.z - apertureZ);
        const int z1 = std::min(Z - 1, peak.z + apertureZ);
        std::vector<float> shellValues;
        for (int z = z0; z <= z1; ++z)
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x)
                {
                    const float dx = static_cast<float>(x - peak.x);
                    const float dy = static_cast<float>(y - peak.y);
                    const float dz = static_cast<float>(z - peak.z) * zScale;
                    const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (distance >= shellInner && distance <= shellOuter)
                        shellValues.push_back(volume[static_cast<size_t>(z)].at<float>(y, x));
                }
        if (shellValues.empty()) continue;
        const float shellMedian = percentileFromValues(shellValues, 0.50f);
        std::vector<float> deviations;
        deviations.reserve(shellValues.size());
        for (float value : shellValues)
            deviations.push_back(std::abs(value - shellMedian));
        const float madNoise = 1.4826f *
            percentileFromValues(std::move(deviations), 0.50f);
        const float q1 = percentileFromValues(shellValues, 0.25f);
        const float q3 = percentileFromValues(std::move(shellValues), 0.75f);
        const float noise = std::max({1.0f, madNoise, (q3 - q1) / 1.349f});
        const float rawPeak = volume[static_cast<size_t>(peak.z)].at<float>(peak.y, peak.x);
        const float rawSnr = (rawPeak - shellMedian) / noise;
        if (rawSnr + 1.0e-6f < config.cellLumen.finalFinePeakRescueMinRawSnr)
        {
            ++rejectedSnr;
            std::cout << "[CellLumen FinePeakRescue Rejected]"
                      << " peak=(" << peak.x << "," << peak.y << "," << peak.z << ")"
                      << " reason=raw_snr"
                      << " raw_snr=" << rawSnr << std::endl;
            continue;
        }
        const float supportThreshold = shellMedian + supportNoiseMultiplier * noise;
        const int localX = x1 - x0 + 1;
        const int localY = y1 - y0 + 1;
        const int localZ = z1 - z0 + 1;
        const auto index = [localX, localY](int x, int y, int z) {
            return (z * localY + y) * localX + x;
        };
        std::vector<unsigned char> visited(
            static_cast<size_t>(localX * localY * localZ), 0);
        std::vector<cv::Point3i> queue;
        queue.push_back(cv::Point3i(peak.x - x0, peak.y - y0, peak.z - z0));
        visited[static_cast<size_t>(index(queue[0].x, queue[0].y, queue[0].z))] = 1;
        std::vector<cv::Point3i> support;
        for (size_t qi = 0; qi < queue.size(); ++qi)
        {
            const cv::Point3i local = queue[qi];
            const int x = x0 + local.x;
            const int y = y0 + local.y;
            const int z = z0 + local.z;
            if (volume[static_cast<size_t>(z)].at<float>(y, x) < supportThreshold)
                continue;
            support.push_back(local);
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        const int nx = local.x + dx;
                        const int ny = local.y + dy;
                        const int nz = local.z + dz;
                        if (nx < 0 || nx >= localX || ny < 0 || ny >= localY ||
                            nz < 0 || nz >= localZ) continue;
                        const size_t ni = static_cast<size_t>(index(nx, ny, nz));
                        if (!visited[ni])
                        {
                            visited[ni] = 1;
                            queue.push_back(cv::Point3i(nx, ny, nz));
                        }
                    }
        }
        if (static_cast<int>(support.size()) < minSupport ||
            static_cast<int>(support.size()) > maxSupport)
        {
            ++rejectedSupport;
            std::cout << "[CellLumen FinePeakRescue Rejected]"
                      << " peak=(" << peak.x << "," << peak.y << "," << peak.z << ")"
                      << " reason=support_voxels"
                      << " support_voxels=" << support.size() << std::endl;
            continue;
        }
        bool touchesBoundary = false;
        int minX = localX, minY = localY, minZ = localZ;
        int maxX = -1, maxY = -1, maxZ = -1;
        double sumWeight = 0.0, sumX = 0.0, sumY = 0.0, sumZ = 0.0;
        for (const cv::Point3i &local : support)
        {
            touchesBoundary = touchesBoundary || local.x == 0 || local.x == localX - 1 ||
                local.y == 0 || local.y == localY - 1 ||
                local.z == 0 || local.z == localZ - 1;
            minX = std::min(minX, local.x); maxX = std::max(maxX, local.x);
            minY = std::min(minY, local.y); maxY = std::max(maxY, local.y);
            minZ = std::min(minZ, local.z); maxZ = std::max(maxZ, local.z);
            const int x = x0 + local.x;
            const int y = y0 + local.y;
            const int z = z0 + local.z;
            const double weight = std::max(
                1.0, static_cast<double>(
                    volume[static_cast<size_t>(z)].at<float>(y, x) - supportThreshold));
            sumWeight += weight;
            sumX += weight * static_cast<double>(x);
            sumY += weight * static_cast<double>(y);
            sumZ += weight * static_cast<double>(z) * zScale;
        }
        if (config.cellLumen.finalFinePeakRescueRejectBoundarySupport && touchesBoundary)
        {
            ++rejectedBoundary;
            std::cout << "[CellLumen FinePeakRescue Rejected]"
                      << " peak=(" << peak.x << "," << peak.y << "," << peak.z << ")"
                      << " reason=boundary_support"
                      << " support_voxels=" << support.size() << std::endl;
            continue;
        }
        const float maxPhysicalSpan = std::max({
            static_cast<float>(maxX - minX),
            static_cast<float>(maxY - minY),
            static_cast<float>(maxZ - minZ) * zScale});
        if (maxPhysicalSpan + 1.0e-6f <
            config.cellLumen.finalFinePeakRescueMinPhysicalSpan)
        {
            ++rejectedSpan;
            std::cout << "[CellLumen FinePeakRescue Rejected]"
                      << " peak=(" << peak.x << "," << peak.y << "," << peak.z << ")"
                      << " reason=physical_span"
                      << " max_physical_span=" << maxPhysicalSpan << std::endl;
            continue;
        }

        DetectedCell candidate;
        candidate.centerScaled = cv::Point3f(
            static_cast<float>(sumX / sumWeight),
            static_cast<float>(sumY / sumWeight),
            static_cast<float>(sumZ / sumWeight));
        candidate.zForCsv = candidate.centerScaled.z / zScale;
        candidate.majorRadius = std::max(
            1.0f, 0.5f * static_cast<float>(std::max(maxX - minX, maxY - minY)));
        candidate.bRadius = candidate.majorRadius;
        candidate.minorRadius = std::max(
            1.0f, 0.5f * static_cast<float>(maxZ - minZ) * zScale);
        candidate.voxelCount = static_cast<int>(support.size());
        annotateSignalStats(volume, candidate);
        nmsPeaks.push_back(peakPhysical);
        result.push_back(candidate);
        std::cout << "[CellLumen FinePeakRescue Added]"
                  << " peak=(" << peak.x << "," << peak.y << "," << peak.z << ")"
                  << " center_scaled=(" << candidate.centerScaled.x << ","
                  << candidate.centerScaled.y << "," << candidate.centerScaled.z << ")"
                  << " contrast_threshold_ratio=" << peak.value / peakThreshold
                  << " raw_snr=" << rawSnr
                  << " support_voxels=" << support.size()
                  << " max_physical_span=" << maxPhysicalSpan
                  << std::endl;
    }

    std::sort(result.begin(), result.end(), detectedCellCenterYxzLess);
    for (size_t i = 0; i < result.size(); ++i)
    {
        result[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
        // Existing cells may retain the acquisition-space center used by the
        // legacy pipeline while carrying an already calibrated CSV Z value.
        // Sorting must therefore preserve zForCsv. Recomputing it here would
        // convert every established cell a second time even when rescue added
        // no candidate at all.
    }
    std::cout << "[CellLumen FinePeakRescue]"
              << " before=" << cells.size()
              << " after=" << result.size()
              << " added=" << result.size() - cells.size()
              << " peak_threshold=" << peakThreshold
              << " required_contrast=" << requiredContrast
              << " local_maxima=" << peaks.size()
              << " rejected_near=" << rejectedNear
              << " rejected_snr=" << rejectedSnr
              << " rejected_support=" << rejectedSupport
              << " rejected_boundary=" << rejectedBoundary
              << " rejected_span=" << rejectedSpan
              << std::endl;
    return result;
}

std::vector<CellLumen::DetectedCell> CellLumen::detectCellsInVolume(
    const std::vector<cv::Mat> &volume,
    const std::string &frameStem,
    const fs::path &imageFile)
{
    // Keep diagnostic intent independent from the frame-scoped density
    // scheduler. Density routing may replace the working configuration while
    // a frame is processed, but an explicitly requested read-only audit must
    // neither disappear nor become enabled because of that replacement.
    const bool finePeakRescueAuditRequested =
        config.cellLumen.finalFinePeakRescueEnabled &&
        config.cellLumen.finalFinePeakRescueDiagnosticOnly;
    const bool finePeakRescueProductionRequested =
        config.cellLumen.finalFinePeakRescueEnabled &&
        !config.cellLumen.finalFinePeakRescueDiagnosticOnly;
    if (config.cellLumen.finalFinePeakRescueEnabled)
    {
        std::cout << "[CellLumen FinePeakRescue Request]"
                  << " diagnostic=" << finePeakRescueAuditRequested
                  << " production=" << finePeakRescueProductionRequested
                  << std::endl;
    }

    // Keep image-derived camera bounds frame scoped. The median across Z makes
    // real cells too sparse to define a whole image side, while a persistent
    // acquisition padding strip remains visible. Only a side whose profile
    // starts below the robust threshold is changed; normal full-field images
    // keep every configured bound and watershed decision exactly unchanged.
    const bool adaptiveBoundaryRequested =
        config.cellLumen.adaptiveAcquisitionBoundaryEnabled &&
        !volume.empty() && !volume.front().empty();
    bool adaptiveBoundaryDetected = false;
    ScopedCellLumenConfigRestore adaptiveBoundaryRestore(
        config.cellLumen,
        adaptiveBoundaryRequested);
    if (adaptiveBoundaryRequested)
    {
        const int rows = volume.front().rows;
        const int cols = volume.front().cols;
        std::vector<float> medianProjection;
        medianProjection.reserve(static_cast<std::size_t>(rows) *
                                 static_cast<std::size_t>(cols));
        std::vector<float> zValues;
        zValues.reserve(volume.size());
        for (int y = 0; y < rows; ++y)
        {
            for (int x = 0; x < cols; ++x)
            {
                zValues.clear();
                for (const cv::Mat &slice : volume)
                {
                    if (!slice.empty() && y < slice.rows && x < slice.cols)
                    {
                        const float value = slice.at<float>(y, x);
                        if (std::isfinite(value))
                        {
                            zValues.push_back(value);
                        }
                    }
                }
                medianProjection.push_back(
                    zValues.empty()
                        ? 0.0f
                        : percentileFromValues(zValues, 0.50f));
            }
        }

        const float lowQuantile = clampf(
            config.cellLumen.adaptiveAcquisitionBoundaryLowQuantile,
            0.0f,
            0.49f);
        const float lowLevel = percentileFromValues(medianProjection, lowQuantile);
        const float referenceLevel = percentileFromValues(medianProjection, 0.50f);
        const float thresholdBlend = clampf(
            config.cellLumen.adaptiveAcquisitionBoundaryThresholdBlend,
            0.05f,
            0.95f);
        const float validThreshold =
            lowLevel + thresholdBlend * (referenceLevel - lowLevel);

        std::vector<float> xProfile(static_cast<std::size_t>(cols), 0.0f);
        std::vector<float> yProfile(static_cast<std::size_t>(rows), 0.0f);
        std::vector<float> profileValues;
        profileValues.reserve(static_cast<std::size_t>(std::max(rows, cols)));
        for (int x = 0; x < cols; ++x)
        {
            profileValues.clear();
            for (int y = 0; y < rows; ++y)
            {
                profileValues.push_back(
                    medianProjection[static_cast<std::size_t>(y) * cols + x]);
            }
            xProfile[static_cast<std::size_t>(x)] =
                percentileFromValues(profileValues, 0.50f);
        }
        for (int y = 0; y < rows; ++y)
        {
            profileValues.clear();
            for (int x = 0; x < cols; ++x)
            {
                profileValues.push_back(
                    medianProjection[static_cast<std::size_t>(y) * cols + x]);
            }
            yProfile[static_cast<std::size_t>(y)] =
                percentileFromValues(profileValues, 0.50f);
        }

        const int stableRun = std::max(
            1,
            config.cellLumen.adaptiveAcquisitionBoundaryMinStableRun);
        auto firstStable = [&](const std::vector<float> &profile, bool reverse) {
            const int count = static_cast<int>(profile.size());
            for (int offset = 0; offset + stableRun <= count; ++offset)
            {
                bool stable = true;
                for (int k = 0; k < stableRun; ++k)
                {
                    const int index = reverse ? count - 1 - offset - k : offset + k;
                    if (profile[static_cast<std::size_t>(index)] < validThreshold)
                    {
                        stable = false;
                        break;
                    }
                }
                if (stable)
                {
                    return reverse ? count - offset : offset;
                }
            }
            return reverse ? 0 : count;
        };

        const bool lowXPadding = !xProfile.empty() && xProfile.front() < validThreshold;
        const bool highXPadding = !xProfile.empty() && xProfile.back() < validThreshold;
        const bool lowYPadding = !yProfile.empty() && yProfile.front() < validThreshold;
        const bool highYPadding = !yProfile.empty() && yProfile.back() < validThreshold;
        const int inset = std::max(
            0,
            static_cast<int>(std::ceil(
                std::max(0.0f, config.cellLumen.seededWatershedBackgroundSigma) *
                std::max(0.0f, config.cellLumen.adaptiveAcquisitionBoundaryInsetSigmaScale))));
        int inferredMinX = lowXPadding ? firstStable(xProfile, false) + inset : 0;
        int inferredMaxX = highXPadding ? firstStable(xProfile, true) - 1 - inset : cols - 1;
        int inferredMinY = lowYPadding ? firstStable(yProfile, false) + inset : 0;
        int inferredMaxY = highYPadding ? firstStable(yProfile, true) - 1 - inset : rows - 1;
        inferredMinX = std::clamp(inferredMinX, 0, cols - 1);
        inferredMaxX = std::clamp(inferredMaxX, 0, cols - 1);
        inferredMinY = std::clamp(inferredMinY, 0, rows - 1);
        inferredMaxY = std::clamp(inferredMaxY, 0, rows - 1);

        const int detectedSideCount =
            static_cast<int>(lowXPadding) + static_cast<int>(highXPadding) +
            static_cast<int>(lowYPadding) + static_cast<int>(highYPadding);
        const int minDetectedSides = std::clamp(
            config.cellLumen.adaptiveAcquisitionBoundaryMinDetectedSides, 1, 4);
        const bool detectedPadding =
            referenceLevel > lowLevel + 1.0e-6f &&
            inferredMaxX >= inferredMinX &&
            inferredMaxY >= inferredMinY &&
            detectedSideCount >= minDetectedSides;
        adaptiveBoundaryDetected = detectedPadding;
        if (detectedPadding)
        {
            config.cellLumen.minOutputCenterX =
                config.cellLumen.minOutputCenterX >= 0.0f
                    ? std::max(config.cellLumen.minOutputCenterX,
                               static_cast<float>(inferredMinX))
                    : static_cast<float>(inferredMinX);
            config.cellLumen.maxOutputCenterX =
                config.cellLumen.maxOutputCenterX >= 0.0f
                    ? std::min(config.cellLumen.maxOutputCenterX,
                               static_cast<float>(inferredMaxX))
                    : static_cast<float>(inferredMaxX);
            config.cellLumen.minOutputCenterY =
                config.cellLumen.minOutputCenterY >= 0.0f
                    ? std::max(config.cellLumen.minOutputCenterY,
                               static_cast<float>(inferredMinY))
                    : static_cast<float>(inferredMinY);
            config.cellLumen.maxOutputCenterY =
                config.cellLumen.maxOutputCenterY >= 0.0f
                    ? std::min(config.cellLumen.maxOutputCenterY,
                               static_cast<float>(inferredMaxY))
                    : static_cast<float>(inferredMaxY);
            if (config.cellLumen
                    .adaptiveAcquisitionBoundaryDisableCountWatershedPreference)
            {
                config.cellLumen.seededWatershedPreferBaseCountMin = -1;
                config.cellLumen.seededWatershedPreferBaseCountMax = -1;
            }
            if (config.cellLumen
                    .adaptiveAcquisitionBoundaryZProfileAdaptationEnabled)
            {
                if (config.cellLumen.adaptiveAcquisitionBoundaryZProfileDisableBlend >= 0.0f)
                {
                    config.cellLumen.signalDensityDisableFinalZProfileRescueAtBlend =
                        config.cellLumen.adaptiveAcquisitionBoundaryZProfileDisableBlend;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryZProfileHalfWindowScaled > 0.0f)
                {
                    config.cellLumen.finalZProfileRescueHalfWindowScaled =
                        config.cellLumen.adaptiveAcquisitionBoundaryZProfileHalfWindowScaled;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryZProfileMaxShiftScaled > 0.0f)
                {
                    config.cellLumen.finalZProfileRescueMaxShiftScaled =
                        config.cellLumen.adaptiveAcquisitionBoundaryZProfileMaxShiftScaled;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryZProfileMinScoreFraction >= 0.0f)
                {
                    config.cellLumen.finalZProfileRescueMinScoreFraction =
                        config.cellLumen.adaptiveAcquisitionBoundaryZProfileMinScoreFraction;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices >= 0.0f)
                {
                    config.cellLumen.finalZProfileRescuePeakPairParentMaxOffsetSlices =
                        config.cellLumen.adaptiveAcquisitionBoundaryZProfileParentMaxOffsetSlices;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryZProfileMinValleyProminence >= 0.0f)
                {
                    config.cellLumen.finalZProfileRescuePeakPairMinValleyProminence =
                        config.cellLumen.adaptiveAcquisitionBoundaryZProfileMinValleyProminence;
                }
                config.cellLumen.finalZProfileRescuePeakPairReanchorParentEnabled =
                    config.cellLumen.adaptiveAcquisitionBoundaryZProfileReanchorParentEnabled;
            }
            if (config.cellLumen.adaptiveAcquisitionBoundaryLowRescueDisableBlend >= 0.0f)
            {
                config.cellLumen.signalDensityDisableLowRescueAtBlend =
                    config.cellLumen.adaptiveAcquisitionBoundaryLowRescueDisableBlend;
            }
            if (config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMinVoxels > 0)
            {
                config.cellLumen.seededWatershedLowRescueMinVoxels =
                    config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMinVoxels;
            }
            if (config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels > 0)
            {
                config.cellLumen.seededWatershedLowRescueMinCandidateVoxels =
                    config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMinCandidateVoxels;
            }
            if (config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell >= 0.0f)
            {
                config.cellLumen.seededWatershedLowRescueMinTop10MinusShell =
                    config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMinTop10MinusShell;
            }
            if (config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMaxAdded > 0)
            {
                config.cellLumen.seededWatershedLowRescueMaxAdded =
                    config.cellLumen.adaptiveAcquisitionBoundaryLowRescueMaxAdded;
            }
            if (config.cellLumen
                    .adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale > 0.0f)
            {
                config.cellLumen.finalImageShapeOutputVoxelZScale =
                    config.cellLumen
                        .adaptiveAcquisitionBoundaryFinalImageShapeOutputVoxelZScale;
            }
            if (config.cellLumen
                    .adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale > 0.0f)
            {
                config.cellLumen.finalMutualEllipsoidDuplicateOutputVoxelZScale =
                    config.cellLumen
                        .adaptiveAcquisitionBoundaryFinalMutualDuplicateOutputVoxelZScale;
            }
            if (config.cellLumen
                    .adaptiveAcquisitionBoundaryShapeSupportAdaptationEnabled)
            {
                if (config.cellLumen.adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale > 0.0f)
                {
                    config.cellLumen.finalImageShapeSupportMaskRadiusScale =
                        config.cellLumen
                            .adaptiveAcquisitionBoundaryShapeSupportMaskRadiusScale;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio > 0.0f)
                {
                    config.cellLumen.finalImageShapeSupportMaxRadiusRatio =
                        config.cellLumen
                            .adaptiveAcquisitionBoundaryShapeSupportMaxRadiusRatio;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction >= 0.0f)
                {
                    config.cellLumen.finalImageShapeSupportRelativeSeedContrastEnabled = true;
                    config.cellLumen.finalImageShapeSupportRelativeSeedContrastFraction =
                        config.cellLumen
                            .adaptiveAcquisitionBoundaryShapeSupportRelativeSeedContrastFraction;
                }
                if (config.cellLumen.adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries >= 0)
                {
                    config.cellLumen.finalImageShapeSupportMaxApertureRetries =
                        config.cellLumen
                            .adaptiveAcquisitionBoundaryShapeSupportMaxApertureRetries;
                }
            }
            if (config.cellLumen.adaptiveAcquisitionBoundaryMinOutputCenterZScaled >= 0.0f)
            {
                // A camera padding decision also proves this is not the Pos
                // acquisition whose historical physical-Z lower bound was
                // tuned separately. The replacement remains YAML supplied.
                config.cellLumen.minOutputCenterZScaled =
                    config.cellLumen.adaptiveAcquisitionBoundaryMinOutputCenterZScaled;
            }
        }
        std::cout << "[CellLumen AdaptiveAcquisitionBoundary]"
                  << " requested=1"
                  << " detected=" << detectedPadding
                  << " low_level=" << lowLevel
                  << " reference_level=" << referenceLevel
                  << " threshold=" << validThreshold
                  << " sides=(" << lowXPadding << "," << highXPadding
                  << "," << lowYPadding << "," << highYPadding << ")"
                  << " side_count=" << detectedSideCount
                  << " min_sides=" << minDetectedSides
                  << " inferred_bounds=(" << inferredMinX << "," << inferredMaxX
                  << "," << inferredMinY << "," << inferredMaxY << ")"
                  << " inset=" << inset
                  << " count_watershed_preference="
                  << (config.cellLumen.seededWatershedPreferBaseCountMin > 0)
                  << " z_profile_adaptation="
                  << config.cellLumen.adaptiveAcquisitionBoundaryZProfileAdaptationEnabled
                  << std::endl;
    }
    // Pavac cells become smaller as the bright voxel occupancy rises. This
    // optional adapter measures that image evidence inside the configured
    // output area, then gradually changes only existing CellLumen size rules.
    // The scoped copy restores the YAML values before this function returns so
    // one frame can never leak its dense settings into the next frame.
    const bool densityAdaptationEnabled =
        config.cellLumen.signalDensityAdaptationEnabled &&
        config.cellLumen.signalDensityIntensityThreshold >= 0.0f &&
        config.cellLumen.signalDensityDenseMinVoxels > 0 &&
        !volume.empty() &&
        !volume.front().empty();
    ScopedCellLumenConfigRestore densityConfigRestore(
        config.cellLumen,
        densityAdaptationEnabled);
    if (densityAdaptationEnabled)
    {
        const CellLumenConfig originalConfig = config.cellLumen;
        const int rows = volume.front().rows;
        const int cols = volume.front().cols;
        int x0 = 0;
        int x1 = cols;
        int y0 = 0;
        int y1 = rows;
        if (originalConfig.minOutputCenterX >= 0.0f)
        {
            x0 = std::clamp(static_cast<int>(std::ceil(originalConfig.minOutputCenterX)), 0, cols);
        }
        if (originalConfig.maxOutputCenterX >= 0.0f)
        {
            x1 = std::clamp(static_cast<int>(std::floor(originalConfig.maxOutputCenterX)) + 1, 0, cols);
        }
        if (originalConfig.minOutputCenterY >= 0.0f)
        {
            y0 = std::clamp(static_cast<int>(std::ceil(originalConfig.minOutputCenterY)), 0, rows);
        }
        if (originalConfig.maxOutputCenterY >= 0.0f)
        {
            y1 = std::clamp(static_cast<int>(std::floor(originalConfig.maxOutputCenterY)) + 1, 0, rows);
        }

        std::uint64_t finiteVoxels = 0;
        std::uint64_t brightVoxels = 0;
        float frameMaximum = -std::numeric_limits<float>::infinity();
        std::vector<float> tailSamples;
        if (originalConfig.signalTailRoutingEnabled)
        {
            tailSamples.reserve(
                volume.size() * static_cast<std::size_t>(std::max(0, y1 - y0)) *
                static_cast<std::size_t>(std::max(0, x1 - x0)));
        }
        if (x1 > x0 && y1 > y0)
        {
            for (const cv::Mat &slice : volume)
            {
                if (slice.empty())
                {
                    continue;
                }
                const int safeY1 = std::min(y1, slice.rows);
                const int safeX1 = std::min(x1, slice.cols);
                for (int y = y0; y < safeY1; ++y)
                {
                    const float *row = slice.ptr<float>(y);
                    for (int x = x0; x < safeX1; ++x)
                    {
                        const float value = row[x];
                        if (!std::isfinite(value))
                        {
                            continue;
                        }
                        finiteVoxels++;
                        frameMaximum = std::max(frameMaximum, value);
                        if (originalConfig.signalTailRoutingEnabled)
                        {
                            tailSamples.push_back(value);
                        }
                        if (value >= originalConfig.signalDensityIntensityThreshold)
                        {
                            brightVoxels++;
                        }
                    }
                }
            }
        }

        const float brightFraction = finiteVoxels > 0
            ? static_cast<float>(static_cast<double>(brightVoxels) /
                                 static_cast<double>(finiteVoxels))
            : 0.0f;

        float tailReference = -1.0f;
        float tailRatio = -1.0f;
        float tailBlend = 0.0f;
        if (originalConfig.signalTailRoutingEnabled && !tailSamples.empty())
        {
            const float safeQuantile = clampf(
                originalConfig.signalTailReferenceQuantile,
                0.0f,
                1.0f);
            const std::size_t tailIndex = std::min(
                tailSamples.size() - 1,
                static_cast<std::size_t>(std::floor(
                    safeQuantile * static_cast<float>(tailSamples.size() - 1))));
            std::nth_element(
                tailSamples.begin(),
                tailSamples.begin() + static_cast<std::ptrdiff_t>(tailIndex),
                tailSamples.end());
            tailReference = tailSamples[tailIndex];
            if (std::isfinite(frameMaximum) && tailReference > 0.0f)
            {
                tailRatio = frameMaximum / tailReference;
                const float tailSpan = std::max(
                    1.0e-6f,
                    originalConfig.signalTailRatioHigh -
                        originalConfig.signalTailRatioLow);
                const float linearTailBlend = clampf(
                    (tailRatio - originalConfig.signalTailRatioLow) / tailSpan,
                    0.0f,
                    1.0f);
                tailBlend = linearTailBlend * linearTailBlend *
                    (3.0f - 2.0f * linearTailBlend);
            }
        }

        // Interpolate between two image regimes before calculating the normal
        // density blend. Both endpoint families come from YAML. The code owns
        // only the relationships, so a new microscope can retune the evidence
        // range without recompilation or dataset-specific branches.
        CellLumenConfig routedConfig = originalConfig;
        const auto routeFloat = [tailBlend](float baseValue, float tailValue) {
            return tailValue >= 0.0f
                ? baseValue + tailBlend * (tailValue - baseValue)
                : baseValue;
        };
        routedConfig.signalDensityHighFraction = routeFloat(
            originalConfig.signalDensityHighFraction,
            originalConfig.signalTailDenseHighFraction);
        routedConfig.signalDensityDenseFinalDuplicateMergeDistance = routeFloat(
            originalConfig.signalDensityDenseFinalDuplicateMergeDistance,
            originalConfig.signalTailDenseFinalDuplicateMergeDistance);
        routedConfig.signalDensityDensePostRefineDuplicateMergeDistance = routeFloat(
            originalConfig.signalDensityDensePostRefineDuplicateMergeDistance,
            originalConfig.signalTailDensePostRefineDuplicateMergeDistance);
        routedConfig.signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend = routeFloat(
            originalConfig.signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend,
            originalConfig.signalTailEnableFinalMutualEllipsoidDuplicateGuardsAtBlend);
        routedConfig.signalDensityEnableFinalDominatedDuplicateFilterAtBlend = routeFloat(
            originalConfig.signalDensityEnableFinalDominatedDuplicateFilterAtBlend,
            originalConfig.signalTailEnableFinalDominatedDuplicateFilterAtBlend);
        routedConfig.signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend = routeFloat(
            originalConfig.signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend,
            originalConfig.signalTailDisableFinalMutualEllipsoidDeepOverlapAtBlend);
        routedConfig.finalConnectedBodyMergeMaxLowDensityFractionRatio = routeFloat(
            originalConfig.finalConnectedBodyMergeMaxLowDensityFractionRatio,
            originalConfig.signalTailFinalConnectedBodyMergeMaxLowDensityFractionRatio);
        routedConfig.finalConnectedBodyMergeMaxCenterDistanceRatio = routeFloat(
            originalConfig.finalConnectedBodyMergeMaxCenterDistanceRatio,
            originalConfig.signalTailFinalConnectedBodyMergeMaxCenterDistanceRatio);
        routedConfig.finalConnectedBodyMergeMaxDirectionalDistanceRatio = routeFloat(
            originalConfig.finalConnectedBodyMergeMaxDirectionalDistanceRatio,
            originalConfig.signalTailFinalConnectedBodyMergeMaxDirectionalDistanceRatio);
        routedConfig.finalConnectedBodyMergeMinBridgeAreaToSeparationRatio = routeFloat(
            originalConfig.finalConnectedBodyMergeMinBridgeAreaToSeparationRatio,
            originalConfig.signalTailFinalConnectedBodyMergeMinBridgeAreaToSeparationRatio);
        routedConfig.signalDensityFinalConnectedBodyMergeAdaptationEnabled =
            originalConfig.signalDensityFinalConnectedBodyMergeAdaptationEnabled &&
            (!originalConfig.signalTailRoutingEnabled ||
             tailBlend >= originalConfig.signalTailConnectedBodyAdaptationMinBlend);
        config.cellLumen = routedConfig;
        const CellLumenConfig sparseConfig = config.cellLumen;

        const float fractionSpan = std::max(
            1e-8f,
            sparseConfig.signalDensityHighFraction - sparseConfig.signalDensityLowFraction);
        const float linearBlend = clampf(
            (brightFraction - sparseConfig.signalDensityLowFraction) / fractionSpan,
            0.0f,
            1.0f);
        const float densityBlend = linearBlend * linearBlend * (3.0f - 2.0f * linearBlend);
        const bool rawDensityRatioValid =
            finiteVoxels > 0 &&
            std::isfinite(sparseConfig.signalDensityLowFraction) &&
            sparseConfig.signalDensityLowFraction > 0.0f;
        const float rawDensityRatio = rawDensityRatioValid
            ? brightFraction / sparseConfig.signalDensityLowFraction
            : -1.0f;
        if (sparseConfig.seededWatershedCropContextAdaptationEnabled &&
            sparseConfig.seededWatershedCropContextMaskDensityRoutingEnabled &&
            rawDensityRatioValid)
        {
            // A continuous occupancy route selects the support-mask endpoint;
            // crop evidence is evaluated later by the watershed itself. Thus
            // this measured value is inert for a full acquisition even when
            // the same runtime profile and YAML are used for both inputs.
            const float ratioLow =
                sparseConfig.seededWatershedCropContextMaskDensityRatioLow;
            const float ratioHigh = std::max(
                ratioLow + 1.0e-6f,
                sparseConfig.seededWatershedCropContextMaskDensityRatioHigh);
            const float linearMaskBlend = clampf(
                (rawDensityRatio - ratioLow) / (ratioHigh - ratioLow),
                0.0f,
                1.0f);
            const float maskBlend =
                linearMaskBlend * linearMaskBlend *
                (3.0f - 2.0f * linearMaskBlend);
            const float sparseMaskPercentile = clampf(
                sparseConfig.seededWatershedCropContextSparseMaskPercentile,
                0.0f,
                100.0f);
            const float denseMaskPercentile = clampf(
                sparseConfig.seededWatershedCropContextMaskPercentile,
                0.0f,
                100.0f);
            config.cellLumen.seededWatershedCropContextMaskPercentile =
                sparseMaskPercentile + maskBlend *
                    (denseMaskPercentile - sparseMaskPercentile);
            std::cout << "[CellLumen CropMaskDensityRouting]"
                      << " raw_density_ratio=" << rawDensityRatio
                      << " ratio_low=" << ratioLow
                      << " ratio_high=" << ratioHigh
                      << " blend=" << maskBlend
                      << " sparse_mask_percentile=" << sparseMaskPercentile
                      << " dense_mask_percentile=" << denseMaskPercentile
                      << " resolved_mask_percentile="
                      << config.cellLumen
                             .seededWatershedCropContextMaskPercentile
                      << std::endl;
        }
        if (sparseConfig
                .seededWatershedLowRescueClosePeakOverflowDensityRoutingEnabled &&
            rawDensityRatioValid)
        {
            // Route the permissive close-peak probe back toward the proven
            // strict window as foreground occupancy rises. Sparse frames can
            // contain genuinely adjacent daughter bodies, while a broader
            // field supplies many more internal texture peaks. The transition
            // uses image evidence only and stays disabled unless YAML opts in.
            const float ratioSpan = std::max(
                1.0e-6f,
                sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowDensityRatioHigh -
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowDensityRatioLow);
            const float linearClosePeakBlend = clampf(
                (rawDensityRatio -
                 sparseConfig
                     .seededWatershedLowRescueClosePeakOverflowDensityRatioLow) /
                    ratioSpan,
                0.0f,
                1.0f);
            const float closePeakBlend =
                linearClosePeakBlend * linearClosePeakBlend *
                (3.0f - 2.0f * linearClosePeakBlend);
            const auto routeClosePeak = [closePeakBlend](
                                            float sparseValue,
                                            float denseValue) {
                return denseValue >= 0.0f
                    ? sparseValue + closePeakBlend *
                          (denseValue - sparseValue)
                    : sparseValue;
            };
            config.cellLumen
                .seededWatershedLowRescueClosePeakOverflowMinDistance =
                routeClosePeak(
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowMinDistance,
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowDenseMinDistance);
            config.cellLumen
                .seededWatershedLowRescueClosePeakOverflowMaxDistance =
                routeClosePeak(
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowMaxDistance,
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowDenseMaxDistance);
            config.cellLumen
                .seededWatershedLowRescueClosePeakOverflowMaxValleyRatio =
                routeClosePeak(
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowMaxValleyRatio,
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowDenseMaxValleyRatio);
            config.cellLumen
                .seededWatershedLowRescueClosePeakOverflowMinValleyDrop =
                routeClosePeak(
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowMinValleyDrop,
                    sparseConfig
                        .seededWatershedLowRescueClosePeakOverflowDenseMinValleyDrop);
            std::cout << "[CellLumen ClosePeakDensityRouting]"
                      << " raw_density_ratio=" << rawDensityRatio
                      << " blend=" << closePeakBlend
                      << " min_distance="
                      << config.cellLumen
                             .seededWatershedLowRescueClosePeakOverflowMinDistance
                      << " max_distance="
                      << config.cellLumen
                             .seededWatershedLowRescueClosePeakOverflowMaxDistance
                      << " max_valley_ratio="
                      << config.cellLumen
                             .seededWatershedLowRescueClosePeakOverflowMaxValleyRatio
                      << " min_valley_drop="
                      << config.cellLumen
                             .seededWatershedLowRescueClosePeakOverflowMinValleyDrop
                      << std::endl;
        }
        if (sparseConfig
                    .seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio >=
                0.0f &&
            (!rawDensityRatioValid ||
             rawDensityRatio + 1.0e-6f <
                 sparseConfig
                     .seededWatershedLowRescueClosePeakOverflowMinRawDensityRatio))
        {
            // Close rescue is useful when many neighboring bodies share a
            // field, but ultra-sparse broad cells often contain several local
            // texture peaks. Route this optional addition using the same
            // measured foreground occupancy as the rest of Cell Lumen.
            config.cellLumen
                .seededWatershedLowRescueClosePeakOverflowEnabled = false;
        }
        const bool connectedBodyDirectionalAdaptationApplied =
            sparseConfig.signalDensityFinalConnectedBodyMergeAdaptationEnabled &&
            rawDensityRatioValid &&
            std::isfinite(
                sparseConfig.signalDensityFinalConnectedBodyMergeMinRawDensityRatio) &&
            sparseConfig.signalDensityFinalConnectedBodyMergeMinRawDensityRatio >= 0.0f &&
            std::isfinite(
                sparseConfig
                    .signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio) &&
            sparseConfig
                    .signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio >=
                0.0f &&
            rawDensityRatio + 1.0e-6f >=
                sparseConfig.signalDensityFinalConnectedBodyMergeMinRawDensityRatio;
        const auto blendFloat = [densityBlend](float sparseValue, float denseValue) {
            return sparseValue + densityBlend * (denseValue - sparseValue);
        };
        const auto blendInt = [densityBlend](int sparseValue, int denseValue) {
            return static_cast<int>(std::lround(
                static_cast<float>(sparseValue) +
                densityBlend * static_cast<float>(denseValue - sparseValue)));
        };

        config.cellLumen.seededWatershedMinVoxels = blendInt(
            sparseConfig.seededWatershedMinVoxels,
            sparseConfig.signalDensityDenseMinVoxels);
        // Keep the inherited sparse rule exactly when the measured blend is
        // zero. Once the image blend starts changing this threshold, disable
        // the old count based jump so two adapters cannot own the same value.
        if (config.cellLumen.seededWatershedMinVoxels !=
            sparseConfig.seededWatershedMinVoxels)
        {
            config.cellLumen.seededWatershedAdaptiveMinVoxelsEnabled = false;
        }
        if (sparseConfig.signalDensityDenseLowRescueMaxAdded >= 0)
        {
            config.cellLumen.seededWatershedLowRescueMaxAdded = blendInt(
                sparseConfig.seededWatershedLowRescueMaxAdded,
                sparseConfig.signalDensityDenseLowRescueMaxAdded);
        }
        if (sparseConfig.signalDensityDenseLowRescueMinDistance >= 0.0f)
        {
            config.cellLumen.seededWatershedLowRescueMinDistance = blendFloat(
                sparseConfig.seededWatershedLowRescueMinDistance,
                sparseConfig.signalDensityDenseLowRescueMinDistance);
        }
        if (sparseConfig.signalDensityDenseLowRescueClusterDistance >= 0.0f)
        {
            config.cellLumen.seededWatershedLowRescueClusterDistance = blendFloat(
                sparseConfig.seededWatershedLowRescueClusterDistance,
                sparseConfig.signalDensityDenseLowRescueClusterDistance);
        }
        if (sparseConfig.signalDensityDenseFinalDuplicateMergeDistance >= 0.0f)
        {
            config.cellLumen.finalDuplicateMergeDistance = blendFloat(
                sparseConfig.finalDuplicateMergeDistance,
                sparseConfig.signalDensityDenseFinalDuplicateMergeDistance);
        }
        if (sparseConfig.signalDensityDenseFinalLocalRefineRadius >= 0.0f)
        {
            config.cellLumen.finalLocalRefineRadius = blendFloat(
                sparseConfig.finalLocalRefineRadius,
                sparseConfig.signalDensityDenseFinalLocalRefineRadius);
        }
        if (adaptiveBoundaryDetected &&
            sparseConfig
                .adaptiveAcquisitionBoundaryLocalRefineTailRoutingEnabled)
        {
            // Foreground occupancy approaches one in this padded low-quality
            // acquisition and cannot select a localization radius. The
            // intensity-tail ratio remains discriminative, so interpolate the
            // two YAML endpoints with that measured continuous evidence.
            const float lowTailRadius = std::max(
                1.0f,
                sparseConfig
                    .adaptiveAcquisitionBoundaryLocalRefineLowTailRadius);
            const float highTailRadius = std::max(
                1.0f,
                sparseConfig
                    .adaptiveAcquisitionBoundaryLocalRefineHighTailRadius);
            config.cellLumen.finalLocalRefineRadius =
                lowTailRadius + tailBlend * (highTailRadius - lowTailRadius);
            if (sparseConfig
                    .finalZProfileRescuePeakPairRefineXyUseSignalTailRadius)
            {
                // Freeze this raw-image route into the peak-pair-only field.
                // Later center-density routing may legitimately change the
                // general local-refine radius, but must not widen late rescue
                // localization in a low-tail frame.
                config.cellLumen.finalZProfileRescuePeakPairRefineXyRadius =
                    std::max(
                        sparseConfig.finalZProfileRescueRadiusXY,
                        config.cellLumen.finalLocalRefineRadius);
            }
        }
        if (sparseConfig.signalDensityDensePostRefineDuplicateMergeDistance >= 0.0f)
        {
            config.cellLumen.finalPostRefineDuplicateMergeDistance = blendFloat(
                sparseConfig.finalPostRefineDuplicateMergeDistance,
                sparseConfig.signalDensityDensePostRefineDuplicateMergeDistance);
        }
        if (sparseConfig.signalDensityDenseClusterCollapseLinkDistance >= 0.0f)
        {
            config.cellLumen.finalClusterCentroidCollapseLinkDistance = blendFloat(
                sparseConfig.finalClusterCentroidCollapseLinkDistance,
                sparseConfig.signalDensityDenseClusterCollapseLinkDistance);
        }

        // The extended groups below are deliberately controlled by their own
        // default-off switches. In particular, do not infer enablement from a
        // dense endpoint's sign: the biological contrast group must be able to
        // interpolate to the established negative "disabled" sentinels.
        if (sparseConfig.signalDensitySeededWatershedAdaptationEnabled)
        {
            config.cellLumen.seededWatershedMinSeedDistance = blendFloat(
                sparseConfig.seededWatershedMinSeedDistance,
                sparseConfig.signalDensityDenseSeededWatershedMinSeedDistance);
            config.cellLumen.seededWatershedCloseSeedMinDistance = blendFloat(
                sparseConfig.seededWatershedCloseSeedMinDistance,
                sparseConfig.signalDensityDenseSeededWatershedCloseSeedMinDistance);
            config.cellLumen.seededWatershedMinValleyDrop = blendFloat(
                sparseConfig.seededWatershedMinValleyDrop,
                sparseConfig.signalDensityDenseSeededWatershedMinValleyDrop);
        }
        if (sparseConfig.signalDensitySeededWatershedAdaptationEnabled &&
            sparseConfig.signalDensityDenseSeededWatershedSignalSigma >= 0.0f)
        {
            // Dense Pavac cells need a smaller signal blur, while the larger
            // early and middle cells keep the original YAML value at blend 0.
            // The negative endpoint sentinel keeps every existing dataset on
            // its byte compatible path unless it explicitly opts in.
            config.cellLumen.seededWatershedSignalSigma = blendFloat(
                sparseConfig.seededWatershedSignalSigma,
                sparseConfig.signalDensityDenseSeededWatershedSignalSigma);
        }
        if (sparseConfig.signalDensityBiologicalContrastAdaptationEnabled)
        {
            config.cellLumen.minTop10MinusShell = blendFloat(
                sparseConfig.minTop10MinusShell,
                sparseConfig.signalDensityDenseMinTop10MinusShell);
            config.cellLumen.minMeanMinusShell = blendFloat(
                sparseConfig.minMeanMinusShell,
                sparseConfig.signalDensityDenseMinMeanMinusShell);
        }
        if (sparseConfig.signalDensityBiologicalVoxelAdaptationEnabled &&
            sparseConfig.signalDensityDenseMinBiologicalVoxelCount >= 0)
        {
            // The minimum supported body volume follows image occupancy rather
            // than a frame number. This preserves the established sparse gate
            // and only reaches the smaller endpoint in a genuinely dense field.
            config.cellLumen.minBiologicalVoxelCount = blendInt(
                sparseConfig.minBiologicalVoxelCount,
                sparseConfig.signalDensityDenseMinBiologicalVoxelCount);
        }
        if (sparseConfig.signalDensityFinalLocalRefineAdaptationEnabled)
        {
            config.cellLumen.finalLocalRefineQuantile = blendFloat(
                sparseConfig.finalLocalRefineQuantile,
                sparseConfig.signalDensityDenseFinalLocalRefineQuantile);
            config.cellLumen.finalLocalRefineBlend = blendFloat(
                sparseConfig.finalLocalRefineBlend,
                sparseConfig.signalDensityDenseFinalLocalRefineBlend);

            // finalLocalRefineZBlend uses -1 as a semantic instruction to
            // follow the XY blend. Interpolating the raw -1 would keep that
            // sentinel active for part of the density range and then jump to
            // an independent Z value. Resolve both endpoints first so the
            // effective Z motion itself follows the requested smooth profile.
            const float sparseEffectiveZBlend =
                sparseConfig.finalLocalRefineZBlend >= 0.0f
                    ? sparseConfig.finalLocalRefineZBlend
                    : sparseConfig.finalLocalRefineBlend;
            const float denseEffectiveZBlend =
                sparseConfig.signalDensityDenseFinalLocalRefineZBlend >= 0.0f
                    ? sparseConfig.signalDensityDenseFinalLocalRefineZBlend
                    : sparseConfig.signalDensityDenseFinalLocalRefineBlend;
            config.cellLumen.finalLocalRefineZBlend = blendFloat(
                sparseEffectiveZBlend,
                denseEffectiveZBlend);
        }
        if (sparseConfig.signalDensityFinalImageShapeAdaptationEnabled)
        {
            config.cellLumen.finalImageShapeRadiusSigmaScale = blendFloat(
                sparseConfig.finalImageShapeRadiusSigmaScale,
                sparseConfig.signalDensityDenseFinalImageShapeRadiusSigmaScale);
        }
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig.signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment >=
                0.0f)
        {
            // A dense endpoint lets small late cells use their own normalized
            // containment tolerance without replacing the early and middle
            // ellipsoid rule. The whole frame scoped configuration is restored
            // before another frame is processed.
            config.cellLumen.finalMutualEllipsoidDuplicateMaxContainment = blendFloat(
                sparseConfig.finalMutualEllipsoidDuplicateMaxContainment,
                sparseConfig.signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment);
        }

        // These opt-in cutoffs enable the already implemented image guards
        // only after the measured density blend crosses the YAML threshold.
        // They never weaken a sparse result and remain disabled for every old
        // configuration because their default sentinel is negative.
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig.signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend >=
                0.0f &&
            densityBlend >=
                sparseConfig.signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend)
        {
            config.cellLumen.finalMutualEllipsoidDuplicateCompleteLinkEnabled = true;
            config.cellLumen.finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled = true;
            config.cellLumen.finalMutualEllipsoidDuplicateUnclippedContrastEnabled = true;
        }
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig.signalDensityEnableFinalDominatedDuplicateFilterAtBlend >=
                0.0f &&
            densityBlend >=
                sparseConfig.signalDensityEnableFinalDominatedDuplicateFilterAtBlend)
        {
            config.cellLumen.finalDominatedDuplicateFilterEnabled = true;
        }
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig
                    .signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend >=
                0.0f &&
            densityBlend >=
                sparseConfig
                    .signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend)
        {
            // Dense cells naturally overlap in the fitted sparse-frame radius
            // scale. Disable only the expanded overlap scope after measured
            // image occupancy reaches the YAML cutoff; the historical mutual
            // containment filter and its image guards remain unchanged.
            config.cellLumen.finalMutualEllipsoidDuplicateDeepOverlapEnabled = false;
        }
        if (connectedBodyDirectionalAdaptationApplied)
        {
            // Only tighten this upper bound. A malformed dense endpoint must
            // never widen the established sparse merge envelope and thereby
            // create a new high-density deletion path.
            config.cellLumen.finalConnectedBodyMergeMaxDirectionalDistanceRatio =
                std::min(
                    sparseConfig.finalConnectedBodyMergeMaxDirectionalDistanceRatio,
                    sparseConfig
                        .signalDensityDenseFinalConnectedBodyMergeMaxDirectionalDistanceRatio);
        }

        // These three stages were designed for sparse fields with large cells.
        // At high image density they can create a bridge between two valid small
        // cells. Each cutoff is optional and is restored after this frame.
        if (sparseConfig.signalDensityDisableLowRescueAtBlend >= 0.0f &&
            densityBlend >= sparseConfig.signalDensityDisableLowRescueAtBlend)
        {
            config.cellLumen.seededWatershedLowRescueEnabled = false;
        }
        if (sparseConfig.signalDensityDisableBrightPairRescueAtBlend >= 0.0f &&
            densityBlend >= sparseConfig.signalDensityDisableBrightPairRescueAtBlend)
        {
            config.cellLumen.finalBrightPairMidpointRescueEnabled = false;
        }
        if (sparseConfig.signalDensityDisableClusterCollapseAtBlend >= 0.0f &&
            densityBlend >= sparseConfig.signalDensityDisableClusterCollapseAtBlend)
        {
            config.cellLumen.finalClusterCentroidCollapseEnabled = false;
        }
        if (sparseConfig.signalDensityDisableFinalZProfileRescueAtBlend <= 1.0f &&
            densityBlend >=
                sparseConfig.signalDensityDisableFinalZProfileRescueAtBlend)
        {
            // Crowded fluorescence fields commonly contain axial double peaks
            // inside otherwise valid nuclei. The add-only Z-profile stage is a
            // sparse-field recall rescue, so applying it here creates dense
            // false additions. Change only this frame-scoped configuration;
            // ScopedCellLumenConfigRestore reinstates the YAML value afterward.
            config.cellLumen.finalZProfileRescueAddEnabled = false;
        }

        std::cout << "[CellLumen SignalDensityAdaptation]"
                  << " enabled=1"
                  << " bright_fraction=" << brightFraction
                  << " blend=" << densityBlend
                  << " tail_routing=" << sparseConfig.signalTailRoutingEnabled
                  << " tail_reference=" << tailReference
                  << " tail_ratio=" << tailRatio
                  << " tail_blend=" << tailBlend
                  << " threshold=" << sparseConfig.signalDensityIntensityThreshold
                  << " roi_x0=" << x0
                  << " roi_x1=" << x1
                  << " roi_y0=" << y0
                  << " roi_y1=" << y1
                  << " min_voxels=" << config.cellLumen.seededWatershedMinVoxels
                  << " low_rescue_max_added=" << config.cellLumen.seededWatershedLowRescueMaxAdded
                  << " low_rescue_min_distance=" << config.cellLumen.seededWatershedLowRescueMinDistance
                  << " low_rescue_cluster_distance=" << config.cellLumen.seededWatershedLowRescueClusterDistance
                  << " low_rescue_enabled=" << config.cellLumen.seededWatershedLowRescueEnabled
                  << " duplicate_distance=" << config.cellLumen.finalDuplicateMergeDistance
                  << " local_refine_radius=" << config.cellLumen.finalLocalRefineRadius
                  << " post_refine_distance=" << config.cellLumen.finalPostRefineDuplicateMergeDistance
                  << " cluster_link_distance=" << config.cellLumen.finalClusterCentroidCollapseLinkDistance
                  << " bright_pair_rescue_enabled=" << config.cellLumen.finalBrightPairMidpointRescueEnabled
                  << " cluster_collapse_enabled=" << config.cellLumen.finalClusterCentroidCollapseEnabled;
        // Keep the established log line byte-for-byte when all new switches
        // are off. Opted-in groups append the values actually installed into
        // the scoped frame configuration, which makes a density sweep directly
        // auditable without changing legacy run logs.
        if (sparseConfig.signalDensitySeededWatershedAdaptationEnabled)
        {
            std::cout << " extended_seeded_watershed=1"
                      << " min_seed_distance=" << config.cellLumen.seededWatershedMinSeedDistance
                      << " close_seed_min_distance=" << config.cellLumen.seededWatershedCloseSeedMinDistance
                      << " min_valley_drop=" << config.cellLumen.seededWatershedMinValleyDrop;
        }
        if (sparseConfig.signalDensitySeededWatershedAdaptationEnabled &&
            sparseConfig.signalDensityDenseSeededWatershedSignalSigma >= 0.0f)
        {
            std::cout << " extended_seed_signal_sigma=1"
                      << " seed_signal_sigma="
                      << config.cellLumen.seededWatershedSignalSigma;
        }
        if (sparseConfig.signalDensityBiologicalContrastAdaptationEnabled)
        {
            std::cout << " extended_biological_contrast=1"
                      << " min_top10_minus_shell=" << config.cellLumen.minTop10MinusShell
                      << " min_mean_minus_shell=" << config.cellLumen.minMeanMinusShell;
        }
        if (sparseConfig.signalDensityBiologicalVoxelAdaptationEnabled &&
            sparseConfig.signalDensityDenseMinBiologicalVoxelCount >= 0)
        {
            std::cout << " extended_biological_voxels=1"
                      << " min_biological_voxels="
                      << config.cellLumen.minBiologicalVoxelCount;
        }
        if (sparseConfig.signalDensityFinalLocalRefineAdaptationEnabled)
        {
            std::cout << " extended_final_local_refine=1"
                      << " local_refine_quantile=" << config.cellLumen.finalLocalRefineQuantile
                      << " local_refine_blend=" << config.cellLumen.finalLocalRefineBlend
                      << " local_refine_z_blend=" << config.cellLumen.finalLocalRefineZBlend;
        }
        if (sparseConfig.signalDensityFinalImageShapeAdaptationEnabled)
        {
            std::cout << " extended_final_image_shape=1"
                      << " image_shape_radius_sigma_scale="
                      << config.cellLumen.finalImageShapeRadiusSigmaScale;
        }
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig.signalDensityDenseFinalMutualEllipsoidDuplicateMaxContainment >=
                0.0f)
        {
            std::cout << " extended_mutual_containment=1"
                      << " mutual_max_containment="
                      << config.cellLumen.finalMutualEllipsoidDuplicateMaxContainment;
        }
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig.signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend >=
                0.0f)
        {
            std::cout << " mutual_guards_cutoff="
                      << sparseConfig.signalDensityEnableFinalMutualEllipsoidDuplicateGuardsAtBlend
                      << " mutual_complete_link="
                      << config.cellLumen.finalMutualEllipsoidDuplicateCompleteLinkEnabled
                      << " mutual_distinct_peak_guard="
                      << config.cellLumen.finalMutualEllipsoidDuplicateDistinctPeakGuardEnabled
                      << " mutual_unclipped_contrast="
                      << config.cellLumen.finalMutualEllipsoidDuplicateUnclippedContrastEnabled;
        }
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig.signalDensityEnableFinalDominatedDuplicateFilterAtBlend >=
                0.0f)
        {
            std::cout << " dominated_filter_cutoff="
                      << sparseConfig.signalDensityEnableFinalDominatedDuplicateFilterAtBlend
                      << " dominated_filter_enabled="
                      << config.cellLumen.finalDominatedDuplicateFilterEnabled;
        }
        if (sparseConfig.signalDensityFinalDuplicateCleanupAdaptationEnabled &&
            sparseConfig
                    .signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend >=
                0.0f)
        {
            std::cout << " mutual_deep_overlap_disable_cutoff="
                      << sparseConfig
                             .signalDensityDisableFinalMutualEllipsoidDeepOverlapAtBlend
                      << " mutual_deep_overlap_enabled="
                      << config.cellLumen
                             .finalMutualEllipsoidDuplicateDeepOverlapEnabled;
        }
        if (sparseConfig.signalDensityFinalConnectedBodyMergeAdaptationEnabled)
        {
            std::cout << " connected_body_directional_density_adaptation=1"
                      << " connected_body_raw_density_ratio="
                      << rawDensityRatio
                      << " connected_body_min_raw_density_ratio="
                      << sparseConfig
                             .signalDensityFinalConnectedBodyMergeMinRawDensityRatio
                      << " connected_body_directional_adaptation_applied="
                      << connectedBodyDirectionalAdaptationApplied
                      << " connected_body_max_directional_distance_ratio="
                      << config.cellLumen
                             .finalConnectedBodyMergeMaxDirectionalDistanceRatio;
        }
        if (sparseConfig.signalDensityDisableFinalZProfileRescueAtBlend <= 1.0f)
        {
            std::cout << " z_profile_rescue_disable_cutoff="
                      << sparseConfig
                             .signalDensityDisableFinalZProfileRescueAtBlend
                      << " z_profile_rescue_enabled="
                      << config.cellLumen.finalZProfileRescueAddEnabled;
        }
        std::cout << std::endl;
    }

    const std::vector<float> percentiles = cellLumenPercentiles(config.cellLumen);

    std::vector<DetectedCell> bestCells;
    float bestScore = -std::numeric_limits<float>::max();
    std::vector<std::vector<DetectedCell>> percentileCandidateSets;
    std::vector<DetectedCell> watershedRescueCandidates;
    if (config.cellLumen.seededWatershedEnabled)
    {
        std::vector<DetectedCell> watershedCells;
        const bool connectedBasinEnabled =
            config.cellLumen.seededWatershedConnectedBasinMergeEnabled;
        const bool irregularBodyEnabled =
            config.cellLumen.irregularBodyReconcileEnabled;
        if (connectedBasinEnabled || irregularBodyEnabled)
        {
            // Artifact construction performs additional full-volume connected-
            // component passes. Even the artifact holder is scoped to this opt-in
            // branch so the default path keeps the exact legacy call and avoids
            // both the artifact work and any additional per-frame container setup.
            SeededWatershedArtifacts watershedArtifacts;
            watershedCells =
                detectCellsBySeededWatershed(volume, frameStem, &watershedArtifacts);
            const size_t legacyPerSeedCount = watershedCells.size();
            const size_t rawConnectedBasinCount = watershedArtifacts.mergedCells.size();
            const bool connectedBasinsAvailable = !watershedArtifacts.mergedCells.empty();
            if (connectedBasinEnabled && connectedBasinsAvailable)
            {
                // The artifact builder groups every face-connected qualified
                // watershed region, allowing multiple internal peaks of one large
                // cell to become one candidate. Artifacts are built before the
                // legacy biological-prior pass, so apply exactly the same prior
                // policy here before candidate scoring and the shared final stages.
                watershedCells = applyBiologicalPriors(
                    watershedArtifacts.mergedCells,
                    volume,
                    "seeded_watershed_connected_basin");
                std::sort(watershedCells.begin(),
                          watershedCells.end(),
                          detectedCellCenterYxzLess);
                for (size_t i = 0; i < watershedCells.size(); ++i)
                {
                    watershedCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
                    watershedCells[i].zForCsv =
                        watershedCells[i].centerScaled.z / effectiveZScaling();
                }
            }
            else if (irregularBodyEnabled)
            {
                // The irregular path consumes both hypotheses from this same
                // watershed call and replaces only evidence-supported groups.
                // Connected-basin-all keeps precedence when both experimental
                // switches are accidentally enabled, avoiding two merge passes.
                watershedCells = reconcileIrregularWatershedBodies(
                    volume,
                    frameStem,
                    watershedCells,
                    watershedArtifacts);
            }

            if (connectedBasinEnabled)
            {
                std::cout << "[CellLumen SeededWatershed ConnectedBasinMerge]"
                          << " enabled=1"
                          << " before_per_seed_cells=" << legacyPerSeedCount
                          << " raw_connected_basins=" << rawConnectedBasinCount
                          << " after_cells=" << watershedCells.size()
                          << " selected="
                          << (connectedBasinsAvailable
                                  ? "connected_basins"
                                  : "legacy_per_seed_fallback")
                          << std::endl;
            }
        }
        else
        {
            watershedCells = detectCellsBySeededWatershed(volume, frameStem);
        }
        if (!watershedCells.empty())
        {
            int totalVoxels = 0;
            int clampedMinorCount = 0;
            int verySmallCount = 0;
            int veryLargeCount = 0;
            int nearDuplicatePairs = 0;
            int flattenedCount = 0;
            int tinyFragmentCount = 0;
            const float watershedScore = scoreCandidateCells(
                watershedCells,
                totalVoxels,
                clampedMinorCount,
                verySmallCount,
                veryLargeCount,
                nearDuplicatePairs,
                flattenedCount,
                tinyFragmentCount);
            std::cout << "[CellLumen Candidate] method=seeded_watershed"
                      << " cells=" << watershedCells.size()
                      << " total_voxels=" << totalVoxels
                      << " minor_floor=" << clampedMinorCount
                      << " very_small=" << verySmallCount
                      << " very_large=" << veryLargeCount
                      << " near_pairs=" << nearDuplicatePairs
                      << " flattened=" << flattenedCount
                      << " tiny_fragments=" << tinyFragmentCount
                      << " score=" << watershedScore
                      << std::endl;

            if (config.cellLumen.seededWatershedPreferOverPercentile &&
                !config.cellLumen.seededWatershedConnectedBasinMergeEnabled &&
                !config.cellLumen.irregularBodyReconcileEnabled)
            {
                watershedCells = filterFinalOutputCenterRange(watershedCells, frameStem);
                watershedCells = mergeFinalAxialDuplicateCandidates(
                    volume,
                    watershedCells,
                    frameStem);
                if (config.cellLumen.finalImageShapeRefineEnabled)
                {
                    refineFinalCellShapesFromImage(volume, watershedCells);
                }
                return watershedCells;
            }

            watershedRescueCandidates = std::move(watershedCells);
        }
    }

    int firstCandidateCellCount = -1;
    for (float percentile : percentiles)
    {
        std::vector<DetectedCell> cells = detectCellsAtPercentile(volume, frameStem, percentile);
        if (adaptiveBoundaryDetected &&
            config.cellLumen.adaptiveAcquisitionBoundaryPercentileConsensusRescueEnabled)
        {
            percentileCandidateSets.push_back(cells);
        }
        if (firstCandidateCellCount < 0)
        {
            firstCandidateCellCount = static_cast<int>(cells.size());
        }
        int totalVoxels = 0;
        int clampedMinorCount = 0;
        int verySmallCount = 0;
        int veryLargeCount = 0;
        int nearDuplicatePairs = 0;
        int flattenedCount = 0;
        int tinyFragmentCount = 0;
        float score = scoreCandidateCells(
            cells,
            totalVoxels,
            clampedMinorCount,
            verySmallCount,
            veryLargeCount,
            nearDuplicatePairs,
            flattenedCount,
            tinyFragmentCount);
        // Prefer the highest threshold when candidates are otherwise close. This
        // keeps the raw-only detector from expanding into dim halo signal just
        // because the lower threshold produces slightly larger connected
        // components.
        score += config.cellLumen.candidatePercentilePreferenceWeight * (percentile - 99.0f);
        const bool protectEarlySparseFrame =
            config.cellLumen.candidateOvergrowthAlwaysBelowFirstCount > 0 &&
            firstCandidateCellCount > 0 &&
            firstCandidateCellCount <= config.cellLumen.candidateOvergrowthAlwaysBelowFirstCount;
        const bool protectNormalFrame =
            config.cellLumen.candidateOvergrowthMinFirstCount <= 0 ||
            firstCandidateCellCount >= config.cellLumen.candidateOvergrowthMinFirstCount;
        if (config.cellLumen.maxCandidateCountGrowthFromFirst > 1.0f &&
            config.cellLumen.candidateOvergrowthPenaltyWeight > 0.0f &&
            firstCandidateCellCount > 0 &&
            (protectEarlySparseFrame || protectNormalFrame))
        {
            const float growth = static_cast<float>(cells.size()) /
                                 static_cast<float>(std::max(1, firstCandidateCellCount));
            if (growth > config.cellLumen.maxCandidateCountGrowthFromFirst)
            {
                const float excess = growth - config.cellLumen.maxCandidateCountGrowthFromFirst;
                score -= config.cellLumen.candidateOvergrowthPenaltyWeight *
                         excess * excess *
                         static_cast<float>(firstCandidateCellCount);
            }
        }

        std::cout << "[CellLumen Candidate] percentile=" << percentile
                  << " cells=" << cells.size()
                  << " total_voxels=" << totalVoxels
                  << " minor_floor=" << clampedMinorCount
                  << " very_small=" << verySmallCount
                  << " very_large=" << veryLargeCount
                  << " near_pairs=" << nearDuplicatePairs
                  << " flattened=" << flattenedCount
                  << " tiny_fragments=" << tinyFragmentCount
                  << " score=" << score
                  << std::endl;

        if (score > bestScore)
        {
            bestCells = std::move(cells);
            bestScore = score;
        }
    }

    if (adaptiveBoundaryDetected &&
        config.cellLumen.adaptiveAcquisitionBoundaryPercentileConsensusRescueEnabled &&
        percentileCandidateSets.size() > 1 && !bestCells.empty())
    {
        struct ConsensusCluster
        {
            DetectedCell representative;
            cv::Point3f centerSum = cv::Point3f(0.0f, 0.0f, 0.0f);
            int support = 0;
        };
        const float clusterDistance = std::max(
            1.0f,
            config.cellLumen
                .adaptiveAcquisitionBoundaryPercentileConsensusClusterDistance);
        const float clusterDistanceSq = clusterDistance * clusterDistance;
        std::vector<ConsensusCluster> clusters;
        for (const std::vector<DetectedCell> &candidateSet : percentileCandidateSets)
        {
            std::vector<unsigned char> used(clusters.size(), 0);
            for (const DetectedCell &candidate : candidateSet)
            {
                int selected = -1;
                float selectedDistance = clusterDistanceSq;
                for (size_t clusterIndex = 0; clusterIndex < clusters.size(); ++clusterIndex)
                {
                    if (used[clusterIndex]) continue;
                    const ConsensusCluster &cluster = clusters[clusterIndex];
                    const cv::Point3f mean = cluster.centerSum *
                        (1.0f / static_cast<float>(std::max(1, cluster.support)));
                    const float distance = squaredDistance(candidate.centerScaled, mean);
                    if (distance <= selectedDistance)
                    {
                        selectedDistance = distance;
                        selected = static_cast<int>(clusterIndex);
                    }
                }
                if (selected < 0)
                {
                    ConsensusCluster cluster;
                    cluster.representative = candidate;
                    cluster.centerSum = candidate.centerScaled;
                    cluster.support = 1;
                    clusters.push_back(cluster);
                    used.push_back(1);
                    continue;
                }
                ConsensusCluster &cluster = clusters[static_cast<size_t>(selected)];
                used[static_cast<size_t>(selected)] = 1;
                cluster.centerSum += candidate.centerScaled;
                ++cluster.support;
                if (candidate.top10MinusShell > cluster.representative.top10MinusShell)
                {
                    cluster.representative = candidate;
                }
            }
        }

        // Support one is allowed only when an experimental YAML explicitly
        // requests it. This exposes the full percentile candidate ledger for
        // recall auditing; the established default remains three and all
        // existing configurations therefore keep their exact behavior.
        const int minSupport = std::max(
            1,
            config.cellLumen.adaptiveAcquisitionBoundaryPercentileConsensusMinSupport);
        const float minCenterDistance = std::max(
            1.0f,
            config.cellLumen
                .adaptiveAcquisitionBoundaryPercentileConsensusMinCenterDistance);
        const float minCenterDistanceSq = minCenterDistance * minCenterDistance;
        const int maxAdded = std::max(
            0,
            config.cellLumen.adaptiveAcquisitionBoundaryPercentileConsensusMaxAdded);
        std::sort(clusters.begin(), clusters.end(),
                  [](const ConsensusCluster &lhs, const ConsensusCluster &rhs) {
                      if (lhs.support != rhs.support) return lhs.support > rhs.support;
                      return lhs.representative.top10MinusShell >
                          rhs.representative.top10MinusShell;
                  });
        int added = 0;
        int rejectedSupport = 0;
        int rejectedNear = 0;
        for (const ConsensusCluster &cluster : clusters)
        {
            if (added >= maxAdded) break;
            if (cluster.support < minSupport)
            {
                ++rejectedSupport;
                continue;
            }
            const cv::Point3f consensusCenter = cluster.centerSum *
                (1.0f / static_cast<float>(cluster.support));
            bool nearExisting = false;
            for (const DetectedCell &existing : bestCells)
            {
                if (squaredDistance(consensusCenter, existing.centerScaled) <
                    minCenterDistanceSq)
                {
                    nearExisting = true;
                    break;
                }
            }
            if (nearExisting)
            {
                ++rejectedNear;
                continue;
            }
            DetectedCell rescued = cluster.representative;
            rescued.centerScaled = consensusCenter;
            rescued.zForCsv = consensusCenter.z / effectiveZScaling();
            annotateSignalStats(volume, rescued);
            bestCells.push_back(rescued);
            ++added;
        }
        std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
        std::cout << "[CellLumen PercentileConsensusRescue]"
                  << " candidate_sets=" << percentileCandidateSets.size()
                  << " clusters=" << clusters.size()
                  << " min_support=" << minSupport
                  << " cluster_distance=" << clusterDistance
                  << " min_center_distance=" << minCenterDistance
                  << " added=" << added
                  << " rejected_support=" << rejectedSupport
                  << " rejected_near=" << rejectedNear
                  << " final_cells=" << bestCells.size()
                  << std::endl;
    }

    // The connected-basin path deliberately does not use the historical early
    // return above. Select it here, after the percentile candidates have been
    // evaluated, so all downstream rescue, refinement, and artifact filters run
    // through the same code path. The switch-off branch retains the legacy early
    // return exactly, preserving established dataset behavior and performance.
    if ((config.cellLumen.seededWatershedConnectedBasinMergeEnabled ||
         config.cellLumen.irregularBodyReconcileEnabled) &&
        config.cellLumen.seededWatershedPreferOverPercentile &&
        !watershedRescueCandidates.empty())
    {
        const size_t percentileCellCount = bestCells.size();
        bestCells = watershedRescueCandidates;
        std::cout << "[CellLumen SeededWatershed UnifiedSelection]"
                  << " reason=prefer_over_percentile"
                  << " percentile_cells=" << percentileCellCount
                  << " watershed_cells=" << watershedRescueCandidates.size()
                  << " selected="
                  << (config.cellLumen.seededWatershedConnectedBasinMergeEnabled
                          ? "seeded_watershed_connected_basin"
                          : "seeded_watershed_irregular_body")
                  << " downstream_filters=enabled"
                  << std::endl;
    }

    bool selectedWatershedEmptyFallback = false;
    if (bestCells.empty() &&
        config.cellLumen.seededWatershedFallbackWhenPercentileEmptyEnabled &&
        !watershedRescueCandidates.empty())
    {
        // The watershed candidates have already passed the same biological
        // priors above. Reuse them only when the independent percentile path
        // has no accepted candidate at any tested threshold; this avoids a
        // fatal empty result without weakening contrast gates or encoding a
        // dataset/frame-specific exception.
        bestCells = watershedRescueCandidates;
        selectedWatershedEmptyFallback = true;
        std::cout << "[CellLumen SeededWatershed EmptyPercentileFallback]"
                  << " enabled=1"
                  << " reason=percentile_candidates_empty"
                  << " percentile_cells=0"
                  << " watershed_cells=" << watershedRescueCandidates.size()
                  << " selected=seeded_watershed"
                  << " downstream_filters=enabled"
                  << std::endl;
    }

    if (bestCells.empty())
    {
        throw std::runtime_error("CellLumen found no valid connected components after preprocessing.");
    }

    if (!selectedWatershedEmptyFallback &&
        !watershedRescueCandidates.empty() &&
        !((config.cellLumen.seededWatershedConnectedBasinMergeEnabled ||
           config.cellLumen.irregularBodyReconcileEnabled) &&
          config.cellLumen.seededWatershedPreferOverPercentile) &&
        config.cellLumen.seededWatershedPreferBaseCountMin > 0 &&
        config.cellLumen.seededWatershedPreferBaseCountMax >= config.cellLumen.seededWatershedPreferBaseCountMin)
    {
        const int baseCount = static_cast<int>(bestCells.size());
        const bool baseCountInRange =
            baseCount >= config.cellLumen.seededWatershedPreferBaseCountMin &&
            baseCount <= config.cellLumen.seededWatershedPreferBaseCountMax;
        if (baseCountInRange)
        {
            std::cout << "[CellLumen SeededWatershed DensitySwitch]"
                      << " base_cells=" << baseCount
                      << " watershed_cells=" << watershedRescueCandidates.size()
                      << " min_base_count=" << config.cellLumen.seededWatershedPreferBaseCountMin
                      << " max_base_count=" << config.cellLumen.seededWatershedPreferBaseCountMax
                      << " selected=seeded_watershed"
                      << std::endl;
            bestCells = watershedRescueCandidates;
        }
        else
        {
            std::cout << "[CellLumen SeededWatershed DensitySwitch]"
                      << " base_cells=" << baseCount
                      << " watershed_cells=" << watershedRescueCandidates.size()
                      << " min_base_count=" << config.cellLumen.seededWatershedPreferBaseCountMin
                      << " max_base_count=" << config.cellLumen.seededWatershedPreferBaseCountMax
                      << " selected=percentile_cc"
                      << std::endl;
        }
    }

    if (config.cellLumen.seededWatershedRescueEnabled && !watershedRescueCandidates.empty())
    {
        std::sort(watershedRescueCandidates.begin(),
                  watershedRescueCandidates.end(),
                  [](const DetectedCell &lhs, const DetectedCell &rhs) {
                      if (std::abs(lhs.top10MinusShell - rhs.top10MinusShell) > 1e-3f)
                      {
                          return lhs.top10MinusShell > rhs.top10MinusShell;
                      }
                      return lhs.voxelCount > rhs.voxelCount;
                  });

        const float rescueDistance = std::max(1.0f, config.cellLumen.seededWatershedRescueMinDistance);
        const float rescueDistanceSq = rescueDistance * rescueDistance;
        const int fractionCap = config.cellLumen.seededWatershedRescueMaxAddedFraction > 0.0f
            ? static_cast<int>(std::ceil(config.cellLumen.seededWatershedRescueMaxAddedFraction *
                                         static_cast<float>(bestCells.size())))
            : std::numeric_limits<int>::max();
        const int absoluteCap = config.cellLumen.seededWatershedRescueMaxAdded > 0
            ? config.cellLumen.seededWatershedRescueMaxAdded
            : std::numeric_limits<int>::max();
        const int maxAdded = std::max(0, std::min(fractionCap, absoluteCap));

        int considered = 0;
        int rejectedNearExisting = 0;
        int rejectedWeakSignal = 0;
        int added = 0;
        for (const DetectedCell &candidate : watershedRescueCandidates)
        {
            if (added >= maxAdded)
            {
                break;
            }
            ++considered;

            if (config.cellLumen.minTop10MinusShell > 0.0f &&
                candidate.top10MinusShell < config.cellLumen.minTop10MinusShell)
            {
                ++rejectedWeakSignal;
                continue;
            }

            bool nearExisting = false;
            for (const DetectedCell &existing : bestCells)
            {
                if (squaredDistance(candidate.centerScaled, existing.centerScaled) <= rescueDistanceSq)
                {
                    nearExisting = true;
                    break;
                }
            }
            if (nearExisting)
            {
                ++rejectedNearExisting;
                continue;
            }

            bestCells.push_back(candidate);
            ++added;
        }

        std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }

        std::cout << "[CellLumen SeededWatershed Rescue]"
                  << " candidates=" << watershedRescueCandidates.size()
                  << " considered=" << considered
                  << " added=" << added
                  << " max_added=" << maxAdded
                  << " rescue_distance=" << rescueDistance
                  << " rejected_near_existing=" << rejectedNearExisting
                  << " rejected_weak_signal=" << rejectedWeakSignal
                  << " final_cells=" << bestCells.size()
                  << std::endl;
    }

    const int lowRescueBaseCellCount = static_cast<int>(bestCells.size());
    const bool lowRescueBaseCountAllowed =
        (config.cellLumen.seededWatershedLowRescueMinBaseCells <= 0 ||
         lowRescueBaseCellCount >= config.cellLumen.seededWatershedLowRescueMinBaseCells) &&
        (config.cellLumen.seededWatershedLowRescueMaxBaseCells <= 0 ||
         lowRescueBaseCellCount <= config.cellLumen.seededWatershedLowRescueMaxBaseCells);
    if (config.cellLumen.seededWatershedLowRescueEnabled && !lowRescueBaseCountAllowed)
    {
        std::cout << "[CellLumen SeededWatershed LowRescue]"
                  << " skipped=base_count_gate"
                  << " base_cells=" << lowRescueBaseCellCount
                  << " min_base_cells=" << config.cellLumen.seededWatershedLowRescueMinBaseCells
                  << " max_base_cells=" << config.cellLumen.seededWatershedLowRescueMaxBaseCells
                  << std::endl;
    }
    if (config.cellLumen.seededWatershedLowRescueEnabled && lowRescueBaseCountAllowed)
    {
        const CellLumenConfig savedCellLumenConfig = config.cellLumen;
        config.cellLumen.seededWatershedSeedPercentile =
            config.cellLumen.seededWatershedLowRescueSeedPercentile;
        config.cellLumen.seededWatershedMinVoxels =
            config.cellLumen.seededWatershedLowRescueMinVoxels;
        if (savedCellLumenConfig.seededWatershedLowRescueMinSeedDistance > 0.0f)
        {
            config.cellLumen.seededWatershedMinSeedDistance =
                savedCellLumenConfig.seededWatershedLowRescueMinSeedDistance;
        }
        if (savedCellLumenConfig.seededWatershedLowRescueCloseSeedMinDistance > 0.0f)
        {
            config.cellLumen.seededWatershedCloseSeedMinDistance =
                savedCellLumenConfig.seededWatershedLowRescueCloseSeedMinDistance;
        }
        if (savedCellLumenConfig.seededWatershedLowRescueMinValleyDrop >= 0.0f)
        {
            config.cellLumen.seededWatershedMinValleyDrop =
                savedCellLumenConfig.seededWatershedLowRescueMinValleyDrop;
        }

        std::vector<DetectedCell> lowRescueCandidates =
            detectCellsBySeededWatershed(volume, frameStem);
        config.cellLumen = savedCellLumenConfig;
        const size_t rawLowRescueCandidateCount = lowRescueCandidates.size();

        int refinedCenters = 0;
        int refineOwnedCandidates = 0;
        int refineUnownedCandidates = 0;
        struct LowRescueRefinePeakPairProposal
        {
            size_t ownerIndex = 0;
            DetectedCell originalCell;
            cv::Point3f originalPeakRaw{};
            cv::Point3f refinedPeakRaw{};
            float centerShift = 0.0f;
            float peakSeparation = 0.0f;
            float peakBalance = 0.0f;
            float valleyRatio = 1.0f;
            float valleyDrop = 0.0f;
            float score = 0.0f;
        };
        std::vector<LowRescueRefinePeakPairProposal>
            lowRescueRefinePeakPairProposals;
        int lowRescueRefinePeakPairConsidered = 0;
        int lowRescueRefinePeakPairAccepted = 0;
        int lowRescueRefinePeakPairAdded = 0;
        if (config.cellLumen.seededWatershedLowRescueRefineEnabled &&
            !lowRescueCandidates.empty())
        {
            const float refineDistance =
                std::max(1.0f, config.cellLumen.seededWatershedLowRescueRefineDistance);
            const float refineDistanceSq = refineDistance * refineDistance;
            if (config.cellLumen
                    .seededWatershedLowRescueRefineExclusiveOwnershipEnabled)
            {
                // The legacy loop below lets one low-threshold candidate
                // contribute to every nearby center. In a dense embryo that
                // can pull several distinct seeds onto the exact same weighted
                // centroid. Exclusive nearest ownership retains the useful
                // lower-threshold center evidence without duplicating it.
                std::vector<double> totalWeights(bestCells.size(), 0.0);
                std::vector<double> sumsX(bestCells.size(), 0.0);
                std::vector<double> sumsY(bestCells.size(), 0.0);
                std::vector<double> sumsZ(bestCells.size(), 0.0);
                std::vector<int> ownedCandidateCounts(bestCells.size(), 0);
                const bool peakPairAuditEnabled =
                    config.cellLumen
                        .seededWatershedLowRescueRefinePeakPairPreserveEnabled &&
                    !volume.empty();
                const std::vector<cv::Mat> peakPairContrast =
                    peakPairAuditEnabled
                        ? buildFinalMergeGuardContrastVolume(volume)
                        : std::vector<cv::Mat>{};
                for (const DetectedCell &candidate : lowRescueCandidates)
                {
                    size_t nearestIndex = bestCells.size();
                    float nearestDistanceSq = refineDistanceSq;
                    for (size_t cellIndex = 0; cellIndex < bestCells.size(); ++cellIndex)
                    {
                        const float distanceSq = squaredDistance(
                            bestCells[cellIndex].centerScaled,
                            candidate.centerScaled);
                        if (distanceSq <= nearestDistanceSq)
                        {
                            nearestDistanceSq = distanceSq;
                            nearestIndex = cellIndex;
                        }
                    }

                    if (nearestIndex == bestCells.size())
                    {
                        ++refineUnownedCandidates;
                        continue;
                    }

                    const double weight = static_cast<double>(
                        std::max(1, candidate.voxelCount));
                    totalWeights[nearestIndex] += weight;
                    sumsX[nearestIndex] +=
                        weight * static_cast<double>(candidate.centerScaled.x);
                    sumsY[nearestIndex] +=
                        weight * static_cast<double>(candidate.centerScaled.y);
                    sumsZ[nearestIndex] +=
                        weight * static_cast<double>(candidate.centerScaled.z);
                    ++ownedCandidateCounts[nearestIndex];
                    ++refineOwnedCandidates;
                }

                for (size_t cellIndex = 0; cellIndex < bestCells.size(); ++cellIndex)
                {
                    const double totalWeight = totalWeights[cellIndex];
                    if (totalWeight <= 0.0)
                    {
                        continue;
                    }
                    DetectedCell &cell = bestCells[cellIndex];
                    DetectedCell refinedCell = cell;
                    refinedCell.centerScaled.x =
                        static_cast<float>(sumsX[cellIndex] / totalWeight);
                    refinedCell.centerScaled.y =
                        static_cast<float>(sumsY[cellIndex] / totalWeight);
                    refinedCell.centerScaled.z =
                        static_cast<float>(sumsZ[cellIndex] / totalWeight);
                    refinedCell.zForCsv =
                        refinedCell.centerScaled.z / effectiveZScaling();

                    if (peakPairAuditEnabled)
                    {
                        const float centerShiftSq = squaredDistance(
                            cell.centerScaled, refinedCell.centerScaled);
                        if (centerShiftSq > 1.0e-6f)
                        {
                            ++lowRescueRefinePeakPairConsidered;
                            cv::Point3f originalPeakRaw{};
                            cv::Point3f refinedPeakRaw{};
                            float peakSeparation = 0.0f;
                            float peakBalance = 0.0f;
                            float valleyRatio = 1.0f;
                            float valleyDrop = 0.0f;
                            const bool preserve = shouldPreserveDistinctPeakPair(
                                peakPairContrast,
                                cell,
                                refinedCell,
                                &originalPeakRaw,
                                &refinedPeakRaw,
                                &peakSeparation,
                                &peakBalance,
                                &valleyRatio,
                                &valleyDrop);
                            const float centerShift = std::sqrt(centerShiftSq);
                            std::cout
                                << "[CellLumen LowRescue RefinePeakPair Evidence]"
                                << " owner_index=" << cellIndex
                                << " original_center=("
                                << cell.centerScaled.x << ","
                                << cell.centerScaled.y << ","
                                << cell.centerScaled.z << ")"
                                << " refined_center=("
                                << refinedCell.centerScaled.x << ","
                                << refinedCell.centerScaled.y << ","
                                << refinedCell.centerScaled.z << ")"
                                << " center_shift=" << centerShift
                                << " owned_candidates="
                                << ownedCandidateCounts[cellIndex]
                                << " owned_weight=" << totalWeight
                                << " original_voxels=" << cell.voxelCount
                                << " original_radii=(" << cell.majorRadius
                                << "," << cell.bRadius
                                << "," << cell.minorRadius << ")"
                                << " original_top10_minus_shell="
                                << cell.top10MinusShell
                                << " original_peak=(" << originalPeakRaw.x
                                << "," << originalPeakRaw.y
                                << "," << originalPeakRaw.z << ")"
                                << " refined_peak=(" << refinedPeakRaw.x
                                << "," << refinedPeakRaw.y
                                << "," << refinedPeakRaw.z << ")"
                                << " peak_separation=" << peakSeparation
                                << " peak_balance=" << peakBalance
                                << " valley_ratio=" << valleyRatio
                                << " valley_drop=" << valleyDrop
                                << " preserve=" << preserve
                                << std::endl;
                            if (preserve)
                            {
                                ++lowRescueRefinePeakPairAccepted;
                                const float score =
                                    peakBalance *
                                    std::max(0.0f, 1.0f - valleyRatio) *
                                    std::max(1.0f, peakSeparation);
                                lowRescueRefinePeakPairProposals.push_back({
                                    cellIndex,
                                    cell,
                                    originalPeakRaw,
                                    refinedPeakRaw,
                                    centerShift,
                                    peakSeparation,
                                    peakBalance,
                                    valleyRatio,
                                    valleyDrop,
                                    score
                                });
                            }
                        }
                    }

                    cell = std::move(refinedCell);
                    ++refinedCenters;
                }

                if (config.cellLumen
                        .seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled &&
                    !lowRescueRefinePeakPairProposals.empty())
                {
                    std::sort(
                        lowRescueRefinePeakPairProposals.begin(),
                        lowRescueRefinePeakPairProposals.end(),
                        [](const LowRescueRefinePeakPairProposal &left,
                           const LowRescueRefinePeakPairProposal &right) {
                            if (std::abs(left.score - right.score) > 1.0e-6f)
                            {
                                return left.score > right.score;
                            }
                            return left.centerShift > right.centerShift;
                        });
                    const int maxAdded = std::max(
                        0,
                        config.cellLumen
                            .seededWatershedLowRescueRefinePeakPairPreserveMaxAdded);
                    int nextPairId = 0;
                    for (const DetectedCell &existing : bestCells)
                    {
                        nextPairId = std::max(
                            nextPairId, existing.verifiedRescuePairId + 1);
                    }
                    for (const LowRescueRefinePeakPairProposal &proposal :
                         lowRescueRefinePeakPairProposals)
                    {
                        if (lowRescueRefinePeakPairAdded >= maxAdded)
                        {
                            break;
                        }
                        if (proposal.ownerIndex >= bestCells.size())
                        {
                            continue;
                        }

                        DetectedCell preservedOriginal = proposal.originalCell;
                        DetectedCell &refinedOwner = bestCells[proposal.ownerIndex];
                        preservedOriginal.verifiedRescuePairId = nextPairId;
                        refinedOwner.verifiedRescuePairId = nextPairId;
                        preservedOriginal.verifiedPeakAnchorValid = true;
                        refinedOwner.verifiedPeakAnchorValid = true;
                        const float zScale = effectiveZScaling();
                        preservedOriginal.verifiedPeakAnchorScaled = cv::Point3f(
                            proposal.originalPeakRaw.x,
                            proposal.originalPeakRaw.y,
                            proposal.originalPeakRaw.z * zScale);
                        refinedOwner.verifiedPeakAnchorScaled = cv::Point3f(
                            proposal.refinedPeakRaw.x,
                            proposal.refinedPeakRaw.y,
                            proposal.refinedPeakRaw.z * zScale);
                        bestCells.push_back(std::move(preservedOriginal));
                        ++nextPairId;
                        ++lowRescueRefinePeakPairAdded;
                        std::cout
                            << "[CellLumen LowRescue RefinePeakPair Added]"
                            << " index=" << lowRescueRefinePeakPairAdded
                            << " owner_index=" << proposal.ownerIndex
                            << " center_shift=" << proposal.centerShift
                            << " peak_separation=" << proposal.peakSeparation
                            << " peak_balance=" << proposal.peakBalance
                            << " valley_ratio=" << proposal.valleyRatio
                            << " valley_drop=" << proposal.valleyDrop
                            << std::endl;
                    }
                }

                if (peakPairAuditEnabled)
                {
                    std::cout
                        << "[CellLumen LowRescue RefinePeakPair]"
                        << " enabled=1"
                        << " apply="
                        << config.cellLumen
                               .seededWatershedLowRescueRefinePeakPairPreserveApplyEnabled
                        << " considered="
                        << lowRescueRefinePeakPairConsidered
                        << " accepted=" << lowRescueRefinePeakPairAccepted
                        << " added=" << lowRescueRefinePeakPairAdded
                        << " max_added="
                        << config.cellLumen
                               .seededWatershedLowRescueRefinePeakPairPreserveMaxAdded
                        << std::endl;
                }
            }
            else
            {
                for (DetectedCell &cell : bestCells)
                {
                    double totalWeight = 0.0;
                    double sx = 0.0;
                    double sy = 0.0;
                    double sz = 0.0;
                    int contributors = 0;
                    for (const DetectedCell &candidate : lowRescueCandidates)
                    {
                        if (squaredDistance(cell.centerScaled, candidate.centerScaled) > refineDistanceSq)
                        {
                            continue;
                        }
                        const double weight = static_cast<double>(
                            std::max(1, candidate.voxelCount));
                        totalWeight += weight;
                        sx += weight * static_cast<double>(candidate.centerScaled.x);
                        sy += weight * static_cast<double>(candidate.centerScaled.y);
                        sz += weight * static_cast<double>(candidate.centerScaled.z);
                        contributors++;
                    }

                    if (contributors > 0 && totalWeight > 0.0)
                    {
                        cell.centerScaled.x = static_cast<float>(sx / totalWeight);
                        cell.centerScaled.y = static_cast<float>(sy / totalWeight);
                        cell.centerScaled.z = static_cast<float>(sz / totalWeight);
                        cell.zForCsv = cell.centerScaled.z / effectiveZScaling();
                        refinedCenters++;
                    }
                }
            }
        }

        int clusteredLowRescueCandidates = 0;
        if (config.cellLumen.seededWatershedLowRescueClusterDistance > 0.0f &&
            !lowRescueCandidates.empty())
        {
            const float clusterDistance = config.cellLumen.seededWatershedLowRescueClusterDistance;
            const float clusterDistanceSq = clusterDistance * clusterDistance;
            const int minCandidateVoxels =
                std::max(1, config.cellLumen.seededWatershedLowRescueMinCandidateVoxels);
            const int softMinCandidateVoxels = std::max(1, minCandidateVoxels / 2);
            const float minSignal = config.cellLumen.seededWatershedLowRescueMinTop10MinusShell;
            const float softMinSignal = minSignal - 8.0f;

            std::vector<DetectedCell> eligible;
            eligible.reserve(lowRescueCandidates.size());
            for (const DetectedCell &candidate : lowRescueCandidates)
            {
                if (candidate.voxelCount < softMinCandidateVoxels)
                {
                    continue;
                }
                if (candidate.top10MinusShell < softMinSignal)
                {
                    continue;
                }
                eligible.push_back(candidate);
            }

            std::vector<char> visited(eligible.size(), 0);
            std::vector<DetectedCell> clustered;
            clustered.reserve(eligible.size());
            for (size_t start = 0; start < eligible.size(); ++start)
            {
                if (visited[start])
                {
                    continue;
                }

                std::vector<size_t> members;
                std::queue<size_t> queue;
                visited[start] = 1;
                queue.push(start);
                while (!queue.empty())
                {
                    const size_t index = queue.front();
                    queue.pop();
                    members.push_back(index);

                    for (size_t other = 0; other < eligible.size(); ++other)
                    {
                        if (visited[other])
                        {
                            continue;
                        }
                        if (squaredDistance(eligible[index].centerScaled,
                                            eligible[other].centerScaled) <= clusterDistanceSq)
                        {
                            visited[other] = 1;
                            queue.push(other);
                        }
                    }
                }

                DetectedCell merged = eligible[members.front()];
                double totalWeight = 0.0;
                double sx = 0.0;
                double sy = 0.0;
                double sz = 0.0;
                double meanSum = 0.0;
                double shellSum = 0.0;
                int shellVoxels = 0;
                int totalVoxels = 0;
                merged.component.x0 = std::numeric_limits<int>::max();
                merged.component.y0 = std::numeric_limits<int>::max();
                merged.component.z0 = std::numeric_limits<int>::max();
                merged.component.x1 = std::numeric_limits<int>::min();
                merged.component.y1 = std::numeric_limits<int>::min();
                merged.component.z1 = std::numeric_limits<int>::min();
                merged.majorRadius = 0.0f;
                merged.bRadius = 0.0f;
                merged.minorRadius = 0.0f;
                merged.top10Intensity = 0.0f;
                merged.top10MinusShell = std::numeric_limits<float>::lowest();

                for (size_t member : members)
                {
                    const DetectedCell &part = eligible[member];
                    const int weight = std::max(1, part.voxelCount);
                    totalWeight += static_cast<double>(weight);
                    sx += static_cast<double>(weight) * part.centerScaled.x;
                    sy += static_cast<double>(weight) * part.centerScaled.y;
                    sz += static_cast<double>(weight) * part.centerScaled.z;
                    meanSum += static_cast<double>(weight) * part.meanIntensity;
                    shellSum += static_cast<double>(std::max(0, part.shellVoxelCount)) *
                                part.shellMeanIntensity;
                    shellVoxels += std::max(0, part.shellVoxelCount);
                    totalVoxels += part.voxelCount;
                    merged.component.x0 = std::min(merged.component.x0, part.component.x0);
                    merged.component.y0 = std::min(merged.component.y0, part.component.y0);
                    merged.component.z0 = std::min(merged.component.z0, part.component.z0);
                    merged.component.x1 = std::max(merged.component.x1, part.component.x1);
                    merged.component.y1 = std::max(merged.component.y1, part.component.y1);
                    merged.component.z1 = std::max(merged.component.z1, part.component.z1);
                    merged.majorRadius = std::max(merged.majorRadius, part.majorRadius);
                    merged.bRadius = std::max(merged.bRadius, part.bRadius);
                    merged.minorRadius = std::max(merged.minorRadius, part.minorRadius);
                    merged.top10Intensity = std::max(merged.top10Intensity, part.top10Intensity);
                    merged.top10MinusShell = std::max(merged.top10MinusShell, part.top10MinusShell);
                }

                if (totalWeight <= 0.0)
                {
                    continue;
                }
                merged.centerScaled.x = static_cast<float>(sx / totalWeight);
                merged.centerScaled.y = static_cast<float>(sy / totalWeight);
                merged.centerScaled.z = static_cast<float>(sz / totalWeight);
                merged.zForCsv = merged.centerScaled.z / effectiveZScaling();
                merged.voxelCount = totalVoxels;
                merged.meanIntensity = static_cast<float>(meanSum / totalWeight);
                merged.shellVoxelCount = shellVoxels;
                if (shellVoxels > 0)
                {
                    merged.shellMeanIntensity =
                        static_cast<float>(shellSum / static_cast<double>(shellVoxels));
                }
                merged.meanMinusShell = merged.meanIntensity - merged.shellMeanIntensity;
                if (merged.top10MinusShell == std::numeric_limits<float>::lowest())
                {
                    merged.top10MinusShell = merged.top10Intensity - merged.shellMeanIntensity;
                }
                merged.component.vox = totalVoxels;
                merged.component.sumI = meanSum;
                merged.component.sumW = totalWeight;
                merged.component.sx = merged.centerScaled.x * totalWeight;
                merged.component.sy = merged.centerScaled.y * totalWeight;
                merged.component.sz = (merged.centerScaled.z / effectiveZScaling()) * totalWeight;

                clustered.push_back(merged);
            }

            clusteredLowRescueCandidates = static_cast<int>(clustered.size());
            lowRescueCandidates = std::move(clustered);
        }

        const auto minDistanceToBest = [&](const DetectedCell &candidate) {
            float bestDistanceSq = std::numeric_limits<float>::max();
            for (const DetectedCell &existing : bestCells)
            {
                bestDistanceSq = std::min(bestDistanceSq,
                                          squaredDistance(candidate.centerScaled,
                                                          existing.centerScaled));
            }
            return bestDistanceSq;
        };

        std::sort(lowRescueCandidates.begin(),
                  lowRescueCandidates.end(),
                  [&](const DetectedCell &lhs, const DetectedCell &rhs) {
                      if (config.cellLumen.seededWatershedLowRescueSortByDistance)
                      {
                          const float lhsDistanceSq = minDistanceToBest(lhs);
                          const float rhsDistanceSq = minDistanceToBest(rhs);
                          if (std::abs(lhsDistanceSq - rhsDistanceSq) > 1e-3f)
                          {
                              return lhsDistanceSq > rhsDistanceSq;
                          }
                      }
                      if (lhs.top10MinusShell != rhs.top10MinusShell)
                      {
                          return lhs.top10MinusShell > rhs.top10MinusShell;
                      }
                      return lhs.voxelCount > rhs.voxelCount;
                  });

        const float minDistance = std::max(1.0f, config.cellLumen.seededWatershedLowRescueMinDistance);
        const float minDistanceSq = minDistance * minDistance;
        const int maxAdded = std::max(0, config.cellLumen.seededWatershedLowRescueMaxAdded);
        int considered = 0;
        int added = 0;
        int rejectedNearExisting = 0;
        int rejectedSmall = 0;
        int rejectedWeak = 0;
        for (const DetectedCell &candidate : lowRescueCandidates)
        {
            if (added >= maxAdded)
            {
                break;
            }
            considered++;
            if (config.cellLumen.seededWatershedLowRescueMinCandidateVoxels > 0 &&
                candidate.voxelCount < config.cellLumen.seededWatershedLowRescueMinCandidateVoxels)
            {
                rejectedSmall++;
                continue;
            }
            if (candidate.top10MinusShell <
                config.cellLumen.seededWatershedLowRescueMinTop10MinusShell)
            {
                rejectedWeak++;
                continue;
            }

            bool nearExisting = false;
            for (const DetectedCell &existing : bestCells)
            {
                if (squaredDistance(candidate.centerScaled, existing.centerScaled) <= minDistanceSq)
                {
                    nearExisting = true;
                    break;
                }
            }
            if (nearExisting)
            {
                rejectedNearExisting++;
                continue;
            }

            bestCells.push_back(candidate);
            added++;
            std::cout << "[CellLumen SeededWatershed LowRescue Added]"
                      << " index=" << added
                      << " center=(" << candidate.centerScaled.x
                      << "," << candidate.centerScaled.y
                      << "," << candidate.centerScaled.z << ")"
                      << " voxels=" << candidate.voxelCount
                      << " top10_minus_shell=" << candidate.top10MinusShell
                      << std::endl;
        }

        int closePeakOverflowAdded = 0;
        int closePeakOverflowCandidateCount = 0;
        int closePeakOverflowRejectedDistance = 0;
        int closePeakOverflowRejectedEvidence = 0;
        int nextClosePeakPairId = 0;
        for (const DetectedCell &cell : bestCells)
        {
            nextClosePeakPairId = std::max(
                nextClosePeakPairId, cell.verifiedRescuePairId + 1);
        }
        if (config.cellLumen.seededWatershedLowRescueClosePeakOverflowEnabled &&
            !volume.empty())
        {
            const int overflowMaxAdded = std::max(
                0,
                config.cellLumen.seededWatershedLowRescueClosePeakOverflowMaxAdded);
            const float overflowMinDistance = std::max(
                0.0f,
                config.cellLumen.seededWatershedLowRescueClosePeakOverflowMinDistance);
            const float overflowMaxDistance = std::max(
                overflowMinDistance,
                config.cellLumen.seededWatershedLowRescueClosePeakOverflowMaxDistance);
            const float overflowMinDistanceSq =
                overflowMinDistance * overflowMinDistance;
            const float overflowMaxDistanceSq =
                overflowMaxDistance * overflowMaxDistance;
            const std::vector<cv::Mat> closePeakContrast =
                buildFinalMergeGuardContrastVolume(volume);

            struct ClosePeakOverflowCandidate
            {
                DetectedCell cell;
                cv::Point3f nearestPeakRaw{};
                cv::Point3f candidatePeakRaw{};
                float nearestDistanceSq = 0.0f;
                float peakSeparation = 0.0f;
                float peakBalance = 0.0f;
                float valleyRatio = 1.0f;
                float valleyDrop = 0.0f;
                bool shallow = false;
            };
            std::vector<ClosePeakOverflowCandidate> overflowCandidates;

            for (const DetectedCell &candidate : lowRescueCandidates)
            {
                if (config.cellLumen.seededWatershedLowRescueMinCandidateVoxels > 0 &&
                    candidate.voxelCount <
                        config.cellLumen.seededWatershedLowRescueMinCandidateVoxels)
                {
                    continue;
                }
                if (candidate.top10MinusShell <
                    config.cellLumen.seededWatershedLowRescueMinTop10MinusShell)
                {
                    continue;
                }

                size_t nearestIndex = 0;
                float nearestDistanceSq = std::numeric_limits<float>::max();
                for (size_t existingIndex = 0;
                     existingIndex < bestCells.size();
                     ++existingIndex)
                {
                    const float distanceSq = squaredDistance(
                        candidate.centerScaled,
                        bestCells[existingIndex].centerScaled);
                    if (distanceSq < nearestDistanceSq)
                    {
                        nearestDistanceSq = distanceSq;
                        nearestIndex = existingIndex;
                    }
                }
                if (nearestDistanceSq < overflowMinDistanceSq ||
                    nearestDistanceSq > overflowMaxDistanceSq)
                {
                    closePeakOverflowRejectedDistance++;
                    continue;
                }
                closePeakOverflowCandidateCount++;

                cv::Point3f leftPeakRaw{};
                cv::Point3f rightPeakRaw{};
                float peakSeparation = 0.0f;
                float peakBalance = 0.0f;
                float valleyRatio = 1.0f;
                float valleyDrop = 0.0f;
                const bool strictPeakEvidence = shouldPreserveDistinctPeakPair(
                    closePeakContrast,
                    bestCells[nearestIndex],
                    candidate,
                    &leftPeakRaw,
                    &rightPeakRaw,
                    &peakSeparation,
                    &peakBalance,
                    &valleyRatio,
                    &valleyDrop);
                const bool shallowPeakEvidence =
                    config.cellLumen
                        .seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled &&
                    peakSeparation >= std::max(
                        0.0f,
                        config.cellLumen.finalMergeDistinctPeakMinSeparation) &&
                    peakBalance >= clampf(
                        config.cellLumen.finalMergeDistinctPeakMinPeakBalance,
                        0.0f,
                        1.0f);
                const auto valleySheet = config.cellLumen
                        .seededWatershedLowRescueValleySheetAuditEnabled
                    ? sampleValleySheetMorphology(
                          volume,
                          bestCells[nearestIndex].centerScaled,
                          candidate.centerScaled,
                          effectiveZScaling(),
                          std::max(
                              1.0f,
                              config.cellLumen
                                  .seededWatershedLowRescueValleySheetCrossRadius),
                          config.cellLumen
                              .seededWatershedLowRescueValleySheetDarkRiseFraction,
                          std::max(
                              2,
                              config.cellLumen
                                  .seededWatershedLowRescueValleySheetGridHalfSize))
                    : std::optional<ValleySheetMorphology>{};
                // This log is available only when the overflow switch is
                // enabled. It records image evidence for every nearby
                // candidate so a future review can distinguish a missed
                // second peak from an ordinary duplicate basin.
                std::cout << "[CellLumen LowRescue ClosePeakOverflow Evidence]"
                          << " center=(" << candidate.centerScaled.x
                          << "," << candidate.centerScaled.y
                          << "," << candidate.centerScaled.z << ")"
                          << " nearest_center=("
                          << bestCells[nearestIndex].centerScaled.x
                          << "," << bestCells[nearestIndex].centerScaled.y
                          << "," << bestCells[nearestIndex].centerScaled.z << ")"
                          << " nearest_distance=" << std::sqrt(nearestDistanceSq)
                          << " top10_minus_shell=" << candidate.top10MinusShell
                          << " left_peak=(" << leftPeakRaw.x
                          << "," << leftPeakRaw.y
                          << "," << leftPeakRaw.z << ")"
                          << " right_peak=(" << rightPeakRaw.x
                          << "," << rightPeakRaw.y
                          << "," << rightPeakRaw.z << ")"
                          << " peak_separation=" << peakSeparation
                          << " peak_balance=" << peakBalance
                          << " valley_ratio=" << valleyRatio
                          << " valley_drop=" << valleyDrop
                          << " strict=" << strictPeakEvidence
                          << " shallow=" << shallowPeakEvidence
                          << " valley_sheet_valid=" << static_cast<bool>(valleySheet)
                          << " valley_sheet_major_span="
                          << (valleySheet ? valleySheet->majorSpan : -1.0f)
                          << " valley_sheet_minor_span="
                          << (valleySheet ? valleySheet->minorSpan : -1.0f)
                          << " valley_sheet_elongation="
                          << (valleySheet ? valleySheet->elongation : -1.0f)
                          << " valley_sheet_continuity="
                          << (valleySheet ? valleySheet->continuity : -1.0f)
                          << " valley_sheet_connected_samples="
                          << (valleySheet ? valleySheet->connectedSamples : 0)
                          << std::endl;
                if (!strictPeakEvidence && !shallowPeakEvidence)
                {
                    closePeakOverflowRejectedEvidence++;
                    continue;
                }
                if (valleyRatio > clampf(
                                      config.cellLumen
                                          .seededWatershedLowRescueClosePeakOverflowMaxValleyRatio,
                                      0.0f,
                                      1.0f) ||
                    valleyDrop < std::max(
                                     0.0f,
                                     config.cellLumen
                                         .seededWatershedLowRescueClosePeakOverflowMinValleyDrop))
                {
                    // Overflow candidates are optional additions. A Pavac
                    // profile can therefore demand a deeper image saddle than
                    // the ordinary guard without changing the established
                    // candidate path used by other data sets.
                    closePeakOverflowRejectedEvidence++;
                    continue;
                }

                overflowCandidates.push_back({candidate,
                                              leftPeakRaw,
                                              rightPeakRaw,
                                              nearestDistanceSq,
                                              peakSeparation,
                                              peakBalance,
                                              valleyRatio,
                                              valleyDrop,
                                              !strictPeakEvidence && shallowPeakEvidence});
            }

            // The ordinary list is distance-sorted, which is why close cells
            // fell behind the historical limit. Rank this tiny overflow by its
            // own local signal instead of inheriting that unrelated order.
            std::sort(overflowCandidates.begin(),
                      overflowCandidates.end(),
                      [](const ClosePeakOverflowCandidate &lhs,
                         const ClosePeakOverflowCandidate &rhs) {
                          if (std::abs(lhs.cell.top10MinusShell -
                                       rhs.cell.top10MinusShell) > 1.0e-3f)
                          {
                              return lhs.cell.top10MinusShell >
                                     rhs.cell.top10MinusShell;
                          }
                          if (std::abs(lhs.peakSeparation - rhs.peakSeparation) >
                              1.0e-3f)
                          {
                              return lhs.peakSeparation > rhs.peakSeparation;
                          }
                          return lhs.nearestDistanceSq > rhs.nearestDistanceSq;
                      });

            for (const ClosePeakOverflowCandidate &ranked : overflowCandidates)
            {
                if (closePeakOverflowAdded >= overflowMaxAdded)
                {
                    break;
                }
                bool nearAnotherAdded = false;
                for (const DetectedCell &existing : bestCells)
                {
                    if (squaredDistance(ranked.cell.centerScaled,
                                        existing.centerScaled) <
                        overflowMinDistanceSq)
                    {
                        nearAnotherAdded = true;
                        break;
                    }
                }
                if (nearAnotherAdded)
                {
                    continue;
                }

                // This candidate comes from the current image rather than a
                // manual annotation. Keeping its original component and signal
                // statistics lets the later fitted-ellipsoid cleanup reject it
                // if its body still proves to be a duplicate.
                DetectedCell protectedCandidate = ranked.cell;
                if (!ranked.shallow)
                {
                    size_t protectedNearestIndex = 0;
                    float protectedNearestDistanceSq =
                        std::numeric_limits<float>::max();
                    for (size_t existingIndex = 0;
                         existingIndex < bestCells.size();
                         ++existingIndex)
                    {
                        const float distanceSq = squaredDistance(
                            protectedCandidate.centerScaled,
                            bestCells[existingIndex].centerScaled);
                        if (distanceSq < protectedNearestDistanceSq)
                        {
                            protectedNearestDistanceSq = distanceSq;
                            protectedNearestIndex = existingIndex;
                        }
                    }
                    protectedCandidate.verifiedRescuePairId = nextClosePeakPairId;
                    bestCells[protectedNearestIndex].verifiedRescuePairId =
                        nextClosePeakPairId;
                    if (config.cellLumen
                            .seededWatershedLowRescueClosePeakAnchorEnabled)
                    {
                        const float zScale = effectiveZScaling();
                        bestCells[protectedNearestIndex]
                            .verifiedPeakAnchorValid = true;
                        bestCells[protectedNearestIndex]
                            .verifiedPeakAnchorScaled = cv::Point3f(
                                ranked.nearestPeakRaw.x,
                                ranked.nearestPeakRaw.y,
                                ranked.nearestPeakRaw.z * zScale);
                        protectedCandidate.verifiedPeakAnchorValid = true;
                        protectedCandidate.verifiedPeakAnchorScaled =
                            cv::Point3f(
                                ranked.candidatePeakRaw.x,
                                ranked.candidatePeakRaw.y,
                                ranked.candidatePeakRaw.z * zScale);
                    }
                    ++nextClosePeakPairId;
                }
                bestCells.push_back(protectedCandidate);
                closePeakOverflowAdded++;
                std::cout << "[CellLumen LowRescue ClosePeakOverflow Added]"
                          << " index=" << closePeakOverflowAdded
                          << " center=(" << ranked.cell.centerScaled.x
                          << "," << ranked.cell.centerScaled.y
                          << "," << ranked.cell.centerScaled.z << ")"
                          << " nearest_distance="
                          << std::sqrt(ranked.nearestDistanceSq)
                          << " top10_minus_shell="
                          << ranked.cell.top10MinusShell
                          << " peak_separation=" << ranked.peakSeparation
                          << " peak_balance=" << ranked.peakBalance
                          << " valley_ratio=" << ranked.valleyRatio
                          << " valley_drop=" << ranked.valleyDrop
                          << " shallow=" << ranked.shallow
                          << std::endl;
            }

            std::cout << "[CellLumen LowRescue ClosePeakOverflow]"
                      << " enabled=1"
                      << " candidates=" << closePeakOverflowCandidateCount
                      << " added=" << closePeakOverflowAdded
                      << " max_added=" << overflowMaxAdded
                      << " min_distance=" << overflowMinDistance
                      << " max_distance=" << overflowMaxDistance
                      << " shallow_peak="
                      << config.cellLumen
                             .seededWatershedLowRescueClosePeakOverflowShallowPeakEnabled
                      << " max_valley_ratio="
                      << config.cellLumen
                             .seededWatershedLowRescueClosePeakOverflowMaxValleyRatio
                      << " min_valley_drop="
                      << config.cellLumen
                             .seededWatershedLowRescueClosePeakOverflowMinValleyDrop
                      << " rejected_distance=" << closePeakOverflowRejectedDistance
                      << " rejected_evidence=" << closePeakOverflowRejectedEvidence
                      << std::endl;
        }

        std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }

        std::cout << "[CellLumen SeededWatershed LowRescue]"
                  << " candidates=" << rawLowRescueCandidateCount
                  << " clustered_candidates=" << clusteredLowRescueCandidates
                  << " considered=" << considered
                  << " added=" << added
                  << " max_added=" << maxAdded
                  << " min_distance=" << minDistance
                  << " cluster_distance=" << config.cellLumen.seededWatershedLowRescueClusterDistance
                  << " min_candidate_voxels=" << config.cellLumen.seededWatershedLowRescueMinCandidateVoxels
                  << " min_top10_minus_shell=" << config.cellLumen.seededWatershedLowRescueMinTop10MinusShell
                  << " refined_centers=" << refinedCenters
                  << " refine_exclusive_ownership="
                  << config.cellLumen
                         .seededWatershedLowRescueRefineExclusiveOwnershipEnabled
                  << " refine_owned_candidates=" << refineOwnedCandidates
                  << " refine_unowned_candidates=" << refineUnownedCandidates
                  << " refine_distance=" << config.cellLumen.seededWatershedLowRescueRefineDistance
                  << " rejected_near_existing=" << rejectedNearExisting
                  << " rejected_small=" << rejectedSmall
                  << " rejected_weak=" << rejectedWeak
                  << " final_cells=" << bestCells.size()
                  << std::endl;
    }

    if (config.cellLumen.finalDuplicateMergeDistance > 0.0f &&
        bestCells.size() >= 2)
    {
        const float mergeDistance = config.cellLumen.finalDuplicateMergeDistance;
        const bool distinctPeakGuardEnabled =
            config.cellLumen.finalMergeDistinctPeakGuardEnabled &&
            !volume.empty();
        const std::vector<cv::Mat> mergeGuardContrast =
            distinctPeakGuardEnabled
                ? buildFinalMergeGuardContrastVolume(volume)
                : std::vector<cv::Mat>{};
        std::vector<DetectedCell> merged;
        merged.reserve(bestCells.size());
        int mergedPairs = 0;
        int distinctPeakGuardedPairs = 0;
        for (DetectedCell cell : bestCells)
        {
            bool absorbed = false;
            for (DetectedCell &existing : merged)
            {
                if (squaredDistance(cell.centerScaled, existing.centerScaled) >
                    mergeDistance * mergeDistance)
                {
                    continue;
                }

                if (distinctPeakGuardEnabled &&
                    shouldPreserveDistinctPeakPair(
                        mergeGuardContrast, existing, cell))
                {
                    // Two dim real cells can lie inside the historical
                    // duplicate radius. Keep both when local contrast shows two
                    // separated lobes; default-off configs never enter here.
                    distinctPeakGuardedPairs++;
                    continue;
                }

                const float leftWeight = std::max(1.0f, static_cast<float>(existing.voxelCount));
                const float rightWeight = std::max(1.0f, static_cast<float>(cell.voxelCount));
                const float totalWeight = leftWeight + rightWeight;
                existing.centerScaled.x =
                    (existing.centerScaled.x * leftWeight + cell.centerScaled.x * rightWeight) / totalWeight;
                existing.centerScaled.y =
                    (existing.centerScaled.y * leftWeight + cell.centerScaled.y * rightWeight) / totalWeight;
                existing.centerScaled.z =
                    (existing.centerScaled.z * leftWeight + cell.centerScaled.z * rightWeight) / totalWeight;
                existing.zForCsv = existing.centerScaled.z / effectiveZScaling();
                existing.majorRadius = std::max(existing.majorRadius, cell.majorRadius);
                existing.bRadius = std::max(existing.bRadius, cell.bRadius);
                existing.minorRadius = std::max(existing.minorRadius, cell.minorRadius);
                existing.voxelCount += cell.voxelCount;
                existing.meanIntensity =
                    (existing.meanIntensity * leftWeight + cell.meanIntensity * rightWeight) / totalWeight;
                existing.component.x0 = std::min(existing.component.x0, cell.component.x0);
                existing.component.x1 = std::max(existing.component.x1, cell.component.x1);
                existing.component.y0 = std::min(existing.component.y0, cell.component.y0);
                existing.component.y1 = std::max(existing.component.y1, cell.component.y1);
                existing.component.z0 = std::min(existing.component.z0, cell.component.z0);
                existing.component.z1 = std::max(existing.component.z1, cell.component.z1);
                annotateSignalStats(volume, existing);
                absorbed = true;
                mergedPairs++;
                break;
            }

            if (!absorbed)
            {
                merged.push_back(cell);
            }
        }

        if (mergedPairs > 0)
        {
            bestCells = std::move(merged);
            std::sort(bestCells.begin(), bestCells.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
                if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
                {
                    return lhs.centerScaled.y < rhs.centerScaled.y;
                }
                return lhs.centerScaled.x < rhs.centerScaled.x;
            });
            for (size_t i = 0; i < bestCells.size(); ++i)
            {
                bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
                bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
            }
        }

        std::cout << "[CellLumen FinalDuplicateMerge]"
                  << " distance=" << mergeDistance
                  << " merged_pairs=" << mergedPairs
                  << " final_cells=" << bestCells.size();
        if (distinctPeakGuardEnabled)
        {
            std::cout << " distinct_peak_guard=1"
                      << " distinct_peak_guarded_pairs="
                      << distinctPeakGuardedPairs;
        }
        std::cout << std::endl;
    }

    float adaptiveBoundaryCenterDensityBlend = 0.0f;
    float adaptiveBoundaryCenterDensityPerMegapixel = -1.0f;
    if (adaptiveBoundaryDetected &&
        config.cellLumen
            .adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled &&
        !volume.empty() && !volume.front().empty())
    {
        const float imageMegapixels = std::max(
            1.0e-6f,
            static_cast<float>(volume.front().rows * volume.front().cols) /
                1000000.0f);
        adaptiveBoundaryCenterDensityPerMegapixel =
            static_cast<float>(bestCells.size()) / imageMegapixels;
        const float densityLow = config.cellLumen
            .adaptiveAcquisitionBoundaryCenterDensityLowPerMegapixel;
        const float densityHigh = std::max(
            densityLow + 1.0e-6f,
            config.cellLumen
                .adaptiveAcquisitionBoundaryCenterDensityHighPerMegapixel);
        const float linearDensityBlend = clampf(
            (adaptiveBoundaryCenterDensityPerMegapixel - densityLow) /
                (densityHigh - densityLow),
            0.0f,
            1.0f);
        adaptiveBoundaryCenterDensityBlend =
            linearDensityBlend * linearDensityBlend *
            (3.0f - 2.0f * linearDensityBlend);

        // Preserve the broad-tail route for unusually bright isolated fields,
        // while allowing a narrow-tail but spatially crowded field to expand.
        // The provisional count is normalized by image area and is not a GT or
        // expected count, so the same evidence transfers across canvas sizes.
        const float densityRadius =
            config.cellLumen.adaptiveAcquisitionBoundaryLocalRefineLowTailRadius +
            adaptiveBoundaryCenterDensityBlend *
                (config.cellLumen
                     .adaptiveAcquisitionBoundaryLocalRefineHighTailRadius -
                 config.cellLumen
                     .adaptiveAcquisitionBoundaryLocalRefineLowTailRadius);
        config.cellLumen.finalLocalRefineRadius = std::max(
            config.cellLumen.finalLocalRefineRadius,
            densityRadius);
        std::cout << "[CellLumen BoundaryCenterDensityRouting]"
                  << " provisional_cells=" << bestCells.size()
                  << " image_megapixels=" << imageMegapixels
                  << " centers_per_megapixel="
                  << adaptiveBoundaryCenterDensityPerMegapixel
                  << " blend=" << adaptiveBoundaryCenterDensityBlend
                  << " local_refine_radius="
                  << config.cellLumen.finalLocalRefineRadius
                  << std::endl;
    }

    std::vector<DetectedCell> deferredAdaptivePeakSplitCandidates;
    if (config.cellLumen.finalLocalRefineEnabled &&
        !bestCells.empty() &&
        !volume.empty())
    {
        const float radius = std::max(1.0f, config.cellLumen.finalLocalRefineRadius);
        const float radiusSq = radius * radius;
        const float quantile = clampf(config.cellLumen.finalLocalRefineQuantile, 0.0f, 0.99f);
        const float centerBlend = clampf(config.cellLumen.finalLocalRefineBlend, 0.0f, 1.0f);
        const float zBlend = config.cellLumen.finalLocalRefineZBlend >= 0.0f
            ? clampf(config.cellLumen.finalLocalRefineZBlend, 0.0f, 1.0f)
            : centerBlend;
        const float zScale = effectiveZScaling();
        const int Z = static_cast<int>(volume.size());
        const int Y = volume[0].rows;
        const int X = volume[0].cols;
        int refinedCenters = 0;

        for (DetectedCell &cell : bestCells)
        {
            const int minX = std::max(0, static_cast<int>(std::floor(cell.centerScaled.x - radius)));
            const int maxX = std::min(X - 1, static_cast<int>(std::ceil(cell.centerScaled.x + radius)));
            const int minY = std::max(0, static_cast<int>(std::floor(cell.centerScaled.y - radius)));
            const int maxY = std::min(Y - 1, static_cast<int>(std::ceil(cell.centerScaled.y + radius)));
            const int zRadius = std::max(1, static_cast<int>(std::ceil(radius / zScale)) + 2);
            const int centerZRaw = static_cast<int>(std::lround(cell.centerScaled.z / zScale));
            const int minZ = std::max(0, centerZRaw - zRadius);
            const int maxZ = std::min(Z - 1, centerZRaw + zRadius);

            std::vector<float> localValues;
            localValues.reserve(static_cast<size_t>(
                std::max(1, maxZ - minZ + 1) *
                std::max(1, maxY - minY + 1) *
                std::max(1, maxX - minX + 1)));
            for (int z = minZ; z <= maxZ; ++z)
            {
                const float dz = static_cast<float>(z) * zScale - cell.centerScaled.z;
                const cv::Mat &slice = volume[static_cast<size_t>(z)];
                for (int y = minY; y <= maxY; ++y)
                {
                    const float dy = static_cast<float>(y) - cell.centerScaled.y;
                    const float *row = slice.ptr<float>(y);
                    for (int x = minX; x <= maxX; ++x)
                    {
                        const float dx = static_cast<float>(x) - cell.centerScaled.x;
                        if (dx * dx + dy * dy + dz * dz <= radiusSq &&
                            std::isfinite(row[x]))
                        {
                            localValues.push_back(row[x]);
                        }
                    }
                }
            }

            if (localValues.size() < 20)
            {
                continue;
            }

            const float threshold = percentileFromValues(localValues, quantile);
            double totalWeight = 0.0;
            double sx = 0.0;
            double sy = 0.0;
            double sz = 0.0;
            int usedVoxels = 0;
            for (int z = minZ; z <= maxZ; ++z)
            {
                const float zScaled = static_cast<float>(z) * zScale;
                const float dz = zScaled - cell.centerScaled.z;
                const cv::Mat &slice = volume[static_cast<size_t>(z)];
                for (int y = minY; y <= maxY; ++y)
                {
                    const float dy = static_cast<float>(y) - cell.centerScaled.y;
                    const float *row = slice.ptr<float>(y);
                    for (int x = minX; x <= maxX; ++x)
                    {
                        const float dx = static_cast<float>(x) - cell.centerScaled.x;
                        const float value = row[x];
                        if (dx * dx + dy * dy + dz * dz > radiusSq ||
                            !std::isfinite(value) ||
                            value < threshold)
                        {
                            continue;
                        }

                        const double weight = static_cast<double>(
                            std::max(0.0f, value - threshold) + 1e-3f);
                        totalWeight += weight;
                        sx += weight * static_cast<double>(x);
                        sy += weight * static_cast<double>(y);
                        sz += weight * static_cast<double>(zScaled);
                        usedVoxels++;
                    }
                }
            }

            if (usedVoxels < 20 || totalWeight <= 0.0)
            {
                continue;
            }

            const cv::Point3f refinedCenter(static_cast<float>(sx / totalWeight),
                                             static_cast<float>(sy / totalWeight),
                                             static_cast<float>(sz / totalWeight));
            cell.centerScaled.x += centerBlend * (refinedCenter.x - cell.centerScaled.x);
            cell.centerScaled.y += centerBlend * (refinedCenter.y - cell.centerScaled.y);
            cell.centerScaled.z += zBlend * (refinedCenter.z - cell.centerScaled.z);
            cell.zForCsv = cell.centerScaled.z / effectiveZScaling();
            annotateSignalStats(volume, cell);
            refinedCenters++;
        }

        int localPeakSnappedCenters = 0;
        if (adaptiveBoundaryDetected &&
            config.cellLumen.adaptiveAcquisitionBoundaryLocalPeakSnapEnabled)
        {
            const float snapRadiusXY = std::max(
                1.0f,
                config.cellLumen.adaptiveAcquisitionBoundaryLocalPeakSnapRadiusXY);
            const float snapHalfWindowScaled = std::max(
                zScale,
                config.cellLumen.adaptiveAcquisitionBoundaryLocalPeakSnapHalfWindowScaled);
            const float centroidRadiusXY = std::max(
                1.0f,
                config.cellLumen.adaptiveAcquisitionBoundaryLocalPeakSnapCentroidRadiusXY);
            const float centroidHalfWindowScaled = std::max(
                zScale,
                config.cellLumen.adaptiveAcquisitionBoundaryLocalPeakSnapCentroidHalfWindowScaled);
            const float minMove = std::max(
                0.0f,
                config.cellLumen.adaptiveAcquisitionBoundaryLocalPeakSnapMinMoveScaled);
            const float maxMove = std::max(
                minMove,
                config.cellLumen.adaptiveAcquisitionBoundaryLocalPeakSnapMaxMoveScaled);
            const int snapZRadius = std::max(
                1,
                static_cast<int>(std::ceil(snapHalfWindowScaled / zScale)));
            const int centroidZRadius = std::max(
                1,
                static_cast<int>(std::ceil(centroidHalfWindowScaled / zScale)));
            const float snapRadiusXYSq = snapRadiusXY * snapRadiusXY;
            const float centroidRadiusXYSq = centroidRadiusXY * centroidRadiusXY;

            for (DetectedCell &cell : bestCells)
            {
                const int centerZRaw = std::clamp(
                    static_cast<int>(std::lround(cell.centerScaled.z / zScale)),
                    0,
                    Z - 1);
                const int minX = std::max(
                    0,
                    static_cast<int>(std::floor(cell.centerScaled.x - snapRadiusXY)));
                const int maxX = std::min(
                    X - 1,
                    static_cast<int>(std::ceil(cell.centerScaled.x + snapRadiusXY)));
                const int minY = std::max(
                    0,
                    static_cast<int>(std::floor(cell.centerScaled.y - snapRadiusXY)));
                const int maxY = std::min(
                    Y - 1,
                    static_cast<int>(std::ceil(cell.centerScaled.y + snapRadiusXY)));
                const int minZ = std::max(0, centerZRaw - snapZRadius);
                const int maxZ = std::min(Z - 1, centerZRaw + snapZRadius);

                float peakValue = -std::numeric_limits<float>::infinity();
                int peakX = -1;
                int peakY = -1;
                int peakZ = -1;
                for (int z = minZ; z <= maxZ; ++z)
                {
                    const cv::Mat &slice = volume[static_cast<size_t>(z)];
                    for (int y = minY; y <= maxY; ++y)
                    {
                        const float dy = static_cast<float>(y) - cell.centerScaled.y;
                        const float *row = slice.ptr<float>(y);
                        for (int x = minX; x <= maxX; ++x)
                        {
                            const float dx = static_cast<float>(x) - cell.centerScaled.x;
                            if (dx * dx + dy * dy > snapRadiusXYSq ||
                                !std::isfinite(row[x]) ||
                                row[x] <= peakValue)
                            {
                                continue;
                            }
                            peakValue = row[x];
                            peakX = x;
                            peakY = y;
                            peakZ = z;
                        }
                    }
                }
                if (peakX < 0)
                {
                    continue;
                }

                const cv::Point3f peakCenter(
                    static_cast<float>(peakX),
                    static_cast<float>(peakY),
                    static_cast<float>(peakZ) * zScale);
                const float peakMove = std::sqrt(
                    squaredDistance(peakCenter, cell.centerScaled));
                if (peakMove < minMove || peakMove > maxMove)
                {
                    continue;
                }

                std::vector<float> peakNeighborhood;
                const int peakMinX = std::max(
                    0,
                    static_cast<int>(std::floor(static_cast<float>(peakX) - centroidRadiusXY)));
                const int peakMaxX = std::min(
                    X - 1,
                    static_cast<int>(std::ceil(static_cast<float>(peakX) + centroidRadiusXY)));
                const int peakMinY = std::max(
                    0,
                    static_cast<int>(std::floor(static_cast<float>(peakY) - centroidRadiusXY)));
                const int peakMaxY = std::min(
                    Y - 1,
                    static_cast<int>(std::ceil(static_cast<float>(peakY) + centroidRadiusXY)));
                const int peakMinZ = std::max(0, peakZ - centroidZRadius);
                const int peakMaxZ = std::min(Z - 1, peakZ + centroidZRadius);
                for (int z = peakMinZ; z <= peakMaxZ; ++z)
                {
                    const cv::Mat &slice = volume[static_cast<size_t>(z)];
                    for (int y = peakMinY; y <= peakMaxY; ++y)
                    {
                        const float dy = static_cast<float>(y - peakY);
                        const float *row = slice.ptr<float>(y);
                        for (int x = peakMinX; x <= peakMaxX; ++x)
                        {
                            const float dx = static_cast<float>(x - peakX);
                            if (dx * dx + dy * dy <= centroidRadiusXYSq &&
                                std::isfinite(row[x]))
                            {
                                peakNeighborhood.push_back(row[x]);
                            }
                        }
                    }
                }
                if (peakNeighborhood.size() < 20)
                {
                    continue;
                }
                const float peakCutoff = percentileFromValues(
                    peakNeighborhood,
                    std::max(quantile, 0.80f));
                double weightSum = 0.0;
                double sx = 0.0;
                double sy = 0.0;
                double sz = 0.0;
                for (int z = peakMinZ; z <= peakMaxZ; ++z)
                {
                    const cv::Mat &slice = volume[static_cast<size_t>(z)];
                    for (int y = peakMinY; y <= peakMaxY; ++y)
                    {
                        const float dy = static_cast<float>(y - peakY);
                        const float *row = slice.ptr<float>(y);
                        for (int x = peakMinX; x <= peakMaxX; ++x)
                        {
                            const float dx = static_cast<float>(x - peakX);
                            const float value = row[x];
                            if (dx * dx + dy * dy > centroidRadiusXYSq ||
                                !std::isfinite(value) ||
                                value < peakCutoff)
                            {
                                continue;
                            }
                            const double weight = std::max(
                                1.0e-3,
                                static_cast<double>(value - peakCutoff));
                            weightSum += weight;
                            sx += weight * static_cast<double>(x);
                            sy += weight * static_cast<double>(y);
                            sz += weight * static_cast<double>(z) * zScale;
                        }
                    }
                }
                if (weightSum <= 0.0)
                {
                    continue;
                }
                cell.centerScaled = cv::Point3f(
                    static_cast<float>(sx / weightSum),
                    static_cast<float>(sy / weightSum),
                    static_cast<float>(sz / weightSum));
                cell.zForCsv = cell.centerScaled.z / zScale;
                annotateSignalStats(volume, cell);
                localPeakSnappedCenters++;
            }
        }

        int postRefineMergedPairs = 0;
        int postRefineDistinctPeakGuardedPairs = 0;
        if (config.cellLumen.finalPostRefineDuplicateMergeDistance > 0.0f &&
            bestCells.size() >= 2)
        {
            const float mergeDistance = config.cellLumen.finalPostRefineDuplicateMergeDistance;
            const float mergeDistanceSq = mergeDistance * mergeDistance;
            const bool distinctPeakGuardEnabled =
                config.cellLumen.finalMergeDistinctPeakGuardEnabled &&
                !volume.empty();
            const std::vector<cv::Mat> mergeGuardContrast =
                distinctPeakGuardEnabled
                    ? buildFinalMergeGuardContrastVolume(volume)
                    : std::vector<cv::Mat>{};
            std::vector<DetectedCell> merged;
            merged.reserve(bestCells.size());
            for (DetectedCell cell : bestCells)
            {
                bool absorbed = false;
                for (DetectedCell &existing : merged)
                {
                    if (squaredDistance(cell.centerScaled, existing.centerScaled) > mergeDistanceSq)
                    {
                        continue;
                    }

                    if (distinctPeakGuardEnabled &&
                        shouldPreserveDistinctPeakPair(
                            mergeGuardContrast, existing, cell))
                    {
                        // Local refinement can move two real dim centers closer
                        // together. Recheck the image before the second merge
                        // instead of trusting distance alone.
                        postRefineDistinctPeakGuardedPairs++;
                        continue;
                    }

                    const float leftWeight = std::max(1.0f, static_cast<float>(existing.voxelCount));
                    const float rightWeight = std::max(1.0f, static_cast<float>(cell.voxelCount));
                    const float totalWeight = leftWeight + rightWeight;
                    existing.centerScaled.x =
                        (existing.centerScaled.x * leftWeight + cell.centerScaled.x * rightWeight) / totalWeight;
                    existing.centerScaled.y =
                        (existing.centerScaled.y * leftWeight + cell.centerScaled.y * rightWeight) / totalWeight;
                    existing.centerScaled.z =
                        (existing.centerScaled.z * leftWeight + cell.centerScaled.z * rightWeight) / totalWeight;
                    existing.zForCsv = existing.centerScaled.z / effectiveZScaling();
                    existing.majorRadius = std::max(existing.majorRadius, cell.majorRadius);
                    existing.bRadius = std::max(existing.bRadius, cell.bRadius);
                    existing.minorRadius = std::max(existing.minorRadius, cell.minorRadius);
                    existing.voxelCount += cell.voxelCount;
                    existing.meanIntensity =
                        (existing.meanIntensity * leftWeight + cell.meanIntensity * rightWeight) / totalWeight;
                    annotateSignalStats(volume, existing);
                    absorbed = true;
                    postRefineMergedPairs++;
                    break;
                }

                if (!absorbed)
                {
                    merged.push_back(cell);
                }
            }
            bestCells = std::move(merged);
        }

        std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }

        std::cout << "[CellLumen FinalLocalRefine]"
                  << " enabled=1"
                  << " radius=" << radius
                  << " quantile=" << quantile
                  << " blend=" << centerBlend
                  << " z_blend=" << zBlend
                  << " refined_centers=" << refinedCenters
                  << " local_peak_snapped=" << localPeakSnappedCenters
                  << " post_refine_merged_pairs=" << postRefineMergedPairs
                  << " final_cells=" << bestCells.size();
        if (config.cellLumen.finalMergeDistinctPeakGuardEnabled &&
            !volume.empty())
        {
            std::cout << " distinct_peak_guard=1"
                      << " post_refine_distinct_peak_guarded_pairs="
                      << postRefineDistinctPeakGuardedPairs;
        }
        std::cout << std::endl;
    }

    if (adaptiveBoundaryDetected &&
        config.cellLumen.adaptiveAcquisitionBoundaryFinalZPeakSplitEnabled &&
        !bestCells.empty())
    {
        // Audit against the pre-filter centers, but defer every addition until
        // all legacy merge and deletion stages are complete. This prevents an
        // extra recall candidate from changing a validated neighbor decision.
        const bool previousEnabled = config.cellLumen.finalZPeakSplitEnabled;
        config.cellLumen.finalZPeakSplitEnabled = true;
        const std::vector<DetectedCell> audited =
            splitCellsByLocalZPeaks(volume, bestCells, frameStem);
        config.cellLumen.finalZPeakSplitEnabled = previousEnabled;
        for (const DetectedCell &candidate : audited)
        {
            bool originalCenter = false;
            for (const DetectedCell &existing : bestCells)
            {
                if (squaredDistance(candidate.centerScaled, existing.centerScaled) <=
                    1.0e-4f)
                {
                    originalCenter = true;
                    break;
                }
            }
            if (!originalCenter)
            {
                deferredAdaptivePeakSplitCandidates.push_back(candidate);
            }
        }
        std::cout << "[CellLumen DeferredAdaptivePeakSplit]"
                  << " audited=" << audited.size()
                  << " base=" << bestCells.size()
                  << " deferred="
                  << deferredAdaptivePeakSplitCandidates.size()
                  << std::endl;
    }

    if (config.cellLumen.finalZColumnRefineBeforeCollapseEnabled)
    {
        refineCentersByZColumn(volume, bestCells);
    }

    reanchorCentersByDistinctPeaks(volume, bestCells);

    const size_t beforeZPeakSplit = bestCells.size();
    if (config.cellLumen.finalZPeakSplitBeforeCollapseEnabled)
    {
        bestCells = splitCellsByLocalZPeaks(volume, bestCells, frameStem);
    }
    if (bestCells.size() != beforeZPeakSplit)
    {
        std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
    }

    bestCells = filterLowDensityArtifacts(bestCells, frameStem);

    if (config.cellLumen.finalSparseIsolatedFloorFilterEnabled &&
        bestCells.size() >= 2)
    {
        const int cellCount = static_cast<int>(bestCells.size());
        const bool sparseCountMode =
            config.cellLumen.finalSparseIsolatedFloorFilterMaxCells <= 0 ||
            cellCount <= config.cellLumen.finalSparseIsolatedFloorFilterMaxCells;
        const bool weakSignalMode =
            config.cellLumen.finalSparseIsolatedFloorWeakSignalMaxCells > 0 &&
            (config.cellLumen.finalSparseIsolatedFloorWeakSignalMinCells <= 0 ||
             cellCount >= config.cellLumen.finalSparseIsolatedFloorWeakSignalMinCells) &&
            cellCount <= config.cellLumen.finalSparseIsolatedFloorWeakSignalMaxCells &&
            config.cellLumen.finalSparseIsolatedFloorMaxTop10MinusShell >= 0.0f;
        const float maxMajor = config.cellLumen.finalSparseIsolatedFloorMaxMajorRadius;
        const float maxMinor = config.cellLumen.finalSparseIsolatedFloorMaxMinorRadius;
        const float minNearest = std::max(0.0f, config.cellLumen.finalSparseIsolatedFloorMinNearestDistance);
        std::vector<DetectedCell> filtered;
        filtered.reserve(bestCells.size());
        int rejected = 0;
        int rejectedBySparseCount = 0;
        int rejectedByWeakSignal = 0;
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            const DetectedCell &cell = bestCells[i];
            const bool floorSized =
                cell.majorRadius <= maxMajor &&
                cell.minorRadius <= maxMinor;
            float nearestDistance = std::numeric_limits<float>::max();
            for (size_t j = 0; j < bestCells.size(); ++j)
            {
                if (i == j)
                {
                    continue;
                }
                nearestDistance = std::min(
                    nearestDistance,
                    std::sqrt(squaredDistance(cell.centerScaled, bestCells[j].centerScaled)));
            }

            const bool weakFloorSignal =
                weakSignalMode &&
                cell.top10MinusShell <= config.cellLumen.finalSparseIsolatedFloorMaxTop10MinusShell;
            const bool rejectAsSparseFloor =
                floorSized &&
                nearestDistance >= minNearest &&
                (sparseCountMode || weakFloorSignal);
            if (rejectAsSparseFloor)
            {
                rejected++;
                if (sparseCountMode)
                {
                    rejectedBySparseCount++;
                }
                else
                {
                    rejectedByWeakSignal++;
                }
                continue;
            }
            filtered.push_back(cell);
        }
        if (rejected > 0)
        {
            bestCells = std::move(filtered);
            std::sort(bestCells.begin(), bestCells.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
                if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
                {
                    return lhs.centerScaled.y < rhs.centerScaled.y;
                }
                return lhs.centerScaled.x < rhs.centerScaled.x;
            });
            for (size_t i = 0; i < bestCells.size(); ++i)
            {
                bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
                bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
            }
        }
        std::cout << "[CellLumen SparseIsolatedFloorFilter]"
                  << " enabled=1"
                  << " before=" << (bestCells.size() + static_cast<size_t>(rejected))
                  << " after=" << bestCells.size()
                  << " rejected=" << rejected
                  << " max_cells=" << config.cellLumen.finalSparseIsolatedFloorFilterMaxCells
                  << " weak_signal_min_cells=" << config.cellLumen.finalSparseIsolatedFloorWeakSignalMinCells
                  << " weak_signal_max_cells=" << config.cellLumen.finalSparseIsolatedFloorWeakSignalMaxCells
                  << " max_top10_minus_shell=" << config.cellLumen.finalSparseIsolatedFloorMaxTop10MinusShell
                  << " rejected_sparse_count=" << rejectedBySparseCount
                  << " rejected_weak_signal=" << rejectedByWeakSignal
                  << " max_major=" << maxMajor
                  << " max_minor=" << maxMinor
                  << " min_nearest_distance=" << minNearest
                  << std::endl;
    }
    const size_t beforeWeakSatelliteFilter = bestCells.size();
    bestCells = filterWeakSatelliteCells(volume, bestCells);
    if (bestCells.size() != beforeWeakSatelliteFilter)
    {
        std::sort(bestCells.begin(), bestCells.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
    }

    const size_t beforeBrightPairMidpointRescue = bestCells.size();
    bestCells = rescueBrightPairMidpoints(volume, bestCells, frameStem);
    if (bestCells.size() != beforeBrightPairMidpointRescue)
    {
        std::sort(bestCells.begin(), bestCells.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
    }

    const size_t beforeClusterCentroidRecallRescue = bestCells.size();
    bestCells = addClusterCentroidRecallCandidates(volume, bestCells, frameStem);
    if (bestCells.size() != beforeClusterCentroidRecallRescue)
    {
        std::sort(bestCells.begin(), bestCells.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
    }

    const size_t beforeClusterCentroidCollapse = bestCells.size();
    bestCells = collapseClusteredCandidates(volume, bestCells, frameStem);
    if (bestCells.size() != beforeClusterCentroidCollapse)
    {
        std::sort(bestCells.begin(), bestCells.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
    }

    if (config.cellLumen.finalPostCollapseZColumnRefineEnabled)
    {
        // Collapse can average several early bright fragments back toward a
        // biased z slice. This optional second pass corrects the final collapsed
        // centers without adding candidates or changing lineage evidence.
        refineCentersByZColumn(volume, bestCells);
    }

    if (config.cellLumen.finalPostCollapseZPeakSplitEnabled)
    {
        // A few sparse early frames contain two real centers that are close in
        // x/y but separated along z. Running a small add-only z split after
        // collapse keeps the low-extra collapse path while giving the reviewer
        // and Cell Universe one extra local candidate for the second center.
        const size_t beforePostCollapseZPeakSplit = bestCells.size();
        bestCells = splitCellsByLocalZPeaks(volume, bestCells, frameStem);
        if (bestCells.size() != beforePostCollapseZPeakSplit)
        {
            std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
            for (size_t i = 0; i < bestCells.size(); ++i)
            {
                bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
                bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
            }
        }
    }

    if (adaptiveBoundaryDetected &&
        config.cellLumen
            .adaptiveAcquisitionBoundaryCenterDensityRoutingEnabled)
    {
        const float sparseValley = config.cellLumen
            .adaptiveAcquisitionBoundarySparseZProfileMinValleyProminence;
        const float denseValley = config.cellLumen
            .adaptiveAcquisitionBoundaryDenseZProfileMinValleyProminence;
        config.cellLumen.finalZProfileRescuePeakPairMinValleyProminence =
            sparseValley + adaptiveBoundaryCenterDensityBlend *
                               (denseValley - sparseValley);
        std::cout << "[CellLumen BoundaryZValleyDensityRouting]"
                  << " centers_per_megapixel="
                  << adaptiveBoundaryCenterDensityPerMegapixel
                  << " blend=" << adaptiveBoundaryCenterDensityBlend
                  << " min_valley_prominence="
                  << config.cellLumen
                         .finalZProfileRescuePeakPairMinValleyProminence
                  << std::endl;
    }

    const size_t beforeZProfileRescue = bestCells.size();
    bestCells = addZProfileRescueCandidates(volume, bestCells, frameStem);
    if (bestCells.size() != beforeZProfileRescue)
    {
        std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
    }

    // Run the same artifact filter again after cluster recall/collapse because
    // those final stages can leave a low-density floating candidate in the
    // output even if the pre-collapse candidate list was already cleaned.
    bestCells = filterLowDensityArtifacts(bestCells, frameStem);

    const size_t beforeDominatedDuplicateFilter = bestCells.size();
    bestCells = filterDominatedDuplicateCandidates(volume, bestCells, frameStem);
    if (bestCells.size() != beforeDominatedDuplicateFilter)
    {
        std::sort(bestCells.begin(), bestCells.end(), [](const DetectedCell &lhs, const DetectedCell &rhs) {
            if (std::abs(lhs.centerScaled.y - rhs.centerScaled.y) > 1e-3f)
            {
                return lhs.centerScaled.y < rhs.centerScaled.y;
            }
            return lhs.centerScaled.x < rhs.centerScaled.x;
        });
        for (size_t i = 0; i < bestCells.size(); ++i)
        {
            bestCells[i].name = makeCellName(frameStem, static_cast<int>(i + 1));
            bestCells[i].zForCsv = bestCells[i].centerScaled.z / effectiveZScaling();
        }
    }

    bestCells = filterFinalOutputCenterRange(bestCells, frameStem);
    bestCells = mergeFinalAxialDuplicateCandidates(volume, bestCells, frameStem);
    if (finePeakRescueAuditRequested &&
        !volume.empty() && !volume.front().empty())
    {
        // Broad Cell Lumen scales deliberately suppress chromosome texture,
        // but that also removes genuinely thin dim cells. This default-off
        // audit builds an independent fine DoG and reports only image-derived
        // maxima that are not already represented by a final center. The
        // diagnostic branch cannot add, remove, or move a cell.
        const int Z = static_cast<int>(volume.size());
        const int Y = volume.front().rows;
        const int X = volume.front().cols;
        const double signalSigma = std::max(
            0.0f, config.cellLumen.finalFinePeakRescueSignalSigma);
        const double backgroundSigma = std::max(
            signalSigma + 0.5,
            static_cast<double>(std::max(
                1.0f, config.cellLumen.finalFinePeakRescueBackgroundSigma)));
        std::vector<cv::Mat> fineContrast;
        fineContrast.reserve(volume.size());
        std::vector<float> positiveValues;
        for (const cv::Mat &slice : volume)
        {
            cv::Mat signal;
            if (signalSigma > 0.0)
            {
                cv::GaussianBlur(slice, signal, cv::Size(0, 0),
                                 signalSigma, signalSigma,
                                 cv::BORDER_REPLICATE);
            }
            else
            {
                signal = slice.clone();
            }
            cv::Mat background;
            cv::GaussianBlur(slice, background, cv::Size(0, 0),
                             backgroundSigma, backgroundSigma,
                             cv::BORDER_REPLICATE);
            cv::Mat contrast = signal - background;
            cv::max(contrast, 0.0f, contrast);
            for (int y = 0; y < contrast.rows; ++y)
            {
                const float *row = contrast.ptr<float>(y);
                for (int x = 0; x < contrast.cols; ++x)
                {
                    if (std::isfinite(row[x]) && row[x] > 0.0f)
                    {
                        positiveValues.push_back(row[x]);
                    }
                }
            }
            fineContrast.push_back(std::move(contrast));
        }

        const float percentileFraction = clampf(
            config.cellLumen.finalFinePeakRescuePeakPercentile / 100.0f,
            0.0f, 1.0f);
        const float peakThreshold = percentileFromValues(
            std::move(positiveValues), percentileFraction);
        struct FinePeakAuditCandidate
        {
            int x = 0;
            int y = 0;
            int z = 0;
            float contrast = 0.0f;
            float rawValue = 0.0f;
            float nearestDistance = std::numeric_limits<float>::max();
        };
        std::vector<FinePeakAuditCandidate> peaks;
        for (int z = 0; z < Z; ++z)
        {
            for (int y = 1; y + 1 < Y; ++y)
            {
                const float *row = fineContrast[static_cast<size_t>(z)].ptr<float>(y);
                for (int x = 1; x + 1 < X; ++x)
                {
                    const float value = row[x];
                    if (!std::isfinite(value) || value + 1.0e-6f < peakThreshold)
                    {
                        continue;
                    }
                    bool strictMaximum = true;
                    for (int dz = -1; dz <= 1 && strictMaximum; ++dz)
                    {
                        const int nz = z + dz;
                        if (nz < 0 || nz >= Z)
                        {
                            continue;
                        }
                        for (int dy = -1; dy <= 1 && strictMaximum; ++dy)
                        {
                            const float *neighborRow =
                                fineContrast[static_cast<size_t>(nz)].ptr<float>(y + dy);
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                if (dx == 0 && dy == 0 && dz == 0)
                                {
                                    continue;
                                }
                                const float neighbor = neighborRow[x + dx];
                                if (neighbor > value + 1.0e-6f ||
                                    (std::abs(neighbor - value) <= 1.0e-6f &&
                                     std::tuple<int, int, int>(nz, y + dy, x + dx) <
                                         std::tuple<int, int, int>(z, y, x)))
                                {
                                    strictMaximum = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (!strictMaximum)
                    {
                        continue;
                    }
                    FinePeakAuditCandidate peak;
                    peak.x = x;
                    peak.y = y;
                    peak.z = z;
                    peak.contrast = value;
                    peak.rawValue = volume[static_cast<size_t>(z)].at<float>(y, x);
                    const cv::Point3f pointPhysical(
                        static_cast<float>(x), static_cast<float>(y),
                        static_cast<float>(z) * effectiveZScaling());
                    for (const DetectedCell &cell : bestCells)
                    {
                        peak.nearestDistance = std::min(
                            peak.nearestDistance,
                            std::sqrt(squaredDistance(pointPhysical, cell.centerScaled)));
                    }
                    peaks.push_back(peak);
                }
            }
        }
        std::sort(peaks.begin(), peaks.end(),
                  [](const FinePeakAuditCandidate &lhs,
                     const FinePeakAuditCandidate &rhs) {
                      return lhs.contrast > rhs.contrast;
                  });
        const float nmsDistance = std::max(
            0.0f, config.cellLumen.finalFinePeakRescueNmsDistance);
        const float nmsDistanceSquared = nmsDistance * nmsDistance;
        const float minCenterDistance = std::max(
            0.0f, config.cellLumen.finalFinePeakRescueMinCenterDistance);
        const int maxLogged = std::max(
            0, config.cellLumen.finalFinePeakRescueMaxCandidatesLogged);
        std::vector<FinePeakAuditCandidate> kept;
        kept.reserve(static_cast<size_t>(maxLogged));
        for (const FinePeakAuditCandidate &peak : peaks)
        {
            if (peak.nearestDistance + 1.0e-6f < minCenterDistance)
            {
                continue;
            }
            bool suppressed = false;
            for (const FinePeakAuditCandidate &existing : kept)
            {
                const float dx = static_cast<float>(peak.x - existing.x);
                const float dy = static_cast<float>(peak.y - existing.y);
                const float dz = static_cast<float>(peak.z - existing.z) *
                    effectiveZScaling();
                if (dx * dx + dy * dy + dz * dz <= nmsDistanceSquared)
                {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed)
            {
                continue;
            }
            kept.push_back(peak);
            if (static_cast<int>(kept.size()) >= maxLogged)
            {
                break;
            }
        }
        std::cout << "[CellLumen FinePeakRescue Audit]"
                  << " diagnostic_only=1"
                  << " signal_sigma=" << signalSigma
                  << " background_sigma=" << backgroundSigma
                  << " percentile="
                  << config.cellLumen.finalFinePeakRescuePeakPercentile
                  << " threshold=" << peakThreshold
                  << " raw_local_maxima=" << peaks.size()
                  << " logged_candidates=" << kept.size()
                  << " final_cells_unchanged=" << bestCells.size()
                  << std::endl;
        for (const FinePeakAuditCandidate &peak : kept)
        {
            std::cout << "[CellLumen FinePeakRescue Candidate]"
                      << " x=" << peak.x
                      << " y=" << peak.y
                      << " z_raw=" << peak.z
                      << " z_scaled="
                      << static_cast<float>(peak.z) * effectiveZScaling()
                      << " contrast=" << peak.contrast
                      << " raw_value=" << peak.rawValue
                      << " nearest_distance=" << peak.nearestDistance
                      << std::endl;
        }
    }
    if (adaptiveBoundaryDetected &&
        config.cellLumen.adaptiveAcquisitionBoundaryRelationalPeakReanchorEnabled &&
        !bestCells.empty())
    {
        const float zScale = effectiveZScaling();
        const int zCount = static_cast<int>(volume.size());
        const int radiusXy = std::max(
            1,
            static_cast<int>(std::ceil(config.cellLumen
                .adaptiveAcquisitionBoundaryRelationalPeakRadiusXy)));
        const int radiusZ = std::max(
            1,
            config.cellLumen
                .adaptiveAcquisitionBoundaryRelationalPeakRadiusZSlices);
        const float boundaryMargin = std::max(
            0.0f,
            config.cellLumen
                .adaptiveAcquisitionBoundaryRelationalPeakBoundaryMarginSlices);
        const float pairMaxXy = std::max(
            0.0f,
            config.cellLumen.adaptiveAcquisitionBoundaryRelationalPeakPairMaxXy);
        const float pairMinZ = std::max(
            0.0f,
            config.cellLumen.adaptiveAcquisitionBoundaryRelationalPeakPairMinZScaled);
        const float pairMaxZ = std::max(
            pairMinZ,
            config.cellLumen.adaptiveAcquisitionBoundaryRelationalPeakPairMaxZScaled);
        const float maxMove = std::max(
            0.0f,
            config.cellLumen.adaptiveAcquisitionBoundaryRelationalPeakMaxMoveScaled);
        std::vector<cv::Mat> smoothed;
        smoothed.reserve(volume.size());
        for (const cv::Mat &slice : volume)
        {
            cv::Mat output;
            cv::GaussianBlur(slice, output, cv::Size(0, 0), 1.0, 1.0,
                             cv::BORDER_REPLICATE);
            smoothed.push_back(std::move(output));
        }
        const std::vector<DetectedCell> anchors = bestCells;
        int boundaryMoved = 0;
        int pairMoved = 0;
        for (size_t cellIndex = 0; cellIndex < bestCells.size(); ++cellIndex)
        {
            DetectedCell &cell = bestCells[cellIndex];
            const float rawZ = cell.zForCsv;
            const bool nearBoundary =
                rawZ <= boundaryMargin ||
                rawZ >= static_cast<float>(zCount - 1) - boundaryMargin;
            bool axialPair = false;
            for (size_t otherIndex = 0; otherIndex < anchors.size(); ++otherIndex)
            {
                if (otherIndex == cellIndex) continue;
                const float dx = anchors[otherIndex].centerScaled.x - cell.centerScaled.x;
                const float dy = anchors[otherIndex].centerScaled.y - cell.centerScaled.y;
                const float xy = std::sqrt(dx * dx + dy * dy);
                const float dz = std::abs(
                    anchors[otherIndex].zForCsv - rawZ) * zScale;
                if (xy <= pairMaxXy && dz >= pairMinZ && dz <= pairMaxZ)
                {
                    axialPair = true;
                    break;
                }
            }
            if (!nearBoundary && !axialPair) continue;

            const int centerX = std::clamp(
                static_cast<int>(std::lround(cell.centerScaled.x)),
                0, volume.front().cols - 1);
            const int centerY = std::clamp(
                static_cast<int>(std::lround(cell.centerScaled.y)),
                0, volume.front().rows - 1);
            const int centerZ = std::clamp(
                static_cast<int>(std::lround(rawZ)), 0, zCount - 1);
            const int x0 = std::max(0, centerX - radiusXy);
            const int x1 = std::min(volume.front().cols - 1, centerX + radiusXy);
            const int y0 = std::max(0, centerY - radiusXy);
            const int y1 = std::min(volume.front().rows - 1, centerY + radiusXy);
            const int z0 = std::max(0, centerZ - radiusZ);
            const int z1 = std::min(zCount - 1, centerZ + radiusZ);
            int peakX = centerX, peakY = centerY, peakZ = centerZ;
            float peakValue = -std::numeric_limits<float>::infinity();
            for (int z = z0; z <= z1; ++z)
                for (int y = y0; y <= y1; ++y)
                {
                    const float *row = smoothed[static_cast<size_t>(z)].ptr<float>(y);
                    for (int x = x0; x <= x1; ++x)
                    {
                        if (row[x] > peakValue)
                        {
                            peakValue = row[x];
                            peakX = x; peakY = y; peakZ = z;
                        }
                    }
                }
            cv::Point3f target = cell.centerScaled;
            target.z = static_cast<float>(peakZ) * zScale;
            if (axialPair && !nearBoundary)
            {
                target.x = static_cast<float>(peakX);
                target.y = static_cast<float>(peakY);
            }
            const float move = std::sqrt(squaredDistance(target, cell.centerScaled));
            if (move <= maxMove + 1.0e-4f)
            {
                cell.centerScaled = target;
                cell.zForCsv = static_cast<float>(peakZ);
                annotateSignalStats(volume, cell);
                if (nearBoundary) ++boundaryMoved;
                else ++pairMoved;
            }
        }
        std::cout << "[CellLumen RelationalPeakReanchor]"
                  << " boundary_moved=" << boundaryMoved
                  << " axial_pair_moved=" << pairMoved
                  << " final_cells=" << bestCells.size()
                  << std::endl;
    }
    const bool finalStableShapePassEnabled =
        config.cellLumen.finalImageShapeStableConnectedSupportEnabled;
    // Center cleanup was validated with the historical shape estimator. Keep
    // those exact decision radii while connected-body and duplicate filters can
    // still change the cell count. The opt-in normalized support fit runs only
    // after every count-changing stage has finished.
    refineFinalCellShapesFromImage(
        volume,
        bestCells,
        false,
        finalStableShapePassEnabled);
    const size_t beforeConnectedBodyMerge = bestCells.size();
    bestCells = mergeFinalConnectedImageBodies(volume, bestCells, frameStem);
    if (bestCells.size() != beforeConnectedBodyMerge)
    {
        // Refit after a real connected-body merge. The Pavac-only switch can
        // restrict this call to newly formed representatives, while its
        // default false value preserves the historical whole-list behavior.
        refineFinalCellShapesFromImage(
            volume,
            bestCells,
            config.cellLumen.finalImageShapePostConnectedBodyMergeMergedOnlyEnabled,
            finalStableShapePassEnabled);
    }
    bestCells = filterMutuallyContainedEllipsoidDuplicates(volume, bestCells, frameStem);
    if (config.cellLumen.seededWatershedLowRescueClosePeakAnchorEnabled)
    {
        std::map<int, std::vector<size_t>> verifiedPairs;
        for (size_t cellIndex = 0; cellIndex < bestCells.size(); ++cellIndex)
        {
            const DetectedCell &cell = bestCells[cellIndex];
            if (cell.verifiedRescuePairId >= 0 &&
                cell.verifiedPeakAnchorValid)
            {
                verifiedPairs[cell.verifiedRescuePairId].push_back(cellIndex);
            }
        }
        int restoredPairs = 0;
        for (const auto &[pairId, members] : verifiedPairs)
        {
            (void)pairId;
            if (members.size() != 2)
            {
                continue;
            }
            for (size_t cellIndex : members)
            {
                DetectedCell &cell = bestCells[cellIndex];
                cell.verifiedPreAnchorCenterValid = true;
                cell.verifiedPreAnchorCenterScaled = cell.centerScaled;
                cell.centerScaled = cell.verifiedPeakAnchorScaled;
                cell.zForCsv = cell.centerScaled.z / effectiveZScaling();
                annotateSignalStats(volume, cell);
            }
            ++restoredPairs;
        }
        std::cout << "[CellLumen VerifiedPeakAnchor]"
                  << " candidate_pairs=" << verifiedPairs.size()
                  << " restored_pairs=" << restoredPairs
                  << " final_cells=" << bestCells.size()
                  << std::endl;
    }
    if (!deferredAdaptivePeakSplitCandidates.empty())
    {
        bestCells.insert(
            bestCells.end(),
            deferredAdaptivePeakSplitCandidates.begin(),
            deferredAdaptivePeakSplitCandidates.end());
        std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
        for (size_t index = 0; index < bestCells.size(); ++index)
        {
            bestCells[index].name = makeCellName(
                frameStem,
                static_cast<int>(index + 1));
            bestCells[index].zForCsv =
                bestCells[index].centerScaled.z / effectiveZScaling();
        }
        std::cout << "[CellLumen DeferredAdaptivePeakSplit]"
                  << " appended="
                  << deferredAdaptivePeakSplitCandidates.size()
                  << " final_cells=" << bestCells.size()
                  << std::endl;
    }
    if (adaptiveBoundaryDetected &&
        config.cellLumen
            .adaptiveAcquisitionBoundaryLateZProfileParentCopyEnabled)
    {
        const bool previousParentCopy =
            config.cellLumen.finalZProfileRescuePeakPairAddParentCopyEnabled;
        const bool previousReanchor =
            config.cellLumen.finalZProfileRescuePeakPairReanchorParentEnabled;
        const float previousValley =
            config.cellLumen.finalZProfileRescuePeakPairMinValleyProminence;
        config.cellLumen.finalZProfileRescuePeakPairAddParentCopyEnabled = true;
        config.cellLumen.finalZProfileRescuePeakPairReanchorParentEnabled = false;
        config.cellLumen.finalZProfileRescuePeakPairMinValleyProminence =
            config.cellLumen
                .adaptiveAcquisitionBoundaryLateZProfileMinValleyProminence;
        bestCells = addZProfileRescueCandidates(volume, bestCells, frameStem);
        config.cellLumen.finalZProfileRescuePeakPairAddParentCopyEnabled =
            previousParentCopy;
        config.cellLumen.finalZProfileRescuePeakPairReanchorParentEnabled =
            previousReanchor;
        config.cellLumen.finalZProfileRescuePeakPairMinValleyProminence =
            previousValley;
    }
    if (finalStableShapePassEnabled)
    {
        // This is a true radii-only postprocess. No later stage is allowed to
        // merge, delete, add, or move a center based on these new ellipsoids.
        refineFinalCellShapesFromImage(volume, bestCells);
    }
    if (finePeakRescueProductionRequested)
    {
        const size_t beforeFinePeakRescue = bestCells.size();
        bestCells = addFinalFinePeakRescueCandidates(
            volume, bestCells, frameStem);
        if (bestCells.size() != beforeFinePeakRescue &&
            finalStableShapePassEnabled)
        {
            // The rescue runs after every deletion and merge stage. Fit only
            // its new unfitted bodies so accepted historical cells remain
            // byte-identical and no new radius can trigger another count edit.
            refineFinalCellShapesFromImage(volume, bestCells, true);
        }
    }
    if (config.cellLumen.finalMultiscaleCandidateRescueEnabled)
    {
        const CropContextEvidence cropEvidence =
            evaluateCropContextEvidence(volume, config.cellLumen);
        const bool routeAllowed =
            !config.cellLumen.finalMultiscaleCandidateRescueRequireCropContext ||
            cropEvidence.applied;
        if (!routeAllowed)
        {
            std::cout << "[CellLumen FinalMultiscaleCandidateRescue]"
                      << " enabled=1 applied=0"
                      << " reason=crop_context_inactive"
                      << " require_crop_context=1"
                      << " crop_geometry_sides=" << cropEvidence.geometrySides
                      << " crop_edge_continuity="
                      << cropEvidence.bestEdgeContinuity
                      << std::endl;
        }
        else
        {
            std::vector<StandaloneCandidateLedgerExistingCell> existingCells;
            existingCells.reserve(bestCells.size());
            for (const DetectedCell &cell : bestCells)
            {
                existingCells.push_back({
                    cell.centerScaled.x,
                    cell.centerScaled.y,
                    cell.zForCsv,
                    cell.majorRadius,
                    cell.bRadius,
                    cell.minorRadius
                });
            }

            // The same analyzer used by the read-only standalone ledger is
            // reused here so promotion cannot silently use a different peak,
            // persistence, support, or ownership definition. Every threshold
            // remains configurable under standalone_candidate_ledger.
            StandaloneCandidateLedgerConfig ledgerConfig =
                config.standaloneCandidateLedger;
            // analyzeVolume keeps the observer's disabled fast path. The live
            // rescue has its own independent opt-in above, so enable only this
            // local copy without turning on the CSV observer.
            ledgerConfig.enabled = true;
            const StandaloneCandidateLedgerResult ledger =
                StandaloneCandidateLedger::analyzeVolume(
                    volume,
                    existingCells,
                    effectiveZScaling(),
                    ledgerConfig);
            const int maxAdded = std::max(
                0,
                config.cellLumen.finalMultiscaleCandidateRescueMaxAdded);
            const bool useSeedCenter = config.cellLumen
                .finalMultiscaleCandidateRescueUseSeedCenter;
            const bool representedPeakPairWaiverEnabled = config.cellLumen
                .finalMultiscaleCandidateRescueRepresentedPeakPairWaiverEnabled;
            const bool representedPeakPairWaiverRequireQuantitativeReady =
                config.cellLumen
                    .finalMultiscaleCandidateRescueRepresentedPeakPairWaiverRequireQuantitativeReady;
            const int maxAddedPerOwner = std::max(
                0,
                config.cellLumen.finalMultiscaleCandidateRescueMaxAddedPerOwner);
            std::vector<cv::Mat> representedPeakPairContrast;
            if (representedPeakPairWaiverEnabled)
            {
                representedPeakPairContrast =
                    buildFinalMergeGuardContrastVolume(volume, true);
            }
            const float minimumAddedDistance = std::max(
                0.0,
                ledgerConfig.existingCenterDistance);
            const float minimumAddedDistanceSq =
                minimumAddedDistance * minimumAddedDistance;
            int added = 0;
            int rejectedAddedNeighbor = 0;
            int rejectedOutputRange = 0;
            int rejectedOutsideCloseCompetition = 0;
            int rejectedOwnerBudget = 0;
            int representedWaiverConsidered = 0;
            int representedWaiverAccepted = 0;
            int representedWaiverRejected = 0;
            const float maxExistingDistance = config.cellLumen
                .finalMultiscaleCandidateRescueMaxExistingDistance;
            const size_t rescueOwnerCellCount = bestCells.size();
            std::vector<int> addedPerOwner(rescueOwnerCellCount, 0);
            for (const StandaloneCandidateLedgerEntry &entry : ledger.entries)
            {
                const bool quantitativeReady =
                    entry.supportVoxelCount >= ledgerConfig.minSupportVoxels &&
                    entry.supportVoxelCount <= ledgerConfig.maxSupportVoxels &&
                    entry.supportPhysicalSpan >=
                        ledgerConfig.minSupportPhysicalSpan &&
                    entry.persistentScaleCount >=
                        ledgerConfig.minPersistentScales &&
                    entry.dogProminence >= ledgerConfig.readyDogProminence &&
                    entry.localRawSnr >= ledgerConfig.readyLocalSnr;
                const bool representedOrSharedSupport =
                    entry.status == "represented_by_existing" ||
                    entry.status == "same_support_as_stronger_peak";
                const bool waiverCandidate =
                    representedPeakPairWaiverEnabled &&
                    representedOrSharedSupport &&
                    (!representedPeakPairWaiverRequireQuantitativeReady ||
                     quantitativeReady);
                if (!entry.supplementalReady && !waiverCandidate)
                {
                    continue;
                }

                const float selectedX = static_cast<float>(
                    useSeedCenter ? entry.seedX : entry.centroidX);
                const float selectedY = static_cast<float>(
                    useSeedCenter ? entry.seedY : entry.centroidY);
                const float selectedZRaw = static_cast<float>(
                    useSeedCenter ? entry.seedZRaw : entry.centroidZRaw);
                const cv::Point3f centerScaled(
                    selectedX,
                    selectedY,
                    selectedZRaw * effectiveZScaling());
                const float initialRadius = std::max(
                    1.0f,
                    0.5f * static_cast<float>(entry.supportPhysicalSpan));
                DetectedCell candidate;
                candidate.centerScaled = centerScaled;
                candidate.zForCsv = selectedZRaw;
                candidate.majorRadius = initialRadius;
                candidate.bRadius = std::max(
                    1.0f,
                    initialRadius /
                        static_cast<float>(std::max(1.0, entry.pcaAspect)));
                candidate.minorRadius = candidate.bRadius;
                candidate.voxelCount = entry.supportVoxelCount;

                size_t ownerIndex = std::numeric_limits<size_t>::max();
                float ownerDistanceSq =
                    std::numeric_limits<float>::infinity();
                for (size_t cellIndex = 0;
                     cellIndex < rescueOwnerCellCount;
                     ++cellIndex)
                {
                    const float distanceSq = squaredDistance(
                        centerScaled, bestCells[cellIndex].centerScaled);
                    if (distanceSq < ownerDistanceSq)
                    {
                        ownerDistanceSq = distanceSq;
                        ownerIndex = cellIndex;
                    }
                }
                const float ownerDistance = std::isfinite(ownerDistanceSq)
                    ? std::sqrt(ownerDistanceSq)
                    : std::numeric_limits<float>::infinity();

                float peakSeparation = -1.0f;
                float peakBalance = -1.0f;
                float valleyRatio = -1.0f;
                float valleyDrop = -1.0f;
                bool representedWaiverPreserve = false;
                if (!entry.supplementalReady && waiverCandidate)
                {
                    ++representedWaiverConsidered;
                    if (ownerIndex != std::numeric_limits<size_t>::max() &&
                        !representedPeakPairContrast.empty())
                    {
                        representedWaiverPreserve = shouldPreserveDistinctPeakPair(
                            representedPeakPairContrast,
                            bestCells[ownerIndex],
                            candidate,
                            nullptr,
                            nullptr,
                            &peakSeparation,
                            &peakBalance,
                            &valleyRatio,
                            &valleyDrop);
                    }
                    if (representedWaiverPreserve)
                    {
                        ++representedWaiverAccepted;
                    }
                    else
                    {
                        ++representedWaiverRejected;
                    }
                }

                const auto logEvidence = [&](const char *action) {
                    std::cout
                        << "[CellLumen FinalMultiscaleCandidateRescue Evidence]"
                        << " seed=(" << entry.seedX << "," << entry.seedY
                        << "," << entry.seedZRaw << ")"
                        << " centroid=(" << entry.centroidX << ","
                        << entry.centroidY << "," << entry.centroidZRaw << ")"
                        << " selected_center=(" << selectedX << ","
                        << selectedY << "," << selectedZRaw << ")"
                        << " center_source="
                        << (useSeedCenter ? "seed" : "support_centroid")
                        << " ledger_status=" << entry.status
                        << " represented_by_existing="
                        << entry.representedByExisting
                        << " supplemental_ready=" << entry.supplementalReady
                        << " quantitative_ready=" << quantitativeReady
                        << " dog_prominence=" << entry.dogProminence
                        << " local_raw_snr=" << entry.localRawSnr
                        << " persistent_scales=" << entry.persistentScaleCount
                        << " support_voxels=" << entry.supportVoxelCount
                        << " support_span=" << entry.supportPhysicalSpan
                        << " ledger_nearest_existing_distance="
                        << entry.nearestExistingDistance
                        << " owner_index="
                        << (ownerIndex == std::numeric_limits<size_t>::max()
                                ? -1
                                : static_cast<int>(ownerIndex))
                        << " owner_distance=" << ownerDistance
                        << " peak_separation=" << peakSeparation
                        << " peak_balance=" << peakBalance
                        << " valley_ratio=" << valleyRatio
                        << " valley_drop=" << valleyDrop
                        << " represented_waiver_preserve="
                        << representedWaiverPreserve
                        << " represented_waiver_require_quantitative_ready="
                        << representedPeakPairWaiverRequireQuantitativeReady
                        << " action=" << action
                        << std::endl;
                };

                if (!entry.supplementalReady && waiverCandidate &&
                    !representedWaiverPreserve)
                {
                    logEvidence("rejected_represented_peak_pair_waiver");
                    continue;
                }

                if (maxExistingDistance >= 0.0f &&
                    entry.nearestExistingDistance > maxExistingDistance)
                {
                    ++rejectedOutsideCloseCompetition;
                    logEvidence("rejected_not_close_competition");
                    continue;
                }

                if (maxAddedPerOwner > 0 &&
                    ownerIndex != std::numeric_limits<size_t>::max() &&
                    addedPerOwner[ownerIndex] >= maxAddedPerOwner)
                {
                    ++rejectedOwnerBudget;
                    logEvidence("rejected_owner_budget");
                    continue;
                }

                const bool outsideOutputRange =
                    (config.cellLumen.minOutputCenterX >= 0.0f &&
                     centerScaled.x < config.cellLumen.minOutputCenterX) ||
                    (config.cellLumen.maxOutputCenterX >= 0.0f &&
                     centerScaled.x > config.cellLumen.maxOutputCenterX) ||
                    (config.cellLumen.minOutputCenterY >= 0.0f &&
                     centerScaled.y < config.cellLumen.minOutputCenterY) ||
                    (config.cellLumen.maxOutputCenterY >= 0.0f &&
                     centerScaled.y > config.cellLumen.maxOutputCenterY) ||
                    (config.cellLumen.minOutputCenterZScaled >= 0.0f &&
                     centerScaled.z < config.cellLumen.minOutputCenterZScaled) ||
                    (config.cellLumen.maxOutputCenterZScaled >= 0.0f &&
                     centerScaled.z > config.cellLumen.maxOutputCenterZScaled);
                if (outsideOutputRange)
                {
                    ++rejectedOutputRange;
                    logEvidence("rejected_output_range");
                    continue;
                }

                bool nearAddedCandidate = false;
                for (size_t cellIndex = 0;
                     cellIndex < bestCells.size();
                     ++cellIndex)
                {
                    if (representedWaiverPreserve && cellIndex == ownerIndex)
                    {
                        continue;
                    }
                    if (squaredDistance(
                            centerScaled,
                            bestCells[cellIndex].centerScaled) <=
                        minimumAddedDistanceSq)
                    {
                        nearAddedCandidate = true;
                        break;
                    }
                }
                if (nearAddedCandidate)
                {
                    ++rejectedAddedNeighbor;
                    logEvidence("rejected_added_neighbor");
                    continue;
                }
                if (added >= maxAdded)
                {
                    continue;
                }

                annotateSignalStats(volume, candidate);
                bestCells.push_back(candidate);
                if (ownerIndex != std::numeric_limits<size_t>::max())
                {
                    ++addedPerOwner[ownerIndex];
                }
                ++added;
                logEvidence(
                    representedWaiverPreserve
                        ? "added_represented_peak_pair_waiver"
                        : "added");
            }

            if (added > 0)
            {
                std::sort(
                    bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
                for (size_t index = 0; index < bestCells.size(); ++index)
                {
                    bestCells[index].name = makeCellName(
                        frameStem, static_cast<int>(index + 1));
                }
                if (finalStableShapePassEnabled)
                {
                    refineFinalCellShapesFromImage(volume, bestCells, true);
                }
            }
            std::cout << "[CellLumen FinalMultiscaleCandidateRescue]"
                      << " enabled=1 applied=1"
                      << " require_crop_context="
                      << config.cellLumen
                             .finalMultiscaleCandidateRescueRequireCropContext
                      << " crop_geometry_sides=" << cropEvidence.geometrySides
                      << " crop_edge_continuity="
                      << cropEvidence.bestEdgeContinuity
                      << " raw_local_maxima=" << ledger.rawLocalMaximumCount
                      << " ledger_entries=" << ledger.entries.size()
                      << " supplemental_ready="
                      << ledger.supplementalReadyCount
                      << " added=" << added
                      << " max_added=" << maxAdded
                      << " rejected_added_neighbor="
                      << rejectedAddedNeighbor
                      << " rejected_output_range=" << rejectedOutputRange
                      << " rejected_not_close_competition="
                      << rejectedOutsideCloseCompetition
                      << " rejected_owner_budget=" << rejectedOwnerBudget
                      << " use_seed_center=" << useSeedCenter
                      << " represented_peak_pair_waiver_enabled="
                      << representedPeakPairWaiverEnabled
                      << " represented_peak_pair_waiver_require_quantitative_ready="
                      << representedPeakPairWaiverRequireQuantitativeReady
                      << " max_added_per_owner=" << maxAddedPerOwner
                      << " represented_waiver_considered="
                      << representedWaiverConsidered
                      << " represented_waiver_accepted="
                      << representedWaiverAccepted
                      << " represented_waiver_rejected="
                      << representedWaiverRejected
                      << " peak_percentile=" << ledgerConfig.peakPercentile
                      << " min_persistent_scales="
                      << ledgerConfig.minPersistentScales
                      << " ready_dog_prominence="
                      << ledgerConfig.readyDogProminence
                      << " ready_local_snr=" << ledgerConfig.readyLocalSnr
                      << " min_support_voxels="
                      << ledgerConfig.minSupportVoxels
                      << " min_support_span="
                      << ledgerConfig.minSupportPhysicalSpan
                      << " existing_center_distance="
                      << ledgerConfig.existingCenterDistance
                      << " max_existing_distance=" << maxExistingDistance
                      << " final_cells=" << bestCells.size()
                      << std::endl;
        }
    }
    // This final rescue is legal only when the same raw-image padding test has
    // already proved a bounded acquisition field. It never examines a dataset
    // name, frame count, lineage, or annotation. A numeric sibling sequence is
    // resolved beside the current TIFF and every configured threshold remains
    // default-off for existing profiles.
    if (config.cellLumen.finalTemporalMedianPeakRescueEnabled)
    {
        if (!adaptiveBoundaryDetected)
        {
            std::cout << "[CellLumen TemporalMedianPeakRescue] enabled=1"
                      << " applied=0 reason=image_boundary_route_inactive"
                      << std::endl;
        }
        else
        {
            try
            {
                TemporalMedianPeakRescueConfig rescueConfig;
                rescueConfig.enabled = true;
                rescueConfig.halfWindow =
                    config.cellLumen.finalTemporalMedianPeakRescueHalfWindow;
                rescueConfig.minFrames =
                    config.cellLumen.finalTemporalMedianPeakRescueMinFrames;
                rescueConfig.normalizeLowPercentile =
                    config.cellLumen.finalTemporalMedianPeakRescueNormalizeLowPercentile;
                rescueConfig.normalizeHighPercentile =
                    config.cellLumen.finalTemporalMedianPeakRescueNormalizeHighPercentile;
                rescueConfig.signalSigmaXy =
                    config.cellLumen.finalTemporalMedianPeakRescueSignalSigmaXy;
                rescueConfig.signalSigmaZ =
                    config.cellLumen.finalTemporalMedianPeakRescueSignalSigmaZ;
                rescueConfig.backgroundSigmaXy =
                    config.cellLumen.finalTemporalMedianPeakRescueBackgroundSigmaXy;
                rescueConfig.backgroundSigmaZ =
                    config.cellLumen.finalTemporalMedianPeakRescueBackgroundSigmaZ;
                rescueConfig.localMaxRadiusXy =
                    config.cellLumen.finalTemporalMedianPeakRescueLocalMaxRadiusXy;
                rescueConfig.localMaxRadiusZ =
                    config.cellLumen.finalTemporalMedianPeakRescueLocalMaxRadiusZ;
                rescueConfig.boundaryMargin =
                    config.cellLumen.finalTemporalMedianPeakRescueBoundaryMargin;
                rescueConfig.minExistingDistance =
                    config.cellLumen.finalTemporalMedianPeakRescueMinExistingDistance;
                rescueConfig.maxAdded =
                    config.cellLumen.finalTemporalMedianPeakRescueMaxAdded;
                rescueConfig.coarseSignalSigmaXy =
                    config.cellLumen.finalTemporalMedianPeakRescueCoarseSignalSigmaXy;
                rescueConfig.coarseSignalSigmaZ =
                    config.cellLumen.finalTemporalMedianPeakRescueCoarseSignalSigmaZ;
                rescueConfig.coarseBackgroundSigmaXy =
                    config.cellLumen.finalTemporalMedianPeakRescueCoarseBackgroundSigmaXy;
                rescueConfig.coarseBackgroundSigmaZ =
                    config.cellLumen.finalTemporalMedianPeakRescueCoarseBackgroundSigmaZ;
                rescueConfig.coarseMaxAdded =
                    config.cellLumen.finalTemporalMedianPeakRescueCoarseMaxAdded;
                rescueConfig.evidenceFilterEnabled =
                    config.cellLumen.finalTemporalMedianPeakRescueEvidenceFilterEnabled;
                rescueConfig.crossScaleMaxDistance =
                    config.cellLumen.finalTemporalMedianPeakRescueCrossScaleMaxDistance;
                rescueConfig.temporalRankFraction =
                    config.cellLumen.finalTemporalMedianPeakRescueTemporalRankFraction;
                rescueConfig.minPersistentFrameFraction =
                    config.cellLumen.finalTemporalMedianPeakRescueMinPersistentFrameFraction;
                rescueConfig.existingOwnershipDistance =
                    config.cellLumen.finalTemporalMedianPeakRescueExistingOwnershipDistance;
                rescueConfig.candidateCompetitionDistance =
                    config.cellLumen.finalTemporalMedianPeakRescueCandidateCompetitionDistance;
                rescueConfig.supportThresholdFraction =
                    config.cellLumen.finalTemporalMedianPeakRescueSupportThresholdFraction;
                rescueConfig.adaptiveScoreMadMultiplier =
                    config.cellLumen.finalTemporalMedianPeakRescueAdaptiveScoreMadMultiplier;
                rescueConfig.adaptiveScoreMinPool =
                    config.cellLumen.finalTemporalMedianPeakRescueAdaptiveScoreMinPool;
                rescueConfig.auditCandidateLedger =
                    config.cellLumen.finalTemporalMedianPeakRescueAuditCandidateLedger;
                rescueConfig.adaptiveOwnershipBySupportRadius =
                    config.cellLumen.finalTemporalMedianPeakRescueAdaptiveOwnershipBySupportRadius;
                rescueConfig.adaptiveOwnershipRadiusFraction =
                    config.cellLumen.finalTemporalMedianPeakRescueAdaptiveOwnershipRadiusFraction;
                rescueConfig.supportMassRelocalization =
                    config.cellLumen.finalTemporalMedianPeakRescueSupportMassRelocalization;
                rescueConfig.supplementalDistanceMadMultiplier =
                    config.cellLumen.finalTemporalMedianPeakRescueSupplementalDistanceMadMultiplier;
                rescueConfig.supplementalSupportDensityMadMultiplier =
                    config.cellLumen.finalTemporalMedianPeakRescueSupplementalSupportDensityMadMultiplier;
                rescueConfig.fineOnlySnrMadMultiplier =
                    config.cellLumen.finalTemporalMedianPeakRescueFineOnlySnrMadMultiplier;
                rescueConfig.targetTrackScoreMadMultiplier =
                    config.cellLumen.finalTemporalMedianPeakRescueTargetTrackScoreMadMultiplier;
                rescueConfig.minSupportSpanQuantile =
                    config.cellLumen.finalTemporalMedianPeakRescueMinSupportSpanQuantile;
                rescueConfig.fineOnlyResponseGapEnabled =
                    config.cellLumen.finalTemporalMedianPeakRescueFineOnlyResponseGapEnabled;
                rescueConfig.ownedZCorrectionEnabled =
                    config.cellLumen.finalTemporalMedianPeakRescueOwnedZCorrectionEnabled;

                TemporalMedianPeakRescueBounds bounds;
                bounds.minX = config.cellLumen.minOutputCenterX >= 0.0f
                    ? static_cast<int>(std::ceil(config.cellLumen.minOutputCenterX)) : 0;
                bounds.maxX = config.cellLumen.maxOutputCenterX >= 0.0f
                    ? static_cast<int>(std::floor(config.cellLumen.maxOutputCenterX))
                    : volume.front().cols - 1;
                bounds.minY = config.cellLumen.minOutputCenterY >= 0.0f
                    ? static_cast<int>(std::ceil(config.cellLumen.minOutputCenterY)) : 0;
                bounds.maxY = config.cellLumen.maxOutputCenterY >= 0.0f
                    ? static_cast<int>(std::floor(config.cellLumen.maxOutputCenterY))
                    : volume.front().rows - 1;
                std::vector<TemporalMedianPeakExistingCenter> existing;
                existing.reserve(bestCells.size());
                const float zScale = std::max(1.0e-6f, effectiveZScaling());
                for (const DetectedCell &cell : bestCells)
                {
                    existing.push_back({cell.centerScaled.x,
                                        cell.centerScaled.y,
                                        cell.centerScaled.z / zScale,
                                        std::max({static_cast<double>(cell.majorRadius),
                                                  static_cast<double>(cell.bRadius),
                                                  static_cast<double>(cell.minorRadius)})});
                }
                const auto rescue = TemporalMedianPeakRescue::analyzeNeighboringFrames(
                    imageFile, volume, existing, zScale, bounds, rescueConfig);
                const std::size_t before = bestCells.size();
                const float fallbackRadius = std::max(
                    1.0f,
                    config.cellLumen.finalTemporalMedianPeakRescueFallbackRadius);
                int fineRank = 0;
                int coarseRank = 0;
                for (const auto &peak : rescue.candidates)
                {
                    const int scaleRank = peak.coarseScale
                        ? ++coarseRank : ++fineRank;
                    if (scaleRank <= 10)
                    {
                        std::cout << "[CellLumen TemporalMedianPeakRescue Candidate]"
                                  << " scale=" << (peak.coarseScale ? "coarse" : "fine")
                                  << " rank=" << scaleRank
                                  << " center_raw=(" << peak.x << "," << peak.y
                                  << "," << peak.zRaw << ")"
                                  << " score=" << peak.score
                                  << " broad_score=" << peak.broadScore
                                  << " target_score=" << peak.targetScore
                                  << " positive_fraction=" << peak.positiveFrameFraction
                                  << " peak_fraction=" << peak.peakFrameFraction
                                  << " mad_ratio=" << peak.temporalMadRatio
                                  << " local_positive_fraction="
                                  << peak.localPositiveFraction
                                  << " trajectory_residual=" << peak.trajectoryResidual
                                  << " trajectory_span=" << peak.trajectorySpan
                                  << " trajectory_efficiency="
                                  << peak.trajectoryEfficiency
                                  << " cross_scale_distance="
                                  << peak.crossScaleDistance
                                  << " median_coarse_rank_fraction="
                                  << peak.medianCoarseRankFraction
                                  << " persistent_coarse_fraction="
                                  << peak.persistentCoarseFrameFraction
                                  << " raw_robust_snr=" << peak.rawRobustSnr
                                  << " support_voxels=" << peak.supportVoxelCount
                                  << " support_span=" << peak.supportPhysicalSpan
                                  << " evidence_score=" << peak.evidenceScore
                                  << std::endl;
                    }
                    DetectedCell candidate;
                    candidate.centerScaled = cv::Point3f(
                        static_cast<float>(peak.x),
                        static_cast<float>(peak.y),
                        static_cast<float>(peak.zRaw * zScale));
                    candidate.zForCsv = static_cast<float>(peak.zRaw);
                    candidate.majorRadius = fallbackRadius;
                    candidate.bRadius = fallbackRadius;
                    candidate.minorRadius = fallbackRadius;
                    annotateSignalStats(volume, candidate);
                    bestCells.push_back(std::move(candidate));
                }
                if (rescueConfig.auditCandidateLedger)
                {
                    int auditRank = 0;
                    for (const auto &peak : rescue.evidenceAuditCandidates)
                    {
                        std::cout << "[CellLumen TemporalMedianPeakRescue Audit]"
                                  << " rank=" << ++auditRank
                                  << " center_raw=(" << peak.x << "," << peak.y
                                  << "," << peak.zRaw << ")"
                                  << " disposition=" << peak.evidenceDisposition
                                  << " fine_score=" << peak.score
                                  << " broad_score=" << peak.broadScore
                                  << " target_score=" << peak.targetScore
                                  << " positive_fraction=" << peak.positiveFrameFraction
                                  << " peak_fraction=" << peak.peakFrameFraction
                                  << " temporal_mad_ratio=" << peak.temporalMadRatio
                                  << " local_positive_fraction="
                                  << peak.localPositiveFraction
                                  << " trajectory_residual=" << peak.trajectoryResidual
                                  << " trajectory_span=" << peak.trajectorySpan
                                  << " trajectory_efficiency="
                                  << peak.trajectoryEfficiency
                                  << " cross_scale_distance="
                                  << peak.crossScaleDistance
                                  << " median_coarse_rank_fraction="
                                  << peak.medianCoarseRankFraction
                                  << " target_coarse_rank_fraction="
                                  << peak.targetCoarseRankFraction
                                  << " target_frame_x=" << peak.targetFrameX
                                  << " target_frame_y=" << peak.targetFrameY
                                  << " target_frame_z=" << peak.targetFrameZRaw
                                  << " projected_target_x="
                                  << peak.projectedTargetX
                                  << " projected_target_y="
                                  << peak.projectedTargetY
                                  << " projected_target_z="
                                  << peak.projectedTargetZRaw
                                  << " coarse_trajectory_residual="
                                  << peak.coarseTrajectoryResidual
                                  << " coarse_trajectory_efficiency="
                                  << peak.coarseTrajectoryEfficiency
                                  << " coarse_trajectory_frames="
                                  << peak.coarseTrajectoryFrameCount
                                  << " linked_target_x=" << peak.linkedTargetX
                                  << " linked_target_y=" << peak.linkedTargetY
                                  << " linked_target_z=" << peak.linkedTargetZRaw
                                  << " linked_trajectory_residual="
                                  << peak.linkedTrajectoryResidual
                                  << " linked_trajectory_efficiency="
                                  << peak.linkedTrajectoryEfficiency
                                  << " linked_trajectory_frames="
                                  << peak.linkedTrajectoryFrameCount
                                  << " persistent_coarse_fraction="
                                  << peak.persistentCoarseFrameFraction
                                  << " raw_robust_snr=" << peak.rawRobustSnr
                                  << " support_voxels=" << peak.supportVoxelCount
                                  << " support_span=" << peak.supportPhysicalSpan
                                  << " support_bbox_density="
                                  << peak.supportBoundingBoxDensity
                                  << " support_mass_x="
                                  << peak.supportMassCentroidX
                                  << " support_mass_y="
                                  << peak.supportMassCentroidY
                                  << " support_mass_z="
                                  << peak.supportMassCentroidZRaw
                                  << " nearest_existing_distance="
                                  << peak.nearestExistingDistance
                                  << " boundary_distance=" << peak.boundaryDistance
                                  << " evidence_score=" << peak.evidenceScore
                                  << std::endl;
                    }
                }
                if (rescueConfig.ownedZCorrectionEnabled &&
                    bestCells.size() != before && finalStableShapePassEnabled)
                    refineFinalCellShapesFromImage(volume, bestCells, true);
                for (const auto &correction : rescue.centerCorrections)
                {
                    if (correction.existingIndex >= before) continue;
                    DetectedCell &cell = bestCells[correction.existingIndex];
                    const float oldZRaw = cell.centerScaled.z / zScale;
                    cell.centerScaled.z = static_cast<float>(
                        correction.zRaw * zScale);
                    cell.zForCsv = static_cast<float>(correction.zRaw);
                    std::cout << "[CellLumen TemporalMedianPeakRescue ZCorrection]"
                              << " existing_index=" << correction.existingIndex
                              << " old_z_raw=" << oldZRaw
                              << " new_z_raw=" << correction.zRaw
                              << " evidence_score=" << correction.evidenceScore
                              << std::endl;
                }
                std::sort(bestCells.begin(), bestCells.end(), detectedCellCenterYxzLess);
                for (std::size_t index = 0; index < bestCells.size(); ++index)
                    bestCells[index].name = makeCellName(
                        frameStem, static_cast<int>(index + 1));
                if (!rescueConfig.ownedZCorrectionEnabled &&
                    bestCells.size() != before && finalStableShapePassEnabled)
                    refineFinalCellShapesFromImage(volume, bestCells, true);
                std::cout << "[CellLumen TemporalMedianPeakRescue] enabled=1"
                          << " applied=1"
                          << " sequence_frames=" << rescue.sequenceFrameCount
                          << " target_index=" << rescue.targetFrameIndex
                          << " fine_local_maxima=" << rescue.fineLocalMaximumCount
                          << " coarse_local_maxima=" << rescue.coarseLocalMaximumCount
                          << " evidence_filter=" << rescueConfig.evidenceFilterEnabled
                          << " evidence_eligible=" << rescue.evidenceEligibleCount
                          << " evidence_rejected_owned="
                          << rescue.evidenceRejectedOwnedCount
                          << " evidence_rejected_persistence="
                          << rescue.evidenceRejectedPersistenceCount
                          << " evidence_rejected_cross_scale="
                          << rescue.evidenceRejectedCrossScaleCount
                          << " evidence_rejected_adaptive="
                          << rescue.evidenceRejectedAdaptiveCount
                          << " evidence_competition_merged="
                          << rescue.evidenceCompetitionMergedCount
                          << " adaptive_evidence_cutoff="
                          << rescue.adaptiveEvidenceCutoff
                          << " evidence_score_min=" << rescue.evidenceScoreMin
                          << " evidence_score_median="
                          << rescue.evidenceScoreMedian
                          << " evidence_score_max=" << rescue.evidenceScoreMax
                          << " evidence_score_mad=" << rescue.evidenceScoreMad
                          << " evidence_largest_gap=" << rescue.evidenceLargestGap
                          << " evidence_natural_cluster_size="
                          << rescue.evidenceNaturalClusterSize
                          << " evidence_fine_only_audit="
                          << rescue.evidenceFineOnlyAuditCount
                          << " evidence_distance_supplement="
                          << rescue.evidenceDistanceSupplementCount
                          << " evidence_distance_cutoff="
                          << rescue.evidenceDistanceSupplementCutoff
                          << " evidence_support_supplement="
                          << rescue.evidenceSupportSupplementCount
                          << " evidence_support_cutoff="
                          << rescue.evidenceSupportSupplementCutoff
                          << " evidence_fine_only_published="
                          << rescue.evidenceFineOnlyPublishedCount
                          << " evidence_fine_only_snr_cutoff="
                          << rescue.evidenceFineOnlySnrCutoff
                          << " evidence_target_track_published="
                          << rescue.evidenceTargetTrackPublishedCount
                          << " evidence_target_track_cutoff="
                          << rescue.evidenceTargetTrackScoreCutoff
                          << " evidence_support_span_cutoff="
                          << rescue.evidenceSupportSpanCutoff
                          << " evidence_rejected_short_span="
                          << rescue.evidenceRejectedShortSpanCount
                          << " evidence_fine_only_response_published="
                          << rescue.evidenceFineOnlyResponsePublishedCount
                          << " evidence_fine_only_response_cutoff="
                          << rescue.evidenceFineOnlyResponseCutoff
                          << " evidence_z_corrections="
                          << rescue.evidenceZCorrectionCount
                          << " added=" << bestCells.size() - before
                          << " final_cells=" << bestCells.size()
                          << " bounds=(" << bounds.minX << "," << bounds.maxX
                          << "," << bounds.minY << "," << bounds.maxY << ")"
                          << std::endl;
            }
            catch (const std::exception &error)
            {
                std::cerr << "[CellLumen TemporalMedianPeakRescue Warning] "
                          << error.what() << " output_changed=0" << std::endl;
            }
        }
    }
    return bestCells;
}

std::vector<Ellipsoid> CellLumen::makeEllipsoids(const std::vector<DetectedCell> &cells) const
{
    std::vector<Ellipsoid> ellipsoids;
    ellipsoids.reserve(cells.size());

    for (const auto &cell : cells)
    {
        EllipsoidParams params(cell.name,
                              cell.centerScaled.x,
                              cell.centerScaled.y,
                              cell.centerScaled.z,
                              cell.majorRadius,
                              cell.minorRadius,
                              // Stable support PCA is default off, so these
                              // values remain exactly zero for every existing
                              // YAML. Passing the fitted angles here is what
                              // makes the opt-in PCA ellipsoid visible in the
                              // rendered Cell Lumen preview without changing
                              // its center or cell count.
                              cell.thetaX,
                              cell.thetaY,
                              cell.thetaZ,
                              config.cell ? config.cell->initialBrightness : 0.2f);
        params.bRadius = cell.bRadius;
        ellipsoids.emplace_back(params);
    }

    return ellipsoids;
}

void CellLumen::exportFineShapeMasks(const fs::path &imageFile,
                                     const std::vector<cv::Mat> &volume,
                                     const std::vector<DetectedCell> &cells) const
{
    if (config.cellLumen.output.ellipsoidOnly) return;
    const bool exportLegacyFineShape =
        config.cellLumen.fineShapeModelEnabled &&
        config.cellLumen.fineShapeModelExportCsv;
    const bool exportIrregularSupport =
        config.cellLumen.irregularBodyReconcileSupportMaskSidecarEnabled;
    if (!exportLegacyFineShape && !exportIrregularSupport)
    {
        return;
    }
    if (volume.empty() || cells.empty())
    {
        return;
    }

    const int zCount = static_cast<int>(volume.size());
    const int rows = volume.front().rows;
    const int cols = volume.front().cols;
    if (zCount <= 0 || rows <= 0 || cols <= 0)
    {
        return;
    }

    const fs::path maskDir = outputDir / "fine_shape_masks";
    fs::create_directories(maskDir);
    const std::string frameStem = imageFile.stem().string();
    if (exportIrregularSupport)
    {
        const fs::path sidecarPath =
            maskDir / (frameStem + "_irregular_support_v1.csv");
        std::ofstream sidecar(sidecarPath);
        if (!sidecar.is_open())
        {
            throw std::runtime_error(
                "Failed to open irregular support sidecar " + sidecarPath.string());
        }
        sidecar
            << "schema_version,frame,z_slices,rows,cols,cell_name,merged_label,"
               "support_voxels,run_count,z,y,x0,x1\n";
        size_t exportedSupportCells = 0;
        size_t exportedRuns = 0;
        size_t exportedVoxels = 0;
        for (const DetectedCell &cell : cells)
        {
            const auto &support = cell.irregularSupportMask;
            if (!support)
            {
                continue;
            }
            bool valid = support->schemaVersion == 1 &&
                support->zSlices == zCount && support->rows == rows &&
                support->cols == cols && support->mergedLabel > 0 &&
                support->voxelCount > 0 && !support->runs.empty();
            int measuredVoxels = 0;
            for (const IrregularSupportRun &run : support->runs)
            {
                valid = valid && run.z >= 0 && run.z < zCount &&
                    run.y >= 0 && run.y < rows && run.x0 >= 0 &&
                    run.x0 <= run.x1 && run.x1 < cols;
                if (valid)
                {
                    measuredVoxels += run.x1 - run.x0 + 1;
                }
            }
            valid = valid && measuredVoxels == support->voxelCount;
            if (!valid)
            {
                std::cout << "[CellLumen IrregularSupportSidecar] cell="
                          << cell.name
                          << " exported=0 reason=invalid_support_bounds_or_count"
                          << std::endl;
                continue;
            }
            for (const IrregularSupportRun &run : support->runs)
            {
                sidecar << "cell_lumen_irregular_support_rle_v1,"
                        << csvCell(frameStem) << ","
                        << zCount << "," << rows << "," << cols << ","
                        << csvCell(cell.name) << ","
                        << support->mergedLabel << ","
                        << support->voxelCount << ","
                        << support->runs.size() << ","
                        << run.z << "," << run.y << ","
                        << run.x0 << "," << run.x1 << "\n";
            }
            ++exportedSupportCells;
            exportedRuns += support->runs.size();
            exportedVoxels += static_cast<size_t>(support->voxelCount);
        }
        std::cout << "[CellLumen IrregularSupportSidecar] enabled=1"
                  << " frame=" << imageFile.filename().string()
                  << " cells=" << exportedSupportCells
                  << " runs=" << exportedRuns
                  << " voxels=" << exportedVoxels
                  << " schema=cell_lumen_irregular_support_rle_v1"
                  << " path=" << sidecarPath
                  << std::endl;
    }
    if (!exportLegacyFineShape)
    {
        return;
    }

    const float zScale = std::max(1.0e-6f, effectiveZScaling());
    const float radiusScale = std::max(0.1f, config.cellLumen.fineShapeModelRadiusScale);
    const float minRadius = std::max(1.0f, config.cellLumen.fineShapeModelMinRadius);
    const float maxRadius = std::max(minRadius, config.cellLumen.fineShapeModelMaxRadius);
    const float thresholdQuantile = std::clamp(config.cellLumen.fineShapeModelThresholdQuantile,
                                               0.0f,
                                               1.0f);
    const float thresholdFloor = std::max(0.0f, config.cellLumen.fineShapeModelThresholdFloor);
    const float seedSearchRadius = std::max(1.0f, config.cellLumen.fineShapeModelSeedSearchRadius);
    const float seedFallbackFraction = std::clamp(config.cellLumen.fineShapeModelSeedFallbackFraction,
                                                  0.05f,
                                                  1.0f);
    const int maxVoxelsPerCell = config.cellLumen.fineShapeModelMaxVoxelsPerCell;

    const fs::path summaryPath = maskDir / (frameStem + "_fine_shape_summary.csv");
    const fs::path runsPath = maskDir / (frameStem + "_fine_shape_runs.csv");

    std::ofstream summary(summaryPath);
    std::ofstream runs(runsPath);
    if (!summary.is_open() || !runs.is_open())
    {
        throw std::runtime_error("Failed to open fine shape CSV outputs in " + maskDir.string());
    }

    summary << "frame,cell_name,center_x,center_y,center_z_scaled,radius_scaled,"
            << "threshold,seed_value,voxels,mean_intensity,truncated,"
            << "bbox_x0,bbox_y0,bbox_z0,bbox_x1,bbox_y1,bbox_z1\n";
    runs << "frame,cell_name,z,y,x0,x1\n";
    summary << std::setprecision(9);

    size_t exportedCells = 0;
    size_t totalMaskVoxels = 0;

    for (const auto &cell : cells)
    {
        const float baseRadius = std::max({cell.majorRadius,
                                           cell.bRadius,
                                           cell.minorRadius,
                                           minRadius});
        const float radiusScaled = std::clamp(baseRadius * radiusScale, minRadius, maxRadius);
        const float radiusSq = radiusScaled * radiusScaled;

        const int x0 = std::max(0, static_cast<int>(std::floor(cell.centerScaled.x - radiusScaled)));
        const int x1 = std::min(cols - 1, static_cast<int>(std::ceil(cell.centerScaled.x + radiusScaled)));
        const int y0 = std::max(0, static_cast<int>(std::floor(cell.centerScaled.y - radiusScaled)));
        const int y1 = std::min(rows - 1, static_cast<int>(std::ceil(cell.centerScaled.y + radiusScaled)));
        const int z0 = std::max(0, static_cast<int>(std::floor((cell.centerScaled.z - radiusScaled) / zScale)));
        const int z1 = std::min(zCount - 1, static_cast<int>(std::ceil((cell.centerScaled.z + radiusScaled) / zScale)));

        if (x0 > x1 || y0 > y1 || z0 > z1)
        {
            continue;
        }

        std::vector<float> localValues;
        localValues.reserve(static_cast<size_t>(std::max(1, x1 - x0 + 1)) *
                            static_cast<size_t>(std::max(1, y1 - y0 + 1)));
        for (int z = z0; z <= z1; ++z)
        {
            const cv::Mat &slice = volume[static_cast<size_t>(z)];
            for (int y = y0; y <= y1; ++y)
            {
                const float *row = slice.ptr<float>(y);
                for (int x = x0; x <= x1; ++x)
                {
                    const float dx = static_cast<float>(x) - cell.centerScaled.x;
                    const float dy = static_cast<float>(y) - cell.centerScaled.y;
                    const float dz = static_cast<float>(z) * zScale - cell.centerScaled.z;
                    if (dx * dx + dy * dy + dz * dz <= radiusSq)
                    {
                        const float value = row[x];
                        if (std::isfinite(value))
                        {
                            localValues.push_back(value);
                        }
                    }
                }
            }
        }
        if (localValues.empty())
        {
            continue;
        }

        float threshold = std::max(thresholdFloor,
                                   percentileFromValues(localValues, thresholdQuantile));

        cv::Point3i seed(-1, -1, -1);
        float seedValue = -std::numeric_limits<float>::infinity();
        const float seedRadiusSq = seedSearchRadius * seedSearchRadius;
        for (int z = z0; z <= z1; ++z)
        {
            const cv::Mat &slice = volume[static_cast<size_t>(z)];
            for (int y = y0; y <= y1; ++y)
            {
                const float *row = slice.ptr<float>(y);
                for (int x = x0; x <= x1; ++x)
                {
                    const float dx = static_cast<float>(x) - cell.centerScaled.x;
                    const float dy = static_cast<float>(y) - cell.centerScaled.y;
                    const float dz = static_cast<float>(z) * zScale - cell.centerScaled.z;
                    const float distSq = dx * dx + dy * dy + dz * dz;
                    if (distSq > seedRadiusSq || distSq > radiusSq)
                    {
                        continue;
                    }
                    const float value = row[x];
                    if (std::isfinite(value) && value > seedValue)
                    {
                        seedValue = value;
                        seed = cv::Point3i(x, y, z);
                    }
                }
            }
        }
        if (seed.x < 0)
        {
            continue;
        }
        if (seedValue < threshold)
        {
            threshold = std::max(thresholdFloor, seedValue * seedFallbackFraction);
        }

        const int localX = x1 - x0 + 1;
        const int localY = y1 - y0 + 1;
        const int localZ = z1 - z0 + 1;
        const size_t localSize = static_cast<size_t>(localX) *
                                 static_cast<size_t>(localY) *
                                 static_cast<size_t>(localZ);
        std::vector<unsigned char> visited(localSize, 0);
        std::vector<unsigned char> mask(localSize, 0);
        std::queue<cv::Point3i> q;

        auto localIndex = [&](int x, int y, int z) -> size_t {
            return (static_cast<size_t>(z - z0) * static_cast<size_t>(localY) +
                    static_cast<size_t>(y - y0)) * static_cast<size_t>(localX) +
                   static_cast<size_t>(x - x0);
        };
        auto insideLocalShape = [&](int x, int y, int z) -> bool {
            if (x < x0 || x > x1 || y < y0 || y > y1 || z < z0 || z > z1)
            {
                return false;
            }
            const float dx = static_cast<float>(x) - cell.centerScaled.x;
            const float dy = static_cast<float>(y) - cell.centerScaled.y;
            const float dz = static_cast<float>(z) * zScale - cell.centerScaled.z;
            return dx * dx + dy * dy + dz * dz <= radiusSq;
        };
        auto voxelValue = [&](int x, int y, int z) -> float {
            return volume[static_cast<size_t>(z)].ptr<float>(y)[x];
        };

        const size_t seedIdx = localIndex(seed.x, seed.y, seed.z);
        visited[seedIdx] = 1;
        q.push(seed);

        int voxelCount = 0;
        double intensitySum = 0.0;
        bool truncated = false;
        int bx0 = cols;
        int by0 = rows;
        int bz0 = zCount;
        int bx1 = -1;
        int by1 = -1;
        int bz1 = -1;

        const std::array<cv::Point3i, 6> neighbors = {
            cv::Point3i(1, 0, 0),
            cv::Point3i(-1, 0, 0),
            cv::Point3i(0, 1, 0),
            cv::Point3i(0, -1, 0),
            cv::Point3i(0, 0, 1),
            cv::Point3i(0, 0, -1)
        };

        while (!q.empty())
        {
            const cv::Point3i p = q.front();
            q.pop();
            const float value = voxelValue(p.x, p.y, p.z);
            if (!std::isfinite(value) || value < threshold)
            {
                continue;
            }

            const size_t pIdx = localIndex(p.x, p.y, p.z);
            mask[pIdx] = 1;
            ++voxelCount;
            intensitySum += static_cast<double>(value);
            bx0 = std::min(bx0, p.x);
            by0 = std::min(by0, p.y);
            bz0 = std::min(bz0, p.z);
            bx1 = std::max(bx1, p.x);
            by1 = std::max(by1, p.y);
            bz1 = std::max(bz1, p.z);

            if (maxVoxelsPerCell > 0 && voxelCount >= maxVoxelsPerCell)
            {
                truncated = true;
                break;
            }

            for (const auto &delta : neighbors)
            {
                const int nx = p.x + delta.x;
                const int ny = p.y + delta.y;
                const int nz = p.z + delta.z;
                if (!insideLocalShape(nx, ny, nz))
                {
                    continue;
                }
                const size_t nIdx = localIndex(nx, ny, nz);
                if (visited[nIdx])
                {
                    continue;
                }
                visited[nIdx] = 1;
                q.emplace(nx, ny, nz);
            }
        }

        if (voxelCount <= 0)
        {
            continue;
        }

        const double meanIntensity = intensitySum / static_cast<double>(voxelCount);
        for (int z = z0; z <= z1; ++z)
        {
            for (int y = y0; y <= y1; ++y)
            {
                int runStart = -1;
                for (int x = x0; x <= x1; ++x)
                {
                    const bool inMask = mask[localIndex(x, y, z)] != 0;
                    if (inMask && runStart < 0)
                    {
                        runStart = x;
                    }
                    if ((!inMask || x == x1) && runStart >= 0)
                    {
                        const int runEnd = inMask && x == x1 ? x : x - 1;
                        runs << csvCell(frameStem) << ","
                             << csvCell(cell.name) << ","
                             << z << ","
                             << y << ","
                             << runStart << ","
                             << runEnd << "\n";
                        runStart = -1;
                    }
                }
            }
        }

        summary << csvCell(frameStem) << ","
                << csvCell(cell.name) << ","
                << cell.centerScaled.x << ","
                << cell.centerScaled.y << ","
                << cell.centerScaled.z << ","
                << radiusScaled << ","
                << threshold << ","
                << seedValue << ","
                << voxelCount << ","
                << meanIntensity << ","
                << (truncated ? 1 : 0) << ","
                << bx0 << ","
                << by0 << ","
                << bz0 << ","
                << bx1 << ","
                << by1 << ","
                << bz1 << "\n";

        ++exportedCells;
        totalMaskVoxels += static_cast<size_t>(voxelCount);
    }

    std::cout << "[CellLumen FineShapeModel]"
              << " enabled=1"
              << " frame=" << imageFile.filename().string()
              << " cells=" << cells.size()
              << " exported_cells=" << exportedCells
              << " total_mask_voxels=" << totalMaskVoxels
              << " summary_csv=" << summaryPath
              << " runs_csv=" << runsPath
              << " mode=center_anchored_brightness_rle"
              << " note=export_only_pca_not_replaced"
              << std::endl;
}

void CellLumen::saveInitialCsv(const fs::path &csvOutputPath,
                                            const std::string &frameFileName,
                                            const std::vector<DetectedCell> &cells) const
{
    fs::create_directories(csvOutputPath.parent_path());
    std::ofstream out(csvOutputPath);
    if (!out.is_open())
    {
        throw std::runtime_error("Failed to open output CSV: " + csvOutputPath.string());
    }

    // Keep every established PCA-off CSV byte compatible. The experimental
    // stable-support PCA switch is already default false; only that opt-in
    // path extends the standalone schema so its proven rotations are not lost
    // between Cell Lumen and a rotation-aware consumer such as Genesis Studio.
    const bool writeStableSupportPcaRotation =
        config.cellLumen.finalImageShapeStableSupportPcaEnabled;
    out << "file,name,x,y,z,majorRadius,bRadius,minorRadius";
    if (writeStableSupportPcaRotation)
    {
        out << ",theta_x,theta_y,theta_z";
    }
    out << "\n";
    out << std::setprecision(15);
    for (const auto &cell : cells)
    {
        out << frameFileName << ","
            << cell.name << ","
            << cell.centerScaled.x << ","
            << cell.centerScaled.y << ","
            << cell.zForCsv << ","
            << cell.majorRadius << ","
            << cell.bRadius << ","
            << cell.minorRadius;
        if (writeStableSupportPcaRotation)
        {
            out << ","
                << cell.thetaX << ","
                << cell.thetaY << ","
                << cell.thetaZ;
        }
        out << "\n";
    }
}

void CellLumen::saveFrameOutputs(const fs::path &imageFile,
                                              const std::vector<cv::Mat> &realFrame,
                                              const std::vector<DetectedCell> &cells) const
{
    if (!config.cellLumen.output.previewImagesEnabled) {
        std::cout << "[CellLumen Output] skip_tiff=1 reason=output.previewImagesEnabled\n";
        return;
    }
    if (shouldSkipCellLumenTiffOutput())
    {
        std::cout << "[CellLumen Output] skip_tiff=1 frame=" << imageFile.filename().string()
                  << " reason=CELLUNIVERSE_CELL_LUMEN_SKIP_TIFF"
                  << std::endl;
        return;
    }

    std::vector<DetectedCell> displayCells = cells;
    // A final image shape fit may use the physical voxel ratio instead of the
    // detector's historical Z stretch. Preview centers, radii, and slices must
    // use that same unit or the fitted ellipsoids appear artificially flat.
    const float zScale =
        config.cellLumen.finalImageShapeRefineEnabled &&
        config.cellLumen.finalImageShapeOutputVoxelZScale > 0.0f
            ? config.cellLumen.finalImageShapeOutputVoxelZScale
            : effectiveZScaling();
    for (auto &cell : displayCells)
    {
        cell.centerScaled.z = cell.zForCsv * zScale;
    }

    std::vector<cv::Mat> displayFrame = interpolateStackForPreview(
        normalizeStackForPreview(realFrame),
        static_cast<int>(std::lround(zScale)));

    const EllipsoidConfig previousCellConfig = Ellipsoid::cellConfig;
    if (config.cell)
    {
        Ellipsoid::cellConfig = *config.cell;
        Ellipsoid::cellConfig.maxZ = static_cast<float>(displayFrame.size()) - 1.0f;
    }
    std::vector<Ellipsoid> ellipsoids = makeEllipsoids(displayCells);
    Ellipsoid::cellConfig = previousCellConfig;

    SimulationConfig displayConfig = config.simulation;
    displayConfig.z_slices = static_cast<int>(displayFrame.size());

    Frame frame(displayFrame,
                displayConfig,
                ellipsoids,
                outputDir.string(),
                imageFile.filename().string());
    frame.setBackgroundColor(0.0f);
    frame.regenerateSynthFrame();

    std::vector<cv::Mat> realImages = frame.generateOutputFrame();
    std::vector<cv::Mat> synthImages = frame.generateOutputSynthFrame();

    const std::string frameDirName = extractFrameFolderName(imageFile);
    fs::create_directories(outputDir);
    const fs::path realTiffPath = outputDir / (frameDirName + "_real.tif");
    const fs::path synthTiffPath = outputDir / (frameDirName + "_synth.tif");
    const int tiffCompression = config.simulation.export_frame_tiff_compression_enabled
        ? losslessTiffCompressionOrNone(config.simulation.export_frame_tiff_compression)
        : 1;
    writeCellLumenTiffStack(realTiffPath, realImages, tiffCompression);
    writeCellLumenTiffStack(synthTiffPath, synthImages, tiffCompression);
    std::cout << "[CellLumen Output] real_tif=" << realTiffPath
              << " synth_tif=" << synthTiffPath
              << " tiff_compression=" << tiffCompression
              << " compression_enabled=" << config.simulation.export_frame_tiff_compression_enabled
              << std::endl;
}

CellLumen::ShadowExportSummary CellLumen::exportUltrackShadowArtifactsForFrame(
    const fs::path &imageFile)
{
    if (!fs::exists(imageFile))
    {
        throw std::runtime_error("CellLumen shadow frame file not found: " + imageFile.string());
    }
    if (!config.cellLumen.seededWatershedEnabled)
    {
        throw std::runtime_error(
            "CellLumen shadow export requires cell_lumen.seededWatershedEnabled=true.");
    }

    activeProfile = inferDatasetProfile(imageFile);
    config.simulation.z_scaling = effectiveZScaling();
    PathVec discoveredInput = ImageHandler::getImageFilePaths(imageFile.string(), 0, 0, config);
    if (discoveredInput.empty())
    {
        throw std::runtime_error("CellLumen shadow input discovery returned no files.");
    }

    const std::vector<cv::Mat> volume = loadCellLumenRawStack(discoveredInput.front());
    config.simulation.z_slices = static_cast<int>(volume.size());
    const std::string frameStem = imageFile.stem().string();
    SeededWatershedArtifacts artifacts;
    const std::vector<DetectedCell> legacyWatershedCells =
        detectCellsBySeededWatershed(volume, frameStem, &artifacts);
    if (artifacts.splitCells.empty() || artifacts.splitLabels.empty())
    {
        throw std::runtime_error(
            "CellLumen shadow export produced no qualified seeded-watershed candidates.");
    }
    if (artifacts.splitCells.size() > std::numeric_limits<std::uint16_t>::max() ||
        artifacts.mergedCells.size() > std::numeric_limits<std::uint16_t>::max())
    {
        throw std::runtime_error("CellLumen shadow label count exceeds uint16 TIFF capacity.");
    }

    const int Z = artifacts.zSlices;
    const int Y = artifacts.rows;
    const int X = artifacts.cols;
    const auto lin = [Y, X](int z, int y, int x) -> size_t {
        return (static_cast<size_t>(z) * static_cast<size_t>(Y) + static_cast<size_t>(y)) *
                   static_cast<size_t>(X) +
               static_cast<size_t>(x);
    };
    const std::array<cv::Point3i, 6> neighbors = {
        cv::Point3i{-1, 0, 0}, cv::Point3i{1, 0, 0},
        cv::Point3i{0, -1, 0}, cv::Point3i{0, 1, 0},
        cv::Point3i{0, 0, -1}, cv::Point3i{0, 0, 1}
    };

    std::vector<cv::Mat> splitStack;
    std::vector<cv::Mat> mergedStack;
    std::vector<cv::Mat> foregroundStack;
    std::vector<cv::Mat> contourStack;
    splitStack.reserve(static_cast<size_t>(Z));
    mergedStack.reserve(static_cast<size_t>(Z));
    foregroundStack.reserve(static_cast<size_t>(Z));
    contourStack.reserve(static_cast<size_t>(Z));
    size_t foregroundVoxels = 0;

    for (int z = 0; z < Z; ++z)
    {
        cv::Mat splitSlice(Y, X, CV_16U, cv::Scalar(0));
        cv::Mat mergedSlice(Y, X, CV_16U, cv::Scalar(0));
        cv::Mat foregroundSlice(Y, X, CV_8U, cv::Scalar(0));
        cv::Mat contourSlice(Y, X, CV_16U, cv::Scalar(0));
        for (int y = 0; y < Y; ++y)
        {
            auto *splitRow = splitSlice.ptr<std::uint16_t>(y);
            auto *mergedRow = mergedSlice.ptr<std::uint16_t>(y);
            auto *foregroundRow = foregroundSlice.ptr<std::uint8_t>(y);
            auto *contourRow = contourSlice.ptr<std::uint16_t>(y);
            for (int x = 0; x < X; ++x)
            {
                const size_t index = lin(z, y, x);
                const int splitLabel = artifacts.splitLabels[index];
                const int mergedLabel = artifacts.mergedLabels[index];
                splitRow[x] = static_cast<std::uint16_t>(splitLabel);
                mergedRow[x] = static_cast<std::uint16_t>(mergedLabel);
                if (splitLabel == 0)
                {
                    continue;
                }

                foregroundRow[x] = 255;
                ++foregroundVoxels;
                bool outerBoundary = false;
                bool splitBoundary = false;
                for (const auto &delta : neighbors)
                {
                    const int nx = x + delta.x;
                    const int ny = y + delta.y;
                    const int nz = z + delta.z;
                    int neighborSplit = 0;
                    int neighborMerged = 0;
                    if (nx >= 0 && nx < X && ny >= 0 && ny < Y && nz >= 0 && nz < Z)
                    {
                        const size_t neighborIndex = lin(nz, ny, nx);
                        neighborSplit = artifacts.splitLabels[neighborIndex];
                        neighborMerged = artifacts.mergedLabels[neighborIndex];
                    }
                    outerBoundary = outerBoundary || neighborMerged != mergedLabel;
                    splitBoundary = splitBoundary || neighborSplit != splitLabel;
                }
                // Outer boundaries are certain. Boundaries seen only in the split
                // hypothesis retain 0.5 confidence so Ultrack can keep both M and A+B.
                contourRow[x] = outerBoundary
                    ? std::numeric_limits<std::uint16_t>::max()
                    : (splitBoundary ? static_cast<std::uint16_t>(32768) : 0);
            }
        }
        splitStack.push_back(std::move(splitSlice));
        mergedStack.push_back(std::move(mergedSlice));
        foregroundStack.push_back(std::move(foregroundSlice));
        contourStack.push_back(std::move(contourSlice));
    }

    const fs::path artifactDir = outputDir / "cell_lumen_shadow" / frameStem;
    fs::create_directories(artifactDir);
    if (config.cellLumen.output.previewImagesEnabled) {
        writeCellLumenNativeTiffStack(artifactDir / "split_labels.tif", splitStack);
        writeCellLumenNativeTiffStack(artifactDir / "merged_labels.tif", mergedStack);
        writeCellLumenNativeTiffStack(artifactDir / "foreground.tif", foregroundStack);
        writeCellLumenNativeTiffStack(artifactDir / "contours.tif", contourStack);
    }

    std::vector<std::vector<int>> childrenByMerged(artifacts.mergedCells.size() + 1);
    std::vector<std::vector<int>> primaryChildrenByMerged(artifacts.mergedCells.size() + 1);
    int primarySplitCandidates = 0;
    for (size_t splitLabel = 1; splitLabel < artifacts.splitToMerged.size(); ++splitLabel)
    {
        const int mergedLabel = artifacts.splitToMerged[splitLabel];
        if (mergedLabel > 0 && mergedLabel < static_cast<int>(childrenByMerged.size()))
        {
            childrenByMerged[static_cast<size_t>(mergedLabel)].push_back(
                static_cast<int>(splitLabel));
            if (artifacts.splitIsPrimary[splitLabel] != 0)
            {
                primaryChildrenByMerged[static_cast<size_t>(mergedLabel)].push_back(
                    static_cast<int>(splitLabel));
                ++primarySplitCandidates;
            }
        }
    }

    int ambiguousGroups = 0;
    for (size_t mergedLabel = 1; mergedLabel < childrenByMerged.size(); ++mergedLabel)
    {
        if (primaryChildrenByMerged[mergedLabel].size() >= 2)
        {
            ++ambiguousGroups;
        }
    }

    const fs::path candidatePath = artifactDir / "candidates.csv";
    std::ofstream candidates(candidatePath);
    if (!candidates.is_open())
    {
        throw std::runtime_error("Failed to open shadow candidate CSV: " + candidatePath.string());
    }
    candidates << "frame,hypothesis,candidate_id,source_seed_label,is_primary_component,"
                  "source_voxel_fraction,conflict_group,name,center_x,center_y,"
                  "center_z_voxel,center_z_scaled,major_radius,b_radius,minor_radius,"
                  "voxel_count,total_intensity,mean_intensity,bbox_x0,bbox_y0,bbox_z0,"
                  "bbox_x1,bbox_y1,bbox_z1\n";
    candidates << std::setprecision(9);
    auto writeCandidate = [&](const std::string &hypothesis,
                              int label,
                              int sourceSeedLabel,
                              int isPrimaryComponent,
                              float sourceVoxelFraction,
                              int conflictGroup,
                              const DetectedCell &cell) {
        candidates << csvCell(frameStem) << ","
                   << hypothesis << ","
                   << label << ","
                   << sourceSeedLabel << ","
                   << isPrimaryComponent << ","
                   << sourceVoxelFraction << ","
                   << conflictGroup << ","
                   << csvCell(cell.name) << ","
                   << cell.centerScaled.x << ","
                   << cell.centerScaled.y << ","
                   << cell.zForCsv << ","
                   << cell.centerScaled.z << ","
                   << cell.majorRadius << ","
                   << cell.bRadius << ","
                   << cell.minorRadius << ","
                   << cell.voxelCount << ","
                   << cell.component.sumI << ","
                   << cell.meanIntensity << ","
                   << cell.component.x0 << ","
                   << cell.component.y0 << ","
                   << cell.component.z0 << ","
                   << cell.component.x1 << ","
                   << cell.component.y1 << ","
                   << cell.component.z1 << "\n";
    };
    for (size_t i = 0; i < artifacts.splitCells.size(); ++i)
    {
        const int label = static_cast<int>(i) + 1;
        writeCandidate("split", label,
                       artifacts.splitSourceSeedLabels[static_cast<size_t>(label)],
                       artifacts.splitIsPrimary[static_cast<size_t>(label)] != 0 ? 1 : 0,
                       artifacts.splitSourceVoxelFractions[static_cast<size_t>(label)],
                       artifacts.splitToMerged[static_cast<size_t>(label)],
                       artifacts.splitCells[i]);
    }
    for (size_t i = 0; i < artifacts.mergedCells.size(); ++i)
    {
        const int label = static_cast<int>(i) + 1;
        writeCandidate("merged", label, -1, -1, -1.0f, label, artifacts.mergedCells[i]);
    }

    const fs::path conflictPath = artifactDir / "conflicts.csv";
    std::ofstream conflicts(conflictPath);
    if (!conflicts.is_open())
    {
        throw std::runtime_error("Failed to open shadow conflict CSV: " + conflictPath.string());
    }
    conflicts << "frame,conflict_group,merged_candidate_id,split_candidate_id,"
                 "is_primary_split,split_children,primary_split_children,is_ambiguous\n";
    for (size_t mergedLabel = 1; mergedLabel < childrenByMerged.size(); ++mergedLabel)
    {
        const auto &children = childrenByMerged[mergedLabel];
        for (const int splitLabel : children)
        {
            conflicts << csvCell(frameStem) << ","
                      << mergedLabel << ","
                      << mergedLabel << ","
                      << splitLabel << ","
                      << (artifacts.splitIsPrimary[static_cast<size_t>(splitLabel)] != 0 ? 1 : 0) << ","
                      << children.size() << ","
                      << primaryChildrenByMerged[mergedLabel].size() << ","
                      << (primaryChildrenByMerged[mergedLabel].size() >= 2 ? 1 : 0) << "\n";
        }
    }

    const fs::path rlePath = artifactDir / "candidate_rle.csv";
    std::ofstream rle(rlePath);
    if (!rle.is_open())
    {
        throw std::runtime_error("Failed to open shadow RLE CSV: " + rlePath.string());
    }
    rle << "frame,hypothesis,candidate_id,conflict_group,z,y,x0,x1,length\n";
    auto writeRuns = [&](const std::string &hypothesis,
                         const std::vector<int> &labelVolume,
                         bool splitHypothesis) {
        for (int z = 0; z < Z; ++z)
        {
            for (int y = 0; y < Y; ++y)
            {
                int x = 0;
                while (x < X)
                {
                    const int label = labelVolume[lin(z, y, x)];
                    if (label == 0)
                    {
                        ++x;
                        continue;
                    }
                    const int x0 = x;
                    while (x + 1 < X && labelVolume[lin(z, y, x + 1)] == label)
                    {
                        ++x;
                    }
                    const int x1 = x;
                    const int conflictGroup = splitHypothesis
                        ? artifacts.splitToMerged[static_cast<size_t>(label)]
                        : label;
                    rle << csvCell(frameStem) << ","
                        << hypothesis << ","
                        << label << ","
                        << conflictGroup << ","
                        << z << ","
                        << y << ","
                        << x0 << ","
                        << x1 << ","
                        << (x1 - x0 + 1) << "\n";
                    ++x;
                }
            }
        }
    };
    writeRuns("split", artifacts.splitLabels, true);
    writeRuns("merged", artifacts.mergedLabels, false);

    const fs::path pairPath = artifactDir / "same_frame_pair_features.csv";
    std::ofstream pairs(pairPath);
    if (!pairs.is_open())
    {
        throw std::runtime_error("Failed to open shadow pair CSV: " + pairPath.string());
    }
    pairs << "frame,conflict_group,merged_root_candidate_id,primary_children_in_group,"
             "daughter_a,daughter_b,separation_scaled,separation_over_root_radius,"
             "midpoint_root_distance,combined_volume_over_root,volume_balance,"
             "combined_intensity_over_root,intensity_balance,bridge_min_intensity,"
             "bridge_valley_ratio,merged_root_elongation\n";
    pairs << std::setprecision(9);
    size_t pairCount = 0;
    const float zScale = effectiveZScaling();
    for (size_t mergedLabel = 1; mergedLabel < primaryChildrenByMerged.size(); ++mergedLabel)
    {
        const auto &children = primaryChildrenByMerged[mergedLabel];
        if (children.size() < 2)
        {
            continue;
        }
        const DetectedCell &mergedRoot = artifacts.mergedCells[mergedLabel - 1];
        for (size_t i = 0; i < children.size(); ++i)
        {
            for (size_t j = i + 1; j < children.size(); ++j)
            {
                const int aLabel = children[i];
                const int bLabel = children[j];
                const DetectedCell &a = artifacts.splitCells[static_cast<size_t>(aLabel - 1)];
                const DetectedCell &b = artifacts.splitCells[static_cast<size_t>(bLabel - 1)];
                const float separation = static_cast<float>(cv::norm(a.centerScaled - b.centerScaled));
                const cv::Point3f midpoint = (a.centerScaled + b.centerScaled) * 0.5f;
                const float midpointDistance = static_cast<float>(
                    cv::norm(midpoint - mergedRoot.centerScaled));
                const float combinedVolume = static_cast<float>(a.voxelCount + b.voxelCount);
                const float volumeDenom = std::max(
                    1.0f, static_cast<float>(mergedRoot.voxelCount));
                const float volumeBalance = std::abs(static_cast<float>(a.voxelCount - b.voxelCount)) /
                                            std::max(1.0f, combinedVolume);
                const double aIntensity = a.component.sumI;
                const double bIntensity = b.component.sumI;
                const double combinedIntensity = aIntensity + bIntensity;
                const double rootIntensity = std::max(1.0e-9, mergedRoot.component.sumI);
                const double intensityBalance = std::abs(aIntensity - bIntensity) /
                                                std::max(1.0e-9, combinedIntensity);
                const cv::Point3f aVoxel(a.centerScaled.x, a.centerScaled.y,
                                         a.centerScaled.z / zScale);
                const cv::Point3f bVoxel(b.centerScaled.x, b.centerScaled.y,
                                         b.centerScaled.z / zScale);
                const float bridgeMinimum = sampleLineMinimum(volume, aVoxel, bVoxel);
                const float daughterReference = std::max(
                    1.0e-6f, std::min(a.meanIntensity, b.meanIntensity));
                const float bridgeRatio = bridgeMinimum / daughterReference;
                const float rootRadius = std::max(1.0e-6f, mergedRoot.majorRadius);
                const float rootElongation = mergedRoot.majorRadius /
                                             std::max(1.0e-6f, mergedRoot.minorRadius);

                pairs << csvCell(frameStem) << ","
                      << mergedLabel << ","
                      << mergedLabel << ","
                      << children.size() << ","
                      << aLabel << ","
                      << bLabel << ","
                      << separation << ","
                      << (separation / rootRadius) << ","
                      << midpointDistance << ","
                      << (combinedVolume / volumeDenom) << ","
                      << volumeBalance << ","
                      << (combinedIntensity / rootIntensity) << ","
                      << intensityBalance << ","
                      << bridgeMinimum << ","
                      << bridgeRatio << ","
                      << rootElongation << "\n";
                ++pairCount;
            }
        }
    }

    const fs::path metadataPath = artifactDir / "metadata.csv";
    std::ofstream metadata(metadataPath);
    if (!metadata.is_open())
    {
        throw std::runtime_error("Failed to open shadow metadata CSV: " + metadataPath.string());
    }
    metadata << "key,value\n"
             << "schema_version,3\n"
             << "frame," << csvCell(frameStem) << "\n"
             << "source_file," << csvCell(discoveredInput.front().string()) << "\n"
             << "z_slices," << Z << "\n"
             << "rows," << Y << "\n"
             << "cols," << X << "\n"
             << "z_scale," << effectiveZScaling() << "\n"
             << "seed_threshold," << artifacts.seedThreshold << "\n"
             << "mask_threshold," << artifacts.maskThreshold << "\n"
             << "split_candidates," << artifacts.splitCells.size() << "\n"
             << "primary_split_candidates," << primarySplitCandidates << "\n"
             << "merged_candidates," << artifacts.mergedCells.size() << "\n"
             << "ambiguous_groups," << ambiguousGroups << "\n"
             << "same_frame_pairs," << pairCount << "\n"
             << "legacy_filtered_watershed_cells," << legacyWatershedCells.size() << "\n"
             << "foreground_voxels," << foregroundVoxels << "\n"
             << "coordinate_order,ZYX\n"
             << "contour_encoding,uint16_0_to_65535\n";

    const fs::path readmePath = artifactDir / "README.txt";
    std::ofstream readme(readmePath);
    if (!readme.is_open())
    {
        throw std::runtime_error("Failed to open shadow README: " + readmePath.string());
    }
    readme << "Cell Lumen Ultrack shadow artifacts (schema v3)\n\n"
           << "split_labels.tif: connected seeded-watershed components; all fragments are retained.\n"
           << "merged_labels.tif: connected foreground M candidates.\n"
           << "foreground.tif: union foreground mask (0/255).\n"
           << "contours.tif: 0 interior, 32768 optional split boundary, 65535 outer boundary.\n"
           << "conflicts.csv: merged candidates and mutually exclusive split children.\n"
           << "candidate_rle.csv: lossless per-candidate masks in row-run form.\n"
           << "candidates.csv: source-seed mapping plus topology-derived primary-component status.\n"
           << "same_frame_pair_features.csv: primary A+B photometric features; these are not "
              "yet used to change tracking decisions.\n";

    ShadowExportSummary summary;
    summary.artifactDirectory = artifactDir;
    summary.zSlices = Z;
    summary.rows = Y;
    summary.cols = X;
    summary.splitCandidates = static_cast<int>(artifacts.splitCells.size());
    summary.primarySplitCandidates = primarySplitCandidates;
    summary.mergedCandidates = static_cast<int>(artifacts.mergedCells.size());
    summary.ambiguousGroups = ambiguousGroups;
    summary.foregroundVoxels = foregroundVoxels;
    std::cout << "[CellLumen Ultrack Shadow] frame=" << frameStem
              << " artifacts=" << artifactDir
              << " shape=(" << Z << "," << Y << "," << X << ")"
              << " split_candidates=" << summary.splitCandidates
              << " primary_split_candidates=" << summary.primarySplitCandidates
              << " merged_candidates=" << summary.mergedCandidates
              << " ambiguous_groups=" << summary.ambiguousGroups
              << " pair_features=" << pairCount
              << " foreground_voxels=" << summary.foregroundVoxels
              << " legacy_behavior_changed=0"
              << std::endl;
    return summary;
}

std::vector<CellLumen::DetectedCell> CellLumen::buildInitialCsvForFrame(
    const fs::path &imageFile,
    const fs::path &csvOutputPath)
{
    using Clock = std::chrono::steady_clock;
    const auto totalStart = Clock::now();
    auto lastMark = totalStart;
    auto logElapsed = [&](const std::string &stage) {
        const auto now = Clock::now();
        const double stageSeconds =
            std::chrono::duration<double>(now - lastMark).count();
        const double totalSeconds =
            std::chrono::duration<double>(now - totalStart).count();
        std::cout << "[CellLumen Timing] frame=" << imageFile.filename().string()
                  << " stage=" << stage
                  << " stage_sec=" << std::fixed << std::setprecision(6) << stageSeconds
                  << " total_sec=" << totalSeconds
                  << std::defaultfloat
                  << std::endl;
        lastMark = now;
    };

    if (!fs::exists(imageFile))
    {
        throw std::runtime_error("CellLumen frame file not found: " + imageFile.string());
    }

    activeProfile = inferDatasetProfile(imageFile);
    config.simulation.z_scaling = effectiveZScaling();
    std::cout << "[CellLumen Dataset] profile=" << activeProfile.label
              << " effective_z_scaling=" << effectiveZScaling();
    if (activeProfile.label == "hl60_sim")
    {
        std::cout << " voxel_size_xyz=(0.125,0.125,0.200)";
    }
    std::cout << std::endl;

    PathVec discoveredInput = ImageHandler::getImageFilePaths(imageFile.string(), 0, 0, config);
    if (discoveredInput.empty())
    {
        throw std::runtime_error("CellLumen input discovery returned no files.");
    }
    logElapsed("input_discovery");

    std::vector<cv::Mat> realFrame = loadCellLumenRawStack(discoveredInput.front());
    std::cout << "[CellLumen RawInput] frame=" << imageFile.filename().string()
              << " mode=no_preprocess"
              << " slices=" << realFrame.size()
              << " min=" << stackPercentile(realFrame, 0.0f, false)
              << " max=" << stackMaxValue(realFrame)
              << " mean=" << stackMeanValue(realFrame)
              << std::endl;
    config.simulation.z_slices = static_cast<int>(realFrame.size());
    logElapsed("load_raw_frame_no_preprocess");

    if (config.cell)
    {
        Ellipsoid::cellConfig = *config.cell;
        Ellipsoid::cellConfig.maxZ = static_cast<float>(realFrame.size()) - 1.0f;
    }

    const std::string frameStem = imageFile.stem().string();
    std::vector<DetectedCell> cells = detectCellsInVolume(
        realFrame, frameStem, imageFile);
    logElapsed("detect_cells");
    const bool neuralApplied = applyNeuralController(imageFile, realFrame, cells);

    std::cout << "[CellLumen Result] frame=" << imageFile.filename().string()
              << " detected_cells=" << cells.size()
              << std::endl;
    for (const auto &cell : cells)
    {
        std::cout << "  [Cell] name=" << cell.name
                  << " centerScaled=(" << cell.centerScaled.x << "," << cell.centerScaled.y << "," << cell.centerScaled.z << ")"
                  << " zCsv=" << cell.zForCsv
                  << " major=" << cell.majorRadius
                  << " minor=" << cell.minorRadius
                  << " vox=" << cell.voxelCount
                  << " meanI=" << cell.meanIntensity
                  << " top10I=" << cell.top10Intensity
                  << " shellMeanI=" << cell.shellMeanIntensity
                  << " top10MinusShell=" << cell.top10MinusShell
                  << std::endl;
    }

    if (neuralApplied) {
        fs::create_directories(csvOutputPath.parent_path());
        const fs::path pendingCsv = csvOutputPath.parent_path() /
            (csvOutputPath.filename().string() + "." +
             neuralControllerCsv.parent_path().filename().string() + ".tmp");
        try {
            fs::copy_file(neuralControllerCsv, pendingCsv);
            fs::rename(pendingCsv, csvOutputPath); // Publish only a complete CSV.
        } catch (...) {
            std::error_code ignored;
            fs::remove(pendingCsv, ignored);
            throw;
        }
    } else {
        saveInitialCsv(csvOutputPath, imageFile.filename().string(), cells);
        exportFineShapeMasks(imageFile, realFrame, cells);
    }
    try
    {
        if (!neuralApplied) saveFrameOutputs(imageFile, realFrame, cells);
    }
    catch (const std::exception &error)
    {
        // Center CSV and FineShape sidecars are the primary algorithm output
        // and were durably written above. Preview stacks are optional review
        // artifacts, so an I/O failure (most commonly a full disk) must not
        // masquerade as a detector or 3D-model crash after successful work.
        std::cerr << "[WARN] CellLumen optional preview export failed; "
                  << "csv_preserved=1 fine_shape_preserved=1 frame="
                  << imageFile.filename().string()
                  << " error=" << error.what()
                  << std::endl;
    }
    catch (...)
    {
        std::cerr << "[WARN] CellLumen optional preview export failed with "
                  << "unknown error; csv_preserved=1 fine_shape_preserved=1 frame="
                  << imageFile.filename().string()
                  << std::endl;
    }
    logElapsed("save_csv_and_preview_images");
    std::cout << "[CellLumen Timing Summary] frame=" << imageFile.filename().string()
              << " detected_cells=" << cells.size()
              << " total_sec=" << std::fixed << std::setprecision(6)
              << std::chrono::duration<double>(Clock::now() - totalStart).count()
              << std::defaultfloat
              << std::endl;
    return cells;
}

std::vector<CellLumen::DetectedCell> CellLumen::detectCellsForFrame(
    const fs::path &imageFile,
    bool printCellDetails,
    bool exportFineShape,
    bool allowNeuralController)
{
    using Clock = std::chrono::steady_clock;
    const auto totalStart = Clock::now();

    if (!fs::exists(imageFile))
    {
        throw std::runtime_error("CellLumen frame file not found: " + imageFile.string());
    }

    activeProfile = inferDatasetProfile(imageFile);
    config.simulation.z_scaling = effectiveZScaling();
    std::cout << "[CellLumen Fusion Dataset] profile=" << activeProfile.label
              << " effective_z_scaling=" << effectiveZScaling()
              << " frame=" << imageFile.filename().string()
              << std::endl;

    PathVec discoveredInput = ImageHandler::getImageFilePaths(imageFile.string(), 0, 0, config);
    if (discoveredInput.empty())
    {
        throw std::runtime_error("CellLumen input discovery returned no files.");
    }

    std::vector<cv::Mat> realFrame = loadCellLumenRawStack(discoveredInput.front());
    config.simulation.z_slices = static_cast<int>(realFrame.size());

    if (config.cell)
    {
        Ellipsoid::cellConfig = *config.cell;
        Ellipsoid::cellConfig.maxZ = static_cast<float>(realFrame.size()) - 1.0f;
    }

    const std::string frameStem = imageFile.stem().string();
    std::vector<DetectedCell> cells = detectCellsInVolume(
        realFrame, frameStem, imageFile);

    const bool neuralApplied = allowNeuralController &&
        applyNeuralController(imageFile, realFrame, cells);

    std::cout << "[CellLumen Fusion Result] frame=" << imageFile.filename().string()
              << " detected_cells=" << cells.size()
              << " total_sec=" << std::fixed << std::setprecision(6)
              << std::chrono::duration<double>(Clock::now() - totalStart).count()
              << std::defaultfloat
              << std::endl;

    if (printCellDetails)
    {
        for (const auto &cell : cells)
        {
            std::cout << "  [CellLumen Fusion Cell] name=" << cell.name
                      << " centerScaled=(" << cell.centerScaled.x << ","
                      << cell.centerScaled.y << "," << cell.centerScaled.z << ")"
                      << " major=" << cell.majorRadius
                      << " b=" << cell.bRadius
                      << " minor=" << cell.minorRadius
                      << " vox=" << cell.voxelCount
                      << " top10MinusShell=" << cell.top10MinusShell
                      << std::endl;
        }
    }

    // The default-off standalone runtime selector needs one output-free pilot
    // pass. Existing callers keep the historical export behavior through the
    // default true argument, while the pilot cannot leave mask artifacts that
    // might be mistaken for the final selected profile.
    if (exportFineShape && !neuralApplied)
    {
        exportFineShapeMasks(imageFile, realFrame, cells);
    }
    return cells;
}
