#include "IrregularBodyReconciler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace IrregularBodyReconciler
{
namespace
{

constexpr double epsilon = 1.0e-12;

struct Vec3
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vec3 operator-(const Vec3 &lhs, const Vec3 &rhs)
{
    return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

double dot(const Vec3 &lhs, const Vec3 &rhs)
{
    return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
}

double norm(const Vec3 &value)
{
    return std::sqrt(std::max(0.0, dot(value, value)));
}

double clamp01(double value)
{
    return std::max(0.0, std::min(1.0, value));
}

double distributionQuantile(std::vector<double> values, double quantile)
{
    if (values.empty()) return 0.0;
    values.erase(std::remove_if(values.begin(), values.end(), [](double value) {
                     return !std::isfinite(value);
                 }),
                 values.end());
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double boundedQuantile = clamp01(quantile);
    const double position = boundedQuantile * static_cast<double>(values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
    if (lower == upper) return values[lower];
    const double fraction = position - static_cast<double>(lower);
    return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

Vec3 normalized(const Vec3 &value)
{
    const double length = norm(value);
    if (length <= epsilon) return {};
    return {value.x / length, value.y / length, value.z / length};
}

std::size_t expectedVoxelCount(const InputView &input)
{
    if (input.zSlices <= 0 || input.rows <= 0 || input.cols <= 0)
    {
        throw std::invalid_argument("IrregularBodyReconciler requires positive volume dimensions");
    }
    if (!std::isfinite(input.zScale) || input.zScale <= 0.0)
    {
        throw std::invalid_argument("IrregularBodyReconciler requires positive finite zScale");
    }
    return static_cast<std::size_t>(input.zSlices) *
           static_cast<std::size_t>(input.rows) *
           static_cast<std::size_t>(input.cols);
}

std::size_t linearIndex(const InputView &input, int z, int y, int x)
{
    return (static_cast<std::size_t>(z) * static_cast<std::size_t>(input.rows) +
            static_cast<std::size_t>(y)) * static_cast<std::size_t>(input.cols) +
           static_cast<std::size_t>(x);
}

struct GroupAccumulator
{
    std::size_t count = 0;
    std::size_t boundaryVoxelCount = 0;
    bool touchesBoundary = false;
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    double sxx = 0.0;
    double syy = 0.0;
    double szz = 0.0;
    double sxy = 0.0;
    double sxz = 0.0;
    double syz = 0.0;
    struct Voxel
    {
        int z = 0;
        int y = 0;
        int x = 0;
    };
    std::vector<Voxel> voxels;
    int minZ = std::numeric_limits<int>::max();
    int minY = std::numeric_limits<int>::max();
    int minX = std::numeric_limits<int>::max();
    int maxZ = std::numeric_limits<int>::min();
    int maxY = std::numeric_limits<int>::min();
    int maxX = std::numeric_limits<int>::min();
};

struct EigenSystem
{
    std::array<double, 3> values{{0.0, 0.0, 0.0}};
    std::array<Vec3, 3> vectors{{Vec3{1.0, 0.0, 0.0},
                                 Vec3{0.0, 1.0, 0.0},
                                 Vec3{0.0, 0.0, 1.0}}};
};

// Small symmetric Jacobi solve keeps this pure module independent from OpenCV.
// Thirty-two sweeps are ample for the 3x3 covariance matrices used here.
EigenSystem symmetricEigenSystem(const std::array<double, 6> &covariance)
{
    double a[3][3] = {
        {covariance[0], covariance[3], covariance[4]},
        {covariance[3], covariance[1], covariance[5]},
        {covariance[4], covariance[5], covariance[2]}
    };
    double v[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}
    };

    for (int iteration = 0; iteration < 32; ++iteration)
    {
        int p = 0;
        int q = 1;
        double largest = std::abs(a[p][q]);
        for (int i = 0; i < 3; ++i)
        {
            for (int j = i + 1; j < 3; ++j)
            {
                const double magnitude = std::abs(a[i][j]);
                if (magnitude > largest)
                {
                    largest = magnitude;
                    p = i;
                    q = j;
                }
            }
        }
        if (largest <= 1.0e-14) break;

        const double angle = 0.5 * std::atan2(2.0 * a[p][q], a[q][q] - a[p][p]);
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double app = a[p][p];
        const double aqq = a[q][q];
        const double apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (int k = 0; k < 3; ++k)
        {
            if (k == p || k == q) continue;
            const double akp = a[k][p];
            const double akq = a[k][q];
            a[k][p] = a[p][k] = c * akp - s * akq;
            a[k][q] = a[q][k] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k)
        {
            const double vkp = v[k][p];
            const double vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }

    std::array<std::pair<double, Vec3>, 3> ranked{{
        {a[0][0], normalized({v[0][0], v[1][0], v[2][0]})},
        {a[1][1], normalized({v[0][1], v[1][1], v[2][1]})},
        {a[2][2], normalized({v[0][2], v[1][2], v[2][2]})}
    }};
    std::sort(ranked.begin(), ranked.end(), [](const auto &lhs, const auto &rhs) {
        return lhs.first > rhs.first;
    });

    EigenSystem result;
    for (int i = 0; i < 3; ++i)
    {
        result.values[static_cast<std::size_t>(i)] =
            std::max(0.0, ranked[static_cast<std::size_t>(i)].first);
        Vec3 axis = ranked[static_cast<std::size_t>(i)].second;
        const std::array<double, 3> absolute{{std::abs(axis.x), std::abs(axis.y), std::abs(axis.z)}};
        const int dominant = static_cast<int>(
            std::distance(absolute.begin(), std::max_element(absolute.begin(), absolute.end())));
        const double dominantValue = dominant == 0 ? axis.x : (dominant == 1 ? axis.y : axis.z);
        if (dominantValue < 0.0)
        {
            axis.x = -axis.x;
            axis.y = -axis.y;
            axis.z = -axis.z;
        }
        result.vectors[static_cast<std::size_t>(i)] = axis;
    }
    return result;
}

Vec3 candidateCenter(const CandidateView &candidate)
{
    return {candidate.centerX, candidate.centerY, candidate.centerZScaled};
}

struct BridgeMetrics
{
    bool valid = false;
    bool adaptiveReferenceUsed = false;
    double continuity = 0.0;
    double valleyRatio = 0.0;
    double robustValleyRatio = 0.0;
    double longestWeakRunFraction = 1.0;
};

double readRawIntensity(const InputView &input,
                        const GroupAccumulator::Voxel &voxel)
{
    return input.rawIntensityAt
        ? static_cast<double>(input.rawIntensityAt(voxel.z, voxel.y, voxel.x))
        : static_cast<double>((*input.rawIntensity)[
              linearIndex(input, voxel.z, voxel.y, voxel.x)]);
}

BridgeMetrics measureSupportPathBridge(
    const InputView &input,
    const Config &config,
    const CandidateView &left,
    const CandidateView &right,
    double adaptiveBackground,
    const std::vector<int> &path,
    const std::vector<GroupAccumulator::Voxel> &voxels)
{
    if (!input.rawIntensityAt && input.rawIntensity == nullptr) return {};
    const std::size_t legacyMinimumPath = static_cast<std::size_t>(
        std::max(0, config.minBridgeInteriorSamples) + 2);
    const bool shortLocalPath = path.size() < legacyMinimumPath;
    if (shortLocalPath && !config.softEvidenceV3Enabled)
        return {};
    // Sample every acquired support voxel.  This is stricter than interpolating
    // a straight segment and cannot skip a one-voxel dim neck between cells.
    const std::size_t firstStep = shortLocalPath ? 0 : 1;
    const std::size_t endStep = shortLocalPath ? path.size() : path.size() - 1;
    std::vector<double> pathRaw;
    pathRaw.reserve(path.size());
    for (const int node : path)
    {
        if (node < 0 || node >= static_cast<int>(voxels.size())) return {};
        const double raw = readRawIntensity(
            input, voxels[static_cast<std::size_t>(node)]);
        if (std::isfinite(raw)) pathRaw.push_back(raw);
    }
    if (pathRaw.empty()) return {};

    double background = 0.5 * (left.localBackground + right.localBackground);
    bool adaptiveReferenceUsed = false;
    double referenceSignal = 0.0;
    if (config.adaptiveEvidenceV4Enabled)
    {
        // Candidate means can belong to small watershed shards and occasionally
        // fall below the frame background even when the raw support between two
        // peaks is bright and continuous.  V4 therefore measures both endpoint
        // cores on the actual acquired path.  A local low tail is used only to
        // keep an overestimated global background from erasing a dim cell; it
        // cannot hide a separating valley because every path voxel is still
        // scored relative to the two endpoint cores.
        if (std::isfinite(adaptiveBackground))
        {
            background = adaptiveBackground;
        }
        else
        {
            const double lowRaw = distributionQuantile(pathRaw, 0.10);
            const double highRaw = distributionQuantile(pathRaw, 0.90);
            const double rawSpan = std::max(0.0, highRaw - lowRaw);
            const double floorPadding = std::max(
                1.0e-6,
                0.02 * std::max(rawSpan, std::abs(lowRaw) * 0.01));
            background = std::min(background, lowRaw - floorPadding);
        }

        const std::size_t endpointWindow = std::max<std::size_t>(
            1, std::min<std::size_t>(4, (path.size() + 3) / 4));
        std::vector<double> leftCoreSignals;
        std::vector<double> rightCoreSignals;
        leftCoreSignals.reserve(endpointWindow);
        rightCoreSignals.reserve(endpointWindow);
        for (std::size_t i = 0; i < endpointWindow && i < path.size(); ++i)
        {
            const double leftRaw = readRawIntensity(
                input, voxels[static_cast<std::size_t>(path[i])]);
            const double rightRaw = readRawIntensity(
                input,
                voxels[static_cast<std::size_t>(path[path.size() - 1 - i])]);
            if (std::isfinite(leftRaw))
                leftCoreSignals.push_back(std::max(0.0, leftRaw - background));
            if (std::isfinite(rightRaw))
                rightCoreSignals.push_back(std::max(0.0, rightRaw - background));
        }
        const double endpointReference = std::min(
            distributionQuantile(leftCoreSignals, 0.50),
            distributionQuantile(rightCoreSignals, 0.50));
        const double candidateReference = std::min(
            std::max(0.0, left.meanIntensity - background),
            std::max(0.0, right.meanIntensity - background));
        referenceSignal = std::max(endpointReference, candidateReference);
        if (!std::isfinite(referenceSignal) || referenceSignal <= epsilon)
        {
            std::vector<double> pathSignals;
            pathSignals.reserve(pathRaw.size());
            for (const double raw : pathRaw)
                pathSignals.push_back(std::max(0.0, raw - background));
            referenceSignal = distributionQuantile(pathSignals, 0.80);
        }
        adaptiveReferenceUsed = true;
    }
    else
    {
        const double leftSignal = std::max(0.0, left.meanIntensity - background);
        const double rightSignal = std::max(0.0, right.meanIntensity - background);
        referenceSignal = std::min(leftSignal, rightSignal);
    }
    if (!std::isfinite(referenceSignal) || referenceSignal <= epsilon) return {};

    int supported = 0;
    int measured = 0;
    int currentWeakRun = 0;
    int longestWeakRun = 0;
    double minimumSignal = std::numeric_limits<double>::infinity();
    std::vector<double> signalRatios;
    signalRatios.reserve(path.size());
    const double supportThreshold =
        referenceSignal * std::max(0.0, config.bridgeSampleThresholdFraction);

    for (std::size_t step = firstStep; step < endStep; ++step)
    {
        const int node = path[step];
        if (node < 0 || node >= static_cast<int>(voxels.size())) return {};
        const double raw = readRawIntensity(input, voxels[static_cast<std::size_t>(node)]);
        if (!std::isfinite(raw)) continue;
        const double signal = std::max(0.0, raw - background);
        minimumSignal = std::min(minimumSignal, signal);
        signalRatios.push_back(signal / referenceSignal);
        if (signal >= supportThreshold)
        {
            ++supported;
            currentWeakRun = 0;
        }
        else
        {
            ++currentWeakRun;
            longestWeakRun = std::max(longestWeakRun, currentWeakRun);
        }
        ++measured;
    }
    const int requiredMeasurements = shortLocalPath
        ? std::min(std::max(1, config.minBridgeInteriorSamples),
                   static_cast<int>(path.size()))
        : config.minBridgeInteriorSamples;
    if (measured < requiredMeasurements || !std::isfinite(minimumSignal))
    {
        return {};
    }
    return {
        true,
        adaptiveReferenceUsed,
        static_cast<double>(supported) / static_cast<double>(measured),
        minimumSignal / referenceSignal,
        distributionQuantile(signalRatios,
                             std::max(0.0, std::min(0.5,
                                 config.softEvidenceQuantile))),
        static_cast<double>(longestWeakRun) / static_cast<double>(measured)
    };
}

struct PairConnection
{
    int left = -1;
    int right = -1;
    double pathLength = std::numeric_limits<double>::infinity();
    double detourRatio = std::numeric_limits<double>::infinity();
    double axisAlignment = 0.0;
    double selectionCost = std::numeric_limits<double>::infinity();
    BridgeMetrics bridge;
    // Retained only long enough for V4 to inspect the local body thickness on
    // selected tree edges. V2/V3 never read it, preserving their decisions.
    std::vector<int> pathNodes;
};

struct DisjointSet
{
    explicit DisjointSet(int count)
        : parent(static_cast<std::size_t>(count)),
          rank(static_cast<std::size_t>(count), 0)
    {
        for (int i = 0; i < count; ++i) parent[static_cast<std::size_t>(i)] = i;
    }

    int find(int value)
    {
        int &entry = parent[static_cast<std::size_t>(value)];
        if (entry != value) entry = find(entry);
        return entry;
    }

    bool unite(int left, int right)
    {
        left = find(left);
        right = find(right);
        if (left == right) return false;
        if (rank[static_cast<std::size_t>(left)] <
            rank[static_cast<std::size_t>(right)])
        {
            std::swap(left, right);
        }
        parent[static_cast<std::size_t>(right)] = left;
        if (rank[static_cast<std::size_t>(left)] ==
            rank[static_cast<std::size_t>(right)])
        {
            ++rank[static_cast<std::size_t>(left)];
        }
        return true;
    }

    std::vector<int> parent;
    std::vector<int> rank;
};

std::size_t localIndex(int z,
                       int y,
                       int x,
                       int zCount,
                       int yCount,
                       int xCount)
{
    (void)zCount;
    return (static_cast<std::size_t>(z) * static_cast<std::size_t>(yCount) +
            static_cast<std::size_t>(y)) * static_cast<std::size_t>(xCount) +
           static_cast<std::size_t>(x);
}

struct CrossSectionMetrics
{
    bool valid = false;
    double lowerTailRatio = 0.0;
    double longestNarrowRunFraction = 1.0;
};

CrossSectionMetrics measureAdaptiveCrossSection(
    const InputView &input,
    const Config &config,
    const GroupAccumulator &group,
    double adaptiveBackground,
    const std::vector<int> &path)
{
    if (path.size() < 2 || group.voxels.empty()) return {};

    const int zCount = group.maxZ - group.minZ + 1;
    const int yCount = group.maxY - group.minY + 1;
    const int xCount = group.maxX - group.minX + 1;
    const std::size_t localVoxelCount =
        static_cast<std::size_t>(zCount) * static_cast<std::size_t>(yCount) *
        static_cast<std::size_t>(xCount);
    std::vector<int> nodeAt(localVoxelCount, -1);
    std::vector<Vec3> physical(group.voxels.size());
    for (std::size_t node = 0; node < group.voxels.size(); ++node)
    {
        const GroupAccumulator::Voxel &voxel = group.voxels[node];
        nodeAt[localIndex(voxel.z - group.minZ,
                          voxel.y - group.minY,
                          voxel.x - group.minX,
                          zCount, yCount, xCount)] = static_cast<int>(node);
        physical[node] = {
            static_cast<double>(voxel.x),
            static_cast<double>(voxel.y),
            static_cast<double>(voxel.z) * input.zScale
        };
    }

    std::vector<double> pathSteps;
    pathSteps.reserve(path.size() - 1);
    for (std::size_t index = 1; index < path.size(); ++index)
    {
        if (path[index - 1] < 0 || path[index] < 0 ||
            path[index - 1] >= static_cast<int>(physical.size()) ||
            path[index] >= static_cast<int>(physical.size()))
        {
            return {};
        }
        pathSteps.push_back(norm(
            physical[static_cast<std::size_t>(path[index])] -
            physical[static_cast<std::size_t>(path[index - 1])]));
    }
    const double slabHalfThickness = distributionQuantile(pathSteps, 0.50);
    if (!std::isfinite(slabHalfThickness) || slabHalfThickness <= epsilon)
        return {};

    const std::array<std::array<int, 3>, 6> neighborOffsets{{
        {{0, 0, -1}}, {{0, 0, 1}}, {{0, -1, 0}},
        {{0, 1, 0}}, {{-1, 0, 0}}, {{1, 0, 0}}
    }};
    std::vector<unsigned int> visited(group.voxels.size(), 0u);
    unsigned int visitStamp = 0u;
    std::vector<double> sectionAreas;
    std::vector<double> sectionMasses;
    sectionAreas.reserve(path.size());
    sectionMasses.reserve(path.size());
    const std::size_t tangentWindow = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::ceil(
               std::sqrt(static_cast<double>(path.size())))));

    for (std::size_t pathIndex = 0; pathIndex < path.size(); ++pathIndex)
    {
        const int centerNode = path[pathIndex];
        const std::size_t before = pathIndex > tangentWindow
            ? pathIndex - tangentWindow : 0;
        const std::size_t after = std::min(
            path.size() - 1, pathIndex + tangentWindow);
        Vec3 tangent = normalized(
            physical[static_cast<std::size_t>(path[after])] -
            physical[static_cast<std::size_t>(path[before])]);
        if (norm(tangent) <= epsilon)
        {
            tangent = normalized(
                physical[static_cast<std::size_t>(path[after])] -
                physical[static_cast<std::size_t>(centerNode)]);
        }
        if (norm(tangent) <= epsilon) return {};

        ++visitStamp;
        if (visitStamp == 0u)
        {
            std::fill(visited.begin(), visited.end(), 0u);
            ++visitStamp;
        }
        std::queue<int> queue;
        queue.push(centerNode);
        visited[static_cast<std::size_t>(centerNode)] = visitStamp;
        double area = 0.0;
        double mass = 0.0;
        const Vec3 centerPoint = physical[static_cast<std::size_t>(centerNode)];
        while (!queue.empty())
        {
            const int node = queue.front();
            queue.pop();
            const GroupAccumulator::Voxel &voxel =
                group.voxels[static_cast<std::size_t>(node)];
            const double axialOffset = std::abs(dot(
                physical[static_cast<std::size_t>(node)] - centerPoint,
                tangent));
            if (axialOffset > slabHalfThickness + epsilon) continue;
            area += 1.0;
            const double raw = readRawIntensity(input, voxel);
            if (std::isfinite(raw))
            {
                const double background = std::isfinite(adaptiveBackground)
                    ? adaptiveBackground : 0.0;
                mass += std::max(0.0, raw - background);
            }
            for (const auto &offset : neighborOffsets)
            {
                const int nz = voxel.z + offset[0];
                const int ny = voxel.y + offset[1];
                const int nx = voxel.x + offset[2];
                if (nz < group.minZ || nz > group.maxZ ||
                    ny < group.minY || ny > group.maxY ||
                    nx < group.minX || nx > group.maxX)
                {
                    continue;
                }
                const int neighbor = nodeAt[localIndex(
                    nz - group.minZ, ny - group.minY, nx - group.minX,
                    zCount, yCount, xCount)];
                if (neighbor < 0 ||
                    visited[static_cast<std::size_t>(neighbor)] == visitStamp)
                {
                    continue;
                }
                const double neighborAxialOffset = std::abs(dot(
                    physical[static_cast<std::size_t>(neighbor)] - centerPoint,
                    tangent));
                if (neighborAxialOffset > slabHalfThickness + epsilon) continue;
                visited[static_cast<std::size_t>(neighbor)] = visitStamp;
                queue.push(neighbor);
            }
        }
        sectionAreas.push_back(area);
        sectionMasses.push_back(mass);
    }

    const std::size_t endpointWindow = std::max<std::size_t>(
        1, std::min<std::size_t>(
               path.size() / 3,
               static_cast<std::size_t>(std::ceil(
                   std::sqrt(static_cast<double>(path.size()))))));
    std::vector<double> leftAreas(sectionAreas.begin(),
                                  sectionAreas.begin() + endpointWindow);
    std::vector<double> rightAreas(sectionAreas.end() - endpointWindow,
                                   sectionAreas.end());
    std::vector<double> leftMasses(sectionMasses.begin(),
                                   sectionMasses.begin() + endpointWindow);
    std::vector<double> rightMasses(sectionMasses.end() - endpointWindow,
                                    sectionMasses.end());
    const double referenceArea = std::min(
        distributionQuantile(leftAreas, 0.50),
        distributionQuantile(rightAreas, 0.50));
    const double referenceMass = std::min(
        distributionQuantile(leftMasses, 0.50),
        distributionQuantile(rightMasses, 0.50));
    if (referenceArea <= epsilon || referenceMass <= epsilon) return {};

    const std::size_t interiorBegin = path.size() > 2 * endpointWindow
        ? endpointWindow : 0;
    const std::size_t interiorEnd = path.size() > 2 * endpointWindow
        ? path.size() - endpointWindow : path.size();
    std::vector<double> ratios;
    ratios.reserve(interiorEnd - interiorBegin);
    for (std::size_t index = interiorBegin; index < interiorEnd; ++index)
    {
        const double areaRatio = sectionAreas[index] / referenceArea;
        const double massRatio = sectionMasses[index] / referenceMass;
        ratios.push_back(std::sqrt(
            std::max(0.0, areaRatio) * std::max(0.0, massRatio)));
    }
    if (ratios.empty()) return {};

    // Average a data-sized lower tail rather than requiring every single
    // section to pass. This ignores an isolated acquisition hole while still
    // exposing the sustained taper-and-neck profile between two broad cells.
    std::vector<double> rankedRatios = ratios;
    std::sort(rankedRatios.begin(), rankedRatios.end());
    const std::size_t lowerTailCount = std::max<std::size_t>(
        1, std::min<std::size_t>(
               rankedRatios.size(),
               static_cast<std::size_t>(std::ceil(
                   std::sqrt(static_cast<double>(rankedRatios.size()))))));
    double lowerTailSum = 0.0;
    for (std::size_t index = 0; index < lowerTailCount; ++index)
        lowerTailSum += rankedRatios[index];
    const double lowerTailRatio =
        lowerTailSum / static_cast<double>(lowerTailCount);

    const double narrowThreshold = std::max(
        0.0, config.minBridgeValleyRatio);
    int currentNarrowRun = 0;
    int longestNarrowRun = 0;
    for (const double ratio : ratios)
    {
        if (ratio < narrowThreshold)
        {
            ++currentNarrowRun;
            longestNarrowRun = std::max(longestNarrowRun, currentNarrowRun);
        }
        else
        {
            currentNarrowRun = 0;
        }
    }
    return {
        true,
        lowerTailRatio,
        static_cast<double>(longestNarrowRun) /
            static_cast<double>(ratios.size())
    };
}

std::vector<PairConnection> buildSupportConnections(
    const InputView &input,
    const Config &config,
    const GroupAccumulator &group,
    const std::vector<const CandidateView *> &candidates,
    double adaptiveBackground,
    const Vec3 &principal)
{
    std::vector<PairConnection> connections;
    if (candidates.size() < 2 || group.voxels.empty()) return connections;

    const int zCount = group.maxZ - group.minZ + 1;
    const int yCount = group.maxY - group.minY + 1;
    const int xCount = group.maxX - group.minX + 1;
    const std::size_t localVoxelCount =
        static_cast<std::size_t>(zCount) * static_cast<std::size_t>(yCount) *
        static_cast<std::size_t>(xCount);
    std::vector<int> nodeAt(localVoxelCount, -1);
    for (std::size_t node = 0; node < group.voxels.size(); ++node)
    {
        const auto &voxel = group.voxels[node];
        nodeAt[localIndex(voxel.z - group.minZ,
                          voxel.y - group.minY,
                          voxel.x - group.minX,
                          zCount, yCount, xCount)] = static_cast<int>(node);
    }

    std::vector<int> anchors(candidates.size(), -1);
    for (std::size_t candidateIndex = 0; candidateIndex < candidates.size(); ++candidateIndex)
    {
        const Vec3 center = candidateCenter(*candidates[candidateIndex]);
        double bestDistance = std::numeric_limits<double>::infinity();
        for (std::size_t node = 0; node < group.voxels.size(); ++node)
        {
            const auto &voxel = group.voxels[node];
            const Vec3 point{static_cast<double>(voxel.x),
                             static_cast<double>(voxel.y),
                             static_cast<double>(voxel.z) * input.zScale};
            const double distance = dot(point - center, point - center);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                anchors[candidateIndex] = static_cast<int>(node);
            }
        }
    }

    const std::array<std::array<int, 3>, 6> neighborOffsets{{
        {{0, 0, -1}}, {{0, 0, 1}}, {{0, -1, 0}},
        {{0, 1, 0}}, {{-1, 0, 0}}, {{1, 0, 0}}
    }};
    const double infinity = std::numeric_limits<double>::infinity();
    for (std::size_t source = 0; source < candidates.size(); ++source)
    {
        if (anchors[source] < 0) continue;
        std::vector<double> distance(group.voxels.size(), infinity);
        std::vector<int> previous(group.voxels.size(), -1);
        using QueueEntry = std::pair<double, int>;
        std::priority_queue<QueueEntry,
                            std::vector<QueueEntry>,
                            std::greater<QueueEntry>> queue;
        distance[static_cast<std::size_t>(anchors[source])] = 0.0;
        queue.emplace(0.0, anchors[source]);
        while (!queue.empty())
        {
            const auto current = queue.top();
            queue.pop();
            if (current.first > distance[static_cast<std::size_t>(current.second)] + epsilon)
                continue;
            const auto &voxel = group.voxels[static_cast<std::size_t>(current.second)];
            for (const auto &offset : neighborOffsets)
            {
                const int nz = voxel.z + offset[0];
                const int ny = voxel.y + offset[1];
                const int nx = voxel.x + offset[2];
                if (nz < group.minZ || nz > group.maxZ ||
                    ny < group.minY || ny > group.maxY ||
                    nx < group.minX || nx > group.maxX)
                    continue;
                const int neighbor = nodeAt[localIndex(
                    nz - group.minZ, ny - group.minY, nx - group.minX,
                    zCount, yCount, xCount)];
                if (neighbor < 0) continue;
                const double edgeLength = offset[0] == 0 ? 1.0 : input.zScale;
                const double proposed = current.first + edgeLength;
                if (proposed + epsilon >= distance[static_cast<std::size_t>(neighbor)])
                    continue;
                distance[static_cast<std::size_t>(neighbor)] = proposed;
                previous[static_cast<std::size_t>(neighbor)] = current.second;
                queue.emplace(proposed, neighbor);
            }
        }

        for (std::size_t target = source + 1; target < candidates.size(); ++target)
        {
            PairConnection connection;
            connection.left = static_cast<int>(source);
            connection.right = static_cast<int>(target);
            const int targetAnchor = anchors[target];
            if (targetAnchor < 0 ||
                !std::isfinite(distance[static_cast<std::size_t>(targetAnchor)]))
            {
                connections.push_back(connection);
                continue;
            }
            connection.pathLength = distance[static_cast<std::size_t>(targetAnchor)];
            const Vec3 delta = candidateCenter(*candidates[target]) -
                               candidateCenter(*candidates[source]);
            const double straightDistance = norm(delta);
            if (straightDistance > epsilon)
            {
                connection.detourRatio = connection.pathLength / straightDistance;
                connection.axisAlignment = std::abs(dot(normalized(delta), principal));
            }
            std::vector<int> path;
            for (int node = targetAnchor; node >= 0;
                 node = previous[static_cast<std::size_t>(node)])
            {
                path.push_back(node);
                if (node == anchors[source]) break;
            }
            if (path.empty() || path.back() != anchors[source])
            {
                connection.pathLength = infinity;
                connections.push_back(connection);
                continue;
            }
            std::reverse(path.begin(), path.end());
            if (config.adaptiveEvidenceV4Enabled)
                connection.pathNodes = path;
            connection.bridge = measureSupportPathBridge(
                input, config, *candidates[source], *candidates[target],
                adaptiveBackground, path, group.voxels);
            connection.selectionCost = connection.pathLength;
            if (config.softEvidenceV3Enabled)
            {
                // Prefer a nearby bright local route, while still letting the
                // support-path distance dominate tree topology.  This avoids
                // choosing a short dim shortcut when a mildly longer branch
                // has much denser measured signal.
                const double continuityPenalty = connection.bridge.valid
                    ? 1.0 - clamp01(connection.bridge.continuity)
                    : 4.0;
                const double valleyPenalty = connection.bridge.valid
                    ? 1.0 - clamp01(connection.bridge.robustValleyRatio)
                    : 4.0;
                const double weakRunPenalty = connection.bridge.valid
                    ? clamp01(connection.bridge.longestWeakRunFraction)
                    : 4.0;
                const double detourPenalty = std::isfinite(connection.detourRatio)
                    ? std::max(0.0, connection.detourRatio - 1.0)
                    : 4.0;
                connection.selectionCost *=
                    1.0 + 0.75 * continuityPenalty + 0.30 * valleyPenalty +
                    0.35 * weakRunPenalty + 0.10 * detourPenalty;
            }
            connections.push_back(connection);
        }
    }
    return connections;
}

} // namespace

Result evaluate(const InputView &input, const Config &config)
{
    Result result;
    if (!config.enabled) return result;

    const std::size_t voxelCount = expectedVoxelCount(input);
    if (input.splitLabels == nullptr || input.mergedLabels == nullptr ||
        input.splitCandidates == nullptr || input.mergedCandidates == nullptr)
    {
        throw std::invalid_argument("IrregularBodyReconciler received a null required view");
    }
    if (input.splitLabels->size() != voxelCount || input.mergedLabels->size() != voxelCount)
    {
        throw std::invalid_argument("IrregularBodyReconciler label volume size mismatch");
    }
    if (!input.rawIntensityAt && input.rawIntensity != nullptr &&
        input.rawIntensity->size() != voxelCount)
    {
        throw std::invalid_argument("IrregularBodyReconciler raw intensity size mismatch");
    }

    std::map<int, GroupAccumulator> accumulators;
    for (int z = 0; z < input.zSlices; ++z)
    {
        for (int y = 0; y < input.rows; ++y)
        {
            for (int x = 0; x < input.cols; ++x)
            {
                const int label = (*input.mergedLabels)[linearIndex(input, z, y, x)];
                if (label <= 0) continue;
                GroupAccumulator &group = accumulators[label];
                const double px = static_cast<double>(x);
                const double py = static_cast<double>(y);
                const double pz = static_cast<double>(z) * input.zScale;
                ++group.count;
                const bool boundaryVoxel =
                    x == 0 || x == input.cols - 1 ||
                    y == 0 || y == input.rows - 1 ||
                    z == 0 || z == input.zSlices - 1;
                group.touchesBoundary = group.touchesBoundary || boundaryVoxel;
                if (boundaryVoxel) ++group.boundaryVoxelCount;
                group.sx += px;
                group.sy += py;
                group.sz += pz;
                group.sxx += px * px;
                group.syy += py * py;
                group.szz += pz * pz;
                group.sxy += px * py;
                group.sxz += px * pz;
                group.syz += py * pz;
                group.minZ = std::min(group.minZ, z);
                group.minY = std::min(group.minY, y);
                group.minX = std::min(group.minX, x);
                group.maxZ = std::max(group.maxZ, z);
                group.maxY = std::max(group.maxY, y);
                group.maxX = std::max(group.maxX, x);

                // Keep only the compact local support required by the path
                // audit.  One extra voxel records that the explicit limit was
                // exceeded without retaining an unexpectedly giant component.
                const std::size_t pathLimit = config.maxSupportVoxelsForPath > 0
                    ? static_cast<std::size_t>(config.maxSupportVoxelsForPath)
                    : std::numeric_limits<std::size_t>::max();
                if (group.voxels.size() <= pathLimit)
                {
                    group.voxels.push_back({z, y, x});
                }
            }
        }
    }

    std::map<int, std::vector<const CandidateView *>> primaryCandidates;
    for (const CandidateView &candidate : *input.splitCandidates)
    {
        if (candidate.primary && candidate.mergedLabel > 0)
        {
            primaryCandidates[candidate.mergedLabel].push_back(&candidate);
        }
    }
    std::set<int> mergedCandidateLabels;
    for (const CandidateView &candidate : *input.mergedCandidates)
    {
        const int label = candidate.mergedLabel > 0
            ? candidate.mergedLabel
            : candidate.splitLabel;
        if (label > 0) mergedCandidateLabels.insert(label);
    }

    for (const auto &entry : accumulators)
    {
        const int mergedLabel = entry.first;
        const GroupAccumulator &accumulator = entry.second;
        GroupDecision decision;
        decision.mergedLabel = mergedLabel;
        GroupMetrics &metrics = decision.metrics;
        metrics.supportVoxelCount = accumulator.count;
        metrics.touchesBoundary = accumulator.touchesBoundary;
        metrics.boundaryContactFraction = accumulator.count > 0
            ? static_cast<double>(accumulator.boundaryVoxelCount) /
                  static_cast<double>(accumulator.count)
            : 0.0;

        std::vector<const CandidateView *> candidates = primaryCandidates[mergedLabel];
        std::map<int, const CandidateView *> uniqueBySeed;
        for (const CandidateView *candidate : candidates)
        {
            const int key = candidate->sourceSeedLabel > 0
                ? candidate->sourceSeedLabel
                : candidate->splitLabel;
            uniqueBySeed.emplace(key, candidate);
        }
        candidates.clear();
        for (const auto &candidate : uniqueBySeed) candidates.push_back(candidate.second);
        metrics.primarySeedCount = static_cast<int>(candidates.size());

        double adaptiveBackground = std::numeric_limits<double>::quiet_NaN();
        if (config.adaptiveEvidenceV4Enabled &&
            (input.rawIntensityAt || input.rawIntensity != nullptr) &&
            accumulator.voxels.size() == accumulator.count)
        {
            // The surrounding one-voxel shell supplies the local space/noise
            // level requested by the image itself.  This is the key distinction
            // between a dim but dense cell tail and two bright cells joined by
            // a foreground-mask accident: a real bridge stays elevated above
            // its immediate shell, while an accidental neck falls back into it.
            const std::array<std::array<int, 3>, 6> shellOffsets{{
                {{0, 0, -1}}, {{0, 0, 1}}, {{0, -1, 0}},
                {{0, 1, 0}}, {{-1, 0, 0}}, {{1, 0, 0}}
            }};
            std::vector<double> shellRaw;
            shellRaw.reserve(accumulator.voxels.size());
            for (const GroupAccumulator::Voxel &voxel : accumulator.voxels)
            {
                for (const auto &offset : shellOffsets)
                {
                    const int nz = voxel.z + offset[0];
                    const int ny = voxel.y + offset[1];
                    const int nx = voxel.x + offset[2];
                    if (nz < 0 || nz >= input.zSlices ||
                        ny < 0 || ny >= input.rows ||
                        nx < 0 || nx >= input.cols)
                    {
                        continue;
                    }
                    if ((*input.mergedLabels)[linearIndex(input, nz, ny, nx)] ==
                        mergedLabel)
                    {
                        continue;
                    }
                    const GroupAccumulator::Voxel shellVoxel{nz, ny, nx};
                    const double raw = readRawIntensity(input, shellVoxel);
                    if (std::isfinite(raw)) shellRaw.push_back(raw);
                }
            }
            metrics.localShellSamples = static_cast<int>(shellRaw.size());
            if (!shellRaw.empty())
            {
                adaptiveBackground = distributionQuantile(shellRaw, 0.50);
                metrics.localShellBackground = adaptiveBackground;
            }
        }

        if (accumulator.count > 0)
        {
            const double inverse = 1.0 / static_cast<double>(accumulator.count);
            metrics.geometricCenter = {{
                accumulator.sx * inverse,
                accumulator.sy * inverse,
                accumulator.sz * inverse
            }};
            const std::size_t boundingBoxVoxels =
                static_cast<std::size_t>(accumulator.maxZ - accumulator.minZ + 1) *
                static_cast<std::size_t>(accumulator.maxY - accumulator.minY + 1) *
                static_cast<std::size_t>(accumulator.maxX - accumulator.minX + 1);
            metrics.boundingBoxOccupancy = boundingBoxVoxels > 0
                ? static_cast<double>(accumulator.count) /
                      static_cast<double>(boundingBoxVoxels)
                : 0.0;

            // V3's one center comes only from current-frame image evidence.
            // Positive background-corrected intensity on the acquired support
            // biases a tadpole toward its bright large head, but produces the
            // ordinary midpoint for a uniform long body.
            if (config.softEvidenceV3Enabled &&
                (input.rawIntensityAt || input.rawIntensity != nullptr) &&
                accumulator.voxels.size() == accumulator.count)
            {
                double backgroundSum = 0.0;
                int backgroundCount = 0;
                for (const CandidateView *candidate : candidates)
                {
                    if (!std::isfinite(candidate->localBackground)) continue;
                    backgroundSum += candidate->localBackground;
                    ++backgroundCount;
                }
                const double background = backgroundCount > 0
                    ? backgroundSum / static_cast<double>(backgroundCount)
                    : 0.0;
                double massX = 0.0;
                double massY = 0.0;
                double massZ = 0.0;
                for (const GroupAccumulator::Voxel &voxel : accumulator.voxels)
                {
                    const double raw = readRawIntensity(input, voxel);
                    if (!std::isfinite(raw)) continue;
                    const double mass = std::max(0.0, raw - background);
                    metrics.positiveIntensityMass += mass;
                    massX += mass * static_cast<double>(voxel.x);
                    massY += mass * static_cast<double>(voxel.y);
                    massZ += mass * static_cast<double>(voxel.z) * input.zScale;
                }
                if (std::isfinite(metrics.positiveIntensityMass) &&
                    metrics.positiveIntensityMass > epsilon)
                {
                    const double inverseMass = 1.0 / metrics.positiveIntensityMass;
                    metrics.intensityMassCenter = {{
                        massX * inverseMass,
                        massY * inverseMass,
                        massZ * inverseMass
                    }};
                    metrics.intensityMassCenterValid = true;
                }
            }
        }

        if (metrics.primarySeedCount < config.minPrimarySeeds)
            decision.reasonBits |= ReasonTooFewPrimarySeeds;
        if (config.maxPrimarySeeds > 0 && metrics.primarySeedCount > config.maxPrimarySeeds)
            decision.reasonBits |= ReasonTooManyPrimarySeeds;
        if (config.rejectBoundaryContact && metrics.touchesBoundary &&
            !config.adaptiveEvidenceV4Enabled)
            decision.reasonBits |= ReasonBoundaryContact;
        if (metrics.supportVoxelCount < static_cast<std::size_t>(std::max(1, config.minSupportVoxels)))
            decision.reasonBits |= ReasonTooFewSupportVoxels;
        if (mergedCandidateLabels.count(mergedLabel) == 0)
            decision.reasonBits |= ReasonMissingMergedCandidate;

        if (accumulator.count > 0)
        {
            const double inverse = 1.0 / static_cast<double>(accumulator.count);
            const double mx = accumulator.sx * inverse;
            const double my = accumulator.sy * inverse;
            const double mz = accumulator.sz * inverse;
            metrics.covariance = {{
                std::max(0.0, accumulator.sxx * inverse - mx * mx),
                std::max(0.0, accumulator.syy * inverse - my * my),
                std::max(0.0, accumulator.szz * inverse - mz * mz),
                accumulator.sxy * inverse - mx * my,
                accumulator.sxz * inverse - mx * mz,
                accumulator.syz * inverse - my * mz
            }};
            const EigenSystem eigen = symmetricEigenSystem(metrics.covariance);
            metrics.eigenvalues = eigen.values;
            metrics.principalAxis = {{
                eigen.vectors[0].x,
                eigen.vectors[0].y,
                eigen.vectors[0].z
            }};
            if (metrics.eigenvalues[0] <= config.minPcaVariance)
            {
                if (!config.softEvidenceV3Enabled)
                    decision.reasonBits |= ReasonPcaDegenerate;
            }
            else
            {
                metrics.elongation = std::sqrt(
                    metrics.eigenvalues[0] /
                    std::max(config.minPcaVariance, metrics.eigenvalues[1]));
                if (!config.softEvidenceV3Enabled &&
                    metrics.elongation < config.minMergedElongation)
                    decision.reasonBits |= ReasonInsufficientElongation;
            }

            const Vec3 principal{
                metrics.principalAxis[0],
                metrics.principalAxis[1],
                metrics.principalAxis[2]
            };

            metrics.minSeedAxisAlignment = 0.0;
            metrics.meanSeedAxisAlignment = 0.0;
            metrics.minBridgeContinuity = 0.0;
            metrics.minBridgeValleyRatio = 0.0;
            metrics.maxBridgePathDetourRatio = 0.0;
            const int requiredConnections = std::max(0, metrics.primarySeedCount - 1);
            if (config.maxSupportVoxelsForPath > 0 &&
                metrics.supportVoxelCount >
                    static_cast<std::size_t>(config.maxSupportVoxelsForPath))
            {
                decision.reasonBits |= ReasonTooManySupportVoxels;
            }
            else if (requiredConnections > 0)
            {
                // Curved cells cannot be audited by sorting peaks on one PCA
                // axis and drawing straight chords.  Build all pair paths only
                // inside measured support, then select the shortest tree that
                // connects every primary peak exactly once.
                std::vector<PairConnection> connections = buildSupportConnections(
                    input, config, accumulator, candidates,
                    adaptiveBackground, principal);
                std::sort(connections.begin(), connections.end(),
                          [&config](const PairConnection &lhs,
                                    const PairConnection &rhs) {
                    const double lhsCost = config.softEvidenceV3Enabled
                        ? lhs.selectionCost : lhs.pathLength;
                    const double rhsCost = config.softEvidenceV3Enabled
                        ? rhs.selectionCost : rhs.pathLength;
                    if (std::abs(lhsCost - rhsCost) > epsilon)
                        return lhsCost < rhsCost;
                    if (lhs.left != rhs.left) return lhs.left < rhs.left;
                    return lhs.right < rhs.right;
                });

                DisjointSet sets(metrics.primarySeedCount);
                int selectedConnections = 0;
                double alignmentSum = 0.0;
                std::vector<double> bridgeContinuities;
                std::vector<double> bridgeValleys;
                std::vector<double> bridgeDetours;
                std::vector<double> bridgeWeakRuns;
                std::vector<double> bridgeCrossSectionLowerTails;
                std::vector<double> bridgeCrossSectionNarrowRuns;
                metrics.minSeedAxisAlignment = 1.0;
                metrics.minBridgeContinuity = 1.0;
                metrics.minBridgeValleyRatio = 1.0;
                for (const PairConnection &connection : connections)
                {
                    if (!std::isfinite(connection.pathLength) ||
                        !sets.unite(connection.left, connection.right))
                    {
                        continue;
                    }
                    ++selectedConnections;
                    metrics.selectedBridges = selectedConnections;
                    metrics.totalTreePathLength += connection.pathLength;
                    alignmentSum += connection.axisAlignment;
                    metrics.minSeedAxisAlignment = std::min(
                        metrics.minSeedAxisAlignment, connection.axisAlignment);
                    metrics.maxBridgePathDetourRatio = std::max(
                        metrics.maxBridgePathDetourRatio, connection.detourRatio);
                    if (std::isfinite(connection.detourRatio))
                        bridgeDetours.push_back(connection.detourRatio);
                    if (connection.bridge.valid)
                    {
                        ++metrics.evaluatedBridges;
                        if (connection.bridge.adaptiveReferenceUsed)
                            ++metrics.adaptiveReferenceBridges;
                        metrics.minBridgeContinuity = std::min(
                            metrics.minBridgeContinuity, connection.bridge.continuity);
                        metrics.minBridgeValleyRatio = std::min(
                            metrics.minBridgeValleyRatio, connection.bridge.valleyRatio);
                        bridgeContinuities.push_back(connection.bridge.continuity);
                        bridgeValleys.push_back(config.softEvidenceV3Enabled
                            ? connection.bridge.robustValleyRatio
                            : connection.bridge.valleyRatio);
                        bridgeWeakRuns.push_back(
                            connection.bridge.longestWeakRunFraction);

                        CrossSectionMetrics crossSection;
                        if (config.adaptiveEvidenceV4Enabled)
                        {
                            crossSection = measureAdaptiveCrossSection(
                                input, config, accumulator,
                                adaptiveBackground, connection.pathNodes);
                            if (crossSection.valid)
                            {
                                ++metrics.adaptiveCrossSectionBridges;
                                bridgeCrossSectionLowerTails.push_back(
                                    crossSection.lowerTailRatio);
                                bridgeCrossSectionNarrowRuns.push_back(
                                    crossSection.longestNarrowRunFraction);
                                const bool weakCrossSection =
                                    crossSection.lowerTailRatio <
                                        config.minBridgeValleyRatio ||
                                    crossSection.longestNarrowRunFraction >
                                        clamp01(
                                            config.softEvidenceMaxWeakRunFraction);
                                if (weakCrossSection)
                                    ++metrics.adaptiveCrossSectionWeakBridges;
                                if (crossSection.lowerTailRatio <
                                    std::max(0.0,
                                        config.minBridgeValleyRatio * 0.85))
                                {
                                    ++metrics
                                        .adaptiveCrossSectionCatastrophicBridges;
                                }
                            }
                        }

                        if (config.softEvidenceV3Enabled)
                        {
                            const double maxWeakRun = clamp01(
                                config.softEvidenceMaxWeakRunFraction);
                            bool strong =
                                connection.bridge.continuity >=
                                    config.minBridgeContinuity &&
                                connection.bridge.robustValleyRatio >=
                                    config.minBridgeValleyRatio &&
                                connection.detourRatio <=
                                    config.maxBridgePathDetourRatio &&
                                connection.bridge.longestWeakRunFraction <= maxWeakRun;
                            if (!strong) ++metrics.weakBridges;

                            // A weak edge may be carried by the rest of a
                            // well-supported group.  These derived lower floors
                            // reject only an edge with virtually no image
                            // support, not an ordinary local dip or bend.
                            const double weakContinuityFloor =
                                clamp01(config.minBridgeContinuity * 0.35);
                            const double weakValleyFloor =
                                std::max(0.0, config.minBridgeValleyRatio * 0.20);
                            const double weakDetourCeiling =
                                std::max(config.maxBridgePathDetourRatio,
                                         config.maxBridgePathDetourRatio * 2.0);
                            const double weakRunCeiling =
                                std::min(1.0, std::max(maxWeakRun,
                                                      maxWeakRun * 2.0));
                            const bool catastrophicContinuity =
                                connection.bridge.continuity < weakContinuityFloor ||
                                connection.bridge.longestWeakRunFraction >
                                    weakRunCeiling;
                            const bool catastrophicValley =
                                connection.bridge.robustValleyRatio < weakValleyFloor;
                            const bool catastrophicDetour =
                                !std::isfinite(connection.detourRatio) ||
                                connection.detourRatio > weakDetourCeiling;
                            if (config.adaptiveEvidenceV4Enabled)
                            {
                                if (catastrophicContinuity || catastrophicValley ||
                                    catastrophicDetour)
                                {
                                    ++metrics.catastrophicBridges;
                                }
                            }
                            else
                            {
                                if (catastrophicContinuity)
                                    decision.reasonBits |= ReasonWeakBridgeContinuity;
                                if (catastrophicValley)
                                    decision.reasonBits |= ReasonDeepBridgeValley;
                                if (catastrophicDetour)
                                    decision.reasonBits |= ReasonExcessiveBridgeDetour;
                            }
                        }
                    }
                    else
                    {
                        metrics.minBridgeContinuity = 0.0;
                        metrics.minBridgeValleyRatio = 0.0;
                        if (config.softEvidenceV3Enabled)
                        {
                            ++metrics.weakBridges;
                            ++metrics.unavailableBridges;
                        }
                    }
                    if (selectedConnections == requiredConnections) break;
                }

                if (selectedConnections > 0)
                {
                    metrics.meanSeedAxisAlignment =
                        alignmentSum / static_cast<double>(selectedConnections);
                }
                if (selectedConnections != requiredConnections)
                    decision.reasonBits |= ReasonBridgePathUnavailable;
                metrics.measuredBridgeFraction = requiredConnections > 0
                    ? static_cast<double>(metrics.evaluatedBridges) /
                          static_cast<double>(requiredConnections)
                    : 0.0;
                if (metrics.evaluatedBridges != requiredConnections)
                {
                    const double unavailableFraction = requiredConnections > 0
                        ? static_cast<double>(metrics.unavailableBridges) /
                              static_cast<double>(requiredConnections)
                        : 1.0;
                    // V4 treats one unmeasurable edge like other weak evidence
                    // only when the rest of a many-edge body is measured.  A
                    // two-peak body with no raw bridge, or a group whose
                    // unavailable fraction exceeds the existing weak-edge
                    // budget, is still rejected.
                    if (!config.adaptiveEvidenceV4Enabled ||
                        metrics.evaluatedBridges == 0 ||
                        unavailableFraction > clamp01(
                            config.softEvidenceMaxWeakBridgeFraction) + epsilon)
                    {
                        decision.reasonBits |= ReasonRawIntensityUnavailable;
                    }
                }

                if (!config.softEvidenceV3Enabled)
                {
                    if (metrics.meanSeedAxisAlignment < config.minSeedAxisAlignment)
                        decision.reasonBits |= ReasonSeedAxisMismatch;
                    if (metrics.minBridgeContinuity < config.minBridgeContinuity)
                        decision.reasonBits |= ReasonWeakBridgeContinuity;
                    if (metrics.minBridgeValleyRatio < config.minBridgeValleyRatio)
                        decision.reasonBits |= ReasonDeepBridgeValley;
                    if (metrics.maxBridgePathDetourRatio >
                        config.maxBridgePathDetourRatio)
                    {
                        decision.reasonBits |= ReasonExcessiveBridgeDetour;
                    }
                }
                else
                {
                    const double evidenceQuantile = std::max(
                        0.0, std::min(0.5, config.softEvidenceQuantile));
                    metrics.bridgeContinuityQuantile = distributionQuantile(
                        bridgeContinuities, evidenceQuantile);
                    metrics.bridgeValleyQuantile = distributionQuantile(
                        bridgeValleys, evidenceQuantile);
                    metrics.bridgeDetourQuantile = distributionQuantile(
                        bridgeDetours, 1.0 - evidenceQuantile);
                    metrics.bridgeWeakRunQuantile = distributionQuantile(
                        bridgeWeakRuns, 1.0 - evidenceQuantile);
                    metrics.bridgeCrossSectionLowerTailQuantile =
                        distributionQuantile(
                            bridgeCrossSectionLowerTails, evidenceQuantile);
                    metrics.bridgeCrossSectionNarrowRunQuantile =
                        distributionQuantile(
                            bridgeCrossSectionNarrowRuns,
                            1.0 - evidenceQuantile);
                    metrics.weakBridgeFraction = requiredConnections > 0
                        ? static_cast<double>(metrics.weakBridges) /
                              static_cast<double>(requiredConnections)
                        : 0.0;
                    metrics.supportVoxelsPerTreeLength =
                        metrics.totalTreePathLength > epsilon
                        ? static_cast<double>(metrics.supportVoxelCount) /
                              metrics.totalTreePathLength
                        : 0.0;

                    const double maxWeakFraction = clamp01(
                        config.softEvidenceMaxWeakBridgeFraction);
                    const int allowedWeakBridges = static_cast<int>(std::floor(
                        maxWeakFraction * static_cast<double>(requiredConnections) +
                        epsilon));
                    if (metrics.weakBridges > allowedWeakBridges)
                        decision.reasonBits |= ReasonTooManyWeakBridges;
                    if (config.adaptiveEvidenceV4Enabled)
                    {
                        int allowedCrossSectionWeakBridges =
                            allowedWeakBridges;
                        if (requiredConnections >= 4)
                        {
                            // Cross-section evidence has an independent,
                            // sublinear uncertainty budget. Raw bridge gaps do
                            // not inherit it. Thus one local acquisition hole
                            // can survive in a many-arm body without making a
                            // missing raw bridge acceptable.
                            const int adaptiveCrossSectionBudget = std::max(
                                1,
                                static_cast<int>(std::floor(std::sqrt(
                                    static_cast<double>(
                                        requiredConnections)))) - 1);
                            allowedCrossSectionWeakBridges = std::max(
                                allowedCrossSectionWeakBridges,
                                adaptiveCrossSectionBudget);
                        }
                        const int unavailableCrossSections = std::max(
                            0, requiredConnections -
                                   metrics.adaptiveCrossSectionBridges);
                        const int uncertainCrossSections =
                            metrics.adaptiveCrossSectionWeakBridges +
                            unavailableCrossSections;
                        if (uncertainCrossSections >
                            allowedCrossSectionWeakBridges)
                            decision.reasonBits |= ReasonTooManyWeakBridges;
                        if (metrics
                                .adaptiveCrossSectionCatastrophicBridges > 0)
                        {
                            decision.reasonBits |= ReasonWeakBridgeContinuity;
                        }
                    }

                    const double densityTarget = std::max(
                        epsilon,
                        config.softEvidenceMinSupportVoxelsPerTreeLength);
                    // Density participates continuously in the score.  Only a
                    // nearly one-voxel accidental bridge gets this hard floor.
                    if (config.softEvidenceMinSupportVoxelsPerTreeLength > 0.0 &&
                        metrics.supportVoxelsPerTreeLength < densityTarget * 0.25)
                    {
                        decision.reasonBits |= ReasonSparseConnectedSupport;
                    }

                    const auto lowerTargetScore = [](double value, double target) {
                        return target > epsilon ? clamp01(value / target) : 1.0;
                    };
                    const auto upperTargetScore = [](double value, double target) {
                        if (target <= epsilon) return value <= epsilon ? 1.0 : 0.0;
                        if (value <= target) return 1.0;
                        return clamp01(target / value);
                    };
                    const double continuityScore = lowerTargetScore(
                        metrics.bridgeContinuityQuantile,
                        config.minBridgeContinuity);
                    const double valleyScore = lowerTargetScore(
                        metrics.bridgeValleyQuantile,
                        config.minBridgeValleyRatio);
                    const double detourScore = upperTargetScore(
                        metrics.bridgeDetourQuantile,
                        config.maxBridgePathDetourRatio);
                    const double weakRunScore = upperTargetScore(
                        metrics.bridgeWeakRunQuantile,
                        clamp01(config.softEvidenceMaxWeakRunFraction));
                    const double treeDensityScore = lowerTargetScore(
                        metrics.supportVoxelsPerTreeLength,
                        config.softEvidenceMinSupportVoxelsPerTreeLength);
                    const double boundingDensityScore = lowerTargetScore(
                        metrics.boundingBoxOccupancy,
                        config.softEvidenceMinBoundingBoxOccupancy);
                    const double multiSeedComplexity = clamp01(
                        static_cast<double>(metrics.primarySeedCount - 2) / 3.0);
                    const double complexDensityScore = std::sqrt(
                        std::max(0.0, treeDensityScore * boundingDensityScore));
                    metrics.supportDensityScore =
                        (1.0 - multiSeedComplexity) * treeDensityScore +
                        multiSeedComplexity * complexDensityScore;
                    const double strongEdgeScore =
                        1.0 - clamp01(metrics.weakBridgeFraction);
                    if (config.adaptiveEvidenceV4Enabled)
                    {
                        const double crossSectionScore = lowerTargetScore(
                            metrics.bridgeCrossSectionLowerTailQuantile,
                            config.minBridgeValleyRatio);
                        const double crossSectionRunScore = upperTargetScore(
                            metrics.bridgeCrossSectionNarrowRunQuantile,
                            clamp01(config.softEvidenceMaxWeakRunFraction));
                        metrics.groupEvidenceScore =
                            0.20 * continuityScore +
                            0.12 * valleyScore +
                            0.12 * detourScore +
                            0.10 * weakRunScore +
                            0.14 * metrics.supportDensityScore +
                            0.10 * strongEdgeScore +
                            0.08 * clamp01(metrics.measuredBridgeFraction) +
                            0.10 * crossSectionScore +
                            0.04 * crossSectionRunScore;
                        const double elongationTarget = std::max(
                            1.0 + epsilon, config.minMergedElongation);
                        const double elongationEvidence = clamp01(
                            (metrics.elongation - 1.0) /
                            (elongationTarget - 1.0));
                        const double branchComplexityEvidence = clamp01(
                            static_cast<double>(metrics.primarySeedCount - 2) /
                            6.0);
                        metrics.shapeAmbiguityScore = std::max(
                            elongationEvidence, branchComplexityEvidence);
                        metrics.groupEvidenceScore *=
                            1.0 - clamp01(
                                config.adaptiveEvidenceShapeAmbiguityWeight) *
                                (1.0 - metrics.shapeAmbiguityScore);
                        const double axialDominance = clamp01(std::abs(
                            metrics.principalAxis[2]));
                        const double axialSeedComplexity = clamp01(
                            static_cast<double>(metrics.primarySeedCount - 1) /
                            3.0);
                        const double axialCrowding =
                            std::pow(axialDominance, 4.0) *
                            axialSeedComplexity * elongationEvidence;
                        metrics.axialSamplingConfidence =
                            1.0 - clamp01(
                                config.adaptiveEvidenceAxialCrowdingWeight) *
                                axialCrowding;
                        metrics.groupEvidenceScore *=
                            metrics.axialSamplingConfidence;
                        if (metrics.touchesBoundary)
                        {
                            const double contactSeverity = clamp01(
                                0.5 + 4.0 * metrics.boundaryContactFraction);
                            metrics.boundaryEvidenceMultiplier = 1.0 -
                                clamp01(config.adaptiveEvidenceBoundaryPenalty) *
                                    contactSeverity;
                            metrics.groupEvidenceScore *=
                                metrics.boundaryEvidenceMultiplier;
                        }
                        if (metrics.catastrophicBridges > 0)
                            decision.reasonBits |= ReasonWeakBridgeContinuity;
                    }
                    else
                    {
                        metrics.groupEvidenceScore =
                            0.28 * continuityScore +
                            0.16 * valleyScore +
                            0.16 * detourScore +
                            0.14 * weakRunScore +
                            0.18 * metrics.supportDensityScore +
                            0.08 * strongEdgeScore;
                    }
                    if (metrics.groupEvidenceScore <
                        clamp01(config.softEvidenceMinGroupScore))
                    {
                        decision.reasonBits |= ReasonLowGroupEvidence;
                    }
                }
            }
        }

        const std::uint32_t commonBlockingReasons =
            ReasonTooFewPrimarySeeds |
            ReasonTooManyPrimarySeeds |
            ReasonBoundaryContact |
            ReasonTooFewSupportVoxels |
            ReasonRawIntensityUnavailable |
            ReasonMissingMergedCandidate |
            ReasonTooManySupportVoxels |
            ReasonBridgePathUnavailable;
        const std::uint32_t blockingReasons = config.softEvidenceV3Enabled
            ? commonBlockingReasons |
                  ReasonWeakBridgeContinuity |
                  ReasonDeepBridgeValley |
                  ReasonExcessiveBridgeDetour |
                  ReasonSparseConnectedSupport |
                  ReasonTooManyWeakBridges |
                  ReasonLowGroupEvidence
            : commonBlockingReasons |
                  ReasonPcaDegenerate |
                  ReasonInsufficientElongation |
                  ReasonSeedAxisMismatch |
                  ReasonWeakBridgeContinuity |
                  ReasonDeepBridgeValley |
                  ReasonExcessiveBridgeDetour;
        if ((decision.reasonBits & blockingReasons) == 0)
        {
            decision.recommendedChoice = Choice::UseMergedBody;
            decision.reasonBits |= ReasonMergeSupported;
            ++result.recommendedMergedGroups;
            if (config.apply && !config.diagnosticOnly)
            {
                decision.appliedChoice = Choice::UseMergedBody;
                ++result.appliedMergedGroups;
            }
            else if (config.diagnosticOnly)
            {
                decision.reasonBits |= ReasonDiagnosticOnly;
            }
            else
            {
                decision.reasonBits |= ReasonApplyDisabled;
            }
        }
        result.groups.push_back(std::move(decision));
    }

    return result;
}

} // namespace IrregularBodyReconciler
