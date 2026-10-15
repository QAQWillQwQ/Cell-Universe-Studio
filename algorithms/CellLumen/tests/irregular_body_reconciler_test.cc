#include "IrregularBodyReconciler.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{

int failures = 0;

void expect(bool condition, const char *message)
{
    if (!condition)
    {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Fixture
{
    int z = 5;
    int y = 15;
    int x = 15;
    double zScale = 2.0;
    std::vector<int> split;
    std::vector<int> merged;
    std::vector<float> raw;
    std::vector<IrregularBodyReconciler::CandidateView> splitCandidates;
    std::vector<IrregularBodyReconciler::CandidateView> mergedCandidates;

    Fixture(int zSlices = 5,
            int rows = 15,
            int cols = 15,
            double physicalZScale = 2.0)
        : z(zSlices),
          y(rows),
          x(cols),
          zScale(physicalZScale),
          split(static_cast<std::size_t>(z * y * x), 0),
          merged(static_cast<std::size_t>(z * y * x), 0),
          raw(static_cast<std::size_t>(z * y * x), 0.0f)
    {
    }

    std::size_t index(int zz, int yy, int xx) const
    {
        return (static_cast<std::size_t>(zz) * static_cast<std::size_t>(y) +
                static_cast<std::size_t>(yy)) * static_cast<std::size_t>(x) +
               static_cast<std::size_t>(xx);
    }

    IrregularBodyReconciler::InputView view() const
    {
        IrregularBodyReconciler::InputView input;
        input.zSlices = z;
        input.rows = y;
        input.cols = x;
        input.zScale = zScale;
        input.splitLabels = &split;
        input.mergedLabels = &merged;
        input.rawIntensity = &raw;
        input.splitCandidates = &splitCandidates;
        input.mergedCandidates = &mergedCandidates;
        return input;
    }
};

IrregularBodyReconciler::CandidateView seed(int splitLabel,
                                            int sourceSeed,
                                            int mergedLabel,
                                            double x,
                                            double y,
                                            double zScaled)
{
    IrregularBodyReconciler::CandidateView candidate;
    candidate.splitLabel = splitLabel;
    candidate.sourceSeedLabel = sourceSeed;
    candidate.mergedLabel = mergedLabel;
    candidate.primary = true;
    candidate.sourceVoxelFraction = 1.0;
    candidate.centerX = x;
    candidate.centerY = y;
    candidate.centerZScaled = zScaled;
    candidate.voxelCount = 20;
    candidate.meanIntensity = 100.0;
    candidate.localBackground = 0.0;
    return candidate;
}

Fixture diagonalBody()
{
    Fixture fixture;
    int splitLabel = 1;
    for (int coordinate = 3; coordinate <= 11; ++coordinate)
    {
        for (int zz = 1; zz <= 3; ++zz)
        {
            for (int offset = -1; offset <= 1; ++offset)
            {
                const int yy = coordinate + offset;
                const int xx = coordinate;
                const std::size_t index = fixture.index(zz, yy, xx);
                fixture.merged[index] = 1;
                fixture.split[index] = splitLabel;
                fixture.raw[index] = 100.0f;
            }
        }
        if (coordinate == 5 || coordinate == 8) ++splitLabel;
    }
    fixture.splitCandidates = {
        seed(1, 1, 1, 4.0, 4.0, 4.0),
        seed(2, 2, 1, 7.0, 7.0, 4.0),
        seed(3, 3, 1, 10.0, 10.0, 4.0)
    };
    auto merged = seed(1, 0, 1, 7.0, 7.0, 4.0);
    merged.primary = false;
    fixture.mergedCandidates = {merged};
    return fixture;
}

Fixture bentBody()
{
    Fixture fixture;
    // An L-shaped acquired body.  Its two endpoints are brightly connected,
    // but the straight chord between them crosses background.  This reproduces
    // the failure mode seen in curved MDA231 cells without loading a TIFF.
    for (int xx = 3; xx <= 10; ++xx)
    {
        for (int zz = 1; zz <= 3; ++zz)
        {
            for (int width = -1; width <= 1; ++width)
            {
                const std::size_t index = fixture.index(zz, 3 + width, xx);
                fixture.merged[index] = 1;
                fixture.split[index] = xx <= 7 ? 1 : 2;
                fixture.raw[index] = 100.0f;
            }
        }
    }
    for (int yy = 4; yy <= 11; ++yy)
    {
        for (int zz = 1; zz <= 3; ++zz)
        {
            for (int width = -1; width <= 1; ++width)
            {
                const std::size_t index = fixture.index(zz, yy, 10 + width);
                fixture.merged[index] = 1;
                fixture.split[index] = 2;
                fixture.raw[index] = 100.0f;
            }
        }
    }
    fixture.splitCandidates = {
        seed(1, 1, 1, 3.0, 3.0, 4.0),
        seed(2, 2, 1, 10.0, 11.0, 4.0)
    };
    auto merged = seed(1, 0, 1, 8.0, 6.0, 4.0);
    merged.primary = false;
    fixture.mergedCandidates = {merged};
    return fixture;
}

Fixture branchedBody()
{
    Fixture fixture;
    // Three local arms form one bright T body.  No single global PCA axis can
    // align with all three seeds, while each arm has a short bright path to the
    // junction.  This is the V3 branch case that V2 intentionally keeps split.
    for (int xx = 3; xx <= 11; ++xx)
    {
        for (int zz = 1; zz <= 3; ++zz)
        {
            for (int width = -1; width <= 1; ++width)
            {
                const std::size_t index = fixture.index(zz, 7 + width, xx);
                fixture.merged[index] = 1;
                fixture.split[index] = xx < 7 ? 1 : 2;
                fixture.raw[index] = 100.0f;
            }
        }
    }
    for (int yy = 3; yy <= 7; ++yy)
    {
        for (int zz = 1; zz <= 3; ++zz)
        {
            for (int width = -1; width <= 1; ++width)
            {
                const std::size_t index = fixture.index(zz, yy, 7 + width);
                fixture.merged[index] = 1;
                fixture.split[index] = 3;
                fixture.raw[index] = 100.0f;
            }
        }
    }
    fixture.splitCandidates = {
        seed(1, 1, 1, 3.0, 7.0, 4.0),
        seed(2, 2, 1, 11.0, 7.0, 4.0),
        seed(3, 3, 1, 7.0, 3.0, 4.0)
    };
    auto merged = seed(1, 0, 1, 7.0, 6.0, 4.0);
    merged.primary = false;
    fixture.mergedCandidates = {merged};
    return fixture;
}

Fixture headHeavyBody()
{
    Fixture fixture;
    for (int xx = 2; xx <= 12; ++xx)
    {
        for (int zz = 1; zz <= 3; ++zz)
        {
            for (int yy = 6; yy <= 8; ++yy)
            {
                const std::size_t index = fixture.index(zz, yy, xx);
                fixture.merged[index] = 1;
                fixture.split[index] = xx <= 6 ? 1 : 2;
                fixture.raw[index] = xx <= 5 ? 100.0f : 40.0f;
            }
        }
    }
    fixture.splitCandidates = {
        seed(1, 1, 1, 4.0, 7.0, 4.0),
        seed(2, 2, 1, 10.0, 7.0, 4.0)
    };
    auto merged = seed(1, 0, 1, 7.0, 7.0, 4.0);
    merged.primary = false;
    fixture.mergedCandidates = {merged};
    return fixture;
}

Fixture broadBodiesWithShortNeck()
{
    Fixture fixture(5, 23, 33, 2.0);
    const auto addBody = [&fixture](int centerX, int splitLabel) {
        for (int zz = 1; zz <= 3; ++zz)
        {
            for (int yy = 5; yy <= 17; ++yy)
            {
                for (int xx = centerX - 6; xx <= centerX + 6; ++xx)
                {
                    const int dx = xx - centerX;
                    const int dy = yy - 11;
                    const int dz = (zz - 2) * 2;
                    if (dx * dx + dy * dy + dz * dz > 36) continue;
                    const std::size_t index = fixture.index(zz, yy, xx);
                    fixture.merged[index] = 1;
                    fixture.split[index] = splitLabel;
                    fixture.raw[index] = 100.0f;
                }
            }
        }
    };
    addBody(8, 1);
    addBody(24, 2);
    // The raw centerline is perfectly bright, so a centerline-only audit
    // cannot distinguish this accidental halo contact from one long body.
    for (int xx = 14; xx <= 18; ++xx)
    {
        const std::size_t index = fixture.index(2, 11, xx);
        fixture.merged[index] = 1;
        fixture.split[index] = xx <= 16 ? 1 : 2;
        fixture.raw[index] = 100.0f;
    }
    fixture.splitCandidates = {
        seed(1, 1, 1, 8.0, 11.0, 4.0),
        seed(2, 2, 1, 24.0, 11.0, 4.0)
    };
    auto merged = seed(1, 0, 1, 16.0, 11.0, 4.0);
    merged.primary = false;
    fixture.mergedCandidates = {merged};
    return fixture;
}

Fixture thinTailBody()
{
    Fixture fixture(5, 23, 33, 2.0);
    for (int zz = 1; zz <= 3; ++zz)
    {
        for (int yy = 5; yy <= 17; ++yy)
        {
            for (int xx = 2; xx <= 14; ++xx)
            {
                const int dx = xx - 8;
                const int dy = yy - 11;
                const int dz = (zz - 2) * 2;
                if (dx * dx + dy * dy + dz * dz > 36) continue;
                const std::size_t index = fixture.index(zz, yy, xx);
                fixture.merged[index] = 1;
                fixture.split[index] = 1;
                fixture.raw[index] = 100.0f;
            }
        }
    }
    for (int xx = 14; xx <= 29; ++xx)
    {
        for (int yy = 10; yy <= 12; ++yy)
        {
            const std::size_t index = fixture.index(2, yy, xx);
            fixture.merged[index] = 1;
            fixture.split[index] = 2;
            fixture.raw[index] = 65.0f;
        }
    }
    fixture.splitCandidates = {
        seed(1, 1, 1, 8.0, 11.0, 4.0),
        seed(2, 2, 1, 27.0, 11.0, 4.0)
    };
    auto merged = seed(1, 0, 1, 14.0, 11.0, 4.0);
    merged.primary = false;
    fixture.mergedCandidates = {merged};
    return fixture;
}

IrregularBodyReconciler::Config permissiveConfig()
{
    IrregularBodyReconciler::Config config;
    config.enabled = true;
    config.diagnosticOnly = false;
    config.apply = true;
    config.minSupportVoxels = 20;
    config.minMergedElongation = 1.5;
    config.minSeedAxisAlignment = 0.75;
    config.minBridgeContinuity = 0.75;
    config.minBridgeValleyRatio = 0.50;
    return config;
}

} // namespace

int main()
{
    using namespace IrregularBodyReconciler;

    Fixture diagonal = diagonalBody();
    Config disabled;
    const Result disabledResult = evaluate(diagonal.view(), disabled);
    expect(disabledResult.groups.empty(), "default disabled path performs no scan");

    Config applyConfig = permissiveConfig();
    const Result accepted = evaluate(diagonal.view(), applyConfig);
    expect(accepted.groups.size() == 1, "one merged label produces one decision");
    expect(accepted.recommendedMergedGroups == 1 && accepted.appliedMergedGroups == 1,
           "supported elongated body is recommended and applied");
    expect(accepted.groups.front().appliedChoice == Choice::UseMergedBody,
           "continuous multi-peak body uses merged hypothesis");
    expect(accepted.groups.front().metrics.covariance[3] > 1.0,
           "full covariance retains diagonal XY cross term");
    expect(std::abs(accepted.groups.front().metrics.principalAxis[0]) > 0.55 &&
           std::abs(accepted.groups.front().metrics.principalAxis[1]) > 0.55,
           "PCA principal axis follows diagonal body instead of world axis");
    expect(accepted.groups.front().metrics.minBridgeContinuity > 0.99,
           "bright body has continuous raw bridge");

    Fixture bent = bentBody();
    Config bentConfig = applyConfig;
    bentConfig.minMergedElongation = 1.10;
    bentConfig.minSeedAxisAlignment = 0.25;
    const Result bentResult = evaluate(bent.view(), bentConfig);
    expect(bentResult.groups.front().appliedChoice == Choice::UseMergedBody,
           "curved bright body is joined through measured support path");
    expect(bentResult.groups.front().metrics.maxBridgePathDetourRatio > 1.15,
           "curved path records detour instead of pretending it is straight");
    expect(bentResult.groups.front().metrics.minBridgeContinuity > 0.99,
           "curved support path remains fully bright");

    Fixture branch = branchedBody();
    Config strictGlobalPca = applyConfig;
    strictGlobalPca.minMergedElongation = 3.0;
    strictGlobalPca.minSeedAxisAlignment = 0.95;
    const Result v2Branch = evaluate(branch.view(), strictGlobalPca);
    expect(v2Branch.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "V2 retains its global PCA hard-gate behavior");

    Config v3BranchConfig = strictGlobalPca;
    v3BranchConfig.softEvidenceV3Enabled = true;
    v3BranchConfig.softEvidenceMinSupportVoxelsPerTreeLength = 1.0;
    const Result v3Branch = evaluate(branch.view(), v3BranchConfig);
    expect(v3Branch.groups.front().appliedChoice == Choice::UseMergedBody,
           "V3 joins a bright branch through local support without global PCA gate");
    expect(!hasReason(v3Branch.groups.front(), ReasonInsufficientElongation) &&
           !hasReason(v3Branch.groups.front(), ReasonSeedAxisMismatch),
           "V3 reports PCA only as geometry, not a branch-blocking reason");
    expect(v3Branch.groups.front().metrics.selectedBridges == 2 &&
           v3Branch.groups.front().metrics.weakBridges == 0,
           "V3 records a fully supported local branch tree");
    expect(v3Branch.groups.front().metrics.groupEvidenceScore > 0.95,
           "bright branch has high fused group evidence");

    Fixture oneWeakBranch = branchedBody();
    for (int zz = 1; zz <= 3; ++zz)
    {
        for (int yy = 3; yy <= 6; ++yy)
        {
            for (int xx = 6; xx <= 8; ++xx)
            {
                oneWeakBranch.raw[oneWeakBranch.index(zz, yy, xx)] = 40.0f;
            }
        }
    }
    Config weakToleranceConfig = v3BranchConfig;
    weakToleranceConfig.minBridgeValleyRatio = 0.50;
    weakToleranceConfig.softEvidenceMaxWeakBridgeFraction = 0.50;
    const Result oneWeakResult = evaluate(oneWeakBranch.view(), weakToleranceConfig);
    expect(oneWeakResult.groups.front().appliedChoice == Choice::UseMergedBody,
           "V3 tolerates one locally dim branch when the group remains supported");
    expect(oneWeakResult.groups.front().metrics.weakBridges == 1,
           "weak branch is counted instead of silently treated as strong");

    Fixture allWeakBranch = branchedBody();
    for (std::size_t index = 0; index < allWeakBranch.raw.size(); ++index)
    {
        if (allWeakBranch.merged[index] == 1) allWeakBranch.raw[index] = 40.0f;
    }
    const Result allWeakResult = evaluate(allWeakBranch.view(), weakToleranceConfig);
    expect(allWeakResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "V3 does not let weak-edge tolerance consume the whole tree");
    expect(hasReason(allWeakResult.groups.front(), ReasonTooManyWeakBridges),
           "too many weak branches have an explicit group reason");

    Fixture headHeavy = headHeavyBody();
    Config headConfig = applyConfig;
    headConfig.softEvidenceV3Enabled = true;
    headConfig.softEvidenceMinSupportVoxelsPerTreeLength = 1.0;
    const Result headResult = evaluate(headHeavy.view(), headConfig);
    expect(headResult.groups.front().metrics.intensityMassCenterValid,
           "V3 derives one center from measured support intensity mass");
    expect(headResult.groups.front().metrics.intensityMassCenter[0] + 0.5 <
               headResult.groups.front().metrics.geometricCenter[0],
           "head-heavy body center moves toward its bright large head");

    Fixture invalidCandidateReference = diagonalBody();
    for (auto &candidate : invalidCandidateReference.splitCandidates)
    {
        candidate.meanIntensity = 50.0;
        candidate.localBackground = 150.0;
    }
    Config invalidReferenceV3 = headConfig;
    const Result invalidReferenceV3Result = evaluate(
        invalidCandidateReference.view(), invalidReferenceV3);
    expect(hasReason(invalidReferenceV3Result.groups.front(),
                     ReasonRawIntensityUnavailable),
           "V3 preserves its candidate-mean raw-reference hard failure");
    Config invalidReferenceV4 = invalidReferenceV3;
    invalidReferenceV4.adaptiveEvidenceV4Enabled = true;
    const Result invalidReferenceV4Result = evaluate(
        invalidCandidateReference.view(), invalidReferenceV4);
    expect(invalidReferenceV4Result.groups.front().appliedChoice ==
               Choice::UseMergedBody,
           "V4 measures continuous raw support when candidate mean is stale");
    expect(invalidReferenceV4Result.groups.front().metrics.adaptiveReferenceBridges == 2,
           "V4 records endpoint-derived bridge references");

    Config crossSectionV4 = headConfig;
    crossSectionV4.adaptiveEvidenceV4Enabled = true;
    crossSectionV4.minBridgeValleyRatio = 0.35;
    crossSectionV4.softEvidenceMaxWeakBridgeFraction = 0.0;
    crossSectionV4.softEvidenceMinGroupScore = 0.80;
    Fixture shortNeck = broadBodiesWithShortNeck();
    const Result shortNeckResult = evaluate(shortNeck.view(), crossSectionV4);
    expect(shortNeckResult.groups.front().metrics.minBridgeContinuity > 0.99,
           "short-neck fixture proves centerline brightness alone is insufficient");
    expect(shortNeckResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "V4 keeps two broad bodies joined only through a narrow bright neck");
    expect(shortNeckResult.groups.front().metrics
               .bridgeCrossSectionLowerTailQuantile <
               crossSectionV4.minBridgeValleyRatio,
           "V4 exposes endpoint-normalized short-neck cross-section evidence");

    Fixture thinTail = thinTailBody();
    const Result thinTailResult = evaluate(thinTail.view(), crossSectionV4);
    expect(thinTailResult.groups.front().appliedChoice == Choice::UseMergedBody,
           "V4 keeps a naturally thin tail attached to one broad head");
    expect(thinTailResult.groups.front().metrics
               .bridgeCrossSectionLowerTailQuantile >=
               crossSectionV4.minBridgeValleyRatio,
           "thin tail uses its own endpoint thickness instead of head width");

    Fixture manyPeaks = diagonalBody();
    manyPeaks.splitCandidates.clear();
    for (int coordinate = 3; coordinate <= 11; ++coordinate)
    {
        manyPeaks.splitCandidates.push_back(seed(
            coordinate - 2,
            coordinate - 2,
            1,
            static_cast<double>(coordinate),
            static_cast<double>(coordinate),
            4.0));
    }
    Config oldPeakCap = headConfig;
    oldPeakCap.maxPrimarySeeds = 8;
    const Result oldPeakCapResult = evaluate(manyPeaks.view(), oldPeakCap);
    expect(hasReason(oldPeakCapResult.groups.front(), ReasonTooManyPrimarySeeds),
           "legacy configured seed cap still blocks a nine-peak body");
    Config adaptivePeakCap = oldPeakCap;
    adaptivePeakCap.adaptiveEvidenceV4Enabled = true;
    adaptivePeakCap.maxPrimarySeeds = 16;
    const Result adaptivePeakCapResult = evaluate(manyPeaks.view(), adaptivePeakCap);
    expect(adaptivePeakCapResult.groups.front().appliedChoice == Choice::UseMergedBody,
           "V4 can join more than eight peaks when the support tree stays bright");
    expect(adaptivePeakCapResult.groups.front().metrics.selectedBridges == 8,
           "many-peak V4 body is supported by a complete local tree");

    Fixture axialManyPeaks(17, 15, 15, 2.0);
    for (int zz = 1; zz <= 15; ++zz)
    {
        for (int yy = 6; yy <= 8; ++yy)
        {
            for (int xx = 6; xx <= 8; ++xx)
            {
                const std::size_t index = axialManyPeaks.index(zz, yy, xx);
                axialManyPeaks.merged[index] = 1;
                axialManyPeaks.split[index] = (zz + 1) / 2;
                axialManyPeaks.raw[index] = 100.0f;
            }
        }
    }
    for (int zz = 1, label = 1; zz <= 15; zz += 2, ++label)
    {
        axialManyPeaks.splitCandidates.push_back(seed(
            label, label, 1, 7.0, 7.0,
            static_cast<double>(zz) * axialManyPeaks.zScale));
    }
    auto axialMerged = seed(1, 0, 1, 7.0, 7.0, 16.0);
    axialMerged.primary = false;
    axialManyPeaks.mergedCandidates = {axialMerged};
    Config axialCrowdingV4 = adaptivePeakCap;
    axialCrowdingV4.softEvidenceMinGroupScore = 0.84;
    const Result axialCrowdingV4Result = evaluate(
        axialManyPeaks.view(), axialCrowdingV4);
    expect(axialCrowdingV4Result.groups.front().appliedChoice ==
               Choice::KeepLegacySeeds,
           "V4 preserves many centers in an axially crowded low-resolution body");
    expect(axialCrowdingV4Result.groups.front().metrics.axialSamplingConfidence < 0.80,
           "axial crowding produces a continuous confidence penalty");

    Fixture shortEdge = headHeavyBody();
    shortEdge.splitCandidates[0].centerX = 6.0;
    shortEdge.splitCandidates[1].centerX = 7.0;
    const Result v2ShortEdge = evaluate(shortEdge.view(), applyConfig);
    expect(hasReason(v2ShortEdge.groups.front(), ReasonRawIntensityUnavailable),
           "V2 keeps its minimum interior-sample requirement");
    Config v3ShortConfig = headConfig;
    v3ShortConfig.minBridgeValleyRatio = 0.35;
    const Result v3ShortEdge = evaluate(shortEdge.view(), v3ShortConfig);
    expect(v3ShortEdge.groups.front().appliedChoice == Choice::UseMergedBody,
           "V3 measures very close duplicate peaks on their local support voxels");
    expect(v3ShortEdge.groups.front().metrics.evaluatedBridges == 1,
           "short V3 bridge still has raw image evidence");

    Config detourConfig = bentConfig;
    detourConfig.maxBridgePathDetourRatio = 1.05;
    const Result detourResult = evaluate(bent.view(), detourConfig);
    expect(detourResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "excessive support detour keeps original centers");
    expect(hasReason(detourResult.groups.front(), ReasonExcessiveBridgeDetour),
           "detour rejection has explicit reason bit");

    Config supportLimitConfig = bentConfig;
    supportLimitConfig.maxSupportVoxelsForPath = 20;
    const Result supportLimitResult = evaluate(bent.view(), supportLimitConfig);
    expect(supportLimitResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "oversized support refuses local path allocation");
    expect(hasReason(supportLimitResult.groups.front(), ReasonTooManySupportVoxels),
           "support allocation guard has explicit reason bit");

    Config diagnostic = applyConfig;
    diagnostic.diagnosticOnly = true;
    const Result diagnosticResult = evaluate(diagonal.view(), diagnostic);
    expect(diagnosticResult.groups.front().recommendedChoice == Choice::UseMergedBody,
           "diagnostic mode still reports merge recommendation");
    expect(diagnosticResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "diagnostic mode cannot remove legacy centers");
    expect(hasReason(diagnosticResult.groups.front(), ReasonDiagnosticOnly),
           "diagnostic decision carries reason bit");

    Fixture valley = diagonalBody();
    for (int zz = 1; zz <= 3; ++zz)
    {
        for (int yy = 6; yy <= 9; ++yy)
        {
            for (int xx = 6; xx <= 9; ++xx)
            {
                valley.raw[valley.index(zz, yy, xx)] = 0.0f;
            }
        }
    }
    const Result valleyResult = evaluate(valley.view(), applyConfig);
    expect(valleyResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "deep raw valley keeps every original center");
    expect(hasReason(valleyResult.groups.front(), ReasonWeakBridgeContinuity) ||
           hasReason(valleyResult.groups.front(), ReasonDeepBridgeValley),
           "valley rejection explains brightness failure");

    Fixture boundary = diagonalBody();
    for (int zz = 1; zz <= 3; ++zz)
    {
        boundary.merged[boundary.index(zz, 7, 0)] = 1;
        boundary.split[boundary.index(zz, 7, 0)] = 1;
        boundary.raw[boundary.index(zz, 7, 0)] = 100.0f;
    }
    const Result boundaryResult = evaluate(boundary.view(), applyConfig);
    expect(boundaryResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "boundary-connected support stays conservative");
    expect(hasReason(boundaryResult.groups.front(), ReasonBoundaryContact),
           "boundary rejection has explicit reason bit");
    Config softBoundaryV4 = headConfig;
    softBoundaryV4.adaptiveEvidenceV4Enabled = true;
    softBoundaryV4.adaptiveEvidenceBoundaryPenalty = 0.08;
    softBoundaryV4.softEvidenceMinGroupScore = 0.80;
    const Result softBoundaryV4Result = evaluate(boundary.view(), softBoundaryV4);
    expect(softBoundaryV4Result.groups.front().appliedChoice == Choice::UseMergedBody,
           "V4 treats one cropped face as uncertainty instead of a hard veto");
    expect(softBoundaryV4Result.groups.front().metrics.boundaryEvidenceMultiplier < 1.0,
           "V4 records the continuous boundary evidence penalty");

    Fixture round;
    const int centerX = 7;
    const int centerY = 7;
    const int centerZ = 2;
    for (int zz = 0; zz < round.z; ++zz)
    {
        for (int yy = 0; yy < round.y; ++yy)
        {
            for (int xx = 0; xx < round.x; ++xx)
            {
                const double dx = xx - centerX;
                const double dy = yy - centerY;
                const double dz = (zz - centerZ) * round.zScale;
                if (dx * dx + dy * dy + dz * dz > 9.0) continue;
                round.merged[round.index(zz, yy, xx)] = 1;
                round.split[round.index(zz, yy, xx)] = xx < centerX ? 1 : 2;
                round.raw[round.index(zz, yy, xx)] = 100.0f;
            }
        }
    }
    round.splitCandidates = {
        seed(1, 1, 1, 5.5, 7.0, 4.0),
        seed(2, 2, 1, 8.5, 7.0, 4.0)
    };
    auto roundMerged = seed(1, 0, 1, 7.0, 7.0, 4.0);
    roundMerged.primary = false;
    round.mergedCandidates = {roundMerged};
    Config roundConfig = applyConfig;
    roundConfig.minMergedElongation = 1.8;
    const Result roundResult = evaluate(round.view(), roundConfig);
    expect(roundResult.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "round two-peak body remains ambiguous and keeps centers");
    expect(hasReason(roundResult.groups.front(), ReasonInsufficientElongation),
           "round ambiguity reports insufficient elongation");
    Config roundV4 = headConfig;
    roundV4.adaptiveEvidenceV4Enabled = true;
    roundV4.softEvidenceMinGroupScore = 0.84;
    const Result roundV4Result = evaluate(round.view(), roundV4);
    expect(roundV4Result.groups.front().appliedChoice == Choice::KeepLegacySeeds,
           "V4 keeps an ambiguous two-peak round body at a high safety score");

    Fixture roundManyPeaks = round;
    roundManyPeaks.splitCandidates = {
        seed(1, 1, 1, 5.5, 7.0, 4.0),
        seed(2, 2, 1, 8.5, 7.0, 4.0),
        seed(3, 3, 1, 7.0, 5.5, 4.0),
        seed(4, 4, 1, 7.0, 8.5, 4.0),
        seed(5, 5, 1, 6.0, 6.0, 4.0),
        seed(6, 6, 1, 8.0, 6.0, 4.0),
        seed(7, 7, 1, 6.0, 8.0, 4.0),
        seed(8, 8, 1, 8.0, 8.0, 4.0)
    };
    const Result roundManyPeaksV4Result = evaluate(
        roundManyPeaks.view(), roundV4);
    expect(roundManyPeaksV4Result.groups.front().appliedChoice ==
               Choice::UseMergedBody,
           "V4 complexity evidence can join a heavily over-split round body");

    Fixture adaptiveValley = diagonalBody();
    for (int zz = 1; zz <= 3; ++zz)
    {
        for (int yy = 6; yy <= 9; ++yy)
        {
            for (int xx = 6; xx <= 9; ++xx)
                adaptiveValley.raw[adaptiveValley.index(zz, yy, xx)] = 0.0f;
        }
    }
    Config adaptiveValleyV4 = headConfig;
    adaptiveValleyV4.adaptiveEvidenceV4Enabled = true;
    const Result adaptiveValleyV4Result = evaluate(
        adaptiveValley.view(), adaptiveValleyV4);
    expect(adaptiveValleyV4Result.groups.front().appliedChoice ==
               Choice::KeepLegacySeeds,
           "V4 keeps separate centers across a true raw-intensity valley");
    expect(adaptiveValleyV4Result.groups.front().metrics.catastrophicBridges > 0,
           "V4 exposes catastrophic valley evidence instead of averaging it away");

    bool mismatchThrew = false;
    InputView bad = diagonal.view();
    std::vector<int> shortLabels(2, 0);
    bad.mergedLabels = &shortLabels;
    try
    {
        (void)evaluate(bad, applyConfig);
    }
    catch (const std::invalid_argument &)
    {
        mismatchThrew = true;
    }
    expect(mismatchThrew, "invalid volume sizes fail before any decision");

    if (failures != 0) return 1;
    std::cout << "irregular body reconciler tests passed\n";
    return 0;
}
