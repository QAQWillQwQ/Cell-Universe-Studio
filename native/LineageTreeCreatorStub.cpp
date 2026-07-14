#include "LineageTreeCreator.hpp"

#include <utility>

struct LineageTreeCreator::Impl
{
};

LineageTreeCreator::LineageTreeCreator()
    : impl(std::make_unique<Impl>())
{
}

LineageTreeCreator::~LineageTreeCreator() = default;

LineageTreeCreator::LineageTreeCreator(LineageTreeCreator &&) noexcept = default;

LineageTreeCreator &LineageTreeCreator::operator=(LineageTreeCreator &&) noexcept = default;

void LineageTreeCreator::update(int, const std::vector<CellViz> &)
{
}

void LineageTreeCreator::close()
{
}

std::vector<LineageTreeCreator::CellViz> LineageTreeCreator::makeCellViz(const std::vector<Ellipsoid> &)
{
    return {};
}

bool LineageTreeCreator::renderCsvFiles(
    const std::vector<std::string> &,
    const std::string &,
    const RenderOptions &)
{
    return false;
}
