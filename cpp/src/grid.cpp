#include "tres_serols/grid.hpp"

#include "tres_serols/errors.hpp"

#include <fmt/format.h>

namespace tres_serols
{

GridShape::GridShape(Index na, Index nb, Index nc) : n_{na, nb, nc}
{
    for (Index n : n_)
        if (n < 2)
            throw InvalidInput(fmt::format(
                "every grid size must be >= 2; got ({}, {}, {})", na,
                nb, nc));
}

} // namespace tres_serols
