/// @file
/// A non-owning view of a multidimensional array with arbitrary strides (in
/// elements), so that arrays owned by the caller -- C (row-major) or Fortran
/// (column-major) order, or a slice -- are read without copying.
#pragma once

#include "tres_serols/grid.hpp"

#include <array>
#include <cstddef>

namespace tres_serols
{

template<typename T, int Rank> class StridedView
{
public:
    StridedView() = default;
    StridedView(T* data, const std::array<Index, Rank>& shape,
                const std::array<Index, Rank>& strides)
        : data_(data), shape_(shape), strides_(strides)
    {
    }

    /// A C-order (row-major) view of contiguous memory.
    static StridedView row_major(T* data,
                                 const std::array<Index, Rank>& shape)
    {
        std::array<Index, Rank> strides{};
        Index s = 1;
        for (int a = Rank - 1; a >= 0; --a) {
            strides[a] = s;
            s *= shape[a];
        }
        return StridedView(data, shape, strides);
    }

    template<typename... I> T& operator()(I... idx) const
    {
        static_assert(sizeof...(I) == Rank, "wrong number of indices");
        const std::array<Index, Rank> i{static_cast<Index>(idx)...};
        Index offset = 0;
        for (int a = 0; a < Rank; ++a)
            offset += i[a] * strides_[a];
        return data_[offset];
    }

    T* data() const
    {
        return data_;
    }
    Index shape(int axis) const
    {
        return shape_[axis];
    }
    const std::array<Index, Rank>& shape() const
    {
        return shape_;
    }
    const std::array<Index, Rank>& strides() const
    {
        return strides_;
    }
    Index size() const
    {
        Index n = 1;
        for (Index s : shape_)
            n *= s;
        return n;
    }

private:
    T* data_ = nullptr;
    std::array<Index, Rank> shape_{};
    std::array<Index, Rank> strides_{};
};

} // namespace tres_serols
