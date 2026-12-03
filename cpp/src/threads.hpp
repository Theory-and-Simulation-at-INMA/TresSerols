// The threads of the OpenMP parallel regions: how many a region uses (the
// number requested, or OpenMP's default if that is not positive) and which
// one is running.
#pragma once

#include <omp.h>

namespace tres_serols
{

inline int thread_count(int requested)
{
    return requested > 0 ? requested : omp_get_max_threads();
}

// The calling thread's number within its parallel region.
inline int thread_id()
{
    return omp_get_thread_num();
}

// The number of threads in the current parallel region.
inline int team_size()
{
    return omp_get_num_threads();
}

} // namespace tres_serols
