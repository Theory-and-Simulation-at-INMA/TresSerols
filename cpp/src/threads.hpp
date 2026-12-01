// The threads of the OpenMP parallel regions: how many a region uses (the
// number requested, or OpenMP's default if that is not positive) and which
// one is running. Without OpenMP there is one thread, number 0.
#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tres_serols
{

inline int thread_count(int requested)
{
#ifdef _OPENMP
    return requested > 0 ? requested : omp_get_max_threads();
#else
    (void)requested;
    return 1;
#endif
}

// The calling thread's number within its parallel region.
inline int thread_id()
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// The number of threads in the current parallel region.
inline int team_size()
{
#ifdef _OPENMP
    return omp_get_num_threads();
#else
    return 1;
#endif
}

} // namespace tres_serols
