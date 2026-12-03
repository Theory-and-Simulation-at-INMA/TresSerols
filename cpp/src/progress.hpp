// The progress of a projected path (PhononOptions::progress): work counted
// in cubes, reported on the calling thread only (worker threads just count),
// so a callback need not be thread-safe and may hold a lock such as Python's.
// An exception from the callback inside a parallel region is kept and
// rethrown by `check` once the region is over; meanwhile `stopped` tells the
// workers to skip their remaining cubes.
#pragma once

#include "tres_serols/phonons.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <thread>
#include <utility>

namespace tres_serols::detail
{

class ProgressTracker
{
public:
    ProgressTracker(const PhononOptions& options, Index n_energies)
        : callback_(options.progress),
          interval_(options.progress_interval),
          owner_(std::this_thread::get_id()),
          start_(std::chrono::steady_clock::now())
    {
        info_.n_energies = n_energies;
    }

    bool active() const
    {
        return bool(callback_);
    }

    // the work of the whole call, in cubes
    void set_total(double total)
    {
        total_ = total;
    }

    // The start of a stage (calling thread, outside parallel regions).
    void stage(const char* name, Index chunk, Index n_chunks,
               Index energies_done)
    {
        if (!callback_)
            return;
        check();
        info_.stage = name;
        info_.chunk = chunk;
        info_.n_chunks = n_chunks;
        info_.energies_done = energies_done;
        report();
    }

    // `units` cubes done (any thread).
    void advance(double units = 1.0)
    {
        if (!callback_)
            return;
        double d = done_.load(std::memory_order_relaxed);
        while (!done_.compare_exchange_weak(d, d + units,
                                            std::memory_order_relaxed))
            ;
        if (std::this_thread::get_id() != owner_ || stopped())
            return;
        if (seconds() - last_ < interval_)
            return;
        try {
            report();
        }
        catch (...) {
            error_ = std::current_exception();
            stop_.store(true);
        }
    }

    bool stopped() const
    {
        return stop_.load(std::memory_order_relaxed);
    }

    // Rethrows the callback's exception, if any (calling thread, outside
    // parallel regions).
    void check()
    {
        if (error_)
            std::rethrow_exception(std::exchange(error_, nullptr));
    }

    void finish(Index n_chunks)
    {
        if (!callback_)
            return;
        check();
        info_.stage = "done";
        info_.chunk = n_chunks;
        info_.n_chunks = n_chunks;
        info_.energies_done = info_.n_energies;
        done_.store(total_);
        report();
    }

private:
    double seconds() const
    {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - start_)
            .count();
    }

    void report()
    {
        last_ = seconds();
        info_.elapsed = last_;
        info_.fraction =
            total_ > 0.0
                ? std::min(1.0, done_.load(std::memory_order_relaxed) /
                                    total_)
                : 0.0;
        callback_(info_);
    }

    const std::function<void(const PhononProgress&)>& callback_;
    double interval_;
    std::thread::id owner_;
    std::chrono::steady_clock::time_point start_;
    PhononProgress info_;
    double total_ = 0.0, last_ = 0.0;
    std::atomic<double> done_{0.0};
    std::atomic<bool> stop_{false};
    std::exception_ptr error_;
};

// Advances the progress (if any) by one when it goes out of scope: a unit
// of work in a loop body with several exits.
struct ProgressStep
{
    ProgressTracker* progress;
    ~ProgressStep()
    {
        if (progress)
            progress->advance();
    }
};

} // namespace tres_serols::detail
