// A record of a projected path's progress reports, for the tests: the
// distinct (stage, chunk, energies done) in order, and whether the fraction
// never decreased.
#pragma once

#include "tres_serols/phonons.hpp"

#include <fmt/format.h>

#include <functional>
#include <string>
#include <vector>

namespace tres_serols::test_fixtures
{

struct ProgressLog
{
    std::vector<std::string> stages;
    double last = -1.0;
    bool monotone = true;
    int calls = 0;

    // the callback to put in PhononOptions::progress
    std::function<void(const PhononProgress&)> callback()
    {
        return [this](const PhononProgress& p) {
            ++calls;
            const std::string s =
                fmt::format("{} {}/{} {}", p.stage, p.chunk, p.n_chunks,
                            p.energies_done);
            if (stages.empty() || stages.back() != s)
                stages.push_back(s);
            monotone = monotone && p.fraction >= last;
            last = p.fraction;
        };
    }

    // the stages of a one- or two-dimensional path with one energy per
    // chunk
    static std::vector<std::string> low_dim(int n_energies)
    {
        std::vector<std::string> out{"setup 0/0 0"};
        for (int c = 0; c < n_energies; ++c)
            for (const char* s : {"weights", "contraction"})
                out.push_back(
                    fmt::format("{} {}/{} {}", s, c, n_energies, c));
        out.push_back(fmt::format("done {0}/{0} {0}", n_energies));
        return out;
    }
};

} // namespace tres_serols::test_fixtures
