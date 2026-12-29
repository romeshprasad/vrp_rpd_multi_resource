// Prints one line per decoded random chromosome, guard on: a hash of the whole
// schedule (vehicle, operation, customer, time of every stop) and its makespan.
// Two versions of the decoder give the same schedules iff their outputs are equal:
//   cmake -S . -B build_old -DSOLVER_DIR=<other solver dir>, run both, cmp.
// Run: <out> [trials] [seed]
#include "mr_decoder.cuh"
#include <cstring>
#include <random>
using namespace vrp_rpd;

int main(int argc, char** argv) {
    const int trials = argc > 1 ? std::atoi(argv[1]) : 20000;
    std::mt19937 g(argc > 2 ? std::atoi(argv[2]) : 1);
    auto ri = [&](int a, int b) { return a + (int)(g() % (unsigned)(b - a + 1)); };
    for (int t = 0; t < trials; ++t) {
        const bool paper = t % 2;                        // half: the fleet of the study
        const int m = paper ? 6 : ri(1, 6), k = paper ? 4 : ri(1, 4);
        const int rmax = std::min(ri(1, 10), m * k), n = ri(1, 60) + 1;
        std::vector<float> D(n * n), p(n, 0.0f);
        std::vector<int> r(n, 0);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) D[i * n + j] = i == j ? 0 : ri(1, 100);
        for (int c = 1; c < n; ++c) { p[c] = ri(1, 300); r[c] = ri(1, rmax); }
        MrUnits u(r);
        std::vector<float> genes(4 * u.num_units);
        for (auto& x : genes) x = (float)((g() >> 8) + 1) / 16777216.0f;
        for (bool earliest : {false, true}) {
            const float theta = (float[]){0.0f, 0.25f, 0.5f, 1.0f}[ri(0, 3)];
            MrSchedule s = mrDecodeHost(mrHostProblem(D, p, u, m, k, theta, earliest, true), genes);
            std::uint64_t h = 1469598103934665603ull;
            auto add = [&](std::uint32_t x) { h = (h ^ x) * 1099511628211ull; };
            for (const MrStop& x : s.stops) {
                std::uint32_t bits; float time = x.time; std::memcpy(&bits, &time, 4);
                add(x.agent); add(x.is_dropoff); add(x.customer); add(bits);
            }
            std::printf("%016llx %d %d %.0f\n", (unsigned long long)h, (int)s.stops.size(), s.undone, s.fitness);
        }
    }
}
