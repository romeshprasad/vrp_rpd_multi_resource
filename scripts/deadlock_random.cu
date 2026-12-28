// Part 1 of the deadlock study: how often do RANDOM chromosomes deadlock when the
// decoder has no guard, and what does the deadlock look like? CPU only.
//
// For every instance x requirement set x theta x decoder rule, decode the same
// random chromosomes and write one CSV row:
//   supply_ratio       sum(r_c - 1) / (m k); deadlock is possible iff >= 1
//   deadlock_share     share of chromosomes that get stuck
// and, averaged over the stuck ones:
//   doomed_at          units dropped when completing the open customers became
//                      impossible, as a share of all R units
//   stuck_after        units dropped when nothing could move any more, same scale
//   served_share       customers that had received all units by then
//   open_customers     customers holding some but not all units (all m k units are there)
//   units_missing      units those customers still wait for
//   open_mean_r        mean r_c of the open customers (compare with mean_r)
// and with the guard on, over the same chromosomes:
//   refusals           mean dropoffs postponed per chromosome
// "violations" counts chromosomes where stuck and doomed disagree (must be 0). The
// doomed test here is written separately from the decoder's own safety check.
//
// Usage: deadlock_random <data root> <out.csv> <chromosomes> <threads> <tag>...
#include "mr_decoder.cuh"
#include "instance.hpp"
#include <atomic>
#include <random>
#include <thread>
using namespace vrp_rpd;

static const char* kInst[] = {"gr24", "bays29", "gr48", "eil51", "berlin52", "kroA100", "eil101"};
constexpr int M = 6, K = 4;

static bool canCompleteAll(std::vector<int> delivered, const std::vector<int>& r) {
    int avail = M * K;
    std::vector<int> open;
    for (std::size_t c = 1; c < r.size(); ++c)
        if (delivered[c] > 0 && delivered[c] < r[c]) { open.push_back((int)c); avail -= delivered[c]; }
    for (bool moved = true; moved;) {
        moved = false;
        for (std::size_t i = 0; i < open.size(); ++i)
            if (r[open[i]] - delivered[open[i]] <= avail) {
                avail += delivered[open[i]];
                open.erase(open.begin() + i);
                moved = true;
                break;
            }
    }
    return open.empty();
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: see header\n"); return 1; }
    const std::string root = argv[1];
    const int trials = std::atoi(argv[3]), threads = std::atoi(argv[4]);
    struct Case { std::string inst, tag; std::vector<float> D, p; MrUnits u; float theta; bool earliest; std::string row; long violations = 0; };
    std::vector<Case> cases;
    for (const char* inst : kInst) {
        const std::string d = root + "/" + inst;
        std::uint32_t n = 0;
        auto D = loadCSVMatrix(d + "/distance_matrix/" + inst + "_matrix.csv", n);
        auto p = loadProcTimes(d + "/job_times/base/job_times.csv", n);
        for (int t = 5; t < argc; ++t) {
            MrUnits u = loadRequirements(d + "/requirements/" + argv[t] + "/requirements.csv", n, M, K);
            for (float theta : {0.0f, 0.5f, 1.0f}) for (bool e : {true, false})
                cases.push_back({inst, argv[t], D, p, u, theta, e, ""});
        }
    }
    auto run = [&](Case& C) {
        const int n = (int)C.u.req.size(), R = C.u.num_units;
        std::seed_seq seed(C.tag.begin(), C.tag.end());   // same chromosomes for all six configs
        std::mt19937 g(seed);
        std::uniform_real_distribution<float> U(0.f, 1.f);
        MrProblem off = mrHostProblem(C.D, C.p, C.u, M, K, C.theta, C.earliest, false), on = off;
        on.guard = true;
        std::vector<float> genes(4 * R);
        double doomed = 0, stuck_after = 0, served = 0, open = 0, missing = 0, open_r = 0, refusals = 0;
        long stuck = 0;
        for (int t = 0; t < trials; ++t) {
            for (auto& x : genes) x = 1.0f - U(g);
            MrSchedule s = mrDecodeHost(off, genes);
            MrSchedule safe = mrDecodeHost(on, genes);
            refusals += safe.refused;
            std::vector<int> delivered(n, 0);
            int drops = 0, doomed_at = -1;
            for (const MrStop& x : s.stops) {
                if (!x.is_dropoff) continue;
                ++delivered[x.customer]; ++drops;
                if (doomed_at < 0 && !canCompleteAll(delivered, C.u.req)) doomed_at = drops;
            }
            C.violations += (s.undone > 0) != (doomed_at >= 0) || safe.undone > 0;
            if (!s.undone) continue;
            ++stuck;
            int o = 0, miss = 0, rr = 0, full = 0;
            for (int c = 1; c < n; ++c) {
                if (delivered[c] == C.u.req[c]) ++full;
                else if (delivered[c]) { ++o; miss += C.u.req[c] - delivered[c]; rr += C.u.req[c]; }
            }
            doomed += double(doomed_at) / R; stuck_after += double(drops) / R; served += double(full) / (n - 1);
            open += o; missing += miss; open_r += o ? double(rr) / o : 0;
        }
        const double q = stuck ? 1.0 / stuck : 0.0;
        char b[512];
        std::snprintf(b, sizeof b, "%s,%s,%d,%d,%.3f,%.3f,%g,%s,%d,%.5f,%.3f,%.3f,%.3f,%.2f,%.2f,%.3f,%.2f,%ld\n",
                      C.inst.c_str(), C.tag.c_str(), n - 1, R, double(R) / (n - 1), double(R - n + 1) / (M * K),
                      C.theta, C.earliest ? "earliest" : "hint", trials, double(stuck) / trials,
                      doomed * q, stuck_after * q, served * q, open * q, missing * q, open_r * q,
                      refusals / trials, C.violations);
        C.row = b;
    };
    std::atomic<int> next{(int)cases.size()};                // largest instances first
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i)
        pool.emplace_back([&] { for (int j; (j = --next) >= 0;) run(cases[j]); });
    for (auto& t : pool) t.join();
    std::ofstream f(argv[2]);
    f << "instance,requirements,n,R,mean_r,supply_ratio,theta,rule,chromosomes,deadlock_share,doomed_at,"
         "stuck_after,served_share,open_customers,units_missing,open_mean_r,refusals,violations\n";
    long bad = 0;
    for (auto& C : cases) { f << C.row; bad += C.violations; }
    std::printf("%zu rows, %ld violations -> %s\n", cases.size(), bad, argv[2]);
    return bad != 0;
}
