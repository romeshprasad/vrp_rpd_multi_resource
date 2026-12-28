// CPU property tests for solver/mr_decoder.cuh on random instances.
//   1 completion : every chromosome gives a complete schedule (guard on)
//   2 deadlock   : with the guard off some of the same chromosomes get stuck
//   3 no loss    : a random feasible schedule, built without the decoder, is
//                  reproduced stop by stop by hint-first from its encoding
//   4 guard only acts on dead ends: a chromosome that completes without the guard
//                  gives the same schedule with it and no refusal; one that gets
//                  stuck without the guard has at least one refusal
//   5 grouping   : r = 4 served as 2 + 2 by two vehicles from "join previous" genes
// Build: cmake target test_decoder
// Run: <out> [trials] [seed] [largest requirement, default 4]
#include "mr_decoder.cuh"
#include <map>
#include <random>
using namespace vrp_rpd;
using Rng = std::mt19937;
static int ri(Rng& g, int a, int b) { return std::uniform_int_distribution<int>(a, b)(g); }

int main(int argc, char** argv) {
    const int trials = argc > 1 ? std::atoi(argv[1]) : 20000;
    const int rlimit = argc > 3 ? std::atoi(argv[3]) : 4;   // largest requirement drawn
    Rng g(argc > 2 ? std::atoi(argv[2]) : 1);
    long decodes = 0, incomplete = 0, stuck = 0, replays = 0, dead_random = 0, mismatch = 0, guard_bad = 0;
    std::map<int, long> stuck_by_rmax;
    for (int t = 0; t < trials; ++t) {
        const int m = ri(g, 1, 6), k = ri(g, 1, 4), rmax = std::min(ri(g, 1, rlimit), m * k);
        const int nc = ri(g, 1, 40), n = nc + 1;
        std::vector<float> D(n * n), p(n, 0.0f);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) D[i * n + j] = i == j ? 0 : ri(g, 1, 100);
        std::vector<int> r(n, 0);
        for (int c = 1; c < n; ++c) { p[c] = ri(g, 1, 300); r[c] = ri(g, 1, rmax); }
        MrUnits u(r);
        const int R = u.num_units, O = 2 * R;
        const float theta = (float[]){0.0f, 0.25f, 0.5f, 1.0f}[t % 4];
        std::vector<float> genes(2 * O);
        for (auto& x : genes) x = 1.0f - std::uniform_real_distribution<float>(0.f, 1.f)(g);
        if (t % 7 == 0) genes[O + ri(g, 0, O - 1)] = 1.0f;
        for (bool earliest : {false, true}) {
            MrProblem P = mrHostProblem(D, p, u, m, k, theta, earliest);
            MrSchedule on = mrDecodeHost(P, genes);
            incomplete += on.undone != 0;
            P.guard = false;
            MrSchedule off = mrDecodeHost(P, genes);
            if (off.undone) { stuck++; stuck_by_rmax[rmax]++; }
            bool same = on.stops.size() == off.stops.size();
            for (std::size_t i = 0; same && i < on.stops.size(); ++i)
                same = on.stops[i].agent == off.stops[i].agent && on.stops[i].customer == off.stops[i].customer &&
                       on.stops[i].is_dropoff == off.stops[i].is_dropoff && on.stops[i].time == off.stops[i].time;
            guard_bad += off.undone ? on.refused == 0 : (!same || on.refused != 0);
            decodes++;
        }
        if (theta == 1.0f) continue;
        // Random feasible schedule: random vehicle, random allowed operation.
        std::vector<int> nd(n, 0), np(n, 0), load(m, k);
        std::vector<MrStop> plan;
        std::vector<float> time(m, 0.f), B(n, 0.f);
        std::vector<int> loc(m, 0);
        while ((int)plan.size() < O) {
            std::vector<MrStop> opts;
            for (int a = 0; a < m; ++a) for (int c = 1; c < n; ++c) {
                if (load[a] > 0 && nd[c] < r[c]) opts.push_back({a, true, c, 0});
                if (load[a] < k && nd[c] == r[c] && np[c] < r[c]) opts.push_back({a, false, c, 0});
            }
            if (opts.empty()) break;
            MrStop s = opts[ri(g, 0, (int)opts.size() - 1)];
            float at = time[s.agent] + D[loc[s.agent] * n + s.customer];
            if (s.is_dropoff) { nd[s.customer]++; load[s.agent]--; B[s.customer] = std::max(B[s.customer], at); }
            else { np[s.customer]++; load[s.agent]++; at = std::max(at, B[s.customer] + p[s.customer]); }
            s.time = time[s.agent] = at; loc[s.agent] = s.customer;
            plan.push_back(s);
        }
        if ((int)plan.size() < O) { dead_random++; continue; }
        std::vector<int> ud(n, 0), up(n, 0);
        for (int i = 0; i < O; ++i) {
            const MrStop& s = plan[i];
            int j = s.is_dropoff ? ud[s.customer]++ : up[s.customer]++;
            int op = u.first_unit[s.customer] + j + (s.is_dropoff ? 0 : R);
            float key = (s.agent + 0.5f) / m;
            genes[op] = (i + 1.0f) / (O + 1);
            genes[O + op] = j == 0 ? key : theta + (1 - theta) * key;
        }
        auto s = mrDecodeHost(mrHostProblem(D, p, u, m, k, theta, false), genes);
        bool same = s.undone == 0 && (int)s.stops.size() == O;
        for (int i = 0; same && i < O; ++i)
            same = s.stops[i].agent == plan[i].agent && s.stops[i].customer == plan[i].customer &&
                   s.stops[i].is_dropoff == plan[i].is_dropoff && s.stops[i].time == plan[i].time;
        replays++; mismatch += !same;
    }
    std::printf("completion: %ld decodes, %ld incomplete (must be 0)\n", decodes, incomplete);
    std::printf("deadlock control, guard off: %ld stuck (must be > 0); by max r:", stuck);
    for (auto& [q, c] : stuck_by_rmax) std::printf(" r%d=%ld", q, c);
    std::printf("\nno loss: %ld random feasible schedules, %ld not reproduced (must be 0); "
                "%ld random builds deadlocked and were skipped\n", replays, mismatch, dead_random);
    std::printf("guard acts only on dead ends: %ld violations (must be 0)\n", guard_bad);
    bool grouping = true;
    {
        MrUnits u({0, 4});
        std::vector<float> D = {0, 10, 10, 0}, p = {0, 5};
        // drop units 1-4 then pickup units 1-4; theta 0.5, two vehicles of 2 units:
        // unit 1 on vehicle 0, 2 joins 1, 3 split on vehicle 1, 4 joins 3.
        std::vector<float> genes = {.1f, .9f, .2f, .8f, .3f, .95f, .4f, .85f,
                                    .25f, .1f, .9f, .1f, .25f, .1f, .9f, .1f};
        for (bool earliest : {false, true}) {
            auto s = mrDecodeHost(mrHostProblem(D, p, u, 2, 2, 0.5f, earliest), genes);
            const int want[8] = {0, 0, 1, 1, 0, 0, 1, 1};
            grouping = grouping && s.stops.size() == 8 && s.fitness == 25.0f;
            for (int i = 0; grouping && i < 8; ++i) grouping = s.stops[i].agent == want[i];
        }
    }
    std::printf("2 + 2 grouping: %s\n", grouping ? "ok" : "WRONG");
    bool ok = !guard_bad && grouping && !incomplete && stuck && replays && !mismatch && !stuck_by_rmax.count(1);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return !ok;
}
