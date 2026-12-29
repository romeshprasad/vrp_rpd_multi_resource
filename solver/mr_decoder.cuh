#pragma once

// ============================================================================
// Multi-resource VRP-RPD decoder: customer c needs r_c identical resources.
// With every r_c = 1 this is the single-resource VRP-RPD.
//
// Units: customer c owns r_c consecutive unit indices. R = sum r_c.
// Chromosome: 4R genes
//   [0 .. 2R-1]    priorities   (R dropoff units, then R pickup units)
//   [2R .. 4R-1]   agent genes  (same order)
// The mating operator needs no change: uniform crossover is gene-wise.
//
// Rules
//   - Processing at c starts when the last of its r_c units is on site (B_c);
//     every pickup at c waits for B_c + p_c.
//   - Unit 1 of a customer uses its agent gene to name a vehicle. The
//     agent gene g of unit j >= 2 also says whether it travels with unit j-1,
//     for dropoffs and pickups separately:
//       g <  theta : together. Committed right after unit j-1, same vehicle,
//                    same visit. If the vehicle has no unit (dropoff) or no
//                    free slot (pickup) left, it is served on its own with
//                    agent key g / theta. It is never served before unit j-1.
//       g >= theta : split. Own priority, agent key (g - theta) / (1 - theta).
//     Joining the previous unit lets the genes form any grouping, e.g. 2 + 2.
//     theta = 0: units fully independent; theta = 1: together when possible.
//   - Deadlock guard: a dropoff is postponed if it would leave a state from
//     which the customers holding some but not all of their units can no longer
//     all be completed (banker's algorithm, one resource type). For r_c <= 2
//     this means at most m*k - 1 half-served customers. Only dead ends are
//     refused, so no feasible schedule is lost.
// ============================================================================

#include <brkga3/decoder.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace vrp_rpd {

constexpr int kMrMaxOps = 2048;         // 2R; gr666 at rho = 0.5 has 1996
constexpr int kMrMaxCustomers = 1024;
constexpr int kMrMaxAgents = 16;
constexpr int kMrMaxRequirement = 10;   // largest r_c
constexpr float kMrPenalty = 100000.0f; // per operation left undone

struct MrProblem {
    const float* travel;     // n x n
    const float* proc;       // n, index 0 = depot
    const int*   req;        // n, r_c (index 0 unused)
    const int*   first_unit; // n, index of unit 1 of c
    const int*   unit_cust;  // R, customer of each unit
    int   n;                 // num_customers + 1
    int   num_units;         // R
    int   num_agents;        // m
    int   capacity;          // k
    float theta;
    bool  earliest_agent;    // true: earliest feasible agent; false: hint-first
    bool  guard;             // deadlock guard; false only to study the deadlock
};

// Units sitting at partly served customers, grouped by how many are missing.
struct MrOpenSites {
    int count[kMrMaxRequirement + 1];   // customers missing exactly q units
    int held[kMrMaxRequirement + 1];    // units on site at those customers
    int total_held;
};

// Would the state after dropping one more unit at a customer that has
// `delivered` of `need` units still allow every open customer to be completed?
__host__ __device__ inline bool mrDropIsSafe(const MrOpenSites& s, int delivered,
                                             int need, int fleet_units) {
    if (delivered + 1 == need) return true;       // completes the customer
    int avail = fleet_units - s.total_held - 1;   // on vehicles or at complete customers
    for (int q = 1; q < kMrMaxRequirement; ++q) {
        int cnt = s.count[q], held = s.held[q];
        if (delivered > 0 && q == need - delivered) { cnt--; held -= delivered; }
        if (q == need - delivered - 1)              { cnt++; held += delivered + 1; }
        if (cnt == 0) continue;
        if (avail < q) return false;
        avail += held;                            // those customers finish and release
    }
    return true;
}

// Decode one chromosome. `order` holds the 2R operations by ascending priority
// and is overwritten. gene(i) returns gene i; on_op(agent, is_dropoff, customer,
// time) is called for every operation in the order it is committed.
// agent_time returns each vehicle's time back at the depot, agent_loc its last
// customer (0 = never left). Returns makespan + penalty * undone operations.
// (Instantiated with host-only callbacks by mrDecodeHost, hence the pragma.)
#pragma nv_exec_check_disable
template <class Gene, class OnOp>
__host__ __device__ inline float mrDecode(const MrProblem& P, std::uint16_t* order,
                                          const Gene& gene, const OnOp& on_op,
                                          float* agent_time, int* agent_loc,
                                          int* undone_out = nullptr,
                                          int* refused_out = nullptr) {
    const int R = P.num_units, num_ops = 2 * R, m = P.num_agents;
    const int fleet_units = m * P.capacity;

    int agent_load[kMrMaxAgents];
    for (int a = 0; a < m; ++a) { agent_time[a] = 0.0f; agent_loc[a] = 0; agent_load[a] = P.capacity; }

    float start_time[kMrMaxCustomers + 1];          // latest dropoff so far; B_c once complete
    std::uint8_t delivered[kMrMaxCustomers + 1];
    for (int c = 0; c < P.n; ++c) { start_time[c] = 0.0f; delivered[c] = 0; }
    bool done[kMrMaxOps];
    for (int o = 0; o < num_ops; ++o) done[o] = false;
    MrOpenSites open;
    for (int q = 0; q <= kMrMaxRequirement; ++q) open.count[q] = open.held[q] = 0;
    open.total_held = 0;

    // A refused dropoff stays refused until some customer receives its last unit:
    // pickups do not change the units the safety check counts, and a dropoff that
    // completes nobody only uses up one more unit. Bit d of no[r] = "a customer that
    // has d of r units was refused since the last completion". The check depends on
    // the customer only through (d, r), so the answer holds for all such customers.
    std::uint16_t no[kMrMaxRequirement + 1];
    for (int q = 0; q <= kMrMaxRequirement; ++q) no[q] = 0;
    int loaded = m * P.capacity;                    // units on the vehicles

    auto together = [&](float g) { return P.theta >= 1.0f || g < P.theta; };

    auto commit = [&](int op, int a, int c, bool is_drop) {
        float t = agent_time[a] + P.travel[agent_loc[a] * P.n + c];
        if (is_drop) {
            const int d = delivered[c], need = P.req[c];
            if (d > 0) { open.count[need - d]--; open.held[need - d] -= d; open.total_held -= d; }
            if (d + 1 < need) {
                open.count[need - d - 1]++; open.held[need - d - 1] += d + 1; open.total_held += d + 1;
            }
            delivered[c]++;
            agent_load[a]--;
            loaded--;
            if (d + 1 == need) for (int q = 0; q <= kMrMaxRequirement; ++q) no[q] = 0;
            if (t > start_time[c]) start_time[c] = t;
        } else {
            const float ready = start_time[c] + P.proc[c];
            if (t < ready) t = ready;
            agent_load[a]++;
            loaded++;
        }
        agent_time[a] = t;
        agent_loc[a] = c;
        done[op] = true;
        on_op(a, is_drop, c, t);
    };

    int refused = 0;                                // safety checks that said no
    // Guard's answer for the next unit of customer c. Needs a loaded vehicle.
    auto safe = [&](int c) {
        const int d = delivered[c], need = P.req[c];
        if (no[need] >> d & 1) return false;
        if (mrDropIsSafe(open, d, need, fleet_units)) return true;
        ++refused;
        // An unserved customer that needs more is at least as hard to complete.
        if (d == 0) for (int q = need; q <= kMrMaxRequirement; ++q) no[q] |= 1;
        else        no[need] |= (std::uint16_t)(1u << d);
        return false;
    };
    int pending = num_ops;
    while (pending > 0) {
        bool progress = false;
        int kept = 0;
        for (int i = 0; i < pending; ++i) {
            const int op = order[i];
            if (done[op]) continue;                 // served with the previous unit
            const bool is_drop = op < R;
            const int unit = is_drop ? op : op - R;
            const int c = P.unit_cust[unit];
            const int first = P.first_unit[c] + (is_drop ? 0 : R);

            float key = gene(num_ops + op);
            bool ok = true;
            if (op != first) {
                if (together(key)) {
                    ok = done[op - 1];
                    key = key / P.theta;
                } else {
                    key = (key - P.theta) / (1.0f - P.theta);
                }
            }
            if (is_drop) {
                if (ok && P.guard) ok = loaded > 0 && safe(c);
            } else       ok = ok && delivered[c] == P.req[c];

            int best = -1;
            if (ok) {
                int hinted = (int)(key * m);
                if (hinted > m - 1) hinted = m - 1;
                const float ready = is_drop ? 0.0f : start_time[c] + P.proc[c];
                auto can = [&](int a) { return is_drop ? agent_load[a] > 0 : agent_load[a] < P.capacity; };
                if (!P.earliest_agent && can(hinted)) {
                    best = hinted;
                } else {
                    // Earliest feasible agent. Under the earliest rule the hinted
                    // agent is tried first so that it wins ties.
                    float best_time = 1e30f;
                    for (int j = 0; j < m; ++j) {
                        const int a = !P.earliest_agent ? j
                                    : (j == 0) ? hinted : ((j <= hinted) ? j - 1 : j);
                        if (!can(a)) continue;
                        float t = agent_time[a] + P.travel[agent_loc[a] * P.n + c];
                        if (t < ready) t = ready;
                        if (t < best_time) { best_time = t; best = a; }
                    }
                }
            }
            if (best < 0) { order[kept++] = (std::uint16_t)op; continue; }

            commit(op, best, c, is_drop);
            progress = true;
            for (int f = op + 1; f < first + P.req[c] && !done[f] && together(gene(num_ops + f)); ++f) {
                if (is_drop ? agent_load[best] == 0 : agent_load[best] == P.capacity) break;
                if (is_drop && P.guard && !safe(c)) break;
                commit(f, best, c, is_drop);
            }
        }
        pending = kept;
        if (!progress) break;
    }

    int undone = 0;
    for (int o = 0; o < num_ops; ++o) undone += !done[o];
    if (undone_out) *undone_out = undone;
    if (refused_out) *refused_out = refused;

    float makespan = 0.0f;
    for (int a = 0; a < m; ++a) {
        if (agent_loc[a] != 0) agent_time[a] += P.travel[agent_loc[a] * P.n];
        if (agent_time[a] > makespan) makespan = agent_time[a];
    }
    return makespan + undone * kMrPenalty;
}

struct MrSoaGenes {
    const brkga3::Gene* genes;
    std::uint32_t pop_size, idx;
    __device__ float operator()(int i) const { return genes[(std::size_t)i * pop_size + idx]; }
};
struct MrNoRecord {
    __host__ __device__ void operator()(int, bool, int, float) const {}
};

__global__ void vrpRpdMrDecodeKernel(const brkga3::Gene* __restrict__ d_genes_soa,
                                     const brkga3::GeneIndex* __restrict__ d_permutations,
                                     brkga3::Fitness* __restrict__ d_fitness,
                                     MrProblem P, std::uint32_t pop_size, std::uint32_t chrom_len) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;
    std::uint16_t order[kMrMaxOps];
    for (int i = 0; i < 2 * P.num_units; ++i)
        order[i] = (std::uint16_t)d_permutations[(std::size_t)idx * chrom_len + i];
    float agent_time[kMrMaxAgents];
    int agent_loc[kMrMaxAgents];
    d_fitness[idx] = mrDecode(P, order, MrSoaGenes{d_genes_soa, pop_size, idx}, MrNoRecord{},
                              agent_time, agent_loc);
}

// ----------------------------------------------------------------------------
// Host side
// ----------------------------------------------------------------------------

// Requirements plus the unit indexing derived from them.
struct MrUnits {
    std::vector<int> req, first_unit, unit_cust;
    int num_units = 0;

    MrUnits() = default;
    explicit MrUnits(std::vector<int> r) : req(std::move(r)), first_unit(req.size(), 0) {
        for (std::size_t c = 1; c < req.size(); ++c) {
            first_unit[c] = num_units;
            num_units += req[c];
            unit_cust.insert(unit_cust.end(), req[c], (int)c);
        }
    }
};

// Read customer_id,resources. Exits on a missing/duplicate customer or on sizes
// the decoder cannot handle, instead of decoding something else.
inline MrUnits loadRequirements(const std::string& path, std::uint32_t n, int num_agents, int capacity) {
    auto fail = [&](const std::string& msg) {
        std::fprintf(stderr, "Requirements %s: %s\n", path.c_str(), msg.c_str());
        std::exit(1);
    };
    std::ifstream f(path);
    if (!f.is_open()) fail("cannot open");
    std::vector<int> req(n, 0);
    std::string line;
    std::getline(f, line);
    if (line.rfind("customer_id,resources", 0) != 0) fail("expected header customer_id,resources");
    while (std::getline(f, line)) {
        if (line.empty() || line == "\r") continue;
        int c = 0, r = 0;
        if (std::sscanf(line.c_str(), "%d,%d", &c, &r) != 2) fail("bad line: " + line);
        if (c < 1 || c >= (int)n) fail("customer out of range: " + line);
        if (req[c]) fail("duplicate customer: " + line);
        if (r < 1 || r > kMrMaxRequirement) fail("resources must be 1.." + std::to_string(kMrMaxRequirement) + ": " + line);
        if (r > num_agents * capacity) fail("customer needs more units than the fleet has: " + line);
        req[c] = r;
    }
    for (std::uint32_t c = 1; c < n; ++c) if (!req[c]) fail("no row for customer " + std::to_string(c));
    MrUnits u(std::move(req));
    if (2 * u.num_units > kMrMaxOps || (int)n - 1 > kMrMaxCustomers || num_agents > kMrMaxAgents)
        fail("instance exceeds the decoder limits (operations " + std::to_string(2 * u.num_units) +
             " of " + std::to_string(kMrMaxOps) + ")");
    return u;
}

struct MrStop { int agent; bool is_dropoff; int customer; float time; };

struct MrSchedule {
    float fitness = 0.0f;
    int undone = 0;
    int refused = 0;                  // dropoffs postponed by the guard
    std::vector<MrStop> stops;        // in commit order
    std::vector<float> return_time;   // per agent, -1 = never left the depot
};

inline MrProblem mrHostProblem(const std::vector<float>& travel, const std::vector<float>& proc,
                               const MrUnits& u, int num_agents, int capacity,
                               float theta, bool earliest_agent, bool guard = true) {
    return {travel.data(), proc.data(), u.req.data(), u.first_unit.data(), u.unit_cust.data(),
            (int)u.req.size(), u.num_units, num_agents, capacity, theta, earliest_agent, guard};
}

inline MrSchedule mrDecodeHost(const MrProblem& P, const std::vector<brkga3::Gene>& genes) {
    std::vector<std::uint16_t> order(2 * P.num_units);
    std::iota(order.begin(), order.end(), (std::uint16_t)0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::uint16_t a, std::uint16_t b) { return genes[a] < genes[b]; });
    MrSchedule s;
    float agent_time[kMrMaxAgents];
    int agent_loc[kMrMaxAgents];
    auto gene = [&](int i) { return genes[i]; };
    auto record = [&](int a, bool d, int c, float t) { s.stops.push_back({a, d, c, t}); };
    s.fitness = mrDecode(P, order.data(), gene, record, agent_time, agent_loc, &s.undone, &s.refused);
    for (int a = 0; a < P.num_agents; ++a)
        s.return_time.push_back(agent_loc[a] ? agent_time[a] : -1.0f);
    return s;
}

// One CSV row per unit, plus the return to the depot of every vehicle.
inline MrSchedule mrDecodeAndExport(const MrProblem& P, const std::vector<brkga3::Gene>& genes,
                               const std::string& out_path) {
    MrSchedule s = mrDecodeHost(P, genes);
    std::ofstream f(out_path);
    f << "agent,seq,op_type,customer,arrival_time\n";
    for (int a = 0; a < P.num_agents; ++a)
        for (std::size_t i = 0; i < s.stops.size(); ++i)
            if (s.stops[i].agent == a)
                f << a << "," << i << "," << (s.stops[i].is_dropoff ? "dropoff" : "pickup") << ","
                  << s.stops[i].customer << "," << s.stops[i].time << "\n";
    int seq = (int)s.stops.size();
    for (int a = 0; a < P.num_agents; ++a)
        if (s.return_time[a] >= 0.0f)
            f << a << "," << seq++ << ",return_to_depot,0," << s.return_time[a] << "\n";
    std::printf("\n--- Route export ---\nRoutes written to: %s\n", out_path.c_str());
    std::printf("Recomputed fitness: %.2f (undone ops: %d, guard refusals: %d)\n",
                s.fitness, s.undone, s.refused);
    return s;
}

class VrpRpdMrDecoder : public brkga3::GpuDecoder {
public:
    VrpRpdMrDecoder(const std::vector<float>& travel, const std::vector<float>& proc,
                    const MrUnits& units, int num_agents, int capacity,
                    float theta, bool earliest_agent, bool guard = true)
        : travel_(travel), proc_(proc), units_(units),
          P_(mrHostProblem(travel_, proc_, units_, num_agents, capacity, theta, earliest_agent, guard)) {}

    void initialize(int gpu_id, std::uint32_t, std::uint32_t) override {
        gpu_id_ = gpu_id;
        brkga3::setDevice(gpu_id);
        P_.travel     = upload(travel_);
        P_.proc       = upload(proc_);
        P_.req        = upload(units_.req);
        P_.first_unit = upload(units_.first_unit);
        P_.unit_cust  = upload(units_.unit_cust);
    }

    void decode(cudaStream_t stream, std::uint32_t population_size, std::uint32_t chromosome_length,
                const brkga3::Gene* d_genes_soa, const brkga3::GeneIndex* d_permutations,
                brkga3::Fitness* d_fitness) override {
        constexpr unsigned THREADS = 128;
        vrpRpdMrDecodeKernel<<<(population_size + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
            d_genes_soa, d_permutations, d_fitness, P_, population_size, chromosome_length);
        BRKGA_CUDA_CHECK_LAST();
    }

    void finalize() override {
        brkga3::setDevice(gpu_id_);
        for (void* p : allocations_) BRKGA_CUDA_CHECK(cudaFree(p));
        allocations_.clear();
    }

private:
    template <class T>
    const T* upload(const std::vector<T>& v) {
        T* p = nullptr;
        BRKGA_CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
        allocations_.push_back(p);
        BRKGA_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }

    std::vector<float> travel_, proc_;
    MrUnits units_;
    MrProblem P_;
    std::vector<void*> allocations_;
    int gpu_id_ = -1;
};

} // namespace vrp_rpd
