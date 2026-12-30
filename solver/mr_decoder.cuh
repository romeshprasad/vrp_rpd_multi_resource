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
//   - Open limit (optional, on top of the guard): a new customer is opened only if
//     the requirements of all open customers, its own included, add up to at most
//     `cap` units; when nothing is open any customer may be opened. An open
//     customer has received some but not all of its units. For cap <= m*k this alone
//     excludes deadlock, so the safety check is skipped. It does exclude feasible
//     schedules. cap is fixed, or read from one extra gene per chromosome:
//       cap = ceil(gene * limit_max * m*k).
//
// With the limit gene both halves of the chromosome are one gene longer, because the
// framework sorts components of equal length:
//   [priorities 2R] [limit] [agent genes 2R] [unused]
//
// Write-back (optional): after decoding, the priorities of a chromosome are replaced
// by the order in which its operations were served, as evenly spaced keys. Decoding
// it again gives the same schedule, and its children inherit the repaired order. Evenly spaced keys rather than the old values in sorted
// order: those can hold ties, which would not keep the served order. A unit that the
// guard separated from the previous one gets the agent gene for "split", same vehicle;
// otherwise a decoder without a guard would join them again. (Impossible for theta = 1.)
//
// Island guards (optional): every island can have its own guard, e.g. one island with
// an open limit and two without a guard. The guarded island has complete schedules
// from the start and sends them to the others. Schedules are written back just before
// they migrate, so an island without a guard decodes them to the same schedule.
//
// Operations are served in cyclic priority order. Operations that cannot be served
// are not scanned: bit masks over the priority ranks hold the candidates, and an
// operation returns to them only after the event that can unblock it.
// ============================================================================

#include <brkga3/decoder.cuh>
#include <brkga3/local_search.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace vrp_rpd {

#ifndef MR_MAX_OPS
#define MR_MAX_OPS 2048                 // CMake: -DMR_MAX_OPS=..., the decoder's stack grows with it
#endif
constexpr int kMrMaxOps = MR_MAX_OPS;   // 2R; gr666 at rho = 0.5 has 1996
static_assert(kMrMaxOps % 32 == 0 && kMrMaxOps <= 65536, "ranks are 16 bit, masks 32 bit");
constexpr int kMrMaxCustomers = 1024;
constexpr int kMrMaxAgents = 16;
constexpr int kMrMaxRequirement = 10;   // largest r_c
constexpr int kMrCut = 1 << 30;         // flag on the op given to on_op: cut off by the guard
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
    int   agent_genes;       // index of the first agent gene
    int   cap;               // open limit in units; 0 = none
    float limit_max;         // > 0: cap comes from gene 2R, as a share of m*k up to this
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

constexpr int kMrMaxWords = kMrMaxOps / 32;

__host__ __device__ inline int mrLowestBit(std::uint32_t x) {   // x != 0
#ifdef __CUDA_ARCH__
    return __ffs((int)x) - 1;
#else
    return __builtin_ctz(x);
#endif
}

// The open limit of a chromosome in units, 0 = none.
template <class Gene>
__host__ __device__ inline int mrOpenLimit(const MrProblem& P, const Gene& gene) {
    if (P.limit_max <= 0.0f) return P.cap;
    const float x = gene(2 * P.num_units) * P.limit_max * (P.num_agents * P.capacity);
    const int cap = (int)x + ((float)(int)x < x);
    return cap < 1 ? 1 : cap;
}

// Decode one chromosome. `order` holds the 2R operations by ascending priority. gene(i) returns gene i; on_op(op, agent, is_dropoff,
// customer, time), op possibly with the flag kMrCut, is called for every operation in the order it is committed.
// agent_time returns each vehicle's time back at the depot, agent_loc its last
// customer (0 = never left). Returns makespan + penalty * undone operations.
// (Instantiated with host-only callbacks by mrDecodeHost, hence the pragma.)
#pragma nv_exec_check_disable
template <class Gene, class OnOp>
__host__ __device__ inline float mrDecode(const MrProblem& P, const std::uint16_t* order,
                                          const Gene& gene, const OnOp& on_op,
                                          float* agent_time, int* agent_loc,
                                          int* undone_out = nullptr,
                                          int* refused_out = nullptr) {
    const int R = P.num_units, num_ops = 2 * R, m = P.num_agents;
    const int fleet_units = m * P.capacity, words = (num_ops + 31) / 32;
    const int cap = mrOpenLimit(P, gene);

    int agent_load[kMrMaxAgents];
    for (int a = 0; a < m; ++a) { agent_time[a] = 0.0f; agent_loc[a] = 0; agent_load[a] = P.capacity; }

    float start_time[kMrMaxCustomers + 1];          // latest dropoff so far; B_c once complete
    std::uint8_t delivered[kMrMaxCustomers + 1];
    for (int c = 0; c < P.n; ++c) { start_time[c] = 0.0f; delivered[c] = 0; }
    bool done[kMrMaxOps], cut[kMrMaxOps];           // cut: the guard ended its group before it
    for (int o = 0; o < num_ops; ++o) done[o] = cut[o] = false;
    MrOpenSites open;
    for (int q = 0; q <= kMrMaxRequirement; ++q) open.count[q] = open.held[q] = 0;
    open.total_held = 0;

    // A refused dropoff stays refused until some customer receives its last unit:
    // pickups do not change the units the safety check counts, and a dropoff that
    // completes nobody only uses up one more unit. The check depends on the customer
    // only through (d, r) = (delivered, required), so the answer holds for all such
    // customers: bit d of no[r]. For unopened customers (d = 0) a refusal also covers
    // every larger r, so max_new, the largest r not refused, is enough.
    std::uint16_t no[kMrMaxRequirement + 1];
    for (int q = 0; q <= kMrMaxRequirement; ++q) no[q] = 0;
    int max_new = kMrMaxRequirement;
    int loaded = fleet_units;                       // units on the vehicles
    int open_need = 0;                              // sum of r_c over the open customers

    // Candidates by priority rank. An operation tied to the previous unit is no
    // candidate before that unit is served.
    std::uint16_t rank[kMrMaxOps];
    for (int i = 0; i < num_ops; ++i) rank[order[i]] = (std::uint16_t)i;
    std::uint32_t fresh[kMrMaxRequirement + 1][kMrMaxWords];   // [q]: dropoffs at unopened customers with r <= q
    std::uint32_t drop[kMrMaxWords], parked[kMrMaxWords];      // dropoffs at open customers; refused ones
    std::uint32_t pick[kMrMaxWords];                           // pickups at complete customers
    for (int w = 0; w < words; ++w) {
        drop[w] = parked[w] = pick[w] = 0;
        for (int q = 0; q <= kMrMaxRequirement; ++q) fresh[q][w] = 0;
    }
    auto bit = [&](int op) { return 1u << (rank[op] & 31); };

    auto together = [&](float g) { return P.theta >= 1.0f || g < P.theta; };
    auto tied = [&](int op, int first) { return op != first && together(gene(P.agent_genes + op)); };
    for (int u = 0; u < R; ++u) {
        const int c = P.unit_cust[u];
        if (!tied(u, P.first_unit[c]))
            for (int q = P.req[c]; q <= kMrMaxRequirement; ++q) fresh[q][rank[u] >> 5] |= bit(u);
    }

    auto commit = [&](int op, int a, int c, bool is_drop) {
        float t = agent_time[a] + P.travel[agent_loc[a] * P.n + c];
        if (is_drop) {
            const int d = delivered[c], need = P.req[c];
            if (d > 0) { open.count[need - d]--; open.held[need - d] -= d; open.total_held -= d; }
            if (d + 1 < need) {
                open.count[need - d - 1]++; open.held[need - d - 1] += d + 1; open.total_held += d + 1;
            }
            if (d == 0) {                           // its dropoffs are now at an open customer
                open_need += need;
                for (int f = P.first_unit[c], e = f + need; f < e; ++f) {
                    const std::uint32_t b = bit(f);
                    const int w = rank[f] >> 5;
                    if (!(fresh[need][w] & b)) continue;
                    for (int q = need; q <= kMrMaxRequirement; ++q) fresh[q][w] &= ~b;
                    drop[w] |= b;
                }
            }
            drop[rank[op] >> 5] &= ~bit(op);
            delivered[c]++;
            agent_load[a]--;
            loaded--;
            if (d + 1 == need) {                    // complete: refusals lapse, pickups open
                open_need -= need;
                for (int q = 0; q <= kMrMaxRequirement; ++q) no[q] = 0;
                max_new = kMrMaxRequirement;
                for (int w = 0; w < words; ++w) { drop[w] |= parked[w]; parked[w] = 0; }
                const int first = P.first_unit[c] + R;
                for (int f = first; f < first + need; ++f)
                    if (!tied(f, first)) pick[rank[f] >> 5] |= bit(f);
            }
            if (t > start_time[c]) start_time[c] = t;
        } else {
            const float ready = start_time[c] + P.proc[c];
            if (t < ready) t = ready;
            pick[rank[op] >> 5] &= ~bit(op);
            agent_load[a]++;
            loaded++;
        }
        agent_time[a] = t;
        agent_loc[a] = c;
        done[op] = true;
        on_op(cut[op] ? op | kMrCut : op, a, is_drop, c, t);
    };

    int refused = 0;                                // safety checks that said no
    // Guard's answer for the next unit of customer c. Needs a loaded vehicle.
    auto safe = [&](int c) {
        const int d = delivered[c], need = P.req[c];
        if (d == 0 ? need > max_new : (no[need] >> d & 1)) return false;
        const bool within = cap == 0 || d > 0 || open_need == 0 || open_need + need <= cap;
        if (within && ((cap > 0 && cap <= fleet_units) || mrDropIsSafe(open, d, need, fleet_units))) return true;
        ++refused;
        if (d == 0) max_new = need - 1;
        else        no[need] |= (std::uint16_t)(1u << d);
        return false;
    };
    // First candidate at or after rank `from`, cyclically; -1 if there is none.
    auto next = [&](int from) {
        auto word = [&](int w) { return loaded > 0 ? pick[w] | drop[w] | fresh[max_new][w] : pick[w]; };
        if (from >= num_ops) from = 0;
        int w = from >> 5;
        std::uint32_t x = word(w) & (~0u << (from & 31));
        for (int i = 0; x == 0; ++i) {
            if (i == words) return -1;
            if (++w == words) w = 0;
            x = word(w);
        }
        return w * 32 + mrLowestBit(x);
    };

    int served = 0;
    for (int at = next(0); at >= 0; at = next(at + 1)) {
        const int op = order[at];
        const bool is_drop = op < R;
        const int c = P.unit_cust[is_drop ? op : op - R];
        const int first = P.first_unit[c] + (is_drop ? 0 : R), end = first + P.req[c];
        if (is_drop && P.guard && !safe(c)) {
            if (delivered[c] > 0)                   // unopened ones are covered by max_new
                for (int f = first; f < end; ++f) {
                    const std::uint32_t b = drop[rank[f] >> 5] & bit(f);
                    drop[rank[f] >> 5] &= ~b;
                    parked[rank[f] >> 5] |= b;
                }
            continue;
        }

        float key = gene(P.agent_genes + op);
        if (op != first) key = together(key) ? key / P.theta : (key - P.theta) / (1.0f - P.theta);
        int hinted = (int)(key * m);
        if (hinted > m - 1) hinted = m - 1;
        const float ready = is_drop ? 0.0f : start_time[c] + P.proc[c];
        auto can = [&](int a) { return is_drop ? agent_load[a] > 0 : agent_load[a] < P.capacity; };
        int best = -1;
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
        if (best < 0) break;                        // cannot happen: a candidate always has a vehicle

        commit(op, best, c, is_drop);
        ++served;
        for (int f = op + 1; f < end && !done[f] && together(gene(P.agent_genes + f)); ++f) {
            const bool full = is_drop ? agent_load[best] == 0 : agent_load[best] == P.capacity;
            if (full || (is_drop && P.guard && !safe(c))) {
                cut[f] = !full;
                (is_drop ? drop : pick)[rank[f] >> 5] |= bit(f);   // on its own from now on
                break;
            }
            commit(f, best, c, is_drop);
            ++served;
        }
    }

    const int undone = num_ops - served;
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
    __host__ __device__ void operator()(int, int, bool, int, float) const {}
};
struct MrServedOrder {
    brkga3::GeneIndex* out;
    int* count;
    __device__ void operator()(int op, int, bool, int, float) const { out[(*count)++] = (brkga3::GeneIndex)op; }
};
constexpr brkga3::GeneIndex kMrIncomplete = ~(brkga3::GeneIndex)0;

__global__ void vrpRpdMrDecodeKernel(const brkga3::Gene* __restrict__ d_genes_soa,
                                     brkga3::GeneIndex* __restrict__ d_permutations,
                                     brkga3::Fitness* __restrict__ d_fitness,
                                     MrProblem P, std::uint32_t pop_size, std::uint32_t chrom_len,
                                     bool keep_order) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;
    std::uint16_t order[kMrMaxOps];
    const int num_ops = 2 * P.num_units;
    for (int i = 0, j = 0; i < num_ops; ++j) {      // skips the limit gene, if there is one
        const int op = (int)d_permutations[(std::size_t)idx * chrom_len + j];
        if (op < num_ops) order[i++] = (std::uint16_t)op;
    }
    float agent_time[kMrMaxAgents];
    int agent_loc[kMrMaxAgents];
    const MrSoaGenes genes{d_genes_soa, pop_size, idx};
    if (!keep_order) {
        d_fitness[idx] = mrDecode(P, order, genes, MrNoRecord{}, agent_time, agent_loc);
        return;
    }
    // The second half of the permutation ranks the agent genes, which nobody uses.
    brkga3::GeneIndex* served = d_permutations + (std::size_t)idx * chrom_len + P.agent_genes;
    int count = 0;
    d_fitness[idx] = mrDecode(P, order, genes, MrServedOrder{served, &count}, agent_time, agent_loc);
    if (count < num_ops) served[0] = kMrIncomplete;
}

__host__ __device__ inline float mrServedKey(int position, int num_ops) { return (position + 0.5f) / num_ops; }
// Agent gene g < theta ("with the previous unit") as a split gene with the same vehicle.
__host__ __device__ inline float mrSplitGene(float g, float theta, int m) {
    int a = (int)(g / theta * m);
    if (a > m - 1) a = m - 1;
    return theta + (1.0f - theta) * ((a + 0.5f) / m);
}
struct MrKeyWriter {
    std::uint32_t num_ops, agent_genes;
    float theta;
    int m;
    // Writes the genes of the operation served at `position`.
    template <class G>
    __host__ __device__ void operator()(G* genes, std::uint32_t served, int position) const {
        const std::uint32_t op = served & ~(std::uint32_t)kMrCut;
        genes[op] = mrServedKey(position, (int)num_ops);
        if (op != served && theta < 1.0f) genes[agent_genes + op] = mrSplitGene(genes[agent_genes + op], theta, m);
    }
};

// Write back the best `count` chromosomes of the population, e.g. before they migrate.
__global__ void mrWriteBackBestKernel(brkga3::Gene* __restrict__ d_chromosomes,
                                      const brkga3::GeneIndex* __restrict__ d_permutations,
                                      const brkga3::GeneIndex* __restrict__ d_fitness_idx, std::uint32_t count,
                                      MrKeyWriter write, std::uint32_t chrom_len) {
    const std::uint32_t num_ops = write.num_ops;
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count * num_ops) return;
    const std::size_t at = (std::size_t)d_fitness_idx[t / num_ops] * chrom_len;
    const brkga3::GeneIndex* served = d_permutations + at + write.agent_genes;
    if (served[0] == kMrIncomplete) return;
    write(d_chromosomes + at, served[t % num_ops], (int)(t % num_ops));
}

// One thread per operation. Elites (the first num_elites chromosomes) had their
// turn when they were born; the others are chosen with probability `share`.
__global__ void mrWriteBackKernel(brkga3::Gene* __restrict__ d_chromosomes,
                                  const brkga3::GeneIndex* __restrict__ d_permutations,
                                  MrKeyWriter write, std::uint32_t chrom_len,
                                  std::uint32_t pop_size, std::uint32_t num_elites, float share,
                                  std::uint32_t salt) {
    const std::uint32_t num_ops = write.num_ops;
    const std::size_t t = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t idx = num_elites + (std::uint32_t)(t / num_ops), i = (std::uint32_t)(t % num_ops);
    if (idx >= pop_size) return;
    std::uint32_t h = idx * 0x9E3779B1u ^ salt;     // same draw for all operations of a chromosome
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu; h = (h ^ (h >> 13)) * 0xC2B2AE35u; h ^= h >> 16;
    if ((h >> 8) >= share * 16777216.0f) return;
    const brkga3::GeneIndex* served = d_permutations + (std::size_t)idx * chrom_len + write.agent_genes;
    if (served[0] == kMrIncomplete) return;         // deadlocked: nothing to learn from
    write(d_chromosomes + (std::size_t)idx * chrom_len, served[i], (int)i);
}

class MrWriteBack : public brkga3::GpuLocalSearch {
public:
    // migrants > 0: also write back the best `migrants` of every island in each
    // `interval`-th generation, when the framework sends them to the other islands.
    MrWriteBack(MrKeyWriter writer, float share, std::uint32_t seed,
                int islands_per_gpu, int interval, int migrants)
        : writer_(writer), share_(share), salt_(seed * 0x9E3779B1u),
          islands_(islands_per_gpu), interval_(interval), migrants_(migrants) {}
    void initialize(int, std::uint32_t, std::uint32_t) override {}
    void apply(cudaStream_t stream, std::uint32_t pop_size, std::uint32_t chrom_len, std::uint32_t num_elites,
               brkga3::Gene* d_chromosomes, brkga3::Gene*, brkga3::GeneIndex* d_permutations,
               brkga3::Fitness*, const brkga3::GeneIndex* d_fitness_idx) override {
        constexpr unsigned THREADS = 256;
        const long generation = calls_++ / islands_ + 1;   // called once per island and generation
        if (migrants_ > 0 && generation % interval_ == 0) {
            mrWriteBackBestKernel<<<(migrants_ * writer_.num_ops + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
                d_chromosomes, d_permutations, d_fitness_idx, migrants_, writer_, chrom_len);
            BRKGA_CUDA_CHECK_LAST();
        }
        if (share_ <= 0.0f) return;
        const std::size_t total = (std::size_t)(pop_size - num_elites) * writer_.num_ops;
        salt_ = salt_ * 1664525u + 1013904223u;     // a new draw for every population and generation
        mrWriteBackKernel<<<(unsigned)((total + THREADS - 1) / THREADS), THREADS, 0, stream>>>(
            d_chromosomes, d_permutations, writer_, chrom_len, pop_size, num_elites, share_, salt_);
        BRKGA_CUDA_CHECK_LAST();
    }
    void finalize() override {}

private:
    MrKeyWriter writer_;
    float share_;
    std::uint32_t salt_;
    int islands_, interval_;
    std::uint32_t migrants_;
    long calls_ = 0;
};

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

// Open limit: units > 0 = fixed; gene_max > 0 = one gene per chromosome, share of the
// fleet's units up to gene_max; both 0 = no limit.
struct MrLimit { int units = 0; float gene_max = 0.0f; };

struct MrStop { int agent; bool is_dropoff; int customer; float time; };

struct MrSchedule {
    float fitness = 0.0f;
    int undone = 0;
    int refused = 0;                  // dropoffs postponed by the guard or the limit
    int cap = 0;                      // open limit used, 0 = none
    std::vector<MrStop> stops;        // in commit order
    std::vector<int> served;          // the operation of every stop, with the flag kMrCut
    std::vector<float> return_time;   // per agent, -1 = never left the depot
};

inline MrProblem mrHostProblem(const std::vector<float>& travel, const std::vector<float>& proc,
                               const MrUnits& u, int num_agents, int capacity,
                               float theta, bool earliest_agent, bool guard = true, MrLimit limit = {}) {
    return {travel.data(), proc.data(), u.req.data(), u.first_unit.data(), u.unit_cust.data(),
            (int)u.req.size(), u.num_units, num_agents, capacity, theta, earliest_agent, guard,
            2 * u.num_units + (limit.gene_max > 0.0f), limit.units, limit.gene_max};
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
    auto record = [&](int op, int a, bool d, int c, float t) { s.stops.push_back({a, d, c, t}); s.served.push_back(op); };
    s.cap = mrOpenLimit(P, gene);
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
    f.precision(9);  // exact for float: times above 1e6 were rounded to 6 digits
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
                    float theta, bool earliest_agent, bool guard = true, MrLimit limit = {},
                    bool keep_order = false)   // needed by MrWriteBack
        : travel_(travel), proc_(proc), units_(units),
          P_(mrHostProblem(travel_, proc_, units_, num_agents, capacity, theta, earliest_agent, guard, limit)),
          keep_order_(keep_order) {}

    // One (guard, open limit in units) per island on this GPU, in the order of the islands.
    // Units -1: the limit is the gene of each chromosome, as with MrLimit::gene_max > 0.
    void setIslandGuards(std::vector<std::pair<bool, int>> guards) { island_guards_ = std::move(guards); }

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
        MrProblem P = P_;
        if (!island_guards_.empty()) {
            // The framework decodes the islands in order at first; each has its own fitness array.
            std::size_t i = std::find(islands_.begin(), islands_.end(), d_fitness) - islands_.begin();
            if (i == islands_.size()) islands_.push_back(d_fitness);
            P.guard = island_guards_.at(i).first;
            P.cap = std::max(0, island_guards_.at(i).second);
            if (island_guards_.at(i).second >= 0) P.limit_max = 0.0f;
        }
        vrpRpdMrDecodeKernel<<<(population_size + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
            d_genes_soa, const_cast<brkga3::GeneIndex*>(d_permutations), d_fitness, P, population_size,
            chromosome_length, keep_order_);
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
    bool keep_order_;
    std::vector<std::pair<bool, int>> island_guards_;
    std::vector<const brkga3::Fitness*> islands_;
    std::vector<void*> allocations_;
    int gpu_id_ = -1;
};

} // namespace vrp_rpd
