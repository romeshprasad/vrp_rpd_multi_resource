// BRKGA solver for the VRP-RPD with multi-resource customers.
// Rules of the decoder: solver/mr_decoder.cuh. Usage: run without arguments.
#include <brkga3/brkga.cuh>
#include <brkga3/config.hpp>

#include "instance.hpp"
#include "mr_decoder.cuh"
#include "trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static const char* kUsage =
    "Usage: mr_solver MATRIX.csv JOB_TIMES.csv VEHICLES CAPACITY GPUS ISLANDS POPULATION GENERATIONS SEED\n"
    "                 --requirements FILE [options]\n"
    "  --requirements FILE      customer_id,resources (one row per customer)\n"
    "  --decoder-rule RULE      earliest (default) or hint\n"
    "  --together-theta F       share of the agent gene that means 'with the previous unit' (0.5)\n"
    "  --no-deadlock-guard      allow deadlock and penalise it instead of preventing it\n"
    "  --open-limit F           open a new customer only while the open ones need at most F * VEHICLES *\n"
    "                           CAPACITY units in total (default 0 = no limit)\n"
    "  --learn-open-limit MAX   F is one extra gene per chromosome, between 0 and MAX\n"
    "  --island-guards LIST     one guard per island, repeated if there are more islands: none, exact, an\n"
    "                           open limit as in --open-limit, or learn (needs --learn-open-limit), e.g.\n"
    "                           0.5,none,none. Migrants are written back\n"
    "  --safety-net N           with --island-guards: the islands with a guard only make sure that there is a\n"
    "                           complete schedule. They evolve in every N-th generation and never send\n"
    "                           migrants, so the islands without a guard search as with --no-deadlock-guard\n"
    "  --write-back F           share of the new chromosomes whose priorities are replaced by the order\n"
    "                           in which the decoder served them (default 0)\n"
    "  --time-budget S          stop after S seconds (0 = only GENERATIONS)\n"
    "  --elite-pct F            0.175      --mutant-pct F         0.10\n"
    "  --rhoe F                 0.675      --migration-interval N 100    --migration-delay N 1\n"
    "  --trace-prefix P         write P_routes.csv, P_summary.json and convergence traces\n";

[[noreturn]] static void fail(const std::string& msg) {
    std::fprintf(stderr, "%s\n%s", msg.c_str(), kUsage);
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc < 10) fail("missing arguments");
    const std::string matrix = argv[1], job_times = argv[2];
    const int m = std::atoi(argv[3]), k = std::atoi(argv[4]), gpus = std::atoi(argv[5]), islands = std::atoi(argv[6]);
    const int population = std::atoi(argv[7]), generations = std::atoi(argv[8]), seed = std::atoi(argv[9]);
    std::string requirements, prefix, island_guards;
    bool earliest = true, guard = true;
    float theta = 0.5f, elite = 0.175f, mutant = 0.10f, rhoe = 0.675f;
    int mig_interval = 100, mig_delay = 1;
    int safety_net = 0;
    double budget = 0.0;
    float open_limit = 0.0f, learn_limit = 0.0f, write_back = 0.0f;
    for (int i = 10; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-deadlock-guard") { guard = false; continue; }
        if (i + 1 >= argc) fail("unknown option or missing value: " + a);
        const std::string v = argv[++i];
        if      (a == "--requirements")       requirements = v;
        else if (a == "--decoder-rule") {
            if (v != "earliest" && v != "hint") fail("--decoder-rule must be earliest or hint");
            earliest = v == "earliest";
        }
        else if (a == "--together-theta")     theta = std::strtof(v.c_str(), nullptr);
        else if (a == "--open-limit")         open_limit = std::strtof(v.c_str(), nullptr);
        else if (a == "--learn-open-limit")   learn_limit = std::strtof(v.c_str(), nullptr);
        else if (a == "--island-guards")      island_guards = v;
        else if (a == "--safety-net") {
            safety_net = std::atoi(v.c_str());
            if (safety_net < 1) fail("--safety-net must be at least 1");
        }
        else if (a == "--write-back")         write_back = std::strtof(v.c_str(), nullptr);
        else if (a == "--time-budget")        budget = std::atof(v.c_str());
        else if (a == "--elite-pct")          elite = std::strtof(v.c_str(), nullptr);
        else if (a == "--mutant-pct")         mutant = std::strtof(v.c_str(), nullptr);
        else if (a == "--rhoe")               rhoe = std::strtof(v.c_str(), nullptr);
        else if (a == "--migration-interval") mig_interval = std::atoi(v.c_str());
        else if (a == "--migration-delay")    mig_delay = std::atoi(v.c_str());
        else if (a == "--trace-prefix")       prefix = v;
        else fail("unknown option: " + a);
    }
    if (requirements.empty()) fail("--requirements is required");
    if (m < 1 || k < 1 || gpus < 1 || islands < 1 || population < 3 || generations < 1)
        fail("VEHICLES, CAPACITY, GPUS, ISLANDS, POPULATION and GENERATIONS must be positive");
    if (!(theta >= 0.0f && theta <= 1.0f)) fail("--together-theta must be in [0, 1]");
    if (!(open_limit >= 0.0f && learn_limit >= 0.0f) || (open_limit > 0.0f && learn_limit > 0.0f))
        fail("--open-limit and --learn-open-limit must be positive and exclude each other");
    if (!(write_back >= 0.0f && write_back <= 1.0f)) fail("--write-back must be in [0, 1]");
    if (!guard && (open_limit > 0.0f || learn_limit > 0.0f)) fail("the open limit needs the deadlock guard");
    if (!(rhoe > 0.0f && rhoe < 1.0f)) fail("--rhoe must be in (0, 1)");

    auto inst = vrp_rpd::loadVRPRPD(matrix, job_times, m, k, matrix);
    const vrp_rpd::MrUnits units = vrp_rpd::loadRequirements(requirements, inst.n, m, k);
    const std::uint32_t num_ops = 2 * units.num_units;
    vrp_rpd::MrLimit limit;
    if (open_limit > 0.0f) limit.units = std::max(1, (int)std::lround(open_limit * m * k));
    limit.gene_max = learn_limit;
    std::vector<std::pair<bool, int>> guards;       // of every island, over all GPUs
    if (!island_guards.empty()) {
        if (!guard || open_limit > 0.0f)
            fail("--island-guards replaces --no-deadlock-guard and --open-limit");
        std::vector<std::pair<bool, int>> list;
        std::stringstream in(island_guards);
        for (std::string g; std::getline(in, g, ',');) {
            char* end = nullptr;
            const float f = std::strtof(g.c_str(), &end);
            if (g == "none") list.push_back({false, 0});
            else if (g == "exact") list.push_back({true, 0});
            else if (g == "learn" && learn_limit > 0.0f) list.push_back({true, -1});
            else if (!g.empty() && *end == '\0' && f > 0.0f) list.push_back({true, std::max(1, (int)std::lround(f * m * k))});
            else fail("bad entry in --island-guards: " + g);
        }
        if (list.empty()) fail("--island-guards is empty");
        if ((learn_limit > 0.0f) != (std::count(list.begin(), list.end(), std::pair<bool, int>{true, -1}) > 0))
            fail("--learn-open-limit and the entry learn in --island-guards need each other");
        for (int i = 0; i < gpus * islands; ++i) guards.push_back(list[i % list.size()]);
    }
    std::vector<std::uint32_t> reserves;
    if (safety_net > 0) {
        for (std::size_t i = 0; i < guards.size(); ++i) if (guards[i].first) reserves.push_back((std::uint32_t)i);
        if (reserves.empty() || reserves.size() == guards.size())
            fail("--safety-net needs --island-guards with both guarded and unguarded islands");
    }
    const std::uint32_t half = num_ops + (learn_limit > 0.0f);   // see the layout in mr_decoder.cuh

    brkga3::BrkgaConfig cfg;
    try {
        cfg = brkga3::BrkgaConfig::Builder()
            .chromosomeLength(2 * half)
            .decodeMode(brkga3::DecodeMode::CHROMOSOME)
            // 0 = sort every component. The decoder reads the permutation of chromosome i at
            // i * chrom_len, so sorting only the first component would misalign it.
            .permutationComponentSize(half, 0)
            .populationSize(population)
            .elitePercentage(elite)
            .mutantPercentage(mutant)
            .numParents(2, brkga3::BiasType::LINEAR, 1)
            .numGpus(gpus)
            .numPopulations(islands)
            .migrationInterval(mig_interval)
            .migrationDelay(mig_delay)
            .numElitesToMigrate(2)
            .reservePopulations(reserves, std::max(1, safety_net))
            .threadsPerBlock(128)
            .seed(seed)
            .build();
    } catch (const std::exception& e) {
        fail(e.what());
    }
    cfg.bias_cdf = {rhoe, 1.0f};   // parent 0 is the elite one: its gene is copied with probability rhoe

    std::printf("  Units: %d  Chromosome: %u  Islands: %u x %u  Rule: %s  Theta: %.3f  Deadlock guard: %s\n",
                units.num_units, cfg.chromosome_length, cfg.totalPopulations(), cfg.population_size,
                earliest ? "earliest agent" : "hint-first", theta, guard ? "on" : "OFF");

    // With a safety net all senders are unguarded, so migrants need no write-back.
    const bool write_migrants = !guards.empty() && safety_net == 0;
    const bool use_order = write_back > 0.0f || write_migrants;
    brkga3::Brkga brkga(cfg, [&](int gpu) -> std::unique_ptr<brkga3::GpuDecoder> {
        auto d = std::make_unique<vrp_rpd::VrpRpdMrDecoder>(inst.travel, inst.proc_times, units, m, k,
                                                            theta, earliest, guard, limit, use_order);
        if (!guards.empty()) d->setIslandGuards({guards.begin() + gpu * islands, guards.begin() + (gpu + 1) * islands});
        return d;
    }, use_order ? brkga3::Brkga::LocalSearchFactory([&](int gpu) -> std::unique_ptr<brkga3::GpuLocalSearch> {
        return std::make_unique<vrp_rpd::MrWriteBack>(vrp_rpd::MrKeyWriter{num_ops, half, theta, m}, write_back, seed * 1009u + gpu, islands,
                                                      mig_interval, write_migrants ? (int)cfg.num_elites_to_migrate : 0);
    }) : nullptr);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };

    std::unique_ptr<vrp_rpd::BrkgaTracer> tracer;
    if (!prefix.empty()) {
        // A stuck schedule leaves at least the m*k pickups of the units on site undone.
        tracer = std::make_unique<vrp_rpd::BrkgaTracer>(prefix, brkga, num_ops, cfg.num_elites, 1.0, 60.0,
                                                        vrp_rpd::kMrPenalty * m * k);
        tracer->onInitial(brkga.getBestFitness());
    }

    float best = std::numeric_limits<float>::infinity();
    std::vector<brkga3::Gene> best_genes;
    int best_island = 0;
    int gen = 0;
    while (gen < generations) {
        brkga.evolve();
        ++gen;
        const float now = brkga.getBestFitness();
        const double t = elapsed();
        if (now < best) {
            best = now;
            if (tracer) tracer->onImprovement(gen, t, now);
            else { best_genes = brkga.getBestChromosome(); best_island = brkga.bestPopIndex(); }
        }
        if (tracer) tracer->onGeneration(gen, t);
        if (gen == 1 || gen % 1000 == 0) std::printf("  Gen %7d | Best %12.2f | %.1f s\n", gen, best, t);
        if (budget > 0.0 && t >= budget) break;
    }
    const double seconds = elapsed();

    // Decode the best chromosome again on the CPU and compare.
    if (tracer) best_island = tracer->bestIsland();
    if (!guards.empty()) { guard = guards[best_island].first; limit.units = std::max(0, guards[best_island].second); }
    auto P = vrp_rpd::mrHostProblem(inst.travel, inst.proc_times, units, m, k, theta, earliest, guard, limit);
    if (!guards.empty() && guards[best_island].second >= 0) P.limit_max = 0.0f;
    const auto schedule = tracer ? vrp_rpd::mrDecodeAndExport(P, tracer->bestGenes(), prefix + "_routes.csv")
                                 : vrp_rpd::mrDecodeHost(P, best_genes);
    const bool verified = std::fabs(schedule.fitness - best) < 0.5f;
    if (tracer) {
        char extra[1024];
        std::snprintf(extra, sizeof extra,
            "\"cpu_verified_best\": %.2f,\n  \"verified_matches_reported\": %s,\n"
            "  \"reported_best\": %.2f,\n  \"population_per_island\": %u,\n  \"islands\": %u,\n"
            "  \"num_elites\": %u,\n  \"num_mutants\": %u,\n  \"rhoe\": %.4f,\n"
            "  \"migration_interval\": %u,\n  \"migration_delay\": %u,\n  \"seed\": %d,\n"
            "  \"decoder_rule\": \"%s\",\n  \"num_units\": %d,\n  \"together_theta\": %.6f,\n"
            "  \"deadlock_guard\": %s,\n  \"best_undone_ops\": %d,\n  \"best_guard_refusals\": %d,\n"
            "  \"open_limit\": %.4f,\n  \"learn_open_limit\": %.4f,\n  \"best_open_limit_units\": %d,\n  \"write_back\": %.4f,\n"
            "  \"safety_net\": %d,\n  \"island_guards\": \"%s\",\n  \"best_island\": %d,\n",
            schedule.fitness, verified ? "true" : "false", best, cfg.population_size, cfg.totalPopulations(),
            cfg.num_elites, cfg.num_mutants, cfg.bias_cdf[0], cfg.migration_interval, cfg.migration_delay, seed,
            earliest ? "earliest" : "hint", units.num_units, theta, guard ? "true" : "false",
            schedule.undone, schedule.refused, open_limit, learn_limit, schedule.cap, write_back,
            safety_net, island_guards.c_str(), best_island);
        tracer->finish(gen, seconds, best, std::string(extra) + "  \"requirements\": \"" + requirements + "\"");
    }

    std::printf("Best: %.2f%s\nGenerations: %d in %.1f s\nCPU check: %s\n", best,
                schedule.undone ? "  (DEADLOCKED, not a complete schedule)" : "", gen, seconds,
                verified ? "ok" : "MISMATCH");
    return verified ? 0 : 2;
}
