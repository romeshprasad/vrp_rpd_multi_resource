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
#include <string>

static const char* kUsage =
    "Usage: mr_solver MATRIX.csv JOB_TIMES.csv VEHICLES CAPACITY GPUS ISLANDS POPULATION GENERATIONS SEED\n"
    "                 --requirements FILE [options]\n"
    "  --requirements FILE      customer_id,resources (one row per customer)\n"
    "  --decoder-rule RULE      earliest (default) or hint\n"
    "  --together-theta F       share of the agent gene that means 'with the previous unit' (0.5)\n"
    "  --no-deadlock-guard      allow deadlock and penalise it instead of preventing it\n"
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
    std::string requirements, prefix;
    bool earliest = true, guard = true;
    float theta = 0.5f, elite = 0.175f, mutant = 0.10f, rhoe = 0.675f;
    int mig_interval = 100, mig_delay = 1;
    double budget = 0.0;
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
    if (!(rhoe > 0.0f && rhoe < 1.0f)) fail("--rhoe must be in (0, 1)");

    auto inst = vrp_rpd::loadVRPRPD(matrix, job_times, m, k, matrix);
    const vrp_rpd::MrUnits units = vrp_rpd::loadRequirements(requirements, inst.n, m, k);
    const std::uint32_t num_ops = 2 * units.num_units;

    brkga3::BrkgaConfig cfg;
    try {
        cfg = brkga3::BrkgaConfig::Builder()
            .chromosomeLength(2 * num_ops)
            .decodeMode(brkga3::DecodeMode::CHROMOSOME)
            // 0 = sort every component. The decoder reads the permutation of chromosome i at
            // i * chrom_len, so sorting only the first component would misalign it.
            .permutationComponentSize(num_ops, 0)
            .populationSize(population)
            .elitePercentage(elite)
            .mutantPercentage(mutant)
            .numParents(2, brkga3::BiasType::LINEAR, 1)
            .numGpus(gpus)
            .numPopulations(islands)
            .migrationInterval(mig_interval)
            .migrationDelay(mig_delay)
            .numElitesToMigrate(2)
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

    brkga3::Brkga brkga(cfg, [&](int) -> std::unique_ptr<brkga3::GpuDecoder> {
        return std::make_unique<vrp_rpd::VrpRpdMrDecoder>(inst.travel, inst.proc_times, units, m, k,
                                                          theta, earliest, guard);
    });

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
    int gen = 0;
    while (gen < generations) {
        brkga.evolve();
        ++gen;
        const float now = brkga.getBestFitness();
        const double t = elapsed();
        if (now < best) {
            best = now;
            if (tracer) tracer->onImprovement(gen, t, now);
            else best_genes = brkga.getBestChromosome();
        }
        if (tracer) tracer->onGeneration(gen, t);
        if (gen == 1 || gen % 1000 == 0) std::printf("  Gen %7d | Best %12.2f | %.1f s\n", gen, best, t);
        if (budget > 0.0 && t >= budget) break;
    }
    const double seconds = elapsed();

    // Decode the best chromosome again on the CPU and compare.
    const auto P = vrp_rpd::mrHostProblem(inst.travel, inst.proc_times, units, m, k, theta, earliest, guard);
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
            "  \"deadlock_guard\": %s,\n  \"best_undone_ops\": %d,\n  \"best_guard_refusals\": %d,\n",
            schedule.fitness, verified ? "true" : "false", best, cfg.population_size, cfg.totalPopulations(),
            cfg.num_elites, cfg.num_mutants, cfg.bias_cdf[0], cfg.migration_interval, cfg.migration_delay, seed,
            earliest ? "earliest" : "hint", units.num_units, theta, guard ? "true" : "false",
            schedule.undone, schedule.refused);
        tracer->finish(gen, seconds, best, std::string(extra) + "  \"requirements\": \"" + requirements + "\"");
    }

    std::printf("Best: %.2f%s\nGenerations: %d in %.1f s\nCPU check: %s\n", best,
                schedule.undone ? "  (DEADLOCKED, not a complete schedule)" : "", gen, seconds,
                verified ? "ok" : "MISMATCH");
    return verified ? 0 : 2;
}
