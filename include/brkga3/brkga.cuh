#pragma once

#include "config.hpp"
#include "decoder.cuh"
#include "local_search.cuh"
#include "island_manager.cuh"
#include <memory>
#include <vector>
#include <functional>

namespace brkga3 {

// ============================================================================
// Brkga — public API for the BRKGA 3.0 framework
//
// Usage:
//   auto cfg = BrkgaConfig::Builder()
//       .chromosomeLength(n)
//       .decodeMode(DecodeMode::PERMUTATION)
//       .populationSize(512)
//       .numElites(51)
//       .numMutants(51)
//       .numParents(3, BiasType::LINEAR, 1)
//       .numGpus(8)
//       .seed(42)
//       .build();
//
//   auto factory = [&](int gpu_id) -> std::unique_ptr<GpuDecoder> {
//       return std::make_unique<MyDecoder>(problem_data);
//   };
//
//   Brkga brkga(cfg, factory);
//   brkga.evolve(1000);
//   printf("Best: %.2f\n", brkga.getBestFitness());
// ============================================================================

class Brkga {
public:
    using DecoderFactory = std::function<std::unique_ptr<GpuDecoder>(int gpu_id)>;
    using LocalSearchFactory = std::function<std::unique_ptr<GpuLocalSearch>(int gpu_id)>;

    // Construct and initialize: allocates GPU memory, generates initial
    // population, runs initial decode + sort on all GPUs.
    // If ls_factory is provided, local search is applied after each decode+sort.
    // If ls_factory is nullptr (default), behavior is identical to before.
    Brkga(const BrkgaConfig& cfg, DecoderFactory decoder_factory,
          LocalSearchFactory ls_factory = nullptr);
    ~Brkga();

    // Non-copyable
    Brkga(const Brkga&) = delete;
    Brkga& operator=(const Brkga&) = delete;

    // --- Evolution ---

    // Evolve all populations by one generation.
    // Automatically handles migration at the configured interval.
    void evolve();

    // Evolve for num_generations generations.
    void evolve(std::uint32_t num_generations);

    // --- Warm-start ---

    // Inject a chromosome into slot 0 of every population, then re-decode
    // and re-sort so the injected solution gets properly ranked.
    // Must be called after construction, before evolve().
    // genes.size() must equal chromosome_length.
    void injectChromosome(const std::vector<Gene>& genes);

    // Inject multiple chromosomes into slots 0..K-1 of every population.
    // Each chromosome.size() must equal chromosome_length.
    // K is clamped to population_size.
    void injectChromosomes(const std::vector<std::vector<Gene>>& chromosomes);

    // Inject chromosomes from a GPU buffer (AoS layout, on src_gpu).
    // d_genes_aos[i * chrom_len + j] = gene j of chromosome i.
    // count chromosomes are injected (clamped to population_size).
    void injectChromosomesDevice(const Gene* d_genes_aos, int count, int src_gpu);

    // --- Queries (these sync GPUs and do D→H transfer) ---

    // Best fitness across all GPUs.
    Fitness getBestFitness();

    // Best chromosome (raw genes).
    std::vector<Gene> getBestChromosome();

    // Best permutation (only valid for PERMUTATION decode mode).
    std::vector<GeneIndex> getBestPermutation();

    // Per-population snapshots for instrumentation (sync that population).
    std::vector<Fitness>   getSortedFitness(int pop_idx);
    std::vector<GeneIndex> getRankIndex(int pop_idx);
    std::vector<Gene>      getPopulationGenes(int pop_idx);
    int bestPopIndex();

    // --- State ---

    std::uint32_t generation() const { return gen_; }
    const BrkgaConfig& config() const { return cfg_; }
    std::uint32_t numPopulations() const { return cfg_.totalPopulations(); }
    std::uint32_t migrationsSent() const { return migrations_sent_; }
    std::uint32_t migrationsApplied() const { return migrations_applied_; }
    // Transfers verified at the first migration (-1: no migration applied yet).
    int migrationCheckTransfers() const { return migration_check_transfers_; }
    // Whether the most recent evolve() sent / applied a migration.
    bool migratedSendThisGen() const { return sent_this_gen_; }
    bool migratedApplyThisGen() const { return applied_this_gen_; }

private:
    BrkgaConfig cfg_;
    std::unique_ptr<IslandManager> island_mgr_;
    std::uint32_t gen_ = 0;
    std::uint32_t migrations_sent_ = 0;
    std::uint32_t migrations_applied_ = 0;
    bool sent_this_gen_ = false;
    bool applied_this_gen_ = false;
    int  migration_check_transfers_ = -1;

    // Migration state
    bool     migration_pending_ = false;
    std::uint32_t migration_apply_gen_ = 0;
};

} // namespace brkga3
