#pragma once

// ============================================================================
// BrkgaTracer — low-overhead instrumentation for the BRKGA phase (--trace-prefix)
//
// Everything is either event-driven (improvements) or sampled
// on a wall-clock period, so the cost does not grow with the generation rate:
//
//   <prefix>_improvements.csv   every best-so-far improvement: which island found it
//   <prefix>_popstats.csv       every ~1 s, per island: fitness distribution
//   <prefix>_diversity.csv      every ~60 s, per island: gene spread, inter-island distance
//   <prefix>_best_chromosome.csv  genes of the best-ever chromosome
//   <prefix>_summary.json       timing per generation type, counts, overhead
//
// ============================================================================

#include <brkga3/brkga.cuh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace vrp_rpd {

class BrkgaTracer {
public:
    BrkgaTracer(const std::string& prefix, brkga3::Brkga& brkga,
                std::uint32_t num_ops, std::uint32_t num_elites,
                double popstats_period_s = 1.0, double diversity_period_s = 60.0,
                float penalized_from = 100000.0f)
        : prefix_(prefix), brkga_(brkga), num_ops_(num_ops), num_elites_(num_elites),
          popstats_period_(popstats_period_s), diversity_period_(diversity_period_s),
          penalized_from_(penalized_from),
          improvements_(prefix + "_improvements.csv"),
          popstats_(prefix + "_popstats.csv"),
          diversity_(prefix + "_diversity.csv")
    {
        improvements_ << "elapsed_s,gen,best,island\n";
        popstats_ << "elapsed_s,gen,island,best,elite_worst,q10,q25,median,q75,q90,worst,"
                     "mean,std,distinct,distinct_elite,penalized\n";
        diversity_ << "elapsed_s,gen,island,priority_gene_std,hint_gene_std,"
                      "best_order_dist_to_other_islands\n";
    }

    // Generation 0: the best of the initial population.
    void onInitial(float best) {
        Timer t(overhead_s_);
        initial_best_ = best;
    }

    // A new best-ever: record the island, snapshot genes.
    void onImprovement(int gen, double elapsed, float best) {
        Timer t(overhead_s_);
        int island = best_island_ = brkga_.bestPopIndex();
        best_genes_ = brkga_.getBestChromosome();
        best_gen_ = gen;
        best_elapsed_ = elapsed;
        ++num_improvements_;
        improvements_ << elapsed << "," << gen << "," << best << "," << island << "\n";
    }

    // Once per generation, after the population best was read.
    void onGeneration(int gen, double elapsed) {
        Timer t(overhead_s_);
        if (elapsed >= next_popstats_) {
            samplePopStats(gen, elapsed);
            next_popstats_ = elapsed + popstats_period_;
        }
        if (elapsed >= next_diversity_) {
            sampleDiversity(gen, elapsed);
            next_diversity_ = elapsed + diversity_period_;
        }
        last_gen_ = gen; last_elapsed_ = elapsed;
    }

    const std::vector<brkga3::Gene>& bestGenes() const { return best_genes_; }
    int bestIsland() const { return best_island_; }

    // Final samples + best chromosome + summary. extra_json: preformatted
    // `"key": value` pairs (comma-separated, no trailing comma) from the caller.
    void finish(int generations, double evo_seconds, float best_ever,
                const std::string& extra_json) {
        {
            Timer t(overhead_s_);
            if (last_gen_ > 0) {
                samplePopStats(last_gen_, last_elapsed_);
                sampleDiversity(last_gen_, last_elapsed_);
            }
        }
        if (!best_genes_.empty()) {
            std::ofstream f(prefix_ + "_best_chromosome.csv");
            for (std::size_t i = 0; i < best_genes_.size(); ++i)
                f << (i ? "," : "") << best_genes_[i];
            f << "\n";
        }
        std::ofstream j(prefix_ + "_summary.json");
        j << "{\n";
        j << "  \"generations\": " << generations << ",\n";
        j << "  \"evolution_seconds\": " << evo_seconds << ",\n";
        j << "  \"generations_per_second\": " << (evo_seconds > 0 ? generations / evo_seconds : 0) << ",\n";
        j << "  \"initial_best\": " << initial_best_ << ",\n";
        j << "  \"best_ever\": " << best_ever << ",\n";
        j << "  \"best_found_gen\": " << best_gen_ << ",\n";
        j << "  \"best_found_seconds\": " << best_elapsed_ << ",\n";
        j << "  \"improvements\": " << num_improvements_ << ",\n";
        j << "  \"migrations_sent\": " << brkga_.migrationsSent() << ",\n";
        j << "  \"migrations_applied\": " << brkga_.migrationsApplied() << ",\n";
        j << "  \"instrumentation_seconds\": " << overhead_s_;
        if (!extra_json.empty()) j << ",\n  " << extra_json;
        j << "\n}\n";
    }

private:
    struct Timer {
        double& acc;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        explicit Timer(double& a) : acc(a) {}
        ~Timer() {
            acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    };

    void samplePopStats(int gen, double elapsed) {
        const int pops = static_cast<int>(brkga_.numPopulations());
        for (int p = 0; p < pops; ++p) {
            std::vector<brkga3::Fitness> f = brkga_.getSortedFitness(p);   // ascending
            const std::size_t n = f.size();
            auto q = [&](double x) { return f[std::min(n - 1, static_cast<std::size_t>(x * (n - 1)))]; };
            double sum = 0, sq = 0;
            std::size_t distinct = 0, distinct_elite = 0, penalized = 0;
            for (std::size_t i = 0; i < n; ++i) {
                sum += f[i]; sq += double(f[i]) * f[i];
                bool is_new = (i == 0 || f[i] != f[i - 1]);
                distinct += is_new;
                if (i < num_elites_) distinct_elite += is_new;
                penalized += (f[i] >= penalized_from_);   // decoder adds 1e5 per unserviced op
            }
            double mean = sum / n;
            double sd = std::sqrt(std::max(0.0, sq / n - mean * mean));
            popstats_ << elapsed << "," << gen << "," << p << "," << f[0] << ","
                      << f[std::min<std::size_t>(num_elites_, n) - 1] << ","
                      << q(0.10) << "," << q(0.25) << "," << q(0.50) << "," << q(0.75) << ","
                      << q(0.90) << "," << f[n - 1] << "," << mean << "," << sd << ","
                      << distinct << "," << distinct_elite << "," << penalized << "\n";
        }
        popstats_.flush();
    }

    void sampleDiversity(int gen, double elapsed) {
        const int pops = static_cast<int>(brkga_.numPopulations());
        const std::size_t L = brkga_.config().chromosome_length;
        std::vector<std::vector<int>> best_order(pops);
        std::vector<double> prio_std(pops), hint_std(pops);

        for (int p = 0; p < pops; ++p) {
            std::vector<brkga3::Gene> g = brkga_.getPopulationGenes(p);   // AoS
            std::vector<brkga3::GeneIndex> rank = brkga_.getRankIndex(p);
            const std::size_t n = g.size() / L;
            std::vector<double> s(L, 0.0), s2(L, 0.0);
            for (std::size_t c = 0; c < n; ++c) {
                const brkga3::Gene* row = &g[c * L];
                for (std::size_t k = 0; k < L; ++k) { s[k] += row[k]; s2[k] += double(row[k]) * row[k]; }
            }
            double sp = 0, sh = 0;
            for (std::size_t k = 0; k < L; ++k) {
                double m = s[k] / n;
                double sd = std::sqrt(std::max(0.0, s2[k] / n - m * m));
                (k < num_ops_ ? sp : sh) += sd;
            }
            prio_std[p] = sp / num_ops_;
            hint_std[p] = (L > num_ops_) ? sh / (L - num_ops_) : 0.0;

            // Operation order of this island's best chromosome
            const brkga3::Gene* best = &g[static_cast<std::size_t>(rank[0]) * L];
            std::vector<int> order(num_ops_);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return best[a] < best[b]; });
            best_order[p] = std::move(order);
        }

        for (int p = 0; p < pops; ++p) {
            diversity_ << elapsed << "," << gen << "," << p << "," << prio_std[p] << ","
                       << hint_std[p] << ",";
            if (pops > 1) {
                // Fraction of positions where the island bests' operation orders differ,
                // averaged over the other islands.
                double d = 0;
                for (int o = 0; o < pops; ++o) {
                    if (o == p) continue;
                    std::size_t diff = 0;
                    for (std::uint32_t k = 0; k < num_ops_; ++k)
                        diff += best_order[p][k] != best_order[o][k];
                    d += double(diff) / num_ops_;
                }
                diversity_ << d / (pops - 1);
            }
            diversity_ << "\n";
        }
        diversity_.flush();
    }

    std::string prefix_;
    brkga3::Brkga& brkga_;
    std::uint32_t num_ops_;
    std::uint32_t num_elites_;
    double popstats_period_, diversity_period_;
    float penalized_from_;   // fitness counted as "penalized" in _popstats.csv
    std::ofstream improvements_, popstats_, diversity_;

    double next_popstats_ = 0.0, next_diversity_ = 0.0;
    double overhead_s_ = 0.0;
    float initial_best_ = 0.0f;
    int best_island_ = 0;
    std::vector<brkga3::Gene> best_genes_;
    int best_gen_ = 0; double best_elapsed_ = 0.0;
    int num_improvements_ = 0;
    int last_gen_ = 0; double last_elapsed_ = 0.0;
};

} // namespace vrp_rpd
