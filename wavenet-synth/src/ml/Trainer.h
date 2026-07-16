// Stage-by-stage trainer for the hierarchical model. Pure C++ (no JUCE),
// designed to be driven from a background thread; progress is reported via
// callback and the whole run can be cancelled through an atomic flag.
//
// Curriculum, exactly as the nesting demands:
//   1. Train stage 0 on raw audio windows until convergence.
//   2. Freeze it, encode the library into embedding sequences.
//   3. Train stage 1 on seqLen-long embedding sequences until convergence.
//   4. Repeat outward: each stage k trains on stage-(k-1) embeddings.
#pragma once

#include "Backend.h"
#include "HierarchicalModel.h"

#include <algorithm>
#include <atomic>
#include <limits>

namespace bbwn
{

struct TrainProgress
{
    int level = 0;          // which stage is training
    int numLevels = 1;
    int epoch = 0;
    int maxEpochs = 0;
    float loss = 0.0f;
    bool finished = false;
    bool cancelled = false;
};

class Trainer
{
public:
    using ProgressFn = std::function<void (const TrainProgress&)>;

    // samples: mono audio clips, already resampled to the model sample rate.
    // backend: optimisation backend; nullptr means single-threaded CPU.
    // Returns true if training ran to completion (not cancelled).
    static bool train (HierarchicalModel& model,
                       const std::vector<std::vector<float>>& samples,
                       std::atomic<bool>& cancelFlag,
                       const ProgressFn& onProgress,
                       TrainBackend* backend = nullptr)
    {
        CpuBackend fallback;
        if (backend == nullptr)
            backend = &fallback;

        const auto& cfg = model.config();
        std::mt19937 rng (0xbeefu);

        // Per-clip embedding sequences from the previous stage; starts as null
        // (stage 0 reads audio directly).
        std::vector<std::vector<std::vector<float>>> prevEmbs;

        for (int level = 0; level < cfg.levels; ++level)
        {
            auto dataset = (level == 0)
                ? buildAudioDataset (samples, cfg, rng)
                : buildEmbeddingDataset (prevEmbs, cfg, rng);

            if (dataset.empty())
                return false;

            if (! trainStage (model, level, dataset, cancelFlag, onProgress, *backend))
            {
                TrainProgress p; p.level = level; p.numLevels = cfg.levels; p.cancelled = true;
                onProgress (p);
                return false;
            }

            // Encode the library through this stage for the next one.
            if (level + 1 < cfg.levels)
                prevEmbs = (level == 0) ? encodeAudioLibrary (model, samples)
                                        : encodeEmbeddingLibrary (model, level, prevEmbs);
        }

        model.setTrained (true);
        TrainProgress p; p.level = cfg.levels - 1; p.numLevels = cfg.levels; p.finished = true;
        onProgress (p);
        return true;
    }

private:
    // ---- datasets --------------------------------------------------------
    static std::vector<Tensor> buildAudioDataset (const std::vector<std::vector<float>>& samples,
                                                  const HierConfig& cfg, std::mt19937& rng)
    {
        std::vector<Tensor> out;
        const int W = cfg.windowSize;
        const int hop = std::max (1, W / 2);
        for (const auto& s : samples)
            for (size_t start = 0; start + (size_t) W <= s.size(); start += (size_t) hop)
            {
                Tensor t (1, W);
                std::copy (s.begin() + (long) start, s.begin() + (long) start + W, t.d.begin());
                out.push_back (std::move (t));
            }
        capDataset (out, (size_t) cfg.maxWindows, rng);
        return out;
    }

    static std::vector<Tensor> buildEmbeddingDataset (
        const std::vector<std::vector<std::vector<float>>>& embs,
        const HierConfig& cfg, std::mt19937& rng)
    {
        std::vector<Tensor> out;
        const int n = cfg.seqLen, D = cfg.latentDim;
        for (const auto& clip : embs)
            for (size_t start = 0; start + (size_t) n <= clip.size(); ++start)
            {
                Tensor t (D, n);
                for (int s = 0; s < n; ++s)
                    for (int d = 0; d < D; ++d)
                        t.at (d, s) = clip[start + (size_t) s][(size_t) d];
                out.push_back (std::move (t));
            }
        capDataset (out, (size_t) cfg.maxWindows, rng);
        return out;
    }

    static void capDataset (std::vector<Tensor>& ds, size_t cap, std::mt19937& rng)
    {
        std::shuffle (ds.begin(), ds.end(), rng);
        if (ds.size() > cap)
            ds.resize (cap);
    }

    // ---- library encoding between stages ----------------------------------
    static std::vector<std::vector<std::vector<float>>> encodeAudioLibrary (
        HierarchicalModel& model, const std::vector<std::vector<float>>& samples)
    {
        const auto& cfg = model.config();
        std::vector<std::vector<std::vector<float>>> out;
        Tensor win (1, cfg.windowSize);
        for (const auto& s : samples)
        {
            std::vector<std::vector<float>> clip;
            for (size_t start = 0; start + (size_t) cfg.windowSize <= s.size();
                 start += (size_t) cfg.windowSize)
            {
                std::copy (s.begin() + (long) start,
                           s.begin() + (long) start + cfg.windowSize, win.d.begin());
                clip.emplace_back();
                model.net (0).encode (win, clip.back());
            }
            if (! clip.empty())
                out.push_back (std::move (clip));
        }
        return out;
    }

    static std::vector<std::vector<std::vector<float>>> encodeEmbeddingLibrary (
        HierarchicalModel& model, int level,
        const std::vector<std::vector<std::vector<float>>>& embs)
    {
        const auto& cfg = model.config();
        std::vector<std::vector<std::vector<float>>> out;
        Tensor seq (cfg.latentDim, cfg.seqLen);
        for (const auto& clip : embs)
        {
            std::vector<std::vector<float>> next;
            for (size_t g = 0; g + (size_t) cfg.seqLen <= clip.size(); g += (size_t) cfg.seqLen)
            {
                for (int s = 0; s < cfg.seqLen; ++s)
                    for (int d = 0; d < cfg.latentDim; ++d)
                        seq.at (d, s) = clip[g + (size_t) s][(size_t) d];
                next.emplace_back();
                model.net (level).encode (seq, next.back());
            }
            if (! next.empty())
                out.push_back (std::move (next));
        }
        return out;
    }

    // ---- per-stage optimisation loop --------------------------------------
    static bool trainStage (HierarchicalModel& model, int level,
                            std::vector<Tensor>& dataset,
                            std::atomic<bool>& cancelFlag,
                            const ProgressFn& onProgress,
                            TrainBackend& backend)
    {
        const auto& cfg = model.config();
        auto& net = model.net (level);

        if (! backend.prepareStage (net, cfg.batchSize))
            return false;

        std::mt19937 rng (0x1234u + (uint32_t) level);
        std::vector<size_t> order (dataset.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;

        float bestLoss = std::numeric_limits<float>::max();
        int epochsSinceImprovement = 0;
        constexpr int patience = 25;
        constexpr float minRelImprovement = 1e-3f;

        for (int epoch = 0; epoch < cfg.maxEpochs; ++epoch)
        {
            std::shuffle (order.begin(), order.end(), rng);
            double epochLoss = 0.0;

            for (size_t i = 0; i < order.size();)
            {
                if (cancelFlag.load (std::memory_order_relaxed))
                    return false;
                const size_t batchEnd = std::min (order.size(), i + (size_t) cfg.batchSize);
                const auto batchN = (int) (batchEnd - i);
                epochLoss += (double) backend.trainBatch (net, dataset, order.data() + i,
                                                          batchN, cfg.learningRate)
                             * (double) batchN;
                i = batchEnd;
            }
            const float loss = (float) (epochLoss / (double) dataset.size());

            TrainProgress p;
            p.level = level; p.numLevels = cfg.levels;
            p.epoch = epoch + 1; p.maxEpochs = cfg.maxEpochs; p.loss = loss;
            onProgress (p);

            if (loss < cfg.targetLoss)
                break;                                   // converged to target
            if (loss < bestLoss * (1.0f - minRelImprovement))
            {
                bestLoss = loss;
                epochsSinceImprovement = 0;
            }
            else if (++epochsSinceImprovement >= patience)
                break;                                   // plateaued
        }
        backend.finishStage (net);   // GPU backends sync weights back here
        return true;
    }
};

} // namespace bbwn
