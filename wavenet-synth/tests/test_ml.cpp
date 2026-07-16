// Standalone test of the ML core (no JUCE needed):
//   1. gradient check on Conv1d/Dense via finite differences
//   2. trains a small 2-level hierarchical model on synthetic audio and
//      asserts the reconstruction loss drops substantially
//   3. round-trips serialization and checks decode output is bit-identical
//
// Build:  g++ -O2 -std=c++17 tests/test_ml.cpp -o test_ml && ./test_ml

#include "../src/ml/Trainer.h"

#include <cstdio>

using namespace bbwn;

static int failures = 0;
#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (! (cond)) { std::printf ("FAIL: %s\n", msg); ++failures; }       \
        else          { std::printf ("ok:   %s\n", msg); }                   \
    } while (false)

// Finite-difference gradient check for a tiny autoencoder.
static void gradCheck()
{
    AEConfig ac;
    ac.inCh = 1; ac.width = 16; ac.channels = 4; ac.blocks = 2; ac.latentDim = 3;
    WaveNetAutoencoder net;
    std::mt19937 rng (7);
    net.init (ac, rng);

    Tensor x (1, 16);
    std::mt19937 xr (11);
    std::normal_distribution<float> nd (0.0f, 0.5f);
    for (auto& v : x.d) v = nd (xr);

    auto params = net.params();
    for (auto* p : params) p->zeroGrad();
    net.accumulateGradients (x);

    // check a few weights in the first param block and the last
    double worst = 0.0;
    for (auto* p : { params.front(), params[params.size() / 2], params.back() })
    {
        for (size_t i = 0; i < std::min<size_t> (4, p->w.size()); ++i)
        {
            const float eps = 1e-3f;
            const float orig = p->w[i];
            p->w[i] = orig + eps;
            const float lp = net.accumulateGradientsLossOnly (x);
            p->w[i] = orig - eps;
            const float lm = net.accumulateGradientsLossOnly (x);
            p->w[i] = orig;
            const double numeric = (lp - lm) / (2.0 * eps);
            const double analytic = p->g[i];
            const double denom = std::max (1e-6, std::abs (numeric) + std::abs (analytic));
            worst = std::max (worst, std::abs (numeric - analytic) / denom);
        }
    }
    std::printf ("grad check worst relative error: %g\n", worst);
    CHECK (worst < 0.05, "analytic gradients match finite differences");
}

int main()
{
    gradCheck();

    // ---- synthetic "sample library": two decaying sine blips -------------
    std::vector<std::vector<float>> samples;
    for (int s = 0; s < 2; ++s)
    {
        std::vector<float> clip (8192);
        const float f = (s == 0 ? 0.02f : 0.037f);
        for (size_t i = 0; i < clip.size(); ++i)
            clip[i] = 0.8f * std::sin (2.0f * 3.14159265f * f * (float) i)
                      * std::exp (-(float) i / 6000.0f);
        samples.push_back (std::move (clip));
    }

    HierConfig cfg;
    cfg.windowSize = 128;
    cfg.seqLen = 4;
    cfg.levels = 2;
    cfg.channels = 12;
    cfg.blocks = 3;
    cfg.latentDim = 4;
    cfg.maxEpochs = 60;
    cfg.batchSize = 8;
    cfg.maxWindows = 128;
    cfg.learningRate = 2e-3f;
    cfg.targetLoss = 1e-4f;

    HierarchicalModel model;
    model.init (cfg);
    CHECK (model.contextSamples() == 128 * 4, "context size = windowSize * seqLen^(levels-1)");

    float firstLoss[8] = {}, lastLoss[8] = {};
    bool seen[8] = {};
    std::atomic<bool> cancel { false };
    const bool completed = Trainer::train (model, samples, cancel,
        [&] (const TrainProgress& p)
        {
            if (p.finished || p.cancelled) return;
            if (! seen[p.level]) { firstLoss[p.level] = p.loss; seen[p.level] = true; }
            lastLoss[p.level] = p.loss;
            if (p.epoch % 20 == 0 || p.epoch == 1)
                std::printf ("  level %d epoch %3d loss %.6f\n", p.level, p.epoch, p.loss);
        });

    CHECK (completed, "training ran to completion");
    CHECK (model.isTrained(), "model marked trained");
    for (int l = 0; l < cfg.levels; ++l)
    {
        std::printf ("level %d: first %.6f -> last %.6f\n", l, firstLoss[l], lastLoss[l]);
        CHECK (seen[l], "stage reported progress");
        CHECK (lastLoss[l] < firstLoss[l] * 0.5f, "stage loss dropped by at least 2x");
    }

    // ---- decode from a latent point ---------------------------------------
    std::vector<float> z (4, 0.0f);
    auto audio0 = model.decodeToAudio (z);
    CHECK ((int) audio0.size() == model.contextSamples(), "decode produces full context length");

    // ---- encode a real region and check reconstruction is sane ------------
    auto zEnc = model.encodeAudio (samples[0].data(), model.contextSamples());
    CHECK ((int) zEnc.size() == cfg.latentDim, "encode yields latentDim values");
    auto recon = model.decodeToAudio (zEnc);
    double err = 0.0, ref = 0.0;
    for (int i = 0; i < model.contextSamples(); ++i)
    {
        const double e = recon[(size_t) i] - samples[0][(size_t) i];
        err += e * e;
        ref += samples[0][(size_t) i] * samples[0][(size_t) i];
    }
    std::printf ("encode->decode relative error: %.4f\n", err / std::max (1e-9, ref));
    CHECK (err < ref, "hierarchical reconstruction beats silence baseline");

    // ---- serialization round-trip ------------------------------------------
    std::vector<uint8_t> blob;
    model.save (blob);
    HierarchicalModel model2;
    CHECK (model2.load (blob.data(), blob.size()), "load succeeds");
    CHECK (model2.isTrained(), "trained flag survives round-trip");
    CHECK (model2.config() == cfg, "config survives round-trip");
    auto audioA = model.decodeToAudio (zEnc);
    auto audioB = model2.decodeToAudio (zEnc);
    bool identical = audioA.size() == audioB.size();
    for (size_t i = 0; identical && i < audioA.size(); ++i)
        identical = (audioA[i] == audioB[i]);
    CHECK (identical, "decoded audio identical after serialization round-trip");

    std::printf (failures == 0 ? "\nALL TESTS PASSED\n" : "\n%d FAILURES\n", failures);
    return failures == 0 ? 0 : 1;
}
