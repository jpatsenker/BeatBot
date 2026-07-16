// Training backend abstraction. The Trainer drives whichever backend it is
// given one minibatch at a time; the backend owns the optimizer state and,
// for GPU backends, keeps the weights resident between batches (prepareStage
// uploads, finishStage syncs back into the CPU-side net).
#pragma once

#include "WaveNetAutoencoder.h"

#include <functional>
#include <string>

namespace bbwn
{

class TrainBackend
{
public:
    virtual ~TrainBackend() = default;

    // Optional diagnostics sink (the plugin routes this into its log panel).
    using LogFn = std::function<void (const std::string&)>;
    void setLogger (LogFn fn) { logFn = std::move (fn); }

    // Called once before a stage starts training. maxBatch is the largest
    // `count` that trainBatch will ever be called with for this stage.
    virtual bool prepareStage (WaveNetAutoencoder& net, int maxBatch) = 0;

    // Compute gradients over dataset[indices[0..count)] and take one
    // optimizer step. Returns the mean reconstruction loss over the batch.
    virtual float trainBatch (WaveNetAutoencoder& net,
                              const std::vector<Tensor>& dataset,
                              const size_t* indices, int count, float lr) = 0;

    // Called once after the stage converges; must leave `net`'s CPU-side
    // weights up to date (the trainer encodes the library through them).
    virtual void finishStage (WaveNetAutoencoder& net) = 0;

    virtual const char* name() const = 0;

protected:
    void log (const std::string& s) const
    {
        if (logFn)
            logFn (s);
    }

private:
    LogFn logFn;
};

// Reference implementation: single-threaded CPU, exactly the hand-written
// backprop in WaveNetAutoencoder. This is the debugging ground truth that
// GPU backends are validated against.
class CpuBackend : public TrainBackend
{
public:
    bool prepareStage (WaveNetAutoencoder& net, int) override
    {
        opt.attach (net.params());
        opt.reset();
        return true;
    }

    float trainBatch (WaveNetAutoencoder& net, const std::vector<Tensor>& dataset,
                      const size_t* indices, int count, float lr) override
    {
        float sum = 0.0f;
        for (int i = 0; i < count; ++i)
            sum += net.accumulateGradients (dataset[indices[(size_t) i]]);
        opt.step (lr, 1.0f / (float) count);
        return sum / (float) count;
    }

    void finishStage (WaveNetAutoencoder&) override {}   // weights already live in net

    const char* name() const override { return "CPU (single-threaded)"; }

private:
    Adam opt;
};

} // namespace bbwn
