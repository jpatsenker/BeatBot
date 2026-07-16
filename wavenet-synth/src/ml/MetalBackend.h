// Factory for the Metal GPU training backend (implemented in
// MetalBackend.mm, compiled on Apple platforms only — the build defines
// BBWN_HAS_METAL when it is available).
//
// createMetalBackend() initialises a Metal device, compiles the kernels,
// and runs a self-test: one identical minibatch is trained on both the CPU
// reference backend and the GPU, and the resulting weights are compared.
// If anything fails — no device, compile error, numerical mismatch — it
// returns nullptr with a human-readable reason, and the caller falls back
// to the CPU backend. A kernel bug can therefore never silently corrupt
// training.
#pragma once

#include "Backend.h"

#include <memory>
#include <string>

namespace bbwn
{

std::unique_ptr<TrainBackend> createMetalBackend (std::string& errorOut);

} // namespace bbwn
