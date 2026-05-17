#pragma once

#include "microgpt/parameter.hpp"
#include "microgpt/tensor.hpp"

#include <string>
#include <vector>

namespace microgpt {

/**
 * Runtime options for the optional OpenCL backend.
 *
 * OpenCL is intentionally not required for the project. The CPU path is the
 * reference implementation and always remains available. When OpenCL is enabled
 * from the CLI, selected dense matrix operations are dispatched to the chosen
 * device.
 */
struct OpenCLDeviceSelection {
    int platform_index = 0;
    int device_index = 0;
};

/** Human-readable description of one OpenCL device discovered on the system. */
struct OpenCLDeviceInfo {
    int platform_index = 0;
    int device_index = 0;
    std::string platform_name;
    std::string device_name;
    std::string device_type;
};

/** True when this binary was compiled with OpenCL headers/libraries. */
bool opencl_compiled_in();

/** Enumerate devices. Returns an empty vector when OpenCL is not compiled in or cannot be queried. */
std::vector<OpenCLDeviceInfo> list_opencl_devices();

/** Print discovered OpenCL devices in a CLI-friendly format. */
void print_opencl_devices();

/**
 * Initialize the global OpenCL runtime.
 *
 * Throws std::runtime_error when OpenCL support is missing, the selected device
 * does not exist, or kernel compilation fails.
 */
void initialize_opencl(const OpenCLDeviceSelection& selection);

/** Disable OpenCL and force CPU code paths. */
void shutdown_opencl();

/** True after initialize_opencl() succeeds. */
bool opencl_enabled();

/** Name of the selected device, or "CPU" when the backend is disabled. */
std::string active_compute_backend_name();

/**
 * Try to evaluate y = x * weight + bias on the active OpenCL device.
 *
 * Shapes:
 *   x      : [rows, in_features]
 *   weight : [in_features, out_features]
 *   bias   : [1, out_features]
 *   y      : [rows, out_features]
 *
 * Returns false when OpenCL is disabled, allowing callers to fall back to CPU.
 * Throws when OpenCL is enabled but the device operation fails.
 */
bool try_linear_forward_opencl(
    const Tensor2D& x,
    const Parameter& weight,
    const Parameter& bias,
    Tensor2D& y
);

/**
 * Try to evaluate Linear::backward() on the active OpenCL device.
 *
 * Computes the three dense-layer gradients:
 *   grad_input  = grad_output * transpose(weight)
 *   grad_weight = transpose(input) * grad_output
 *   grad_bias   = row_sum(grad_output)
 *
 * The returned grad_weight/grad_bias are DELTAS for this backward call.
 * Linear::backward() still accumulates them into Parameter::grad on the CPU,
 * because AdamW and gradient clipping are intentionally kept in readable C++.
 */
bool try_linear_backward_opencl(
    const Tensor2D& input,
    const Tensor2D& grad_output,
    const Parameter& weight,
    Tensor2D& grad_input,
    std::vector<float>& grad_weight,
    std::vector<float>& grad_bias
);

} // namespace microgpt
