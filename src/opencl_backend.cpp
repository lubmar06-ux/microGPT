#include "microgpt/opencl_backend.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>

#if defined(MICROGPT_HAS_OPENCL)
#  if defined(__APPLE__)
#    include <OpenCL/opencl.h>
#  else
#    include <CL/cl.h>
#  endif
#endif

namespace microgpt {

namespace {

#if defined(MICROGPT_HAS_OPENCL)

const char* kOpenCLKernels = R"CLC(
__kernel void linear_forward(
    __global const float* x,
    __global const float* w,
    __global const float* b,
    __global float* y,
    const int rows,
    const int in_cols,
    const int out_cols
) {
    const int o = (int)get_global_id(0);
    const int r = (int)get_global_id(1);
    if (r >= rows || o >= out_cols) return;

    float sum = b[o];
    for (int i = 0; i < in_cols; ++i) {
        // weight is row-major: [in_cols, out_cols]
        sum += x[r * in_cols + i] * w[i * out_cols + o];
    }
    y[r * out_cols + o] = sum;
}

__kernel void linear_backward_input(
    __global const float* grad_output,
    __global const float* w,
    __global float* grad_input,
    const int rows,
    const int in_cols,
    const int out_cols
) {
    const int i = (int)get_global_id(0);
    const int r = (int)get_global_id(1);
    if (r >= rows || i >= in_cols) return;

    float sum = 0.0f;
    for (int o = 0; o < out_cols; ++o) {
        sum += grad_output[r * out_cols + o] * w[i * out_cols + o];
    }
    grad_input[r * in_cols + i] = sum;
}

__kernel void linear_backward_weight(
    __global const float* x,
    __global const float* grad_output,
    __global float* grad_weight,
    const int rows,
    const int in_cols,
    const int out_cols
) {
    const int o = (int)get_global_id(0);
    const int i = (int)get_global_id(1);
    if (i >= in_cols || o >= out_cols) return;

    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        sum += x[r * in_cols + i] * grad_output[r * out_cols + o];
    }
    grad_weight[i * out_cols + o] = sum;
}

__kernel void linear_backward_bias(
    __global const float* grad_output,
    __global float* grad_bias,
    const int rows,
    const int out_cols
) {
    const int o = (int)get_global_id(0);
    if (o >= out_cols) return;

    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        sum += grad_output[r * out_cols + o];
    }
    grad_bias[o] = sum;
}
)CLC";

std::string get_platform_string(cl_platform_id platform, cl_platform_info param) {
    size_t size = 0;
    clGetPlatformInfo(platform, param, 0, nullptr, &size);
    std::string s(size, '\0');
    if (size > 0) clGetPlatformInfo(platform, param, size, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string get_device_string(cl_device_id device, cl_device_info param) {
    size_t size = 0;
    clGetDeviceInfo(device, param, 0, nullptr, &size);
    std::string s(size, '\0');
    if (size > 0) clGetDeviceInfo(device, param, size, s.data(), nullptr);
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string device_type_to_string(cl_device_type type) {
    if (type & CL_DEVICE_TYPE_GPU) return "GPU";
    if (type & CL_DEVICE_TYPE_CPU) return "CPU";
    if (type & CL_DEVICE_TYPE_ACCELERATOR) return "ACCELERATOR";
    if (type & CL_DEVICE_TYPE_DEFAULT) return "DEFAULT";
    return "UNKNOWN";
}

void check_cl(cl_int err, const char* what) {
    if (err != CL_SUCCESS) {
        std::ostringstream ss;
        ss << what << " failed with OpenCL error " << err;
        throw std::runtime_error(ss.str());
    }
}

struct DeviceBuffer {
    cl_mem mem = nullptr;
    size_t capacity_bytes = 0;

    void release() {
        if (mem) clReleaseMemObject(mem);
        mem = nullptr;
        capacity_bytes = 0;
    }

    void ensure(cl_context context, size_t required_bytes) {
        if (required_bytes == 0) required_bytes = sizeof(float);
        if (mem && capacity_bytes >= required_bytes) return;
        release();
        cl_int err = CL_SUCCESS;
        mem = clCreateBuffer(context, CL_MEM_READ_WRITE, required_bytes, nullptr, &err);
        check_cl(err, "clCreateBuffer(reusable)");
        capacity_bytes = required_bytes;
    }
};

struct OpenCLRuntime {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel linear_forward_kernel = nullptr;
    cl_kernel backward_input_kernel = nullptr;
    cl_kernel backward_weight_kernel = nullptr;
    cl_kernel backward_bias_kernel = nullptr;
    std::string device_name;

    // Reusable buffers. The earlier implementation created and destroyed OpenCL
    // buffers on every Linear::forward() call, which absolutely murders tiny
    // kernels. These buffers grow as needed and are reused across calls.
    DeviceBuffer x_buf;
    DeviceBuffer w_buf;
    DeviceBuffer b_buf;
    DeviceBuffer y_buf;
    DeviceBuffer go_buf;
    DeviceBuffer gi_buf;
    DeviceBuffer gw_buf;
    DeviceBuffer gb_buf;

    ~OpenCLRuntime() { release(); }

    void release() {
        x_buf.release();
        w_buf.release();
        b_buf.release();
        y_buf.release();
        go_buf.release();
        gi_buf.release();
        gw_buf.release();
        gb_buf.release();

        if (linear_forward_kernel) clReleaseKernel(linear_forward_kernel);
        if (backward_input_kernel) clReleaseKernel(backward_input_kernel);
        if (backward_weight_kernel) clReleaseKernel(backward_weight_kernel);
        if (backward_bias_kernel) clReleaseKernel(backward_bias_kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);

        platform = nullptr;
        device = nullptr;
        context = nullptr;
        queue = nullptr;
        program = nullptr;
        linear_forward_kernel = nullptr;
        backward_input_kernel = nullptr;
        backward_weight_kernel = nullptr;
        backward_bias_kernel = nullptr;
        device_name.clear();
    }

    void init(const OpenCLDeviceSelection& selection) {
        release();

        cl_uint platform_count = 0;
        check_cl(clGetPlatformIDs(0, nullptr, &platform_count), "clGetPlatformIDs(count)");
        if (platform_count == 0) throw std::runtime_error("No OpenCL platforms found");

        std::vector<cl_platform_id> platforms(platform_count);
        check_cl(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs(list)");

        if (selection.platform_index < 0 || selection.platform_index >= static_cast<int>(platforms.size())) {
            throw std::runtime_error("OpenCL platform index is out of range");
        }
        platform = platforms[static_cast<std::size_t>(selection.platform_index)];

        cl_uint device_count = 0;
        check_cl(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &device_count), "clGetDeviceIDs(count)");
        if (device_count == 0) throw std::runtime_error("Selected OpenCL platform has no devices");

        std::vector<cl_device_id> devices(device_count);
        check_cl(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, device_count, devices.data(), nullptr), "clGetDeviceIDs(list)");

        if (selection.device_index < 0 || selection.device_index >= static_cast<int>(devices.size())) {
            throw std::runtime_error("OpenCL device index is out of range");
        }
        device = devices[static_cast<std::size_t>(selection.device_index)];
        device_name = get_device_string(device, CL_DEVICE_NAME);

        cl_int err = CL_SUCCESS;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        check_cl(err, "clCreateContext");

#  if defined(CL_VERSION_2_0)
        const cl_queue_properties props[] = {0};
        queue = clCreateCommandQueueWithProperties(context, device, props, &err);
#  else
        queue = clCreateCommandQueue(context, device, 0, &err);
#  endif
        check_cl(err, "clCreateCommandQueue");

        const char* src = kOpenCLKernels;
        const size_t len = std::char_traits<char>::length(kOpenCLKernels);
        program = clCreateProgramWithSource(context, 1, &src, &len, &err);
        check_cl(err, "clCreateProgramWithSource");

        err = clBuildProgram(program, 1, &device, "", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::string log(log_size, '\0');
            if (log_size > 0) {
                clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
            }
            throw std::runtime_error("OpenCL kernel build failed:\n" + log);
        }

        linear_forward_kernel = clCreateKernel(program, "linear_forward", &err);
        check_cl(err, "clCreateKernel(linear_forward)");
        backward_input_kernel = clCreateKernel(program, "linear_backward_input", &err);
        check_cl(err, "clCreateKernel(linear_backward_input)");
        backward_weight_kernel = clCreateKernel(program, "linear_backward_weight", &err);
        check_cl(err, "clCreateKernel(linear_backward_weight)");
        backward_bias_kernel = clCreateKernel(program, "linear_backward_bias", &err);
        check_cl(err, "clCreateKernel(linear_backward_bias)");
    }

    void write_buffer(DeviceBuffer& buf, const void* ptr, size_t bytes, const char* name) {
        buf.ensure(context, bytes);
        if (bytes > 0) {
            std::string label = std::string("clEnqueueWriteBuffer(") + name + ")";
            check_cl(clEnqueueWriteBuffer(queue, buf.mem, CL_FALSE, 0, bytes, ptr, 0, nullptr, nullptr), label.c_str());
        }
    }

    bool linear_forward(const Tensor2D& x, const Parameter& weight, const Parameter& bias, Tensor2D& y) {
        if (!context || !queue || !linear_forward_kernel) return false;
        if (x.cols != weight.rows || bias.rows != 1 || bias.cols != weight.cols) {
            throw std::runtime_error("OpenCL linear_forward shape mismatch");
        }

        y.resize(x.rows, weight.cols, 0.0f);

        const size_t x_bytes = x.data.size() * sizeof(float);
        const size_t w_bytes = weight.value.size() * sizeof(float);
        const size_t b_bytes = bias.value.size() * sizeof(float);
        const size_t y_bytes = y.data.size() * sizeof(float);

        write_buffer(x_buf, x.data.data(), x_bytes, "x");
        write_buffer(w_buf, weight.value.data(), w_bytes, "weight");
        write_buffer(b_buf, bias.value.data(), b_bytes, "bias");
        y_buf.ensure(context, y_bytes);

        const int rows = x.rows;
        const int in_cols = x.cols;
        const int out_cols = weight.cols;

        check_cl(clSetKernelArg(linear_forward_kernel, 0, sizeof(cl_mem), &x_buf.mem), "clSetKernelArg(linear_forward x)");
        check_cl(clSetKernelArg(linear_forward_kernel, 1, sizeof(cl_mem), &w_buf.mem), "clSetKernelArg(linear_forward w)");
        check_cl(clSetKernelArg(linear_forward_kernel, 2, sizeof(cl_mem), &b_buf.mem), "clSetKernelArg(linear_forward b)");
        check_cl(clSetKernelArg(linear_forward_kernel, 3, sizeof(cl_mem), &y_buf.mem), "clSetKernelArg(linear_forward y)");
        check_cl(clSetKernelArg(linear_forward_kernel, 4, sizeof(int), &rows), "clSetKernelArg(linear_forward rows)");
        check_cl(clSetKernelArg(linear_forward_kernel, 5, sizeof(int), &in_cols), "clSetKernelArg(linear_forward in_cols)");
        check_cl(clSetKernelArg(linear_forward_kernel, 6, sizeof(int), &out_cols), "clSetKernelArg(linear_forward out_cols)");

        const size_t global[2] = {static_cast<size_t>(out_cols), static_cast<size_t>(rows)};
        check_cl(clEnqueueNDRangeKernel(queue, linear_forward_kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel(linear_forward)");
        check_cl(clEnqueueReadBuffer(queue, y_buf.mem, CL_TRUE, 0, y_bytes, y.data.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer(y)");
        return true;
    }

    bool linear_backward(
        const Tensor2D& input,
        const Tensor2D& grad_output,
        const Parameter& weight,
        Tensor2D& grad_input,
        std::vector<float>& grad_weight,
        std::vector<float>& grad_bias
    ) {
        if (!context || !queue || !backward_input_kernel || !backward_weight_kernel || !backward_bias_kernel) return false;
        if (input.rows != grad_output.rows || input.cols != weight.rows || grad_output.cols != weight.cols) {
            throw std::runtime_error("OpenCL linear_backward shape mismatch");
        }

        grad_input.resize(input.rows, input.cols, 0.0f);
        grad_weight.assign(weight.value.size(), 0.0f);
        grad_bias.assign(static_cast<std::size_t>(weight.cols), 0.0f);

        const size_t x_bytes = input.data.size() * sizeof(float);
        const size_t go_bytes = grad_output.data.size() * sizeof(float);
        const size_t w_bytes = weight.value.size() * sizeof(float);
        const size_t gi_bytes = grad_input.data.size() * sizeof(float);
        const size_t gw_bytes = grad_weight.size() * sizeof(float);
        const size_t gb_bytes = grad_bias.size() * sizeof(float);

        write_buffer(x_buf, input.data.data(), x_bytes, "backward_input_x");
        write_buffer(go_buf, grad_output.data.data(), go_bytes, "grad_output");
        write_buffer(w_buf, weight.value.data(), w_bytes, "backward_weight_w");
        gi_buf.ensure(context, gi_bytes);
        gw_buf.ensure(context, gw_bytes);
        gb_buf.ensure(context, gb_bytes);

        const int rows = input.rows;
        const int in_cols = input.cols;
        const int out_cols = weight.cols;

        // grad_input = grad_output * W^T
        check_cl(clSetKernelArg(backward_input_kernel, 0, sizeof(cl_mem), &go_buf.mem), "clSetKernelArg(backward_input go)");
        check_cl(clSetKernelArg(backward_input_kernel, 1, sizeof(cl_mem), &w_buf.mem), "clSetKernelArg(backward_input w)");
        check_cl(clSetKernelArg(backward_input_kernel, 2, sizeof(cl_mem), &gi_buf.mem), "clSetKernelArg(backward_input gi)");
        check_cl(clSetKernelArg(backward_input_kernel, 3, sizeof(int), &rows), "clSetKernelArg(backward_input rows)");
        check_cl(clSetKernelArg(backward_input_kernel, 4, sizeof(int), &in_cols), "clSetKernelArg(backward_input in_cols)");
        check_cl(clSetKernelArg(backward_input_kernel, 5, sizeof(int), &out_cols), "clSetKernelArg(backward_input out_cols)");
        const size_t gi_global[2] = {static_cast<size_t>(in_cols), static_cast<size_t>(rows)};
        check_cl(clEnqueueNDRangeKernel(queue, backward_input_kernel, 2, nullptr, gi_global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel(linear_backward_input)");

        // grad_weight = input^T * grad_output
        check_cl(clSetKernelArg(backward_weight_kernel, 0, sizeof(cl_mem), &x_buf.mem), "clSetKernelArg(backward_weight x)");
        check_cl(clSetKernelArg(backward_weight_kernel, 1, sizeof(cl_mem), &go_buf.mem), "clSetKernelArg(backward_weight go)");
        check_cl(clSetKernelArg(backward_weight_kernel, 2, sizeof(cl_mem), &gw_buf.mem), "clSetKernelArg(backward_weight gw)");
        check_cl(clSetKernelArg(backward_weight_kernel, 3, sizeof(int), &rows), "clSetKernelArg(backward_weight rows)");
        check_cl(clSetKernelArg(backward_weight_kernel, 4, sizeof(int), &in_cols), "clSetKernelArg(backward_weight in_cols)");
        check_cl(clSetKernelArg(backward_weight_kernel, 5, sizeof(int), &out_cols), "clSetKernelArg(backward_weight out_cols)");
        const size_t gw_global[2] = {static_cast<size_t>(out_cols), static_cast<size_t>(in_cols)};
        check_cl(clEnqueueNDRangeKernel(queue, backward_weight_kernel, 2, nullptr, gw_global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel(linear_backward_weight)");

        // grad_bias = sum_rows(grad_output)
        check_cl(clSetKernelArg(backward_bias_kernel, 0, sizeof(cl_mem), &go_buf.mem), "clSetKernelArg(backward_bias go)");
        check_cl(clSetKernelArg(backward_bias_kernel, 1, sizeof(cl_mem), &gb_buf.mem), "clSetKernelArg(backward_bias gb)");
        check_cl(clSetKernelArg(backward_bias_kernel, 2, sizeof(int), &rows), "clSetKernelArg(backward_bias rows)");
        check_cl(clSetKernelArg(backward_bias_kernel, 3, sizeof(int), &out_cols), "clSetKernelArg(backward_bias out_cols)");
        const size_t gb_global[1] = {static_cast<size_t>(out_cols)};
        check_cl(clEnqueueNDRangeKernel(queue, backward_bias_kernel, 1, nullptr, gb_global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel(linear_backward_bias)");

        check_cl(clEnqueueReadBuffer(queue, gi_buf.mem, CL_FALSE, 0, gi_bytes, grad_input.data.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer(grad_input)");
        check_cl(clEnqueueReadBuffer(queue, gw_buf.mem, CL_FALSE, 0, gw_bytes, grad_weight.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer(grad_weight)");
        check_cl(clEnqueueReadBuffer(queue, gb_buf.mem, CL_TRUE, 0, gb_bytes, grad_bias.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer(grad_bias)");
        return true;
    }
};

std::unique_ptr<OpenCLRuntime> g_runtime;

#else

struct OpenCLRuntime {};

#endif

} // namespace

bool opencl_compiled_in() {
#if defined(MICROGPT_HAS_OPENCL)
    return true;
#else
    return false;
#endif
}

std::vector<OpenCLDeviceInfo> list_opencl_devices() {
    std::vector<OpenCLDeviceInfo> result;

#if defined(MICROGPT_HAS_OPENCL)
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) return result;

    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), nullptr) != CL_SUCCESS) return result;

    for (int pi = 0; pi < static_cast<int>(platforms.size()); ++pi) {
        const std::string platform_name = get_platform_string(platforms[static_cast<std::size_t>(pi)], CL_PLATFORM_NAME);

        cl_uint device_count = 0;
        if (clGetDeviceIDs(platforms[static_cast<std::size_t>(pi)], CL_DEVICE_TYPE_ALL, 0, nullptr, &device_count) != CL_SUCCESS) continue;

        std::vector<cl_device_id> devices(device_count);
        if (clGetDeviceIDs(platforms[static_cast<std::size_t>(pi)], CL_DEVICE_TYPE_ALL, device_count, devices.data(), nullptr) != CL_SUCCESS) continue;

        for (int di = 0; di < static_cast<int>(devices.size()); ++di) {
            cl_device_type type = 0;
            clGetDeviceInfo(devices[static_cast<std::size_t>(di)], CL_DEVICE_TYPE, sizeof(type), &type, nullptr);
            OpenCLDeviceInfo info;
            info.platform_index = pi;
            info.device_index = di;
            info.platform_name = platform_name;
            info.device_name = get_device_string(devices[static_cast<std::size_t>(di)], CL_DEVICE_NAME);
            info.device_type = device_type_to_string(type);
            result.push_back(info);
        }
    }
#endif

    return result;
}

void print_opencl_devices() {
    if (!opencl_compiled_in()) {
        std::cout << "OpenCL support was not compiled into this binary.\n";
        return;
    }

    const auto devices = list_opencl_devices();
    if (devices.empty()) {
        std::cout << "No OpenCL devices found.\n";
        return;
    }

    std::cout << "OpenCL devices:\n";
    for (const auto& d : devices) {
        std::cout << "  platform " << d.platform_index
                  << ", device " << d.device_index
                  << " | " << d.device_type
                  << " | " << d.platform_name
                  << " | " << d.device_name << "\n";
    }
}

void initialize_opencl(const OpenCLDeviceSelection& selection) {
#if defined(MICROGPT_HAS_OPENCL)
    g_runtime = std::make_unique<OpenCLRuntime>();
    g_runtime->init(selection);
    std::cout << "OpenCL backend active: " << g_runtime->device_name << "\n";
    std::cout << "OpenCL acceleration mode: reusable buffers + Linear forward/backward kernels\n";
#else
    (void)selection;
    throw std::runtime_error("This binary was built without OpenCL support. Install OpenCL headers/runtime and rebuild with MICROGPT_ENABLE_OPENCL=ON.");
#endif
}

void shutdown_opencl() {
#if defined(MICROGPT_HAS_OPENCL)
    g_runtime.reset();
#endif
}

bool opencl_enabled() {
#if defined(MICROGPT_HAS_OPENCL)
    return static_cast<bool>(g_runtime);
#else
    return false;
#endif
}

std::string active_compute_backend_name() {
#if defined(MICROGPT_HAS_OPENCL)
    if (g_runtime) return "OpenCL: " + g_runtime->device_name;
#endif
    return "CPU";
}

bool try_linear_forward_opencl(
    const Tensor2D& x,
    const Parameter& weight,
    const Parameter& bias,
    Tensor2D& y
) {
#if defined(MICROGPT_HAS_OPENCL)
    if (!g_runtime) return false;
    return g_runtime->linear_forward(x, weight, bias, y);
#else
    (void)x;
    (void)weight;
    (void)bias;
    (void)y;
    return false;
#endif
}

bool try_linear_backward_opencl(
    const Tensor2D& input,
    const Tensor2D& grad_output,
    const Parameter& weight,
    Tensor2D& grad_input,
    std::vector<float>& grad_weight,
    std::vector<float>& grad_bias
) {
#if defined(MICROGPT_HAS_OPENCL)
    if (!g_runtime) return false;
    return g_runtime->linear_backward(input, grad_output, weight, grad_input, grad_weight, grad_bias);
#else
    (void)input;
    (void)grad_output;
    (void)weight;
    (void)grad_input;
    (void)grad_weight;
    (void)grad_bias;
    return false;
#endif
}

} // namespace microgpt
