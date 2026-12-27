#include <cuda.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <cmath>
#include <csignal>
#include <string>

volatile std::sig_atomic_t stopping = 0;
void requestStop(int) { stopping = 1; }

#define PARAMS(type, name) type name{}; name.structSize = type##_STRUCT_SIZE
#define CHECK(action) check(action, #action)
void check(CUptiResult result, const char* action) {
    if (result == CUPTI_SUCCESS) return;
    const char* reason = nullptr;
    cuptiGetResultString(result, &reason);
    throw std::runtime_error(std::string(action) + ": " + std::to_string(result) +
                             " " + (reason ? reason : "unknown error"));
}

using Names = std::vector<const char*>;
Names names = {
    "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active_realtime_v2.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
};

std::vector<uint8_t> configure(CUpti_Profiler_Host_Object* host) {
    for (auto name : names) {
        PARAMS(CUpti_Profiler_Host_GetMetricProperties_Params, meta);
        meta.pHostObject = host;
        meta.pMetricName = name;
        CHECK(cuptiProfilerHostGetMetricProperties(&meta));
        std::cerr << name << " : " << meta.pDescription << "\n";
    }
    PARAMS(CUpti_Profiler_Host_ConfigAddMetrics_Params, add);
    add.pHostObject = host;
    add.ppMetricNames = names.data();
    add.numMetrics = names.size();
    CHECK(cuptiProfilerHostConfigAddMetrics(&add));
    PARAMS(CUpti_Profiler_Host_GetConfigImageSize_Params, size);
    size.pHostObject = host;
    CHECK(cuptiProfilerHostGetConfigImageSize(&size));
    std::vector<uint8_t> config(size.configImageSize);
    PARAMS(CUpti_Profiler_Host_GetConfigImage_Params, image);
    image.pHostObject = host;
    image.configImageSize = config.size();
    image.pConfigImage = config.data();
    CHECK(cuptiProfilerHostGetConfigImage(&image));
    PARAMS(CUpti_Profiler_Host_GetNumOfPasses_Params, passes);
    passes.pConfigImage = config.data();
    passes.configImageSize = config.size();
    CHECK(cuptiProfilerHostGetNumOfPasses(&passes));
    std::cerr << "Passes: " << passes.numOfPasses << "\n";
    if (passes.numOfPasses != 1) throw std::runtime_error("PM sampling needs one pass");
    return config;
}

void sample(CUpti_PmSampling_Object* pm, CUpti_Profiler_Host_Object* host,
            const std::vector<uint8_t>& config) {
    PARAMS(CUpti_PmSampling_SetConfig_Params, settings);
    settings.pPmSamplingObject = pm;
    settings.pConfig = config.data();
    settings.configSize = config.size();
    settings.hardwareBufferSize = 8 * 1024 * 1024;
    settings.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    settings.samplingInterval = 1000000;  // 1 ms
    CHECK(cuptiPmSamplingSetConfig(&settings));

    PARAMS(CUpti_PmSampling_GetCounterDataSize_Params, size);
    size.pPmSamplingObject = pm;
    size.pMetricNames = names.data();
    size.numMetrics = names.size();
    size.maxSamples = 4096;
    CHECK(cuptiPmSamplingGetCounterDataSize(&size));
    std::vector<uint8_t> data(size.counterDataSize);
    PARAMS(CUpti_PmSampling_CounterDataImage_Initialize_Params, image);
    image.pPmSamplingObject = pm;
    image.counterDataSize = data.size();
    image.pCounterData = data.data();
    CHECK(cuptiPmSamplingCounterDataImageInitialize(&image));

    PARAMS(CUpti_PmSampling_Start_Params, start);
    start.pPmSamplingObject = pm;
    CHECK(cuptiPmSamplingStart(&start));
    std::cerr << "Collecting samples for two seconds...\n";
    std::this_thread::sleep_for(std::chrono::seconds(2));
    PARAMS(CUpti_PmSampling_Stop_Params, stop);
    stop.pPmSamplingObject = pm;
    CHECK(cuptiPmSamplingStop(&stop));
    PARAMS(CUpti_PmSampling_DecodeData_Params, decode);
    decode.pPmSamplingObject = pm;
    decode.pCounterDataImage = data.data();
    decode.counterDataImageSize = data.size();
    CHECK(cuptiPmSamplingDecodeData(&decode));
    if (decode.overflow) throw std::runtime_error("PM buffer overflow");
    PARAMS(CUpti_PmSampling_GetCounterDataInfo_Params, info);
    info.pCounterDataImage = data.data();
    info.counterDataImageSize = data.size();
    CHECK(cuptiPmSamplingGetCounterDataInfo(&info));
    if (!info.numCompletedSamples) throw std::runtime_error("No complete hardware samples");
    std::vector<double> values(names.size()), sums(names.size());
    size_t valid = 0;
    for (size_t i = 0; i < info.numCompletedSamples; ++i) {
        PARAMS(CUpti_Profiler_Host_EvaluateToGpuValues_Params, eval);
        eval.pHostObject = host;
        eval.pCounterDataImage = data.data();
        eval.counterDataImageSize = data.size();
        eval.rangeIndex = i;
        eval.ppMetricNames = names.data();
        eval.numMetrics = names.size();
        eval.pMetricValues = values.data();
        CHECK(cuptiProfilerHostEvaluateToGpuValues(&eval));
        if (!std::isfinite(values[0]) || !std::isfinite(values[1]) || !std::isfinite(values[2])) continue;
        for (size_t j = 0; j < names.size(); ++j) sums[j] += values[j];
        ++valid;
    }
    if (!valid) throw std::runtime_error("No finite samples");
    std::cerr << "valid samples: " << valid << "/" << info.numCompletedSamples << "\n";
    std::cout << "lab_cupti_sm_active_percent " << sums[0]/valid << "\n"
              << "lab_cupti_tensor_active_percent " << sums[1]/valid << "\n"
              << "lab_cupti_dram_throughput_percent " << sums[2]/valid << "\n" << std::flush;
}

int main(int argc, char **argv) try {
    const bool stream = argc == 2 && std::string(argv[1]) == "--stream";
    if (argc != 1 && !stream) throw std::runtime_error("Usage: cupti-probe [--stream]");
    if (stream) {
        std::signal(SIGINT, requestStop);
        std::signal(SIGTERM, requestStop);
        std::signal(SIGPIPE, SIG_IGN);
    }
    if (cuInit(0) != CUDA_SUCCESS) throw std::runtime_error("CUDA initialization failed");
    CUdevice device{};
    CUcontext context{};
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
        cuCtxSetCurrent(context) != CUDA_SUCCESS) {
        throw std::runtime_error("Unable to initialize the CUDA context");
    }
    PARAMS(CUpti_Profiler_Initialize_Params, init);
    CHECK(cuptiProfilerInitialize(&init));
    PARAMS(CUpti_Device_GetChipName_Params, chip);
    CHECK(cuptiDeviceGetChipName(&chip));
    PARAMS(CUpti_Profiler_DeviceSupported_Params, support);
    support.cuDevice = device;
    support.api = CUPTI_PROFILER_PM_SAMPLING;
    CHECK(cuptiProfilerDeviceSupported(&support));
    std::cerr << "Chip: " << chip.pChipName << " PM sampling supported: "
              << (support.isSupported == CUPTI_PROFILER_CONFIGURATION_SUPPORTED) << "\n";
    PARAMS(CUpti_PmSampling_GetCounterAvailability_Params, available);
    auto status = cuptiPmSamplingGetCounterAvailability(&available);
    std::vector<uint8_t> counters;
    if (status == CUPTI_SUCCESS) {
        counters.resize(available.counterAvailabilityImageSize);
        available.pCounterAvailabilityImage = counters.data();
        status = cuptiPmSamplingGetCounterAvailability(&available);
    }
    if (status == CUPTI_SUCCESS) std::cerr << "Device availability image: " << counters.size() << " bytes\n";
    if (status != CUPTI_SUCCESS) {
        counters.clear();
        std::cerr << "Device availability unavailable (" << status << "), checking chip catalogue only\n";
    }
    PARAMS(CUpti_Profiler_Host_Initialize_Params, host);
    host.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    host.pChipName = chip.pChipName;
    host.pCounterAvailabilityImage = counters.empty() ? nullptr : counters.data();
    CHECK(cuptiProfilerHostInitialize(&host));
    auto config = configure(host.pHostObject);
    do {
        PARAMS(CUpti_PmSampling_Enable_Params, enable);
        CHECK(cuptiPmSamplingEnable(&enable));
        PARAMS(CUpti_PmSampling_Disable_Params, disable);
        disable.pPmSamplingObject = enable.pPmSamplingObject;
        try {
            sample(enable.pPmSamplingObject, host.pHostObject, config);
        } catch (...) {
            cuptiPmSamplingDisable(&disable);
            throw;
        }
        CHECK(cuptiPmSamplingDisable(&disable));
    } while (stream && !stopping && std::cout);
    PARAMS(CUpti_Profiler_Host_Deinitialize_Params, release);
    release.pHostObject = host.pHostObject;
    CHECK(cuptiProfilerHostDeinitialize(&release));
    PARAMS(CUpti_Profiler_DeInitialize_Params, close);
    CHECK(cuptiProfilerDeInitialize(&close));
    cuCtxSetCurrent(nullptr);
    cuDevicePrimaryCtxRelease(device);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
