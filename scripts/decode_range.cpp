// CUPTI 12.8 single-pass, single user range in the caller's current CUDA context.
#include <cuda.h>
#include <cupti_target.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_range_profiler.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>

#define PARAMS(T,p) T p{}; p.structSize=T##_STRUCT_SIZE
#define CHECK(f) verify(f,#f)
static void verify(CUptiResult status,const char* call){
    if(status==CUPTI_SUCCESS) return;
    const char* text=nullptr;
    cuptiGetResultString(status,&text);
    throw std::runtime_error(std::string(call)+" : "+(text?text:"unknown")+" ("+std::to_string(status)+")");
}
static void require(bool valid, const char* msg) {
    if(!valid) throw std::runtime_error(msg);
}

struct Profiler {
    CUpti_Profiler_Host_Object* host=nullptr;
    CUpti_RangeProfiler_Object* obj=nullptr;
    CUcontext ctx=nullptr;
    inline static const char* metrics[]={"dram__bytes_read.sum","dram__bytes_write.sum",
#ifdef DRAM_CROSSCHECK
       "dram__sectors_read.sum","dram__sectors_read.avg","dram__sectors_read.min","dram__sectors_read.max",
       "fbpa__dram_read_sectors.sum","fbpa__dram_read_sectors.avg","fbpa__dram_read_sectors.min",
       "fbpa__dram_read_sectors.max","fbpa__dram_read_bytes.sum","lts__t_sectors_op_read_lookup_miss.sum",
       "dramc__sectors_op_read.sum"
#endif
    };
    std::vector<uint8_t> availability,config,image;
    bool initialized=false, started=false, pushed=false;

    void init(){
        require(!initialized,"already initialized");
        require(cuCtxGetCurrent(&ctx)==CUDA_SUCCESS && ctx,"no current CUDA context");
        CUdevice dev;
        require(cuCtxGetDevice(&dev)==CUDA_SUCCESS,"cannot get device");
        PARAMS(CUpti_Profiler_Initialize_Params,init);
        CHECK(cuptiProfilerInitialize(&init));
        initialized=true;
        PARAMS(CUpti_Device_GetChipName_Params,chip);
        chip.deviceIndex=dev;
        CHECK(cuptiDeviceGetChipName(&chip));
        PARAMS(CUpti_Profiler_DeviceSupported_Params,sup);
        sup.cuDevice=dev;
        sup.api=CUPTI_PROFILER_RANGE_PROFILING;
        CHECK(cuptiProfilerDeviceSupported(&sup));
        std::cerr<<"Chip "<<chip.pChipName<<" range support status="<<sup.isSupported<<"\n";
        require(sup.isSupported==CUPTI_PROFILER_CONFIGURATION_SUPPORTED,"range profiling unsupported");
        PARAMS(CUpti_Profiler_GetCounterAvailability_Params,avail);
        avail.ctx=ctx;
        CHECK(cuptiProfilerGetCounterAvailability(&avail));
        availability.resize(avail.counterAvailabilityImageSize);
        avail.pCounterAvailabilityImage=availability.data();
        CHECK(cuptiProfilerGetCounterAvailability(&avail));
        PARAMS(CUpti_Profiler_Host_Initialize_Params,h);
        h.profilerType=CUPTI_PROFILER_TYPE_RANGE_PROFILER;
        h.pChipName=chip.pChipName;
        h.pCounterAvailabilityImage=availability.data();
        CHECK(cuptiProfilerHostInitialize(&h));
        host=h.pHostObject;
        PARAMS(CUpti_Profiler_Host_ConfigAddMetrics_Params,add);
        add.pHostObject=host;
        add.ppMetricNames=metrics;
        add.numMetrics=std::size(metrics);
        CHECK(cuptiProfilerHostConfigAddMetrics(&add));
        PARAMS(CUpti_Profiler_Host_GetConfigImageSize_Params,len);
        len.pHostObject=host;
        CHECK(cuptiProfilerHostGetConfigImageSize(&len));
        config.resize(len.configImageSize);
        PARAMS(CUpti_Profiler_Host_GetConfigImage_Params,cfg);
        cfg.pHostObject=host;
        cfg.pConfigImage=config.data();
        cfg.configImageSize=config.size();
        CHECK(cuptiProfilerHostGetConfigImage(&cfg));
        PARAMS(CUpti_Profiler_Host_GetNumOfPasses_Params,passes);
        passes.pConfigImage=config.data();
        passes.configImageSize=config.size();
        CHECK(cuptiProfilerHostGetNumOfPasses(&passes));
        require(passes.numOfPasses==1,"cannot profile in a single pass");
        std::cerr<<"Device availability bytes="<<availability.size()<<" passes=1\n";
    }

    void begin(){
        CUcontext current=nullptr;
        require(host && !obj && cuCtxGetCurrent(&current)==CUDA_SUCCESS && current==ctx,"CUDA context mismatch");
        PARAMS(CUpti_RangeProfiler_Enable_Params,en);
        en.ctx=ctx;
        CHECK(cuptiRangeProfilerEnable(&en));
        obj=en.pRangeProfilerObject;
        PARAMS(CUpti_RangeProfiler_GetCounterDataSize_Params,sz);
        sz.pRangeProfilerObject=obj;
        sz.pMetricNames=metrics;
        sz.numMetrics=std::size(metrics);
        sz.maxNumOfRanges=1;
        sz.maxNumRangeTreeNodes=2;
        CHECK(cuptiRangeProfilerGetCounterDataSize(&sz));
        image.assign(sz.counterDataSize,0);
        PARAMS(CUpti_RangeProfiler_CounterDataImage_Initialize_Params,img);
        img.pRangeProfilerObject=obj;
        img.counterDataSize=image.size();
        img.pCounterData=image.data();
        CHECK(cuptiRangeProfilerCounterDataImageInitialize(&img));
        PARAMS(CUpti_RangeProfiler_SetConfig_Params,set);
        set.pRangeProfilerObject=obj;
        set.pConfig=config.data();
        set.configSize=config.size();
        set.pCounterDataImage=image.data();
        set.counterDataImageSize=image.size();
        set.range=CUPTI_UserRange;
        set.replayMode=CUPTI_UserReplay;
        set.maxRangesPerPass=1;
        set.numNestingLevels=set.minNestingLevel=set.targetNestingLevel=1;
        set.passIndex=0;
        CHECK(cuptiRangeProfilerSetConfig(&set));
        PARAMS(CUpti_RangeProfiler_Start_Params,start);
        start.pRangeProfilerObject=obj;
        CHECK(cuptiRangeProfilerStart(&start));
        started=true;
        PARAMS(CUpti_RangeProfiler_PushRange_Params,push);
        push.pRangeProfilerObject=obj;
        push.pRangeName="decode";
        CHECK(cuptiRangeProfilerPushRange(&push));
        pushed=true;
    }

    void end(double* values){
        require(pushed && values,"range not active");
        PARAMS(CUpti_RangeProfiler_PopRange_Params,pop);
        pop.pRangeProfilerObject=obj;
        CHECK(cuptiRangeProfilerPopRange(&pop));
        pushed=false;
        PARAMS(CUpti_RangeProfiler_Stop_Params,stop);
        stop.pRangeProfilerObject=obj;
        CHECK(cuptiRangeProfilerStop(&stop));
        started=false;
        require(stop.isAllPassSubmitted,"incomplete replay");
        PARAMS(CUpti_RangeProfiler_DecodeData_Params,dec);
        dec.pRangeProfilerObject=obj;
        CHECK(cuptiRangeProfilerDecodeData(&dec));
        require(dec.numOfRangeDropped==0,"dropped ranges");
        PARAMS(CUpti_RangeProfiler_GetCounterDataInfo_Params,info);
        info.pCounterDataImage=image.data();
        info.counterDataImageSize=image.size();
        CHECK(cuptiRangeProfilerGetCounterDataInfo(&info));
        require(info.numTotalRanges==1,"expected one range");
        PARAMS(CUpti_Profiler_Host_EvaluateToGpuValues_Params,ev);
        ev.pHostObject=host;
        ev.pCounterDataImage=image.data();
        ev.counterDataImageSize=image.size();
        ev.rangeIndex=0;
        ev.ppMetricNames=metrics;
        ev.numMetrics=std::size(metrics);
        ev.pMetricValues=values;
        CHECK(cuptiProfilerHostEvaluateToGpuValues(&ev));
        PARAMS(CUpti_RangeProfiler_Disable_Params,dis);
        dis.pRangeProfilerObject=obj;
        CHECK(cuptiRangeProfilerDisable(&dis));
        obj=nullptr;
        require(std::isfinite(values[0]) && values[0]>0 && std::isfinite(values[1]) && values[1]>=0,
                "invalid hardware counters");
    }

    void cleanup(){
        if(pushed){PARAMS(CUpti_RangeProfiler_PopRange_Params,p);p.pRangeProfilerObject=obj;cuptiRangeProfilerPopRange(&p);pushed=false;}
        if(started){PARAMS(CUpti_RangeProfiler_Stop_Params,p);p.pRangeProfilerObject=obj;cuptiRangeProfilerStop(&p);started=false;}
        if(obj){PARAMS(CUpti_RangeProfiler_Disable_Params,p);p.pRangeProfilerObject=obj;cuptiRangeProfilerDisable(&p);obj=nullptr;}
        if(host){PARAMS(CUpti_Profiler_Host_Deinitialize_Params,p);p.pHostObject=host;cuptiProfilerHostDeinitialize(&p);host=nullptr;}
        if(initialized){PARAMS(CUpti_Profiler_DeInitialize_Params,p);cuptiProfilerDeInitialize(&p);initialized=false;}
    }
};
static Profiler profiler;
static std::string err;
#ifdef DRAM_CROSSCHECK
extern "C" const char* metric_name(unsigned i) {
    return i<std::size(profiler.metrics) ? profiler.metrics[i] : nullptr;
}
extern "C" const char* crosscheck_call(int action,double* values) try {
#else
extern "C" const char* range_call(int action,double* values) try {
#endif
    switch(action) {
        case 0: profiler.init(); break;
        case 1: profiler.begin(); break;
        case 2: profiler.end(values); break;
        case 3: profiler.cleanup(); break;
        default: throw std::runtime_error("invalid action");
    }
    return nullptr;
} catch(const std::exception& e){err=e.what();profiler.cleanup();return err.c_str();}
