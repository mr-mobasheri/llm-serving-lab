// Build PM metric configurations for a chip without opening a device profiling session.
#include <cupti_target.h>
#include <cupti_profiler_host.h>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>

#define PARAMS(T, p) T p{}; p.structSize=T##_STRUCT_SIZE
void check(CUptiResult r) {
    if(r==CUPTI_SUCCESS) return;
    const char* text=nullptr;
    cuptiGetResultString(r,&text);
    throw std::runtime_error(text? text: std::to_string(r));
}
struct Session {
    CUpti_Profiler_Host_Object* obj;
    Session(const char* chip, CUpti_ProfilerType type) {
        PARAMS(CUpti_Profiler_Host_Initialize_Params, h);
        h.profilerType=type;
        h.pChipName=chip;
        check(cuptiProfilerHostInitialize(&h));
        obj=h.pHostObject;
    }
    ~Session() {
        PARAMS(CUpti_Profiler_Host_Deinitialize_Params,d);
        d.pHostObject=obj;
        cuptiProfilerHostDeinitialize(&d);
    }
};
using Names=std::vector<const char*>;
bool config(const char* chip, CUpti_ProfilerType type, Names names) try {
    Session s(chip,type);
    PARAMS(CUpti_Profiler_Host_ConfigAddMetrics_Params,a);
    a.pHostObject=s.obj;
    a.ppMetricNames=names.data();
    a.numMetrics=names.size();
    check(cuptiProfilerHostConfigAddMetrics(&a));
    PARAMS(CUpti_Profiler_Host_GetConfigImageSize_Params,len);
    len.pHostObject=s.obj;
    check(cuptiProfilerHostGetConfigImageSize(&len));
    std::vector<uint8_t> buf(len.configImageSize);
    PARAMS(CUpti_Profiler_Host_GetConfigImage_Params,img);
    img.pHostObject=s.obj;
    img.pConfigImage=buf.data();
    img.configImageSize=buf.size();
    check(cuptiProfilerHostGetConfigImage(&img));
    PARAMS(CUpti_Profiler_Host_GetNumOfPasses_Params,passes);
    passes.pConfigImage=buf.data();
    passes.configImageSize=buf.size();
    check(cuptiProfilerHostGetNumOfPasses(&passes));
    std::cout<<"config bytes="<<buf.size()<<" passes="<<passes.numOfPasses<<"\n";
    return passes.numOfPasses==1;
} catch(const std::exception& e) {
    std::cout<<e.what()<<"\n";
    return false;
}
void inspect(const char* chip, CUpti_ProfilerType type) {
    std::cout << (type==CUPTI_PROFILER_TYPE_PM_SAMPLING ? "PM Sampling" : "Range Profiler") << "\n";
    Session s(chip,type);
    for(auto kind : {CUPTI_METRIC_TYPE_COUNTER,CUPTI_METRIC_TYPE_RATIO,CUPTI_METRIC_TYPE_THROUGHPUT}) {
        PARAMS(CUpti_Profiler_Host_GetBaseMetrics_Params,ls);
        ls.pHostObject=s.obj;
        ls.metricType=kind;
        check(cuptiProfilerHostGetBaseMetrics(&ls));
        std::cout<<"type="<<kind<<" total base metrics="<<ls.numMetrics<<"\n";
        for(size_t i=0;i<ls.numMetrics;++i) {
            std::string name=ls.ppMetricNames[i];
            if (name.rfind("dram__",0)==0 || name.rfind("dramc__",0)==0 || name.rfind("fbpa__",0)==0)
                std::cout<<"  "<<name<<"\n";
        }
    }
    Names current={"sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
        "sm__pipe_tensor_cycles_active_realtime_v2.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed"};
    Names rw={"dram__bytes_read.sum","dram__bytes_write.sum"};
    for (auto name : Names{rw[0],rw[1],"dram__bytes.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed","dram__cycles_active.sum"}) {
        PARAMS(CUpti_Profiler_Host_GetMetricProperties_Params,prop);
        prop.pHostObject=s.obj;
        prop.pMetricName=name;
        std::cout<<name<<" : ";
        try {check(cuptiProfilerHostGetMetricProperties(&prop)); std::cout<<prop.pDescription<<"\n";}
        catch(const std::exception& e){std::cout<<e.what()<<"\n";}
    }
    std::cout<<"read and write: ";config(chip,type,rw);
    std::cout<<"total: ";config(chip,type,{"dram__bytes.sum"});
    if (type==CUPTI_PROFILER_TYPE_PM_SAMPLING) {
        std::cout<<"current metrics: ";config(chip,type,current);
        auto rates=current;
        rates.push_back("dram__read_throughput.avg.pct_of_peak_sustained_elapsed");
        rates.push_back("dram__write_throughput.avg.pct_of_peak_sustained_elapsed");
        std::cout<<"current metrics + DRAM read/write percentages: ";config(chip,type,rates);
        auto both=current;
        both.insert(both.end(),rw.begin(),rw.end());
        std::cout<<"current metrics + read and write: ";config(chip,type,both);
        current.push_back("dram__bytes.sum");
        std::cout<<"current metrics + total: ";config(chip,type,current);
    }
}
int main(int argc,char** argv) try {
    const char* chip=argc>1 ? argv[1] : "AD107";
    std::cout<<"CUPTI chip catalogue only: "<<chip<<" (no hardware samples)\n";
    inspect(chip,CUPTI_PROFILER_TYPE_PM_SAMPLING);
    inspect(chip,CUPTI_PROFILER_TYPE_RANGE_PROFILER);
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
