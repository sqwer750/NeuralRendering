// 仅用于开发阶段的基准测试：以非阻塞方式轮询真实的 D3D11 时间戳和时钟有效性查询。
// 离屏帧在结束查询之后通过 Flush 提交。
// 不回读纹理或张量，也不修改渲染状态。
#include <d3d11.h>
#include <dxgi1_4.h>
#include <atomic>
#include <mutex>
#include <deque>
#include "IUnityInterface.h"
#include "IUnityGraphics.h"
#include "IUnityGraphicsD3D11.h"

namespace {
constexpr int Capacity=128,MarkerCount=12;
struct Slot {
    ID3D11Query* start=nullptr;
    ID3D11Query* end=nullptr;
    ID3D11Query* disjoint=nullptr;
    ID3D11Query* markers[MarkerCount]{};
    unsigned markerMask=0;
    bool pending=false;
    int phase=0,ordinal=0;
};
struct Result {int phase,ordinal;double milliseconds;};
struct SectionResult {int phase,ordinal,section;double milliseconds;};
IUnityInterfaces* interfaces=nullptr;
IUnityGraphics* graphics=nullptr;
ID3D11DeviceContext* context=nullptr;
IDXGIAdapter3* memoryAdapter=nullptr;
std::atomic<unsigned long long> localUsage{0};
Slot slots[Capacity];
int current=-1,next=0,lastPhase=-1,ordinal=0;
std::mutex resultMutex;
std::deque<Result> results;
std::deque<SectionResult> sectionResults;
// 释放 COM 接口并将指针置空，避免重复释放。
template<typename T> void Release(T*& value){if(value){value->Release();value=nullptr;}}

// 释放 GPU 查询、设备上下文和显存接口，并清空待取计时结果。
void Shutdown() {
    for(auto& slot:slots){Release(slot.start);Release(slot.end);Release(slot.disjoint);for(auto& marker:slot.markers)Release(marker);slot.pending=false;}
    Release(memoryAdapter);localUsage=0;
    Release(context);current=-1;next=0;lastPhase=-1;ordinal=0;
    std::lock_guard<std::mutex> lock(resultMutex);results.clear();sectionResults.clear();
}
// 响应 Unity 图形设备初始化或关闭，为 D3D11 创建或销毁计时查询。
void UNITY_INTERFACE_API DeviceEvent(UnityGfxDeviceEventType type) {
    if(type==kUnityGfxDeviceEventShutdown){Shutdown();return;}
    if(type!=kUnityGfxDeviceEventInitialize||!graphics||graphics->GetRenderer()!=kUnityGfxRendererD3D11||context)return;
    auto device=interfaces->Get<IUnityGraphicsD3D11>()->GetDevice();
    if(!device)return;
    device->GetImmediateContext(&context);
    IDXGIDevice* dxgiDevice=nullptr;IDXGIAdapter* adapter=nullptr;
    if(SUCCEEDED(device->QueryInterface(__uuidof(IDXGIDevice),(void**)&dxgiDevice))) {
        if(SUCCEEDED(dxgiDevice->GetAdapter(&adapter)))adapter->QueryInterface(__uuidof(IDXGIAdapter3),(void**)&memoryAdapter);
    }
    Release(adapter);Release(dxgiDevice);
    D3D11_QUERY_DESC timestamp{D3D11_QUERY_TIMESTAMP,0},disjoint{D3D11_QUERY_TIMESTAMP_DISJOINT,0};
    for(auto& slot:slots) {
        if(FAILED(device->CreateQuery(&timestamp,&slot.start))||FAILED(device->CreateQuery(&timestamp,&slot.end))||
            FAILED(device->CreateQuery(&disjoint,&slot.disjoint))){Shutdown();return;}
        for(auto& marker:slot.markers)if(FAILED(device->CreateQuery(&timestamp,&marker))){Shutdown();return;}
    }
}
// 非阻塞轮询已完成的 GPU 查询，换算有效时间戳并缓存区间与分段耗时。
void Poll() {
    for(auto& slot:slots) {
        if(!slot.pending)continue;
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint{};
        UINT64 begin=0,end=0;
        if(context->GetData(slot.disjoint,&disjoint,sizeof(disjoint),D3D11_ASYNC_GETDATA_DONOTFLUSH)!=S_OK||
            context->GetData(slot.start,&begin,sizeof(begin),D3D11_ASYNC_GETDATA_DONOTFLUSH)!=S_OK||
            context->GetData(slot.end,&end,sizeof(end),D3D11_ASYNC_GETDATA_DONOTFLUSH)!=S_OK)continue;
        slot.pending=false;
        if(disjoint.Disjoint||disjoint.Frequency==0||end<begin)continue;
        std::lock_guard<std::mutex> lock(resultMutex);
        if(results.size()<4096)results.push_back({slot.phase,slot.ordinal,double(end-begin)*1000.0/double(disjoint.Frequency)});
        for(int section=0;section<MarkerCount/2;section++) {
            unsigned mask=3u<<(section*2);UINT64 a=0,b=0;
            if((slot.markerMask&mask)!=mask)continue;
            if(context->GetData(slot.markers[section*2],&a,sizeof(a),D3D11_ASYNC_GETDATA_DONOTFLUSH)==S_OK&&
               context->GetData(slot.markers[section*2+1],&b,sizeof(b),D3D11_ASYNC_GETDATA_DONOTFLUSH)==S_OK&&b>=a&&a>=begin&&b<=end&&sectionResults.size()<8192)
                sectionResults.push_back({slot.phase,slot.ordinal,section,double(b-a)*1000.0/double(disjoint.Frequency)});
        }
    }
}
// 在当前计时槽写入指定阶段的时间戳，并记录标记有效位。
void UNITY_INTERFACE_API MarkerEvent(int id) {
    if(!context||current<0||id<0||id>=MarkerCount)return;
    auto& slot=slots[current];context->End(slot.markers[id]);slot.markerMask|=1u<<id;
}
// 根据事件编号开始或结束 GPU 计时区间，结束时提交命令并更新显存统计。
void UNITY_INTERFACE_API RenderEvent(int eventId) {
    if(!context)return;
    Poll();
    int phase=eventId/2;
    if((eventId&1)==0) {
        if(current>=0)return;
        if(phase!=lastPhase){lastPhase=phase;ordinal=0;}
        ordinal++;
        auto& slot=slots[next];
        if(slot.pending)return;
        current=next;next=(next+1)%Capacity;
        slot.phase=phase;slot.ordinal=ordinal;slot.markerMask=0;
        context->Begin(slot.disjoint);context->End(slot.start);
    } else if(current>=0) {
        auto& slot=slots[current];
        context->End(slot.end);context->End(slot.disjoint);slot.pending=true;current=-1;context->Flush();
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if(memoryAdapter&&SUCCEEDED(memoryAdapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&info)))localUsage=info.CurrentUsage;
    }
}
}

// 保存 Unity 接口并注册设备事件，初始化 GPU 计时资源。
extern "C" void UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API UnityPluginLoad(IUnityInterfaces* value) {
    interfaces=value;graphics=interfaces->Get<IUnityGraphics>();
    graphics->RegisterDeviceEventCallback(DeviceEvent);DeviceEvent(kUnityGfxDeviceEventInitialize);
}
// 注销设备事件并释放插件资源，清除 Unity 接口引用。
extern "C" void UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API UnityPluginUnload() {
    if(graphics)graphics->UnregisterDeviceEventCallback(DeviceEvent);Shutdown();graphics=nullptr;interfaces=nullptr;
}
// 返回供 Unity 渲染线程调用的区间计时回调。
extern "C" UnityRenderingEvent UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API GetGpuTimerEvent() {return RenderEvent;}
// 从线程安全结果队列弹出一条计时记录；没有结果时返回零。
extern "C" int UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API ReadGpuTimer(int* phase,int* ordinal,double* milliseconds) {
    std::lock_guard<std::mutex> lock(resultMutex);
    if(results.empty())return 0;
    auto value=results.front();results.pop_front();
    *phase=value.phase;*ordinal=value.ordinal;*milliseconds=value.milliseconds;return 1;
}

// 返回最近缓存的本地显存占用字节数。
extern "C" unsigned long long UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API ReadLocalVideoMemory() {return localUsage.load();}

// 返回供 Unity 渲染线程调用的分段时间戳回调。
extern "C" UnityRenderingEvent UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API GetGpuMarkerEvent() {return MarkerEvent;}
// 从线程安全队列读取阶段、帧序号、分段编号与毫秒耗时。
extern "C" int UNITY_INTERFACE_EXPORT UNITY_INTERFACE_API ReadGpuSection(int* phase,int* ordinal,int* section,double* milliseconds) {
    std::lock_guard<std::mutex> lock(resultMutex);if(sectionResults.empty())return 0;
    auto v=sectionResults.front();sectionResults.pop_front();*phase=v.phase;*ordinal=v.ordinal;*section=v.section;*milliseconds=v.milliseconds;return 1;
}
