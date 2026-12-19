#include <vulkan/vulkan.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include <random>
#include "oracle.hpp"
using namespace vk;
struct Args { uint32_t cols, src, weights, dst; float eps; };
static_assert(sizeof(Args)==20);
int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
    if(!f || f.tellg()<=0 || f.tellg()%4) return 2;
    std::vector<uint32_t> code(size_t(f.tellg())/4);
    if(!f.seekg(0).read(reinterpret_cast<char*>(code.data()),code.size()*4)) return 2;
    auto instance=createInstanceUnique(InstanceCreateInfo{});
    auto gpu=instance->enumeratePhysicalDevices().at(0);
    std::cout<<gpu.getProperties().deviceName.data()<<std::endl;
    auto families=gpu.getQueueFamilyProperties();
    uint32_t q=0;
    while(!(families.at(q).queueFlags & QueueFlagBits::eCompute)) ++q;
    float priority=1;
    DeviceQueueCreateInfo qi({},q,1,&priority);
    auto d=gpu.createDeviceUnique(DeviceCreateInfo({},1,&qi));
    auto queue=d->getQueue(q,0);
    constexpr uint32_t rows=5, bytes=(rows*2+1)*4096*sizeof(float);
    UniqueDeviceMemory mem;
    auto buf=d->createBufferUnique(BufferCreateInfo({},bytes,BufferUsageFlagBits::eStorageBuffer));
    auto req=d->getBufferMemoryRequirements(*buf);
    auto props=gpu.getMemoryProperties();
    auto need=MemoryPropertyFlagBits::eHostVisible|MemoryPropertyFlagBits::eHostCoherent;
    uint32_t m=0;
    for(;m<props.memoryTypeCount;++m)
        if((req.memoryTypeBits&(1u<<m)) && (props.memoryTypes[m].propertyFlags&need)==need) break;
    if(m==props.memoryTypeCount) throw std::runtime_error("No coherent host buffer");
    mem=d->allocateMemoryUnique({req.size,m});
    d->bindBufferMemory(*buf,*mem,0);
    auto data=static_cast<float*>(d->mapMemory(*mem,0,bytes));
    constexpr auto stage=ShaderStageFlagBits::eCompute;
    constexpr auto type=DescriptorType::eStorageBuffer;
    DescriptorSetLayoutBinding binding(0,type,1,stage);
    auto layout=d->createDescriptorSetLayoutUnique({{},1,&binding});
    DescriptorPoolSize size(type,1);
    auto pool=d->createDescriptorPoolUnique({{},1,1,&size});
    auto set=d->allocateDescriptorSets({*pool,1,&*layout}).at(0);
    DescriptorBufferInfo info(*buf,0,bytes);
    WriteDescriptorSet write(set,0,0,1,type,nullptr,&info);
    d->updateDescriptorSets(write,{});
    PushConstantRange range(stage,0,sizeof(Args));
    auto pl=d->createPipelineLayoutUnique({{},1,&*layout,1,&range});
    auto shader=d->createShaderModuleUnique({{},code.size()*4,code.data()});
    auto pipeline=d->createComputePipelineUnique({},{{},{{},stage,*shader,"main"},*pl}).value;
    auto cp=d->createCommandPoolUnique({CommandPoolCreateFlagBits::eResetCommandBuffer,q});
    auto cmd=d->allocateCommandBuffers({*cp,CommandBufferLevel::ePrimary,1}).at(0);
    std::mt19937 gen(37);
    std::uniform_real_distribution<float> rand(-2,2);
    double worst=0;
    unsigned cases=0;
    for(uint32_t n:{1,63,64,65,128,256,1025,2048,2560,4096})
    for(bool weighted:{false,true}) for(bool inplace:{false,true}) {
        Args a{n,0,weighted?rows*n:UINT32_MAX,inplace?0:(rows+1)*n,1e-5f};
        std::vector<float> w(weighted?n:0);
        for(unsigned i=0;i<w.size();++i) data[a.weights+i]=w[i]=rand(gen);
        std::vector<std::vector<double>> ref(rows,std::vector<double>(n));
        for(unsigned r=0;r<rows;++r) {
            for(unsigned i=0;i<n;++i) ref[r][i]=data[r*n+i]=rand(gen)*(r==0?0.f:r==1?1e-6f:1.f);
            ref_rms_norm(ref[r],w,a.eps);
        }
        if(!inplace) std::fill_n(data+a.dst,rows*n,NAN);
        cmd.begin(CommandBufferBeginInfo{});
        cmd.bindPipeline(PipelineBindPoint::eCompute,*pipeline);
        cmd.bindDescriptorSets(PipelineBindPoint::eCompute,*pl,0,set,{});
        cmd.pushConstants(*pl,stage,0,sizeof(a),&a);
        cmd.dispatch(rows,1,1);
        MemoryBarrier barrier(AccessFlagBits::eShaderWrite,AccessFlagBits::eHostRead);
        cmd.pipelineBarrier(PipelineStageFlagBits::eComputeShader,PipelineStageFlagBits::eHost,{},barrier,{},{});
        cmd.end();
        SubmitInfo submit; submit.setCommandBuffers(cmd);
        queue.submit(submit); queue.waitIdle();
        for(unsigned i=0;i<rows*n;++i) {
            double err=std::abs(data[a.dst+i]-ref[i/n][i%n]);
            if(!(err<=1e-5)) { std::cerr<<"Mismatch n="<<n<<" i="<<i<<" err="<<err<<'\n'; return 1; }
            worst=std::max(worst,err);
        }
        ++cases;
    }
    d->unmapMemory(*mem);
    std::cout<<cases<<" RMSNorm cases passed; max absolute error "<<worst<<'\n';
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
