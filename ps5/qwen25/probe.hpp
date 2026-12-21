#pragma once
#include <algorithm>
#include <cstdio>
#include <vector>
#include <fstream>
#include <stdexcept>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
extern "C" PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance,const char*);
static FILE *logfile;
#define V(n) reinterpret_cast<PFN_vk##n>(vk_icdGetInstanceProcAddr(instance,"vk" #n))
#define CHECK(n, ...) do { auto fn=V(n); if(!fn || fn(__VA_ARGS__)!=VK_SUCCESS) throw std::runtime_error(#n); } while(0)
class Arena {
 VkInstance instance{}; VkDevice d{}; VkQueue q{}; VkCommandBuffer cmd{};
 VkPipeline pipeline{}; VkPipelineLayout layout{}; VkDescriptorSet set{};
public:
 float *data{};
 Arena(uint32_t words){
 VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; CHECK(CreateInstance,&ci,nullptr,&instance);
 uint32_t count=1; VkPhysicalDevice gpu{}; CHECK(EnumeratePhysicalDevices,instance,&count,&gpu); if(!count) throw std::runtime_error("no GPU");
 VkPhysicalDeviceProperties prop{}; V(GetPhysicalDeviceProperties)(gpu,&prop); fprintf(logfile,"GPU %s\n",prop.deviceName);
 V(GetPhysicalDeviceQueueFamilyProperties)(gpu,&count,nullptr); std::vector<VkQueueFamilyProperties> families(count); V(GetPhysicalDeviceQueueFamilyProperties)(gpu,&count,families.data());
 uint32_t i=0; while(i<count && !(families[i].queueFlags&VK_QUEUE_COMPUTE_BIT)) ++i;
 if(i==count) throw std::runtime_error("no compute queue");
 float priority=1; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,nullptr,0,i,1,&priority};
 VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,nullptr,0,1,&qi}; CHECK(CreateDevice,gpu,&di,nullptr,&d); V(GetDeviceQueue)(d,i,0,&q);
 VkCommandPool pool; VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,nullptr,VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,i}; CHECK(CreateCommandPool,d,&pi,nullptr,&pool);
 VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,nullptr,pool,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1}; CHECK(AllocateCommandBuffers,d,&ai,&cmd);
 VkBuffer buf; VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,nullptr,0,4ull*words,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}; CHECK(CreateBuffer,d,&bi,nullptr,&buf);
 VkMemoryRequirements req; V(GetBufferMemoryRequirements)(d,buf,&req); VkPhysicalDeviceMemoryProperties mem; V(GetPhysicalDeviceMemoryProperties)(gpu,&mem);
 unsigned flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
 for(i=0;i<mem.memoryTypeCount;++i) if((req.memoryTypeBits&(1u<<i)) && (mem.memoryTypes[i].propertyFlags&flags)==flags) break;
 if(i==mem.memoryTypeCount) throw std::runtime_error("no coherent memory");
 VkDeviceMemory allocation; VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,nullptr,req.size,i}; CHECK(AllocateMemory,d,&mi,nullptr,&allocation); CHECK(BindBufferMemory,d,buf,allocation,0); void *mapped; CHECK(MapMemory,d,allocation,0,req.size,0,&mapped); data=(float*)mapped;
 constexpr auto type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; VkDescriptorSetLayoutBinding binding{0,type,1,VK_SHADER_STAGE_COMPUTE_BIT}; VkDescriptorSetLayout sl; VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,nullptr,0,1,&binding}; CHECK(CreateDescriptorSetLayout,d,&si,nullptr,&sl);
 VkDescriptorPoolSize size{type,1}; VkDescriptorPool dp; VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,nullptr,0,1,1,&size}; CHECK(CreateDescriptorPool,d,&dpi,nullptr,&dp);
 VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,nullptr,dp,1,&sl}; CHECK(AllocateDescriptorSets,d,&sai,&set);
 VkDescriptorBufferInfo info{buf,0,VK_WHOLE_SIZE}; VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,nullptr,set,0,0,1,type,nullptr,&info}; V(UpdateDescriptorSets)(d,1,&write,0,nullptr);
 VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,8}; VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,nullptr,0,1,&sl,1,&range}; CHECK(CreatePipelineLayout,d,&li,nullptr,&layout);
 }
 void ensure_pipeline(const char *spv){
  if(pipeline) return;
  std::ifstream file(spv,std::ios::binary|std::ios::ate); auto len=(long)file.tellg(); if(len<=0 || len%4) throw std::runtime_error("shader size"); std::vector<uint32_t> code(len/4); file.seekg(0); if(!file.read((char*)code.data(),len)) throw std::runtime_error("shader read");
  VkShaderModule mod; VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,nullptr,0,code.size()*4,code.data()}; CHECK(CreateShaderModule,d,&sm,nullptr,&mod);
  VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,VK_SHADER_STAGE_COMPUTE_BIT,mod,"main"}; VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,nullptr,0,stage,layout}; CHECK(CreateComputePipelines,d,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline);
 }
 // Batch API: one command buffer per flush, many dispatches between begin/flush.
 void begin(const char *spv){
  ensure_pipeline(spv);
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CHECK(BeginCommandBuffer,cmd,&begin);
  V(CmdBindPipeline)(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline); V(CmdBindDescriptorSets)(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
 }
 template<class T> void dispatch(const T &pc,unsigned N){
  static_assert(sizeof(T)==8);
  V(CmdPushConstants)(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(T),&pc); V(CmdDispatch)(cmd,N,1,1);
 }
 void barrier(){
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER,nullptr,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT};
  V(CmdPipelineBarrier)(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,nullptr,0,nullptr);
 }
 void flush(){
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,nullptr,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT}; V(CmdPipelineBarrier)(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr); CHECK(EndCommandBuffer,cmd);
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount=1; submit.pCommandBuffers=&cmd; CHECK(QueueSubmit,q,1,&submit,VK_NULL_HANDLE); CHECK(QueueWaitIdle,q);
 }
};
