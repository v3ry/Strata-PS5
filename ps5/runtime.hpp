#pragma once
#include <fstream>
#include <iostream>
#include <type_traits>
#include <unordered_map>
#include <vulkan/vulkan.hpp>

// Linux parity runner. A single coherent allocation, reusable pipelines and
// synchronous completion so the caller can inspect each intermediate tensor.
class Arena {
  vk::UniqueInstance instance;
  vk::UniqueDevice d;
  vk::UniqueDeviceMemory mem;
  vk::UniqueBuffer buf;
  vk::UniqueDescriptorSetLayout layout;
  vk::UniqueDescriptorPool pool;
  vk::UniquePipelineLayout pl;
  vk::UniqueCommandPool cp;
  vk::CommandBuffer cmd;
  vk::Queue queue;
  vk::DescriptorSet set;
  vk::PhysicalDeviceLimits limits;
  std::unordered_map<std::string, vk::UniquePipeline> pipelines;
  static constexpr auto stage = vk::ShaderStageFlagBits::eCompute;

  uint32_t count;

public:
  uint32_t capacity() const { return count; }
  float *data = nullptr;
  explicit Arena(uint32_t words) : count(words) {
    using namespace vk;
    if (!words)
      throw std::invalid_argument("Empty arena");
    const DeviceSize bytes = DeviceSize(words) * 4;
    instance = createInstanceUnique(InstanceCreateInfo{});
    auto gpu = instance->enumeratePhysicalDevices().at(0);
    std::cout << gpu.getProperties().deviceName.data() << std::endl;
    auto families = gpu.getQueueFamilyProperties();
    uint32_t q = 0;
    while (!(families.at(q).queueFlags & QueueFlagBits::eCompute))
      ++q;
    float priority = 1;
    DeviceQueueCreateInfo qi({}, q, 1, &priority);
    d = gpu.createDeviceUnique(DeviceCreateInfo({}, 1, &qi));
    queue = d->getQueue(q, 0);
    limits = gpu.getProperties().limits;
    if (bytes > limits.maxStorageBufferRange)
      throw std::length_error("Arena too large");
    buf = d->createBufferUnique(
        BufferCreateInfo({}, bytes, BufferUsageFlagBits::eStorageBuffer));
    auto req = d->getBufferMemoryRequirements(*buf);
    auto props = gpu.getMemoryProperties();
    auto need = MemoryPropertyFlagBits::eHostVisible |
                MemoryPropertyFlagBits::eHostCoherent;
    uint32_t m = 0;
    for (; m < props.memoryTypeCount; ++m)
      if ((req.memoryTypeBits & (1u << m)) &&
          (props.memoryTypes[m].propertyFlags & need) == need)
        break;
    if (m == props.memoryTypeCount)
      throw std::runtime_error("No coherent host buffer");
    mem = d->allocateMemoryUnique({req.size, m});
    d->bindBufferMemory(*buf, *mem, 0);
    data = static_cast<float *>(d->mapMemory(*mem, 0, bytes));

    constexpr auto type = DescriptorType::eStorageBuffer;
    DescriptorSetLayoutBinding binding(0, type, 1, stage);
    layout = d->createDescriptorSetLayoutUnique({{}, 1, &binding});
    DescriptorPoolSize size(type, 1);
    pool = d->createDescriptorPoolUnique({{}, 1, 1, &size});
    set = d->allocateDescriptorSets({*pool, 1, &*layout}).at(0);
    DescriptorBufferInfo info(*buf, 0, bytes);
    WriteDescriptorSet write(set, 0, 0, 1, type, nullptr, &info);
    d->updateDescriptorSets(write, {});
    PushConstantRange range(stage, 0, 128);
    pl = d->createPipelineLayoutUnique({{}, 1, &*layout, 1, &range});
    cp = d->createCommandPoolUnique(
        {CommandPoolCreateFlagBits::eResetCommandBuffer, q});
    cmd =
        d->allocateCommandBuffers({*cp, CommandBufferLevel::ePrimary, 1}).at(0);
  }
  ~Arena() {
    if (data)
      d->unmapMemory(*mem);
  }
  template <class T>
  void run(const std::string &path, const T &a, uint32_t x, uint32_t y = 1,
           uint32_t z = 1) {
    using namespace vk;
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 128 &&
                  sizeof(T) % 4 == 0);
    auto max = limits.maxComputeWorkGroupCount;
    if (!x || !y || !z || x > max[0] || y > max[1] || z > max[2])
      throw std::out_of_range("Invalid dispatch dimensions");
    if (!pipelines.count(path)) {
      std::ifstream f(path, std::ios::binary | std::ios::ate);
      if (!f || f.tellg() <= 0 || f.tellg() % 4)
        throw std::runtime_error("Invalid SPIR-V: " + path);
      std::vector<uint32_t> code(size_t(f.tellg()) / 4);
      if (!f.seekg(0).read(reinterpret_cast<char *>(code.data()),
                           code.size() * 4))
        throw std::runtime_error("Invalid SPIR-V: " + path);
      auto shader =
          d->createShaderModuleUnique({{}, code.size() * 4, code.data()});
      auto pipeline = d->createComputePipelineUnique(
                           {}, {{}, {{}, stage, *shader, "main"}, *pl})
                          .value;
      pipelines.emplace(path, std::move(pipeline));
    }
    auto &pipeline = pipelines.at(path);
    cmd.begin(CommandBufferBeginInfo{});
    cmd.bindPipeline(PipelineBindPoint::eCompute, *pipeline);
    cmd.bindDescriptorSets(PipelineBindPoint::eCompute, *pl, 0, set, {});
    cmd.pushConstants(*pl, stage, 0, sizeof(a), &a);
    cmd.dispatch(x, y, z);
    MemoryBarrier barrier(AccessFlagBits::eShaderWrite,
                          AccessFlagBits::eHostRead |
                              AccessFlagBits::eShaderRead |
                              AccessFlagBits::eShaderWrite);
    cmd.pipelineBarrier(PipelineStageFlagBits::eComputeShader,
                        PipelineStageFlagBits::eHost |
                            PipelineStageFlagBits::eComputeShader,
                        {}, barrier, {}, {});
    cmd.end();
    SubmitInfo submit;
    submit.setCommandBuffers(cmd);
    queue.submit(submit);
    queue.waitIdle();
  }
};
