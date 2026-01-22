# torch.zeros() 完整调用栈和源码分析

本文档详细追踪了从Python接口调用 `torch.zeros()` 到C++底层实现的完整调用链。

## 调用栈概览

```
Python层: torch.zeros()
    ↓
Python绑定层: torch._C._VariableFunctions.zeros (自动生成)
    ↓
C++绑定层: python_torch_functions.cpp (自动生成)
    ↓
ATen层: aten::zeros_symint()
    ↓
实现层: empty_symint() + zero_()
    ↓
底层: 内存分配 + 填充操作
```

---

## 1. Python层入口

### 1.1 torch/__init__.py

`torch.zeros` 函数从 `torch._C._VariableFunctions` 模块导入：

```python:2174:2195:torch/__init__.py
from torch._C._VariableFunctions import *  # type: ignore[assignment, misc] # noqa: F403

# ... 

for __name in dir(_C._VariableFunctions):
    if __name.startswith("__") or __name in PRIVATE_OPS:
        continue
    __obj = getattr(_C._VariableFunctions, __name)
    __obj.__module__ = __name__  # "torch"
    globals()[__name] = __obj
```

**关键点：**
- `torch.zeros` 实际上是从C++扩展模块 `torch._C._VariableFunctions` 导入的函数
- 这些函数在模块初始化时通过 `from torch._C import *` 加载

### 1.2（补充）`torch._C._VariableFunctions.zeros` 在 Python 侧“长什么样”

`torch._C._VariableFunctions.zeros` 本质上是 **C++ 扩展注册到 `torch._C._VariableFunctionsClass` 上的一个内建方法（`PyCFunction`）**。在 Python 侧，你通常能观察到这些特征：

```python
import torch, inspect

f = torch._C._VariableFunctions.zeros
print(f)                   # <built-in method zeros of torch._C._VariableFunctionsClass object at 0x...>
print(type(f))             # builtin_function_or_method / builtin_method（依 Python 版本略有差异）
print(f.__module__)        # "torch"（torch/__init__.py 里会把 __module__ 设成 torch）
print(f.__doc__[:120])     # 文档字符串（签名 + 说明）
print(inspect.signature(torch.zeros))
```

注意：`torch.zeros` 和 `torch._C._VariableFunctions.zeros` 指向同一个底层实现，只是 `torch/__init__.py` 会把 `_C._VariableFunctions` 里的函数“复制/暴露”到 `torch` 命名空间。

---

## 2. C++绑定层（自动生成）

### 2.1 绑定代码生成

Python绑定代码由 `tools/autograd/gen_python_functions.py` 自动生成：

```python:294:304:tools/autograd/gen_python_functions.py
functions = load_signatures(native_functions, deprecated_yaml_path, method=False)
create_python_bindings_sharded(
    fm,
    functions,
    is_py_torch_function,  # 判断是否为torch.*函数
    "torch",
    "python_torch_functions.cpp",  # 生成 torch.add() 等函数
    method=False,
    num_shards=3,
    symint=symint,
)
```

### 2.2 模板文件

绑定代码使用模板 `tools/autograd/templates/python_torch_functions.cpp` 生成：

```cpp:1:93:tools/autograd/templates/python_torch_functions.cpp
// Python bindings for torch.* functions implemented through ATen.
//
// The functions are bound as static methods on a class
// torch._C._VariableFunctions which is also aliased as Variable._torch
// and also copied into 'torch' module.

#include <Python.h>
#include <ATen/ATen.h>
// ... includes ...

namespace torch::autograd {

// generated forward declarations start here
${py_forwards}

static PyMethodDef torch_functions_shard[] = {
  ${py_method_defs}
};

void gatherTorchFunctions${shard_id}(std::vector<PyMethodDef> &torch_functions) {
  // ...
}

// generated methods start here
${py_methods}

} // namespace torch::autograd
```

### 2.2.1（补充）生成的 `zeros` 绑定函数（形态示例）

最终生成的 `torch.zeros` 绑定函数会像一类典型的 `THPVariable_<op>` 入口函数：

- 使用 `PythonArgParser` 解析 `zeros(*size, *, out=None, dtype=None, layout=..., device=None, pin_memory=..., requires_grad=...)`
- 处理 `__torch_function__`（如有）
- **无 out**：走 functional variant（通常会调用到 `at::zeros_symint(...)`）
- **有 out**：先 `check_out_type_matches(...)` 再走 out variant（通常是 `at::zeros_out(...)` / `at::zeros_outf(...)`）

你可以在 `torch/csrc/autograd/python_torch_functions_manual.cpp` 里看到同一风格的真实函数（例如 `torch.range`），其结构与生成的 `torch.zeros` 十分接近：签名不同，但“解析参数 → 调用 ATen → wrap 返回值”的骨架一致。

```70:113:torch/csrc/autograd/python_torch_functions_manual.cpp
static PyObject* THPVariable_range(
    PyObject* self,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({
      "range(Scalar start, Scalar end, Scalar step=1, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool requires_grad=False)",
  });

  ParsedArgs<8> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if (r.idx == 0) {
    if (r.isNone(3)) {
      const auto options = TensorOptions()
                               .dtype(r.scalartype(4))
                               .device(r.device(6))
                               .layout(r.layout(5))
                               .requires_grad(r.toBool(7));
      return wrap(
          dispatch_range(r.scalar(0), r.scalar(1), r.scalar(2), options));
    } else {
      check_out_type_matches(
          r.tensor(3),
          r.scalartype(4),
          r.isNone(4),
          r.layout(5),
          r.device(6),
          r.isNone(6));
      return wrap(
          dispatch_range(r.scalar(0), r.scalar(1), r.scalar(2), r.tensor(3))
              .set_requires_grad(r.toBool(7)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
```

### 2.3 模块初始化

在 `torch/csrc/Module.cpp` 中，这些函数通过 `initNNFunctions` 等函数注册：

```cpp:2257:2262:torch/csrc/Module.cpp
torch::autograd::initReturnTypes(module);
torch::autograd::initNNFunctions(module);
torch::autograd::initFFTFunctions(module);
torch::autograd::initLinalgFunctions(module);
torch::autograd::initNestedFunctions(module);
torch::autograd::initSparseFunctions(module);
```

---

## 3. ATen层：函数定义

### 3.1 native_functions.yaml 定义

`zeros` 函数在 `native_functions.yaml` 中定义：

```yaml:6799:6806:aten/src/ATen/native/native_functions.yaml
- func: zeros(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  dispatch:
    CompositeExplicitAutograd: zeros_symint

- func: zeros.out(SymInt[] size, *, Tensor(a!) out) -> Tensor(a!)
  dispatch:
    CompositeExplicitAutograd: zeros_out
    SparseCPU, SparseCUDA, SparseMPS, SparseMeta: zeros_sparse_out
```

**关键点：**
- `zeros` 被标记为 `CompositeExplicitAutograd`，意味着它由其他基础操作组合而成
- 实际实现是 `zeros_symint` 函数

---

## 4. 实现层：zeros_symint()

### 4.1 主要实现

`zeros_symint` 在 `aten/src/ATen/native/TensorFactories.cpp` 中实现：

```cpp:1749:1769:aten/src/ATen/native/TensorFactories.cpp
Tensor zeros_symint(
    SymIntArrayRef size,
    std::optional<ScalarType> dtype,
    std::optional<Layout> layout,
    std::optional<Device> device,
    std::optional<bool> pin_memory) {
  for (const auto& dim_size : size) {
    TORCH_CHECK(dim_size >= 0, "zeros: Dimension size must be non-negative.");
  }
  Layout layout_ = layout.value_or(Layout::Strided);
  if (at::sparse_csr::is_sparse_compressed(layout_)) {
    return zeros_sparse_compressed_symint(
        size, dtype, layout_, device, pin_memory);
  }
  // See [Note: hacky wrapper removal for TensorOptions]
  TensorOptions options =
      TensorOptions().dtype(dtype).layout(layout).device(device).pinned_memory(
          pin_memory);
  auto result = at::empty_symint(size, options);
  return result.zero_();
}
```

**执行流程：**
1. **参数验证**：检查所有维度大小非负
2. **布局处理**：处理稀疏压缩布局的特殊情况
3. **创建空张量**：调用 `at::empty_symint()` 分配内存
4. **填充零值**：调用 `result.zero_()` 将张量填充为0

---

## 5. 内存分配：empty_symint()

### 5.1 空张量创建

`empty_symint` 根据设备类型分发到不同的实现：

**CPU实现：**
```cpp:269:274:aten/src/ATen/EmptyTensor.cpp
TensorBase empty_cpu(IntArrayRef size, ScalarType dtype, bool pin_memory,
                     std::optional<c10::MemoryFormat> memory_format_opt) {
  auto allocator = GetCPUAllocatorMaybePinned(pin_memory);
  constexpr c10::DispatchKeySet cpu_ks(c10::DispatchKey::CPU);
  return empty_generic(size, allocator, cpu_ks, dtype, memory_format_opt);
}
```

**CUDA实现：**
```cpp:8:21:aten/src/ATen/cuda/EmptyTensor.cpp
TensorBase empty_cuda(
    IntArrayRef size,
    ScalarType dtype,
    std::optional<Device> device_opt,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
  const auto device = device_or_default(device_opt);
  TORCH_INTERNAL_ASSERT(device.is_cuda());
  const DeviceGuard device_guard(device);
  auto* allocator = at::cuda::getCUDADeviceAllocator();
  constexpr c10::DispatchKeySet cuda_dks(c10::DispatchKey::CUDA);
  return at::detail::empty_generic(
      size, allocator, cuda_dks, dtype, memory_format_opt);
}
```

### 5.2 通用内存分配

所有设备最终都调用 `empty_generic_symint`：

```cpp:219:226:aten/src/ATen/EmptyTensor.cpp
TensorBase empty_generic_symint(
    SymIntArrayRef size,
    c10::Allocator* allocator,
    c10::DispatchKeySet ks,
    ScalarType scalar_type,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  return _empty_generic(size, allocator, ks, scalar_type, memory_format_opt);
}
```

**核心分配逻辑：**
```cpp:175:208:aten/src/ATen/EmptyTensor.cpp
template <typename T>
static TensorBase _empty_generic(
    ArrayRef<T> size,
    c10::Allocator* allocator,
    c10::DispatchKeySet ks,
    ScalarType scalar_type,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  at::detail::check_size_nonnegative(size);
  at::detail::raise_warning_for_complex_half(scalar_type);
  caffe2::TypeMeta dtype = scalarTypeToTypeMeta(scalar_type);
  auto size_bytes = computeStorageNbytesContiguous(size, dtype.itemsize());
  auto storage_impl = c10::make_intrusive<StorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      size_bytes,
      allocator,
      /*resizeable=*/true);

  auto tensor = detail::make_tensor_base<TensorImpl>(
      std::move(storage_impl), ks, dtype);
  // Default TensorImpl has size [0]
  // NB: test for meta dispatch key to avoid guarding on zero-ness
  if (ks.has(c10::DispatchKey::Meta) || size.size() != 1 || size[0] != 0) {
    tensor.unsafeGetTensorImpl()->generic_set_sizes_contiguous(size);
  }

  if (memory_format_opt.has_value()) {
    // Restriding a just-created empty contiguous tensor does nothing.
    if (*memory_format_opt != MemoryFormat::Contiguous) {
      tensor.unsafeGetTensorImpl()->empty_tensor_restride(*memory_format_opt);
    }
  }

  return tensor;
}
```

**关键步骤：**
1. **计算存储大小**：`computeStorageNbytesContiguous(size, dtype.itemsize())`
2. **创建存储**：`StorageImpl` 管理实际内存
3. **创建张量**：`TensorImpl` 管理张量的元数据（大小、步长等）
4. **设置尺寸**：`generic_set_sizes_contiguous(size)`

---

## 6. 填充零值：zero_()

### 6.1 zero_() 实现

`zero_()` 在 `aten/src/ATen/core/Tensor.cpp` 中定义：

```cpp:32:36:aten/src/ATen/core/Tensor.cpp
const TensorBase& TensorBase::zero_() const {
  Tensor self(*this);
  at::_ops::zero_::call(self);
  return *this;
}
```

### 6.2 zero_() 的native实现

在 `aten/src/ATen/native/Fill.cpp` 中：

```cpp:150:158:aten/src/ATen/native/Fill.cpp
Tensor& zero_(Tensor &self) {
  int64_t nelements = c10::multiply_integers(self.sizes());
  if (self.device() == at::kCPU &&
      self.is_non_overlapping_and_dense() &&
      nelements < internal::GRAIN_SIZE) {
    return zero_cpu_(self, nelements);
  }
  return self.fill_(0);
}
```

**优化路径：**
- 对于小张量（`nelements < GRAIN_SIZE`）且是CPU上的连续张量，使用优化的 `zero_cpu_`：
  ```cpp:138:148:aten/src/ATen/native/Fill.cpp
  static Tensor& zero_cpu_(Tensor &self, int64_t nelements) {
    void* ptr = self.data_ptr();
    if (nullptr == ptr) {
      return self.fill_(0);
    }
    auto size_bytes = nelements * self.dtype().itemsize();
    if (size_bytes > 0) {
      std::memset(ptr, 0, size_bytes);
    }
    return self;
  }
  ```
- 其他情况调用通用的 `fill_(0)`

### 6.3 fill_() 实现

`fill_()` 使用 `TensorIterator` 进行通用填充：

```cpp:47:49:aten/src/ATen/native/Fill.cpp
Tensor& fill_(Tensor& self, const Scalar& value) {
  return fill_out(self, value);
}
```

```cpp:25:36:aten/src/ATen/native/Fill.cpp
Tensor& fill_out(Tensor& self, const Scalar& value) {
  if (self.device() == at::kCPU && self.numel() == 1) {
    return at::detail::scalar_fill(self, value);
  }
  auto iter = TensorIteratorConfig()
    .set_check_mem_overlap(false)  // Fill is idempotent, so overlap is okay
    .check_all_same_dtype(false)
    .add_output(self)
    .resize_outputs(false)
    .build();
  fill_stub(iter.device_type(), iter, value);
  return self;
}
```

### 6.4 设备特定实现

`fill_stub` 根据设备类型分发到不同的kernel：

**CPU实现：** `aten/src/ATen/native/cpu/FillKernel.cpp`
**CUDA实现：** `aten/src/ATen/native/cuda/FillKernel.cu`
**MPS实现：** `aten/src/ATen/native/mps/operations/ConstantOps.mm`

例如，CPU的fill kernel：
```cpp:39:aten/src/ATen/native/cpu/FillKernel.cpp
void fill_kernel(TensorIterator& iter, const Scalar& value_scalar) {
  // 使用TensorIterator遍历并填充每个元素
}
```

---

## 7. 完整调用链总结

```
用户代码: torch.zeros(2, 3)
    ↓
Python层: torch/__init__.py
    ├─ 从 torch._C._VariableFunctions 导入 zeros
    └─ 调用 C++ 扩展函数
    ↓
C++绑定层: torch/csrc/autograd/generated/python_torch_functions.cpp (自动生成)
    ├─ Python参数解析
    ├─ 类型转换
    └─ 调用 ATen 函数
    ↓
ATen层: aten/src/ATen/native/TensorFactories.cpp
    └─ zeros_symint()
        ├─ 参数验证
        ├─ 调用 empty_symint() 分配内存
        └─ 调用 zero_() 填充零值
    ↓
内存分配: aten/src/ATen/EmptyTensor.cpp
    └─ empty_generic_symint()
        ├─ 计算存储大小
        ├─ 创建 StorageImpl (管理内存)
        ├─ 创建 TensorImpl (管理元数据)
        └─ 根据设备类型分发:
            ├─ CPU: empty_cpu() → GetCPUAllocatorMaybePinned()
            ├─ CUDA: empty_cuda() → getCUDADeviceAllocator()
            └─ 其他设备...
    ↓
填充操作: aten/src/ATen/native/Fill.cpp
    └─ zero_()
        ├─ 小张量优化: zero_cpu_() → std::memset()
        └─ 通用路径: fill_(0)
            └─ fill_out()
                └─ fill_stub() → 设备特定kernel
                    ├─ CPU: FillKernel.cpp
                    ├─ CUDA: FillKernel.cu
                    └─ 其他设备...
```

---

## 8. 关键数据结构

### 8.1 TensorImpl
- 位置：`c10/core/TensorImpl.h`
- 作用：管理张量的元数据（大小、步长、数据类型等）

### 8.2 StorageImpl
- 位置：`c10/core/StorageImpl.h`
- 作用：管理实际的内存存储

### 8.3 TensorIterator
- 位置：`aten/src/ATen/native/TensorIterator.h`
- 作用：用于高效遍历和操作张量元素

---

## 9. 性能优化点

1. **小张量优化**：对于小张量，`zero_()` 直接使用 `memset` 而不是通用的 `fill_`
2. **内存分配优化**：不同设备使用专门的分配器（CPU、CUDA等）
3. **TensorIterator优化**：使用 `TensorIterator` 进行向量化操作

---

## 10. 相关文件清单

### Python层
- `torch/__init__.py` - Python模块入口
- `torch/_torch_docs.py` - 文档字符串

### C++绑定层（自动生成）
- `torch/csrc/autograd/generated/python_torch_functions.cpp`
- `tools/autograd/gen_python_functions.py` - 生成脚本
- `tools/autograd/templates/python_torch_functions.cpp` - 模板

### ATen层
- `aten/src/ATen/native/native_functions.yaml` - 函数定义
- `aten/src/ATen/native/TensorFactories.cpp` - zeros实现
- `aten/src/ATen/EmptyTensor.cpp` - 内存分配
- `aten/src/ATen/native/Fill.cpp` - 填充操作

### 设备特定实现
- `aten/src/ATen/native/cpu/FillKernel.cpp` - CPU填充kernel
- `aten/src/ATen/native/cuda/FillKernel.cu` - CUDA填充kernel
- `aten/src/ATen/cuda/EmptyTensor.cpp` - CUDA内存分配

---

## 参考资料

- PyTorch代码生成文档：`PYTORCH_CODE_GENERATION.md`
- ATen文档：`aten/src/ATen/README.md`
- Dispatch机制：`c10/core/DispatchKey.h`
