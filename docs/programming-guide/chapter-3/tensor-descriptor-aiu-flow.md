# Tensor Descriptor / Block Pointer 到 PPU AIU 的完整流程

本文按实际执行顺序说明三种写法如何最终生成 PPU AIU load：

1. host 侧通过 `TensorDescriptor.from_tensor(...)` 创建 descriptor，再把它传给 `@triton.jit` kernel；
2. 在 `@triton.jit` kernel 中通过 `tl.make_tensor_descriptor(...)` 创建 device-side descriptor；
3. 在 `@triton.jit` kernel 中通过 `tl.make_block_ptr(...)` 创建 block pointer，再执行 `tl.load(...)`。

重点不只是“什么条件会使用 AIU”，而是说清楚：

- Python 参数在 host、Triton 前端和 device IR 中分别是什么形态；
- 为什么普通 tensor 参数的 shape 不会自动出现在 device 语义中，而 host descriptor 的 shape/stride 可以被 JIT 读取；
- `tl.constexpr`、运行时标量、const pointer 和 descriptor metadata 的区别；
- specialization 的 `(type, key)` 如何同时影响 kernel signature、编译缓存和 MLIR attribute；
- host/device 两条 descriptor 路径如何汇合到 `tt.aiu_load`，以及 block pointer 路径在哪里汇入；
- 为什么最终能在 LLIR 中看到 `cp.async.aiu`。

## 1. 先区分三个容易混淆的“阶段”

### 1.1 Host API：kernel 外创建 descriptor

```python
desc = TensorDescriptor.from_tensor(x, block_shape=[32, 32])
kernel[grid](desc, output)
```

`TensorDescriptor.from_tensor(...)` 是普通 host Python 代码。它在调用 Triton kernel 之前执行，创建一个 Python dataclass 对象。

### 1.2 Device API：在 kernel 中创建 descriptor

```python
@triton.jit
def kernel(x, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    desc = tl.make_tensor_descriptor(
        x,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[BLOCK_M, BLOCK_N],
    )
    value = desc.load([0, 0])
```

这里虽然也在写 Python，但并不是把这段 Python 原样放到 GPU 上执行。Triton 在编译 kernel 时执行 Python 前端和 semantic 层，生成 MLIR；GPU 最终执行的是编译后的指令。

因此，“device-side descriptor”指的是 descriptor 由 kernel 内的 IR 构造，不表示 `semantic.py` 中的 Python 判断在 GPU 上运行。

### 1.3 Host JIT specialization：编译前检查实际 Python 参数

每次调用 JIT kernel 时，host 上的 binder 都会检查实际传入的 Python 参数，生成参数类型和 specialization key。这个过程发生在 host 上，即使参数随后会成为 device MLIR 的函数参数。

本文新增的 host descriptor AIU 支持就发生在这一阶段。

一句话概括：

> host descriptor 的 AIU 判断发生在 JIT 参数特化阶段；device descriptor 的判断发生在 kernel AST 到 MLIR 的前端语义构建阶段；两者最后通过不同的 IR 标记汇入 descriptor load rewrite。

## 2. 三种写法的总流程

```text
路径 A：host TensorDescriptor
---------------------------
TensorDescriptor.from_tensor
  → 保存 base/shape/strides/block_shape/padding
  → JIT binder 收到原始 Python descriptor 对象
  → native_specialize_impl
  → specialize_arg
  → handle_tensor_descriptor
  → specialize_tensordesc 生成类型字符串
  → PPU get_tensor_descriptor_specialization 判断是否返回 "AIU"
  → specialization = (type_string, specialization_key)
  → specialization 参与 compute_cache_key
  → cache miss 时 _pack_args
  → PPU parse_attr("AIU")
  → MLIR 函数参数属性 tt.ppu.aiu_eligible = 1
  → RewriteTensorDescriptorToPointer 将属性转移到 DescriptorLoadOp
  → RewriteLoadPattern 生成 tt.aiu_load
  → PPU AIU lowering
  → LLIR 中的 ppu.cp.async.aiu... 指令

路径 B：device tl.make_tensor_descriptor
--------------------------------------
普通参数先完成 JIT specialization
  → Triton 开始 AST codegen / semantic 构建
  → tl.make_tensor_descriptor
  → semantic.make_tensor_descriptor 检查静态与动态信息
  → create_make_tensor_descriptor(..., promote_use_aiu)
  → MakeTensorDescOp.isAIU
  → RewriteTensorDescriptorToPointer 将 isAIU 转移到 DescriptorLoadOp
  → 与路径 A 共用 RewriteLoadPattern
  → tt.aiu_load
  → ppu.cp.async.aiu...

路径 C：tl.make_block_ptr
------------------------
普通参数先完成 JIT specialization
  → tl.make_block_ptr
  → _block_ptr 保存 dynamic/static metadata 并计算 _is_aiu
  → tl.load(block_ptr)
  → 满足 load 条件时直接调用 semantic.aiu_load
  → tt.aiu_load
  → ppu.cp.async.aiu...
  → 否则展开 pointer/mask，生成普通 tt.load
```

路径 C 不经过 host descriptor 的 JIT `"AIU"` cache marker，也不依赖 `MakeTensorDescOp.isAIU`。它在前端直接选择 AIU load；三条路径最终共享的是 PPU 的 AIU IR 和指令 lowering。

## 3. 路径 A：host TensorDescriptor 从头到尾

### 3.1 第一步：`from_tensor` 只保存 metadata，不决定 AIU

实现位于 `python/triton/tools/tensor_descriptor.py`：

```python
@dataclass
class TensorDescriptor:
    base: Any
    shape: List[int]
    strides: List[int]
    block_shape: List[int]
    padding: str = "zero"
    round_f32_to_tf32: bool = False

    @staticmethod
    def from_tensor(tensor, block_shape, padding="zero",
                    round_f32_to_tf32=False):
        return TensorDescriptor(
            tensor,
            tensor.shape,
            tensor.stride(),
            block_shape,
            padding,
            round_f32_to_tf32,
        )
```

假设：

```python
x.shape == [128, 256]
x.stride() == [256, 1]
x.dtype == torch.bfloat16
block_shape == [32, 32]
```

得到的对象逻辑上就是：

```python
TensorDescriptor(
    base=x,
    shape=[128, 256],
    strides=[256, 1],
    block_shape=[32, 32],
    padding="zero",
    round_f32_to_tf32=False,
)
```

这里没有 `is_aiu` 字段，也没有调用 PPU 编译器。`from_tensor` 的职责是读取并保存 tensor metadata；AIU 是后续 JIT/backend 根据这些 metadata 做出的编译决策。

`__post_init__` 还会检查 descriptor API 的通用约束，例如：

- shape、strides、block shape 的 rank 一致；
- base 地址满足 16-byte alignment；
- 非最后一维 stride 满足 16-byte alignment；
- 最后一维 stride 为 1；
- padding 只能是 `"zero"` 或 `"nan"`。

这些是 descriptor 是否合法的基础检查，不等同于 AIU 的完整 eligibility 判断。

### 3.2 第二步：JIT binder 收到的是原始 Python 对象

调用：

```python
kernel[grid](desc, output, ROWS=128, COLS=256,
             BLOCK_ROWS=32, BLOCK_COLS=32)
```

时，`python/triton/runtime/jit.py` 根据 kernel signature 动态生成 binder。binder 调用：

```python
native_specialize_impl(
    backend, arg, is_const, specialize_value, align
)
```

对于 `desc`，`arg` 仍然是完整的 `TensorDescriptor` Python 对象，因此此时可以读取：

```python
arg.base
arg.base.dtype
arg.shape
arg.strides
arg.block_shape
arg.padding
```

这里不要求 `desc` 对应的 kernel 参数声明为 `tl.constexpr`：

```python
@triton.jit
def kernel(input_desc, ...):  # 普通参数即可
    values = input_desc.load([0, 0])
```

原因是要区分两件事：

- “host JIT 能否在调用时检查原始 Python 对象”；
- “该值是否作为 compile-time constant 嵌入 kernel body”。

`tl.constexpr` 控制后者，不是前者的开关。

### 3.3 对比普通 tensor、运行时标量、constexpr 和 descriptor

普通 tensor 在 host 上当然也有 shape：

```python
x.shape       # host 上存在
x.stride()    # host 上存在
```

问题不是“x 在传入 kernel 前没有 shape”，而是普通 tensor 参数进入 device semantic 后，默认被表示为指针：

```text
host torch.Tensor x
  → JIT 参数处理读取 dtype、data_ptr、alignment 等信息
  → signature 中形成 *bf16 等指针类型
  → kernel body 中的 x 是指针语义的 tl.tensor
```

编译器不会仅因为 host 上的 `x` 有 shape，就自动让 device 代码中的 `x.shape` 表示原始逻辑矩阵形状。若 kernel 需要 shape，通常要显式传入 `M`、`N` 等参数。

几种参数的区别如下：

| 写法 | Host specialization 看到什么 | Device frontend 中的主要形态 | 是否直接嵌入 kernel body |
|---|---|---|---|
| 普通 `torch.Tensor` 参数 `x` | 完整 tensor 对象 | 标量指针 | 否，传运行时 pointer |
| 普通整数参数 `N` | Python `int` | 运行时 MLIR scalar / `tl.tensor` | 否 |
| `N: tl.constexpr` | `tl.constexpr` 包装值 | 解包后的 Python 常量 | 是 |
| 普通 host descriptor 参数 `desc` | 完整 `TensorDescriptor` | tensor descriptor 类型的函数参数 | metadata 用于编译；运行时仍传所需字段 |

因此，host descriptor 特殊之处不是“只有它能在 host 上拥有 metadata”，而是：

> 它把 base、shape、strides、block shape、padding 组织成一个明确的参数对象；通用 JIT specialization 可以先读取这个对象，再把决定编码进 signature/cache key/attrs。

### 3.4 第三步：native specialization 初始化并按参数类型分派

实现位于 `python/src/specialize.cc`。

初始化时有：

```cpp
static PyObject *get_tensor_desc_spec_attr = nullptr;

get_tensor_desc_spec_attr =
    intern_from_string("get_tensor_descriptor_specialization");
```

`intern_from_string(...)` 做的是：

1. 创建并驻留一个 Python 字符串；
2. 保存 backend 方法名；
3. 避免每次参数特化都重新创建相同字符串。

它本身不是 backend 方法，也不做 AIU 判断。后面真正调用方法的是：

```cpp
PyObject_CallMethodObjArgs(
    backend, get_tensor_desc_spec_attr, arg, nullptr)
```

其效果等价于：

```python
backend.get_tensor_descriptor_specialization(arg)
```

`specialize_arg(...)` 根据实际 Python 类型查找 handler：

- 普通 `TensorDescriptor` → `handle_tensor_descriptor`；
- Gluon descriptor → `handle_gluon_tensor_descriptor`；
- 普通 tensor → `handle_tensor`；
- 整数 → `handle_long_type`；
- constexpr → `handle_constexpr_type`；
- tuple → 递归处理各元素。

本次修改只扩展普通 host `TensorDescriptor`，没有改变 Gluon descriptor handler。

### 3.5 第四步：`specialize_tensordesc` 先生成类型，不判断 AIU

`handle_tensor_descriptor` 首先调用：

```cpp
auto result = specialize_tensordesc(arg, false);
```

第二个参数 `false` 表示普通 Triton descriptor 不走 Gluon layout/im2col 类型格式。

`specialize_tensordesc(arg, false)` 依次完成：

1. 读取 `arg.base`；
2. 读取 `arg.base.dtype`；
3. 将 dtype canonicalize 为 Triton 类型名，例如 `bf16`；
4. 读取 `arg.block_shape`；
5. 拼出类型字符串，例如：

   ```text
   tensordesc<bf16[32, 32]>
   ```

6. 返回：

   ```cpp
   {type_string, py::none()}
   ```

对应到 Python 概念就是：

```python
result = ("tensordesc<bf16[32, 32]>", None)
```

这个函数故意只回答“参数是什么类型”，不回答“能否使用 AIU”。后一个问题需要 backend-specific 规则，因此交给 PPU backend hook。

### 3.6 第五步：逐行理解 `handle_tensor_descriptor`

当前核心代码为：

```cpp
std::pair<py::object, py::object>
handle_tensor_descriptor(PyObject *backend, PyObject *arg,
                         bool is_const, bool specialize_value,
                         bool align) {
  auto result = specialize_tensordesc(arg, false);
  if (!result.first || !result.second || !specialize_value)
    return result;

  auto key = from_new_ref(PyObject_CallMethodObjArgs(
      backend, get_tensor_desc_spec_attr, arg, nullptr));
  if (!key)
    return {};
  result.second = std::move(key);
  return result;
}
```

#### 参数分别是什么

| 参数 | 含义 | 在 descriptor handler 中的作用 |
|---|---|---|
| `backend` | 当前 backend 对象，例如 PPU backend | 调用 backend-specific specialization hook |
| `arg` | 完整的原始 Python 参数 | 这里是 `TensorDescriptor` 对象 |
| `is_const` | 通用参数处理中的 const-pointer 信息 | 当前未使用 |
| `specialize_value` | 是否允许 value specialization | 为 false 时跳过 AIU hook |
| `align` | 普通整数/指针的 alignment specialization 开关 | 当前未使用 |

`is_const` 不表示 `desc.base` 是否只读，也不表示 descriptor 对象是不是 `tl.constexpr`。普通 tensor handler 会用它构造 const/non-const pointer 类型；descriptor handler 当前不需要它。

`align` 同样属于通用 handler 接口。普通指针会用它生成 `"D"` 等 divisibility specialization；descriptor AIU hook 自己检查所需条件，所以这里不使用 `align`。

#### 第一行为什么先调用 `specialize_tensordesc`

```cpp
auto result = specialize_tensordesc(arg, false);
```

先生成所有 descriptor 都需要的类型字符串。即使不允许 value specialization，也仍然需要知道参数类型。

#### 什么时候直接返回

```cpp
if (!result.first || !result.second || !specialize_value)
  return result;
```

这里包含三种情况：

- `result.first` 是无效 C++ handle：类型生成失败；
- `result.second` 是无效 C++ handle：处理失败；
- `specialize_value == false`：不执行值特化，保留 `(type, None)`。

需要特别注意：

> `py::none()` 是一个有效的 Python `None` 对象。`!result.second` 检查的是 C++ handle 是否无效，不是在检查 Python 值是否为 `None`。

同样，后面的 `if (!key)` 表示 Python C API 调用失败；backend 正常返回 Python `None` 不属于错误。

`specialize_value == false` 对应 `do_not_specialize` 等场景。此时仍然生成 descriptor 类型，但不会调用 PPU AIU hook，因此不会自动获得 `"AIU"` key。

#### 什么时候调用 PPU backend

```cpp
auto key = from_new_ref(PyObject_CallMethodObjArgs(
    backend, get_tensor_desc_spec_attr, arg, nullptr));
```

到这一行才会执行：

```python
PPUBackend.get_tensor_descriptor_specialization(desc)
```

#### 最后两行做什么

```cpp
result.second = std::move(key);
return result;
```

保留 `result.first` 的类型字符串，只把第二个元素从默认 `None` 替换成 backend 返回值：

```python
# 满足条件
("tensordesc<bf16[32, 32]>", "AIU")

# 不满足条件
("tensordesc<bf16[32, 32]>", None)
```

### 3.7 第六步：PPU hook 在哪里第一次产生 `"AIU"`

实现位于 `third_party/ppu/backend/compiler.py`：

```python
@staticmethod
def get_tensor_descriptor_specialization(arg):
    if os.getenv("PPU_DISABLE_AIU_PROMOTION", "").upper() in {
            "ON", "1", "YES", "TRUE", "Y"}:
        return None

    elem_size = arg.base.dtype.itemsize
    if (len(arg.shape) == 2
            and elem_size == 2
            and arg.padding == "zero"
            and arg.block_shape[-2] % 16 == 0
            and arg.block_shape[-1] * elem_size >= 32
            and arg.shape[-1] == arg.strides[-2]):
        return "AIU"
    return None
```

因此，`"AIU"` 第一次出现是在这个函数的：

```python
return "AIU"
```

不是在 `from_tensor` 中，也不是在 `parse_attr` 中，更不是在 MLIR rewrite 中临时猜测。

当前 host dense-row promotion 条件为：

| 条件 | 含义 |
|---|---|
| `len(arg.shape) == 2` | 只自动处理二维 descriptor |
| `elem_size == 2` | FP16/BF16 等 2-byte element |
| `padding == "zero"` | 越界 padding 必须是 zero |
| `block_shape[-2] % 16 == 0` | 非连续维 block extent 满足 16 的倍数 |
| `block_shape[-1] * elem_size >= 32` | 连续维 block 至少 32 bytes |
| `shape[-1] == strides[-2]` | 每一行是 dense 的，没有行尾 padding |

最后一项就是 dense-row 证明。二维 dense tensor：

```text
shape   = [M, N]
strides = [N, 1]
```

所以：

```text
shape[-1]    = N
strides[-2]  = N
```

二者相等。

若逻辑列数仍为 `N`，但物理行 stride 是 `N + padding`：

```text
shape   = [M, N]
strides = [N + padding, 1]
```

则二者不相等，host hook 返回 `None`，后续走普通 load。

`PPU_DISABLE_AIU_PROMOTION` 的支持值不区分大小写：

```text
ON, 1, YES, TRUE, Y
```

设置后返回 `None`，表示关闭自动 promotion；普通 descriptor 功能不受影响。

使用 `"AIU"` 而不是含义不明的 `"A"`，是为了让 cache key、调试输出和 `parse_attr` 中的判断都能直接表达用途。

### 3.8 第七步：`result.first` 和 `result.second` 回到 Python 后的用途

`native_specialize_impl` 在 `specialize_impl(...)` 中解包结果：

```cpp
auto [type, key] =
    specialize_arg(backend, arg, is_const, specialize_value, align);

if (!type || !key) {
  // 返回 Python 异常
}

return PyTuple_Pack(2, type.ptr(), key.ptr());
```

Python 侧最终得到：

```python
specialization = [
    # 每个参数一个 (type, key)
    ("tensordesc<bf16[32, 32]>", "AIU"),
    ("*bf16", "D"),
    ("constexpr", 128),
    ...
]
```

其中：

- `result.first` / `type`：参数类型，之后进入 kernel signature；
- `result.second` / `key`：值特化信息，之后参与 cache key，并在需要时转换为 MLIR attributes。

不能把第二个元素只看作临时标记。它同时承担“选择正确编译结果”和“把决定传给编译器”两个职责。

### 3.9 第八步：为什么 specialization key 必须进入编译缓存

`JITFunction.run(...)` 中：

```python
bound_args, specialization, options = binder(*args, **kwargs)
key = compute_cache_key(kernel_key_cache, specialization, options)
kernel = kernel_cache.get(key, None)
```

`compute_cache_key(...)` 使用完整的 `specialization` 和 compile options。

考虑两个 descriptor：

```text
dense:
  shape   = [128, 256]
  strides = [256, 1]

padded:
  shape   = [128, 256]
  strides = [272, 1]
```

如果二者 block shape 都是 `[32, 32]`、dtype 都是 BF16，那么 `specialize_tensordesc` 给出的类型完全相同：

```text
tensordesc<bf16[32, 32]>
```

但 AIU 决策不同：

```python
dense  -> ("tensordesc<bf16[32, 32]>", "AIU")
padded -> ("tensordesc<bf16[32, 32]>", None)
```

因此它们生成不同 cache key，分别编译/复用不同 kernel。

如果只比较第一个元素，padded descriptor 可能错误复用 dense descriptor 的 AIU binary。将 `"AIU"` 放进 `result.second` 不是附带优化，而是正确性要求。

还需区分每次调用和 cache miss：

- binder 和 specialization 每次 JIT 调用都会执行；
- cache key 每次都会计算；
- 只有 cache miss 时才重新构造 signature/attrs 并编译；
- cache hit 时直接复用已经包含相应 AIU 决策的 compiled kernel。

### 3.10 第九步：cache miss 时 `_pack_args` 分开 signature 和 attrs

cache miss 时，`python/triton/runtime/jit.py` 执行：

```python
sigvals = [x[0] for x in specialization]
signature = {k: v for (k, v) in zip(sigkeys, sigvals)}

attrvals = [
    '' if x[0] == 'constexpr' else x[1]
    for x in specialization
]
attrs = find_paths_if(
    attrvals, lambda _, x: isinstance(x, str)
)
attrs = {
    k: backend.parse_attr(get_iterable_path(attrvals, k))
    for k in attrs
}
```

对 host descriptor：

- 第一个元素进入 `signature`；
- 第二个元素如果是字符串，则交给 `backend.parse_attr(...)`；
- 第二个元素如果是 `None`，不会生成对应 attribute。

例如：

```text
signature:
  input_desc = tensordesc<bf16[32, 32]>

backend.parse_attr 的输入:
  "AIU"
```

这里 `parse_attr(desc)` 的参数名 `desc` 容易误导。它收到的不是原始 `TensorDescriptor` 对象，而是 specialization key 字符串 `"AIU"`。

### 3.11 第十步：`parse_attr("AIU")` 把字符串变成 MLIR 参数属性

通用 backend 的默认实现位于 `python/triton/backends/compiler.py`：

```python
@staticmethod
def parse_attr(desc):
    ret = []
    if "D" in desc:
        ret += [["tt.divisibility", 16]]
    return ret

@staticmethod
def get_tensor_descriptor_specialization(arg):
    return None
```

默认 hook 返回 `None`，所以非 PPU backend 不会因为本次修改自动获得 AIU 属性。

PPU backend 覆盖 `parse_attr`：

```python
@staticmethod
def parse_attr(desc):
    ret = BaseBackend.parse_attr(desc)
    if "AIU" in desc:
        ret += [["tt.ppu.aiu_eligible", 1]]
    return ret
```

执行顺序是：

```text
get_tensor_descriptor_specialization(desc object)
  → 返回字符串 "AIU"
  → specialization 保留该字符串
  → cache miss 时调用 parse_attr("AIU")
  → 返回 [["tt.ppu.aiu_eligible", 1]]
```

不是先调用 `parse_attr`，再产生 `"AIU"`。

对 `"AIU"` 而言，`BaseBackend.parse_attr("AIU")` 不包含 `"D"`，先返回空列表；PPU 扩展随后添加：

```python
[["tt.ppu.aiu_eligible", 1]]
```

### 3.12 第十一步：host descriptor 在 MLIR 中是函数参数，不是 `MakeTensorDescOp`

host descriptor 进入 kernel 后，其 descriptor value 是 public kernel function 的 `BlockArgument`。

下面是结构示意，不要求与打印格式逐字一致：

```mlir
tt.func public @kernel(
    %input_desc: !tt.tensordesc<...> {
      tt.ppu.aiu_eligible = 1 : i32
    },
    ...) {
  %values = tt.descriptor_load %input_desc[...] : ...
}
```

它与 device descriptor 的 IR 来源不同：

```text
host descriptor:
  kernel 外已经存在
  → MLIR function BlockArgument
  → eligibility 挂在函数参数属性上

device descriptor:
  kernel body 内创建
  → tt.make_tensor_descriptor / MakeTensorDescOp
  → eligibility 挂在 MakeTensorDescOp.isAIU 上
```

`isHostSideDescriptor(...)` 会检查：

1. value 是否是 `BlockArgument`；
2. 所属 parent 是否是 function；
3. function 是否是 public kernel。

本次 host 路径覆盖直接传入 public kernel 的 descriptor 参数，包括正常的 tuple flattening/inlining；没有新增任意跨函数或复杂 `scf` SSA 的自动传播。

### 3.13 第十二步：rewrite 前先把 AIU 决定转移到每个 load

实现位于：

```text
lib/Dialect/Triton/Transforms/RewriteTensorDescriptorToPointer.cpp
```

统一属性名为：

```cpp
constexpr llvm::StringLiteral
    kAIUEligibilityAttr = "tt.ppu.aiu_eligible";
```

在 descriptor 被拆成 base/shape/strides 等普通值之前，pass 先遍历所有 `DescriptorLoadOp`：

```cpp
op.walk([&](triton::DescriptorLoadOp load) {
  auto descOp =
      load.getDesc().getDefiningOp<triton::MakeTensorDescOp>();

  if (descOp && descOp.getIsAIU()) {
    load->setAttr(kAIUEligibilityAttr,
                  UnitAttr::get(op.getContext()));
    return;
  }

  if (isHostSideDescriptor(load.getDesc())) {
    auto arg = cast<BlockArgument>(load.getDesc());
    auto funcOp = cast<FunctionOpInterface>(
        arg.getOwner()->getParentOp());
    auto attr = funcOp.getArgAttrOfType<IntegerAttr>(
        arg.getArgNumber(), kAIUEligibilityAttr);
    if (attr && attr.getInt() != 0)
      load->setAttr(kAIUEligibilityAttr,
                    UnitAttr::get(op.getContext()));
  }
});
```

这里先检查 device 路径：

```text
DescriptorLoadOp.desc
  → defining MakeTensorDescOp
  → isAIU == true
  → 给 load 设置 tt.ppu.aiu_eligible
```

再检查 host 路径：

```text
DescriptorLoadOp.desc
  → public kernel BlockArgument
  → 根据 arg number 找函数参数属性
  → tt.ppu.aiu_eligible != 0
  → 给 load 设置同名 unit attribute
```

`funcOp.getArgAttrOfType<IntegerAttr>(...)` 就是 host specialization 决策在 C++ IR pass 中被实际读取的位置。

之所以要从“descriptor 来源”转移到“load operation”，是因为后续 `RewriteLoadPattern` 只直接处理 load；同时 descriptor conversion 会把原 descriptor 拆成多个普通值，不能等拆完后再寻找原始函数参数属性。

### 3.14 第十三步：`RewriteLoadPattern` 选择 AIU 或普通 load

pattern 开头读取并清除临时标记：

```cpp
bool isAIU = op->hasAttr(kAIUEligibilityAttr);
op->removeAttr(kAIUEligibilityAttr);
```

随后 descriptor adaptor 被解包为：

```cpp
Descriptor {
  base,
  shape,
  strides,
  paddingOption,
  roundF32ToTF32
}
```

#### AIU 分支

```cpp
if (isAIU) {
  auto newLoad = triton::AIULoadOp::create(...);
}
```

生成的 TTIR 操作表现为：

```text
tt.aiu_load
```

已有的单-use `tl.trans` 融合也在这里复用：满足原有模式时，可以直接生成适配 transpose 结果的 AIU load，而不是先普通 load 再单独转置。

#### 普通分支

若没有 AIU 标记，则生成：

1. 基于 offsets、shape、strides 的 pointer tensor；
2. 边界 mask；
3. padding/other 值；
4. 普通 `tt.load`。

因此不满足 eligibility、显式关闭 promotion 或没有属性时，都有普通 load fallback。

descriptor store 不进入这个 AIU load 分支。`RewriteStorePattern` 仍按原逻辑生成 pointer、mask 和普通 `tt.store`。

### 3.15 第十四步：从 `tt.aiu_load` 到 `cp.async.aiu`

`tt.aiu_load` 还不是最终机器指令。PPU 后续 pass 会：

1. 在 `AIULowering.cpp` 中检查 tile 和硬件版本；
2. 选择 AIU load strategy、shared-memory layout 等；
3. 在 TritonPPU GPU 到 LLVM 的 lowering 中生成对应 inline assembly；
4. 最终在 LLIR 中出现包含以下名字的指令：

   ```text
   ppu.cp.async.aiu...
   ```

测试中检查：

```python
"cp.async.aiu" in kernel.asm["llir"]
```

就是利用这一最终特征验证结果，而不是只检查 Python 标记。

完整数据流可以压缩为：

```text
Python metadata
  → host specialization key "AIU"
  → MLIR function argument attribute
  → DescriptorLoadOp attribute
  → tt.aiu_load
  → PPU cp.async.aiu instruction
```

## 4. 路径 B：device `tl.make_tensor_descriptor` 从头到尾

### 4.1 普通参数先经过同一套 JIT specialization

考虑：

```python
@triton.jit
def kernel(x, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    ...
```

在 AST codegen 前：

- `x` 被识别为指针参数；
- `M`、`N` 被识别为运行时整数标量；
- `BLOCK_M`、`BLOCK_N` 是 constexpr。

进入 kernel semantic 后，`x`、`M`、`N` 可以是带有 MLIR handle 的 Triton 值，而 constexpr 可以解包成 Python 整数。

这与 host descriptor 不矛盾：host descriptor 的 AIU 决策在 AST codegen 之前由 C++ specialization 完成；device descriptor 的决策在 AST codegen 期间由 Python semantic 完成。

### 4.2 `_unwrap_if_constexpr` 不要求输入必须是 constexpr

实现位于 `python/triton/language/core.py`：

```python
def _unwrap_if_constexpr(o):
    if isinstance(o, list):
        return [_unwrap_if_constexpr(x) for x in o]
    if isinstance(o, builtins.tuple):
        return _tuple_create(
            o, [_unwrap_if_constexpr(x) for x in o]
        )
    if isinstance(o, tuple):
        return tuple(
            [_unwrap_if_constexpr(x) for x in o], o.type
        )
    return o.value if isinstance(o, constexpr) else o
```

它的行为是：

```python
_unwrap_if_constexpr(tl.constexpr(128))  # → 128
_unwrap_if_constexpr(128)                # → 128
_unwrap_if_constexpr(runtime_scalar)     # → runtime_scalar，原样返回
```

所以函数名的含义是“如果是 constexpr 就解包”，不是“只接受 constexpr”，更不会把运行时 scalar 自动变成编译期常量。

### 4.3 semantic 层先检查通用 descriptor 约束，再判断 AIU

实现位于 `python/triton/language/semantic.py` 的 `make_tensor_descriptor(...)`。

通用检查包括：

- rank 在支持范围内；
- shape/strides/block shape 长度一致；
- base 是指针；
- 最后一维 stride 为 1；
- descriptor block 最后一维满足 API 的最小 byte 要求；
- 静态可知的 stride 满足 16-byte alignment。

AIU 初始条件为：

```python
promote_use_aiu = (
    backend_name == "ppu"
    and ndim == 2
    and elem_size == 2
    and padding == PAD_ZERO
)
```

然后读取：

```python
contiguous_shape = _unwrap_if_constexpr(shape[-1])
non_contiguous_stride = _unwrap_if_constexpr(strides[-2])
non_contiguous_extent = _unwrap_if_constexpr(block_shape[-2])
```

并计算 dense-row 证明：

```python
has_dense_rows = (
    contiguous_shape is non_contiguous_stride
    or (
        isinstance(contiguous_shape, int)
        and isinstance(non_contiguous_stride, int)
        and contiguous_shape == non_contiguous_stride
    )
)
```

这里有两种证明方式：

1. **两个 Python 整数比较相等**：编译期直接证明数值相等；
2. **两个位置引用同一个 scalar 对象**：即使数值在运行时才知道，也能证明两处使用的是同一个值。

当前 device 路径还保留 capability 8.9 / `sm89` 的静态 strided 扩展：

```python
has_supported_stride = (
    arch == "sm89"
    and isinstance(non_contiguous_stride, int)
    and 0 < non_contiguous_stride <= supported_limit
)
```

最终还要求：

```python
non_contiguous_extent % 16 == 0
contig_dim_size * elem_size >= 32
has_dense_rows or has_supported_stride
```

环境变量可以统一关闭自动 promotion。

注意：host hook 当前实现覆盖 dense-row 条件；device descriptor 的 `sm89` 静态 strided 扩展是额外路径，不能据此假设 host padded descriptor 也会自动走同一扩展。

### 4.4 动态 shape/stride 是合法输入，但自动 AIU 需要编译期可证明的关系

例如：

```python
@triton.jit
def kernel(x, M, N,
           BLOCK_M: tl.constexpr,
           BLOCK_N: tl.constexpr):
    desc = tl.make_tensor_descriptor(
        x,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[BLOCK_M, BLOCK_N],
    )
    values = desc.load([0, 0])
```

即使 `M`、`N` 不是 constexpr，descriptor 本身仍然可以正常生成，load 也可以正常工作。

而且对于 `shape[-1]` 和 `strides[-2]` 都直接使用同一个 `N` 对象的写法：

```python
shape[-1] is strides[-2]
```

在前端可以成立。因此 `has_dense_rows` 可通过对象同一性得到证明，自动 AIU 并不总是要求把 `N` 改成 constexpr。

相反：

```python
@triton.jit
def kernel(x, M, N, row_stride, ...):
    desc = tl.make_tensor_descriptor(
        x,
        shape=[M, N],
        strides=[row_stride, 1],
        block_shape=[BLOCK_M, BLOCK_N],
    )
```

即使某次调用恰好满足：

```python
N == row_stride
```

如果它们是两个独立的运行时标量，前端也只能看到两个不同的动态值，不能仅根据“本次运行时可能相等”生成依赖 dense layout 的 AIU binary。此时走普通 load。

同理，若通过运算生成一个新的动态 scalar：

```python
strides=[N + 0, 1]
```

数学上可能等于 `N`，但它不再与 `shape[-1]` 是同一个对象，也不是 Python 整数；当前检查不会继续做任意表达式等价证明。

所以“去掉 constexpr 是否还能转换”的准确答案是：

> 对 device descriptor，普通动态 shape/stride 始终可以使用；自动 AIU 是否保留取决于能否静态证明条件。相同 scalar 对象的复用仍可证明 dense rows，独立动态值则通常回退。对 block pointer，当前自动 dense-row 检查更严格，见下一节。

### 4.5 AIU 决定写入 `MakeTensorDescOp.isAIU`

检查完成后，shape 和 strides 被转换为 IR scalar，最后调用：

```python
handle = self.builder.create_make_tensor_descriptor(
    base_handle,
    [s.handle for s in shape],
    [s.handle for s in strides],
    block_shape,
    is_signed_int,
    padding,
    promote_use_aiu,
)
```

最后一个参数把前端判断传入 MLIR：

```text
MakeTensorDescOp.isAIU = promote_use_aiu
```

之后进入第 3.13 节已经介绍的公共 descriptor rewrite：

```text
MakeTensorDescOp.isAIU
  → DescriptorLoadOp.tt.ppu.aiu_eligible
  → RewriteLoadPattern
  → tt.aiu_load
  → cp.async.aiu
```

device 路径不需要 host JIT 的 `"AIU"` 字符串，也不需要 `parse_attr("AIU")`，因为 descriptor 是在 kernel body 内创建的，决定可以直接附着在 `MakeTensorDescOp` 上。

## 5. 路径 C：`tl.make_block_ptr` 的动态、静态与 AIU 流程

### 5.1 哪些字段是动态的，哪些必须是静态整数

`tl.make_block_ptr(...)` 进入 `_block_ptr` 后，先保留原始输入：

```python
original_shape = [
    _unwrap_if_constexpr(value) for value in shape
]
original_strides = [
    _unwrap_if_constexpr(value) for value in strides
]
```

然后规范化字段：

```python
self.shape = _canonicalize_block_ptr_dynamic_tuple(...)
self.strides = _canonicalize_block_ptr_dynamic_tuple(...)
self.offsets = _canonicalize_block_ptr_dynamic_tuple(...)
self.block_shape = _canonicalize_block_ptr_static_tuple(...)
self.order = _canonicalize_block_ptr_static_tuple(...)
```

因此：

| 字段 | 当前要求 |
|---|---|
| `shape` | 可以是动态整数 scalar |
| `strides` | 可以是动态整数 scalar |
| `offsets` | 可以是动态整数 scalar |
| `block_shape` | 必须是静态 Python 整数或相应 constexpr |
| `order` | 必须是静态整数排列 |

“shape/strides 可以动态”与“自动 AIU 的 dense-row 检查需要静态整数”是两个不同层次：前者决定 block pointer API 能否工作，后者决定能否安全自动选择 AIU。

### 5.2 block pointer 当前的自动 AIU 条件

当前实现要求：

- backend 是 PPU；
- rank 为 2；
- 连续维 stride 是 Python 整数 1；
- element size 为 2 bytes；
- 连续维 block 至少 32 bytes；
- 非连续维 block extent 是 16 的倍数；
- 连续维 shape 与非连续维 stride 都是 Python 整数且相等；
- base pointer 没有触发 `_base_ptr_changed` 限制；
- 未设置 `PPU_DISABLE_AIU_PROMOTION`。

核心 dense 检查为：

```python
isinstance(contiguous_shape, int)
and isinstance(non_contiguous_stride, int)
and contiguous_shape == non_contiguous_stride
```

这里没有采用 device descriptor 的“同一个动态 scalar 对象也算证明”分支。

例如：

```python
@triton.jit
def kernel(x, M, K,
           BLOCK_M: tl.constexpr,
           BLOCK_K: tl.constexpr):
    ptr = tl.make_block_ptr(
        base=x,
        shape=(M, K),
        strides=(K, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    values = tl.load(ptr)
```

若 `K` 是普通运行时参数：

- block pointer 合法；
- 普通 load 合法；
- 但当前自动 AIU dense 检查看到 `K` 不是 Python `int`，不会自动 promotion。

若 `K: tl.constexpr`，或者 shape/strides 中直接使用静态整数字面量，则可以进行整数相等比较；其余条件满足时才自动 promotion。

### 5.3 `tl.load(block_ptr)` 才真正选择 load 形式

`_block_ptr` 将判断结果保存为：

```python
self._is_aiu = constexpr(promote_use_aiu)
```

`tl.advance(...)` 创建新 block pointer 时会传递已有 `_is_aiu`，避免 advance 后无故丢失原决定。

在 `_block_ptr.load(...)` 中，还必须满足：

```python
self._is_aiu.value
and not checked_dims
and padding_option == ""
and not volatile
```

满足时直接调用：

```python
_semantic.aiu_load(...)
```

否则通过 `_materialize(...)` 展开：

```text
base + offsets/strides
  → pointer tensor
  → 可选 boundary mask
  → 普通 tt.load
```

所以 block pointer 的 AIU 决策不只取决于 constructor；load 时的 boundary check、padding、volatile 等条件也必须允许。

block pointer store 仍走普通 pointer/mask/store 路径。

显式 `tl.aiu_load(...)` 是另一种手工指定路径，不等同于自动 promotion；调用方需要保证目标硬件和 layout 约束。

## 6. 三种路径放在一起比较

| 项目 | Host `TensorDescriptor` | Device `make_tensor_descriptor` | `make_block_ptr` |
|---|---|---|---|
| 创建位置 | kernel 外的 host Python | kernel AST codegen / semantic | kernel AST codegen / frontend |
| 原始 metadata | Python dataclass 字段 | Python int、constexpr、动态 Triton scalar | 原始值加规范化后的 dynamic/static tuples |
| 自动 AIU 决策位置 | C++ JIT specialization 调 PPU backend hook | `semantic.make_tensor_descriptor` | `_block_ptr.__init__` |
| 决策载体 | specialization key `"AIU"` | `MakeTensorDescOp.isAIU` | `_block_ptr._is_aiu` |
| 是否参与 JIT cache key | 是，通过 `(type, key)` | 普通参数的 specialization 仍参与；决策在编译期生成 | 同左 |
| 进入 MLIR 的形态 | public kernel `BlockArgument` | `MakeTensorDescOp` | block pointer frontend aggregate |
| 到 AIU load 的桥梁 | 函数参数属性 → load 属性 | `isAIU` → load 属性 | `tl.load` 直接调用 `semantic.aiu_load` |
| 普通 fallback | `tt.load` + pointer/mask/other | 同一个 descriptor rewrite fallback | 普通 `tl.load` pointer/mask 展开 |
| 自动 store 到 AIU | 否 | 否 | 否 |

最重要的共同原则是：

> 自动 AIU 不是根据变量名字或表面写法猜测，而是要求编译时能获得足够的 layout 证明；无法证明时保留普通 load。

## 7. 为什么 host descriptor 需要额外 patch

device descriptor 原本已有：

```text
semantic.make_tensor_descriptor
  → promote_use_aiu
  → MakeTensorDescOp.isAIU
```

但 host descriptor 不经过这个 constructor。它在 kernel 外已经创建，进入 MLIR 后直接是函数参数，所以不存在可供原逻辑检查的 `MakeTensorDescOp`。

如果只保留原实现：

```text
TensorDescriptor.from_tensor
  → JIT 知道它是 tensordesc<dtype[block_shape]>
  → 但没有 backend AIU key
  → 没有函数参数 tt.ppu.aiu_eligible
  → prewalk 找不到 MakeTensorDescOp.isAIU
  → 普通 tt.load
```

本次 patch 补的是这条缺失的信息通道，而不是重新实现一套 AIU load：

```text
JIT 读取 host metadata
  → backend 做 eligibility 判断
  → cache key 固定决策
  → 参数属性传递决策
  → 复用已有 descriptor load rewrite
  → 复用已有 AIU lowering
```

这样避免了以下问题：

- 不在 `TensorDescriptor` dataclass 中增加 PPU 专用字段；
- 不改变其他 backend 的默认行为；
- 不让 host/device 两条路径各自维护一套 load lowering；
- 不让相同 signature 的 dense/padded descriptor 错用同一个 binary；
- 不满足条件时仍保留原有普通 load。

## 8. 如何验证每一层，而不只看“结果算对了”

数值正确只能说明最终计算没有错，不能证明实际使用了 AIU。需要分层检查。

### 8.1 Python specialization 测试

`python/test/unit/runtime/test_specialize.py` 中的 Python reference specializer 与 native C++ 实现保持一致：

```python
key = backend.get_tensor_descriptor_specialization(arg) \
    if specialize_value else None
return (
    f"tensordesc<{inner}{list(arg.block_shape)}>",
    key,
)
```

它验证 descriptor handler 新增 hook 后，native specialization 与参考实现仍一致。

### 8.2 MLIR rewrite lit 测试

`test/Triton/rewrite-tensor-descriptor-to-pointer.mlir` 直接构造 host descriptor 函数参数：

- `tt.ppu.aiu_eligible = 1` 应生成 `tt.aiu_load`；
- `tt.ppu.aiu_eligible = 0` 应回退到 `tt.load`。

这一层验证的是“函数参数属性能否正确驱动 rewrite”，不需要启动 GPU。

### 8.3 PPU 端到端测试

`python/test/unit/ppu/aiu/test_aiu_descriptor_load.py` 中新增 host descriptor 测试：

```python
desc = TensorDescriptor.from_tensor(
    input, block_shape=[32, 32]
)
kernel = _host_descriptor_load[grid](desc, ...)
```

positive case 同时检查：

```python
assert "tt.aiu_load" in kernel.asm["ttir"]
assert "tt.load " not in kernel.asm["ttir"]
assert "cp.async.aiu" in kernel.asm["llir"]
```

并进行数值比较。

negative/fallback case 覆盖：

- padded/non-dense rows；
- FP32 element；
- NaN padding；
- 不满足非连续维 block extent；
- 连续维 block 不足 32 bytes；
- 设置 `PPU_DISABLE_AIU_PROMOTION`；
- 取消环境变量后重新启用。

dense 和 padded descriptor 还应得到不同的 compiled kernel，验证 cache key 没有把二者混为一谈。

## 9. SwiGLU 中的实际意义

此前在 BF16 forward、以下形状下验证：

```text
batch  = 528
seq    = 512
dim    = 512
hidden = 2048
warmup = 10
iters  = 30
reps   = 5
```

一次 rebase 后的测量结果为：

| variant | median latency | TFLOPS |
|---|---:|---:|
| eager | 18.223 ms | 93.3 |
| host TMA descriptor + 本 patch | 21.886 ms | 77.7 |
| pointer | 19.182 ms | 88.7 |
| explicit AIU | 17.341 ms | 98.1 |
| host TMA descriptor + 关闭自动 promotion | 55.468 ms | 30.7 |

只比较同一 host descriptor 写法：

```text
55.468 ms → 21.886 ms
```

即：

- latency 降低约 60.5%；
- 速度约为原来的 2.53 倍。

这说明 patch 消除了 host descriptor 未进入 AIU 时的严重负优化，但不表示所有 descriptor 路径开销都已消失。该配置下 TMA descriptor 仍慢于 eager，剩余差距需要继续分析 descriptor path、pipeline 和 kernel 配置，不能归因于 host AIU 标记缺失。

## 10. 最后一次用一个完整例子串起来

假设 host 上有：

```python
x = torch.randn(
    (128, 256), dtype=torch.bfloat16, device="cuda"
)
desc = TensorDescriptor.from_tensor(
    x, block_shape=[32, 32]
)
```

完整过程为：

```text
1. from_tensor 保存：
   base        = x
   shape       = [128, 256]
   strides     = [256, 1]
   block_shape = [32, 32]
   padding     = "zero"

2. JIT binder 收到原始 desc，即使 input_desc 不是 constexpr。

3. specialize_tensordesc 生成：
   type = "tensordesc<bf16[32, 32]>"
   key  = None

4. PPU get_tensor_descriptor_specialization 检查：
   rank 2                     通过
   element size 2             通过
   zero padding               通过
   block_shape[-2] = 32       通过
   32 * 2 bytes >= 32         通过
   shape[-1] = strides[-2]    256 == 256，通过

5. specialization 变为：
   ("tensordesc<bf16[32, 32]>", "AIU")

6. "AIU" 进入 cache key，避免和 padded descriptor 共用 binary。

7. cache miss 时：
   parse_attr("AIU")
   → [["tt.ppu.aiu_eligible", 1]]

8. MLIR public kernel 的 input_desc 参数带：
   tt.ppu.aiu_eligible = 1

9. RewriteTensorDescriptorToPointer 找到直接使用该参数的 load：
   BlockArgument + 参数属性
   → DescriptorLoadOp 获得 AIU 标记

10. RewriteLoadPattern：
    DescriptorLoadOp
    → AIULoadOp
    → TTIR 中出现 tt.aiu_load

11. PPU lowering：
    tt.aiu_load
    → AIU async copy
    → LLIR 中出现 cp.async.aiu

12. 若不满足条件或设置 PPU_DISABLE_AIU_PROMOTION：
    specialization key = None
    → 不生成 AIU 参数属性
    → DescriptorLoadOp 没有 AIU 标记
    → 普通 pointer/mask/other + tt.load
```

device descriptor 和 block pointer 不需要复制第 3～8 步的 host specialization 标记流程：它们分别通过 `MakeTensorDescOp.isAIU` 和 `_block_ptr._is_aiu` 把决定直接交给前端 IR，最终同样生成 `tt.aiu_load` 或普通 `tt.load`。

## 11. 相关源码索引

| 功能 | 文件 |
|---|---|
| Host descriptor 对象与 `from_tensor` | `python/triton/tools/tensor_descriptor.py` |
| JIT binder、cache key、signature/attrs 打包 | `python/triton/runtime/jit.py` |
| Native 参数类型与 specialization | `python/src/specialize.cc` |
| 通用 backend 默认 hook 与 `D` 属性 | `python/triton/backends/compiler.py` |
| PPU host AIU eligibility 与 `parse_attr` | `third_party/ppu/backend/compiler.py` |
| Device descriptor 构造与 AIU 判断 | `python/triton/language/semantic.py` |
| constexpr 解包、block pointer、显式 AIU API | `python/triton/language/core.py` |
| Host descriptor 的 public-kernel 参数识别 | `lib/Dialect/Triton/IR/Utility.cpp` |
| Descriptor load/store rewrite | `lib/Dialect/Triton/Transforms/RewriteTensorDescriptorToPointer.cpp` |
| PPU AIU IR lowering | `third_party/ppu/lib/TritonPPUGPUTransforms/AIULowering.cpp` |
| PPU AIU LLVM/inline-asm lowering | `third_party/ppu/lib/TritonPPUGPUToLLVM/LoadStoreOpToLLVM.cpp` |
| Python specialization 测试 | `python/test/unit/runtime/test_specialize.py` |
| Descriptor rewrite lit 测试 | `test/Triton/rewrite-tensor-descriptor-to-pointer.mlir` |
| PPU descriptor AIU 端到端测试 | `python/test/unit/ppu/aiu/test_aiu_descriptor_load.py` |
