# ai-rs：从零训练一个字符级小语言模型

用 Rust 和 [burn](https://burn.dev) 写的小型 GPT。在一个文本文件上从零训练，然后按这份文本的风格续写，也可以导出给 llama.cpp 使用。

默认使用 TinyShakespeare（莎士比亚剧本片段，约 1.1 MB）。模型约 128 万参数，只会**续写**，不能对话。生成的内容有剧本格式和像样的单词，但句子意思不通。

## 目录

1. [能不能在别的电脑上训练](#1-能不能在别的电脑上训练)
2. [安装环境](#2-安装环境)
3. [准备训练数据](#3-准备训练数据)
4. [编译和自检](#4-编译和自检)
5. [训练](#5-训练)
6. [生成文本](#6-生成文本)
7. [用 llama.cpp 运行](#7-用-llamacpp-运行)
8. [修改模型和训练参数](#8-修改模型和训练参数)
9. [常见问题](#9-常见问题)
10. [C# 代码续写模型](#10-c-代码续写模型)
11. [项目结构和测试](#11-项目结构和测试)

## 1. 能不能在别的电脑上训练

可以尝试，代码没有绑定某一款硬件。程序通过 [wgpu](https://wgpu.rs) 使用显卡，不需要 CUDA。但是**目前只在下面这一套配置上实际跑过**：

| 项目          | 实测配置                                 |
| ------------- | ---------------------------------------- |
| 系统          | Windows，x86_64                          |
| 处理器 / 内存 |                                          |
| 显卡          |                                          |
| Rust          | 1.99.1，`x86_64-pc-windows-gnu` 工具链 |
| 训练耗时      | 5000 步，2085 秒（约 35 分钟）           |
| 验证损失      | 1.5600                                   |

其他环境的情况：

| 环境                                   | 预期（**均未实测**）           |
| -------------------------------------- | ------------------------------------ |
| Windows + 支持 Vulkan 或 DX12 的显卡 | 应当可以                             |
| Windows 上用 MSVC 工具链               | 应当可以                             |
| Linux + 支持 Vulkan 的显卡             | 应当可以，需要装好显卡驱动           |
| macOS                                  | 应当可以，走 Metal                   |
| 没有可用显卡的机器、虚拟机、远程服务器 | 可能启动就报错，或者用软件模拟而极慢 |

训练时间取决于显卡，换机器后需要重新估计（方法见[第 5 节](#5-训练)）。

**换机器后一定要先跑自检**（[第 4 节](#4-编译和自检)）。本项目开发时遇到过显卡**算错结果但不报任何错误**的情况：程序照常运行，训练出来的模型却是坏的。

## 2. 安装环境

1. 安装 Rust：[https://rustup.rs](https://rustup.rs)。版本需要 **1.95 或更高**（burn 0.22 的要求）。已经装过的话用 `rustup update` 升级。
2. Windows 上 rustup 默认使用 MSVC 工具链，需要按安装程序提示装好 Visual Studio 的 C++ 生成工具。
3. 更新显卡驱动。
4. 磁盘空间多留一些。编译产物在 `target/` 目录，开发机上反复编译后达到 25 GB；只编译一次会少很多，具体数值没有测过。

换机器时只需要复制 `Cargo.toml`、`Cargo.lock`、`src/`、`tests/`；要用 C# 代码模型的评测，还要复制 `tools/` 和 `eval/`。`target/` 不用复制。

以下命令都要在项目根目录下执行。

## 3. 准备训练数据

数据文件不随代码提交，需要下载到 `data/input.txt`。

PowerShell：

```powershell
mkdir data
curl.exe -L -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Linux / macOS / Git Bash：

```bash
mkdir -p data
curl -L -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

下载后文件应为 1,115,394 字节。

程序把文件前 90% 用于训练，后 10% 用于计算验证损失。

### 用自己的文本

任何 UTF-8 文本文件都可以：

```bash
cargo run --release -- train --data 你的文件.txt
```

- 文件里出现过的每个字符是一个词，模型只能写出这些字符。
- 切分后的两份都要至少 129 个字符，也就是全文至少约 1300 个字符。实际要有像样的效果，需要远多于此。
- 中文可以训练和生成，但字符种类多、默认模型太小，效果没有测过；中文模型**不能导出 GGUF**。

## 4. 编译和自检

```bash
cargo test --release
```

第一次编译要下载依赖，耗时较长。这条命令不需要训练数据。

全部通过（会有 6 个测试显示 `ignored`，它们需要语料、训练好的模型或 llama.cpp，这是正常的）说明这台机器可以训练。其中 `gpu_matches_cpu` 把显卡的计算结果和 CPU 逐个对比，**它失败时不要训练**，处理办法见[常见问题](#9-常见问题)。

这个测试只覆盖几种输入形状，通过不代表所有计算都一定正确。训练时如果损失异常（见下一节），同样要怀疑显卡。

## 5. 训练

### 先试跑，估计时间

```bash
cargo run --release -- train --steps 300 --out target/trial
```

记下最后显示的用时。完整训练是 5000 步，大约是它的 16.7 倍。`--out target/trial` 是为了不覆盖正式结果。开发机上大约 0.4 秒一步。

### 完整训练

```bash
cargo run --release -- train
```

等价于：

```bash
cargo run --release -- train --data data/input.txt --out out --steps 5000
```

| 参数        | 默认值             | 含义                                     |
| ----------- | ------------------ | ---------------------------------------- |
| `--data`  | `data/input.txt` | 训练文本                                 |
| `--out`   | `out`            | 结果保存目录，其中旧的 `model.bpk` 和 `meta.json` 会被覆盖 |
| `--steps` | `5000`           | 训练步数，必须大于 0                     |

### 看懂输出

每 250 步打印一行：

```text
step 0/5000: train loss 4.2...
step 250/5000: train loss ...
...
训练完成：验证损失 1.5600，用时 2085 秒，已保存到 out
```

- 损失越低越好。使用 TinyShakespeare 时，第 0 步应在 4.2～4.4（相当于在 65 个字符里瞎猜），并随训练下降；试跑 300 步后约 2.3。
- 默认配置下，开发机最终验证损失是 1.56。明显高于 1.70 说明有问题。
- 损失长时间停在 4 左右不下降，通常意味着显卡在算错。

结果保存在：

- `out/model.bpk`：模型权重
- `out/meta.json`：模型结构和词表

两个文件要放在一起。把整个 `out/` 目录复制到另一台机器，就能直接生成文本，不用重新训练。

`--out` 目录里的其他文件不会被删除。例如之前导出的 `out/model.gguf` 在重新训练后仍然留在原处，但已和新权重不对应；需要重新运行 `export` 更新它（见[第 7 节](#7-用-llamacpp-运行)）。

训练默认**只在全部步数结束时保存权重**。要能中断后继续，加上断点目录：

```bash
cargo run --release -- train --checkpoint out/checkpoint --save-every 250
```

用同样的命令再运行一次，会从最近的断点继续。改了步数、批大小等设置后旧断点会被拒绝。训练期间不要让电脑休眠。

## 6. 生成文本

```bash
cargo run --release -- generate
cargo run --release -- generate --prompt "ROMEO:" --length 1000 --temperature 0.8 --seed 7
```

| 参数              | 默认值     | 含义                                   |
| ----------------- | ---------- | -------------------------------------- |
| `--out`         | `out`    | 训练结果目录                           |
| `--prompt`      | `ROMEO:` | 开头文字，只能用训练文本里出现过的字符 |
| `--length`      | `200`    | 在开头之后生成多少个字符               |
| `--temperature` | `0.8`    | 越小越保守，越大越随机，必须大于 0     |
| `--seed`        | `42`     | 同样的种子和参数得到同样的结果         |

模型一次只能看到最近的 128 个字符。`generate` 会自动丢掉更早的内容，所以 `--length` 可以超过 128。

## 7. 用 llama.cpp 运行

先导出 GGUF 文件：

```bash
cargo run --release -- export
cargo run --release -- export --out out --gguf out/model.gguf   # 与上一条等价
```

再用 [llama.cpp](https://github.com/ggml-org/llama.cpp)（实测版本 b12977）运行，以下用 `llama-completion`、`llama-server` 代表它们的实际路径：

```bash
llama-completion -m out/model.gguf -p "ROMEO:" -n 122 --temp 0.8 -no-cnv
llama-server -m out/model.gguf --port 8080
```

**限制：开头加生成的字符数不能超过 128。** llama.cpp 不会替这个模型删掉旧内容，`--context-shift` 实测也不起作用：

- `llama-completion` 超过后直接崩溃（`GGML_ASSERT ... failed`）。
- `llama-server` 生成到上限会停止，返回 `"truncated":true`。
- 发给 `llama-server` 的内容本身超过 128，会报 `exceeds the available context size`。要继续写，调用方需要只保留最后几十个字符再发。
- 网页聊天界面每轮都带上全部历史和对话模板，很快就超限。这个模型也没学过对话。

只支持纯 ASCII 词表。llama.cpp 的 GELU 是近似算法，数值与本项目有微小差别。

## 8. 修改模型和训练参数

命令行只开放了步数和断点设置。其他参数要改源码，改完重新训练。

模型大小在 `src/model.rs` 的 `GptConfig::small`：

| 字段           | 默认值 | 含义                               |
| -------------- | ------ | ---------------------------------- |
| `block_size` | 128    | 一次最多看多少个字符               |
| `n_layer`    | 4      | 层数                               |
| `n_head`     | 4      | 注意力头数                         |
| `d_model`    | 160    | 向量维度，必须能被 `n_head` 整除 |

训练参数在 `src/train.rs` 的 `TrainConfig::default`：

| 字段              | 默认值 | 含义                             |
| ----------------- | ------ | -------------------------------- |
| `batch_size`    | 64     | 每步用多少段文本；显存不够时调小 |
| `learning_rate` | 0.001  | 学习率峰值                       |
| `warmup_steps`  | 100    | 学习率从小升到峰值用的步数       |
| `log_every`     | 250    | 多少步打印一次                   |
| `seed`          | 1337   | 随机种子                         |
| `accumulation_steps` | 1 | 累积几批梯度再更新一次 |
| `weight_decay` | 0.1 | 权重衰减，只作用于矩阵参数 |
| `beta_2` | 0.95 | AdamW 二阶动量系数 |
| `max_gradient_norm` | 1.0 | 全局梯度范数上限 |

上面第 5 节记录的 1.5600 是调整优化器设置之前测的；按现在的默认设置重测为验证损失 1.5411，用时 3186 秒（测量时本机还在做别的事，速度偏慢）。

把 `block_size`、层数或维度调大，训练会变慢、占用显存更多。上面列出的耗时和损失只对默认值有效，其他组合没有测过。

## 9. 常见问题

**编译报 `requires rustc 1.95`**
运行 `rustup update`。

**启动时报错，提示找不到显卡（adapter）**
机器上没有可用的 Vulkan / DX12 / Metal 设备。更新显卡驱动。

**有多块显卡，想指定用哪一块**
设置环境变量 `CUBECL_WGPU_DEFAULT_DEVICE`，例如 `DiscreteGpu(0)`（第一块独显）或 `IntegratedGpu(0)`（第一块核显）。换了显卡后要重跑自检。

**`gpu_matches_cpu` 失败，或者损失不下降**
显卡算错了。开发机上遇到过的原因和处理：

- `Cargo.toml` 里 burn 必须保持 `default-features = false`。打开默认特性会启用 autotune，它曾挑到算错结果的计算方式。
- 在开发机上，改走 DX12 也会算错。
- 更新或回退显卡驱动，或换一块显卡，然后重跑自检。

这些结论只来自一台开发机，根本原因没有查明。

**运行时报 `to implement dyn MaybeVectorizedType`**
`Cargo.toml` 里的 `codegen-units = 1` 被删掉了，加回去。

**报 `读不了语料 data/input.txt`**
没有下载数据，或不在项目根目录下运行。

**报 `字符 'x' 不在词表里`**
`--prompt` 用了训练文本里没有的字符。

## 10. C# 代码续写模型

另一套模型和命令，约 995 万参数，用 C# 仓库训练，只做代码续写。设计和验收标准见 [docs/0001-csharp代码模型.md](docs/0001-csharp代码模型.md)。

### 准备语料

把仓库克隆到同一个目录下（`data/` 不会提交）。注意各仓库的许可证：

```bash
git clone --depth 1 https://github.com/dotnet/runtime data/repos/runtime
git clone --depth 1 https://github.com/dotnet/aspnetcore data/repos/aspnetcore
git clone --depth 1 https://github.com/dotnet/efcore data/repos/efcore
git clone --depth 1 https://github.com/dotnet/roslyn data/repos/roslyn

cargo run --release -- prepare-code --repositories data/repos --validation efcore
```

`--validation` 指定整个留作验证的仓库。输出在 `data/code/`。

### 训练、评测、使用

```bash
cargo run --release -- train-code                 # 默认 1 亿词元，中断后重新运行即可继续
cargo run --release -- eval-code                  # 验证损失、bigram 基线、语法通过率（需要 .NET 10 SDK）
cargo run --release -- generate-code --prompt "public static int Sum(int[] values)"
cargo run --release -- export-code                # 写出 out-code/model.gguf
llama-completion -m out-code/model.gguf -p "public class " -n 200 -no-cnv
```

模型上下文为 512 个词元。

### 验收测试

```bash
# 与 llama.cpp 对比分词和续写
LLAMA_CPP_DIR=/path/to/llama.cpp/bin cargo test --release --test export_llama -- --ignored

# 速度、验证损失、语法通过率（需要 data/code 和训练好的 out-code/）
cargo test --release --test quality -- --ignored --test-threads=1 --nocapture
```

## 11. 项目结构和测试

```text
src/
  main.rs        命令行：train / generate / export，以及 *-code 子命令
  lib.rs         模块入口和显卡选择
  tokenizer.rs   字符级分词
  data.rs        训练/验证切分和取批
  model.rs       GPT 模型
  train.rs       训练循环
  generate.rs    生成文本
  checkpoint.rs  保存和加载
  export.rs      转成 llama.cpp 的张量布局
  gguf.rs        写 GGUF 文件
  rng.rs         可复现的随机数
  error.rs       错误类型
  optimizer.rs   梯度裁剪和 AdamW 分组
  resume.rs      断点续训
  bpe.rs         代码模型的分词
  corpus.rs      C# 语料预处理
  code_model.rs  代码模型
  code_checkpoint.rs / code_export.rs / code_commands.rs  代码模型的存取、导出、命令
  completion.rs  代码续写
  method_eval.rs 语法通过率评测
  baseline.rs    bigram 基线
tools/SyntaxCheck/  用 Roslyn 检查语法
tests/
  acceptance.rs  功能测试
  backend.rs     显卡与 CPU 结果对比
  gguf.rs        GGUF 导出测试
  training.rs / corpus.rs / code_backend.rs / export_llama.rs / quality.rs  代码模型的验收测试
```

字符模型有两个默认跳过的测试（代码模型的见第 10 节）：

```bash
# 完整训练一次并检查验证损失和耗时（需要 data/input.txt，会覆盖 out/）
cargo test --release --test acceptance ac7_train_quality -- --ignored --nocapture

# 与 llama.cpp 的生成结果逐字对比（需要训练好的 out/）
LLAMA_CPP_DIR=/path/to/llama.cpp/bin cargo test --release --test gguf -- --ignored
```

第二条是 bash 写法。PowerShell 里先执行 `$env:LLAMA_CPP_DIR="D:\llama"`，再运行 `cargo test ...`。
