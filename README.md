# aisbench_auto_tools_prefix

pr合入联系张睿滢

# 最新更新（2026/8/14）
1、并发获取vllm metrics信息
2、优化prefix cache命中率计算和日志存储
3、优化前缀数据集测试逻辑

# 适用场景

1、模型性能测试

2、prefix cache性能测试

3、指定gsm8k格式数据集的性能测试，如medium2

4、指定gsm8k格式数据集的精度测试

5、利用本工具生成数据集

6、使用原始 OpenAI 消息列表 JSONL 进行 custom_chat 性能测试

# 使用方法

进入带[aisbench](https://github.com/AISBench/benchmark)的环境，下载本工具（mindie/vllm镜像均已打包aisbench） -> 修改本工具的config.py -> 运行python命令

## 一、修改config.py

**注：自动生成数据集时需要准备存储目录。custom_chat 直接读取指定的 JSONL，不使用 DATASET_PATH 和 WORK_PATH。**

```
# 数据集文件夹路径，需可访问
DATASET_PATH = "/home/dataset"

# aisbench 工作路径, 为 git clone aisbench 后得到的 benchmark 目录的绝对路径
# 可通过命令 `pip show ais-bench-benchmark` 查询location
WORK_PATH = "/home/benchmark"

# 服务化配置的模型名称
MODEL_NAME = "ds"
# 模型权重路径, 用于读取 tokenizer
MODEL_PATH = "/home/weights/model_weights"
# 请求目的 IP
HOST_IP = "141.xx.xx.xx"
# 请求目的端口
HOST_PORT = "8004"

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"

# aisbench输出日志保存路径
OUTPUT_DIR = "./outputs/default"

# 各节点信息，格式为 ["{ip}:{port}"]
# 用于查询vllm metrics计算各个dp域的prefix cache命中率，不配置默认为HOST_IP:HOST_PORT
# PD分离场景请填写各个节点的IP和对应dp域的port
# POD_INFO = ["141.xx.xx.11:8000","141.xx.xx.12:8000"]
POD_INFO = []
```

## 二、参数详解

`python3 aisbench_test.py --help`可查看所有参数

| 参数名| type |释义 |
| --- | --- | --- |
| --input_len / --input-len | int | GSM8K 自动生成时默认 3500，指定现成文件时不调整。custom_chat 省略时保留原始消息，指定正整数时固定输入长度 |
| --output_len / --output-len | int | 最大输出 token 数，默认 1500 |
| --ignore_eos / --ignore-eos | bool | true 忽略 EOS，false 遇 EOS 自然结束。单写开关等同于 true，也接受 1 和 0。省略时沿用原命令的行为 |
| --data_num | int | custom_chat 取前 N 条，省略时用全部数据。其他模式默认 8192 |
| --concurrency | int |系统最大并发数 |
| --request_rate | int |请求频率，默认0  |
| --test_type | str |text or stream，测试流式or非流式，默认流式即stream |
| --dataset | str | 测试数据路径。custom_chat 必须传入原始 JSONL |
| --repeat | int | 单条命令的测试次数，默认值1，注：数据采集功能只能采集最后一次测试数据 |
| --enable_think | bool | GSM8K 和 custom_chat 默认发送 enable_thinking=false，添加此参数后发送 enable_thinking=true |
| --test_accuracy | bool | 测试精度，仅支持gsm8k数据集，默认值false |
| --npu_num | int | npu卡数，用于计算单卡吞吐，默认值1 |
| --dataset_type| str | normal（默认）、prefix_cache 或 custom_chat（仅 perf）|
| --prefix_num | int | 前缀个数，默认值1 |
| --repeat_rate| str | 数据集前缀重复率，默认值0.5，支持格式：百分比如 "50%" 或小数如 "0.5" |
| --prefix_test| bool | 是否在全量数据集测试前，先测试一遍前缀，默认值false|
| --seed| int | 随机种子，仅适用生成带前缀数据集，不同seed生成的随机token不重复，默认值1 |
| --dp| int | dp域数量，默认值1 ，保证模型推理时前缀会预热到每个dp域上|
| --length_mean | int|输入长度均值|
| --length_std | int|输入长度标准差|
| --length_min | int|输入长度最小值|
| --length_max | int|输入长度最大值|
| --spec-decode | bool |向AISBench透传`--spec-decode`参数，默认关闭|

### 独立控制输入、输出和思考

GSM8K 和 custom_chat 各支持下表 4 种长度组合。每种默认关闭思考，追加 `--enable_think` 即可开启，共 8 种。表中参数接在 `python3 aisbench_test.py` 后。custom_chat 还需加 `--dataset_type custom_chat --dataset /path/to/chat.jsonl`。

| 输入 / 输出 | GSM8K 输入参数 | custom_chat 输入参数 | 两者通用的输出参数 |
| --- | --- | --- | --- |
| 自然 / 自然 | `--dataset "$PWD/GSM8K.jsonl"` | 省略 `--input_len` | `--output_len 2048 --ignore_eos false` |
| 自然 / 固定 | `--dataset "$PWD/GSM8K.jsonl"` | 省略 `--input_len` | `--output_len 2048 --ignore_eos true` |
| 固定 / 自然 | `--input_len 4096` | `--input_len 4096` | `--output_len 2048 --ignore_eos false` |
| 固定 / 固定 | `--input_len 4096` | `--input_len 4096` | `--output_len 2048 --ignore_eos true` |

GSM8K 的 `--dataset` 使用现成文件，优先于自动生成。固定输入时省略 `--dataset`，脚本调整题目正文长度，服务端套用对话模板后可能增加 token。custom_chat 固定输入按套用模板后的长度计算。

省略 `--ignore_eos` 时，GSM8K（含精度和 prefix_cache）仍忽略 EOS。custom_chat 使用原始输入时保留 EOS，指定 `--input_len` 时忽略 EOS。显式传值优先于这些默认设置。固定输出要求服务端支持忽略 EOS，实际生成长度以服务端返回的 usage 为准。

### custom_chat 对话性能测试

在客户端环境中使用包含 `CustomDataset`、`CorpusQAPromptTemplate` 和 `VLLMCustomAPIChat` 的 AISBench 版本。与 `default_api.py` 一样，`custom_chat_perf.py` 是模板，和 `aisbench_test.py` 放在同一目录，由主脚本自动替换占位符。只需在 `config.py` 配置服务的 `HOST_IP`、`HOST_PORT`、`MODEL_NAME`、`API_KEY`、HF tokenizer 目录 `MODEL_PATH` 和结果目录 `OUTPUT_DIR`。

输入文件使用 UTF-8 编码，每行一个 JSON 对象，不留空行。示例：

```json
{"prompt":[{"role":"system","content":"简洁回答。"},{"role":"user","content":"请打开客厅灯。"}],"answer":"好的。"}
```

- 定长模式需要同目录的 `fixed_chat_template.py`。输入长度包含 system、历史消息、对话模板和生成提示。脚本只在内存中截断或重复最后一条 user 消息，沿用 GSM8K 的 token 处理逻辑。保留的上下文过长或无法精确调整时会报错。
- 请确保 `MODEL_PATH` 的 tokenizer、对话模板和思考设置与服务端一致。
- 两种模式都只读原始 JSONL，不生成新 JSONL 或替换 GSM8K 软链接。临时配置在调用结束后清理，AISBench 自身的运行记录保留在输出目录。
- `--data_num` 对应 `--num-prompts`，请求条数大于数据量时会在发送前报错。生成 GSM8K 用的变长分布参数不影响 custom_chat。
- 默认零预热、流式输出、关闭思考。可通过 `--test_type text` 切换非流式，通过 `--enable_think` 开启思考，通过 `--spec-decode` 采集投机指标。
- 只进行性能测试，不使用 answer 评分，不支持 `--test_accuracy` 或 `--prefix_test`。复用 `aisbench.log`、`aisbench_all.log` 和 `aisbench_result.csv`，未采集到的指标留空。

### ※ 数据集生成逻辑

前缀：随机挑选一条未使用的GSM8K数据，重复/截取到输入长度input_len

后缀：随机挑选一条GSM8K数据（可能重复），重复/截取到固定长度

完整数据集 = 前缀 + 3个随机token（--seed控制） + 后缀

### ※ 前缀数据集结构说明

1、前缀重复率50%：指每条请求的前50%能在kv cache中命中

```
# 数据集示例
abc123
abc456
abc789
...
```

2、前缀个数：指前缀种类

```
# 前缀重复率50%，2个前缀数据集示例
abc123
def456
abc789
def!@#
...
```

3、随机种子seed：seed不同则生成的随机token不同

```
# 前缀重复率50%，前缀个数1，不同seed的数据集示例

# seed=1
${prefix_data1}qwe${suffix_data1}
${prefix_data1}rty${suffix_data2}
...

# seed=2
${prefix_data2}!@#${suffix_data1}
${prefix_data2}%^&${suffix_data2}
...
```

## 三、命令示例

### 3.1 选择输入长度、输出长度和思考模式

在已配置好 `config.py` 的客户端上进入本仓库根目录，按需复制一条命令。以下示例均使用 10 并发、流式请求、零预热，每条命令运行一轮性能测试。

- 自然输出遇到 EOS 即停止，最多生成 2048 token。固定输出请求忽略 EOS，目标为 2048 token。
- 关闭思考时省略 `--enable_think`，开启时添加该开关。服务端和模型模板需要支持对应设置。
- 固定输入示例使用 4096 token。请预留足够的上下文，容纳输入、对话模板和最大输出。

#### custom_chat · 智慧家庭 200 条

以下命令读取同一份原始 JSONL。自然输入保留消息原文，固定输入按套用对话模板后的总长度调整最后一条用户消息。

**自然输入 · 自然输出 · 关闭思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --output_len 2048 --ignore_eos false
```

**自然输入 · 自然输出 · 开启思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --output_len 2048 --ignore_eos false --enable_think
```

**自然输入 · 固定输出 · 关闭思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --output_len 2048 --ignore_eos true
```

**自然输入 · 固定输出 · 开启思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --output_len 2048 --ignore_eos true --enable_think
```

**固定输入 · 自然输出 · 关闭思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos false
```

**固定输入 · 自然输出 · 开启思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos false --enable_think
```

**固定输入 · 固定输出 · 关闭思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos true
```

**固定输入 · 固定输出 · 开启思考**

```bash
python3 aisbench_test.py --dataset_type custom_chat --dataset /home/datasets/zhihuijiating_1_7B_200_vllm.jsonl --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos true --enable_think
```

#### GSM8K · 仓库自带数据

自然输入直接读取仓库中的 `GSM8K.jsonl`，默认跑完整文件（当前 1319 条）。传入现成的 GSM8K 文件时，`--data_num` 不会截取前 200 条。固定输入示例省略 `--dataset`，生成或复用 200 条题目正文目标长度为 4096 token 的样本，服务端套用模板后实际输入可能更长。

**自然输入 · 自然输出 · 关闭思考**

```bash
python3 aisbench_test.py --dataset "$PWD/GSM8K.jsonl" \
  --concurrency 10 --output_len 2048 --ignore_eos false
```

**自然输入 · 自然输出 · 开启思考**

```bash
python3 aisbench_test.py --dataset "$PWD/GSM8K.jsonl" \
  --concurrency 10 --output_len 2048 --ignore_eos false --enable_think
```

**自然输入 · 固定输出 · 关闭思考**

```bash
python3 aisbench_test.py --dataset "$PWD/GSM8K.jsonl" \
  --concurrency 10 --output_len 2048 --ignore_eos true
```

**自然输入 · 固定输出 · 开启思考**

```bash
python3 aisbench_test.py --dataset "$PWD/GSM8K.jsonl" \
  --concurrency 10 --output_len 2048 --ignore_eos true --enable_think
```

**固定输入 · 自然输出 · 关闭思考**

```bash
python3 aisbench_test.py --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos false
```

**固定输入 · 自然输出 · 开启思考**

```bash
python3 aisbench_test.py --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos false --enable_think
```

**固定输入 · 固定输出 · 关闭思考**

```bash
python3 aisbench_test.py --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos true
```

**固定输入 · 固定输出 · 开启思考**

```bash
python3 aisbench_test.py --data_num 200 \
  --concurrency 10 --input_len 4096 --output_len 2048 --ignore_eos true --enable_think
```

### 3.2 前缀缓存、精度与其他示例

**注：测试prefix cache功能需先预热前缀，保证跑完整数据集时存在命中**

1、测试2k/2k不带前缀的gsm8k数据集性能

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10
`

2、测试2k/2k不带前缀的gsm8k数据集性能，开启**思考模式**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --enable_think
`

3、测试2k/2k带前缀的gsm8k数据集性能，前缀个数1，数据集前缀重复率50%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 0.5 --prefix_test --dp 2
`

4、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率73%，不预热前缀直接跑完整数据集

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 73% --seed 200 --prefix_num 3
`

5、测试8k~128k**不定长**，平均32k，带前缀的gsm8k数据集性能，数据集前缀重复率90%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 32768 --output_len 300 --data_num 32 --concurrency 8 --request_rate 0 --dataset_type prefix_cache --repeat_rate 90% --prefix_test --dp 2 --length_mean 32768 --length_std 49152 --length_min 8192 --length_max 131072
`

6、测试指定数据集性能（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/medium2.jsonl" --output_len 20 --concurrency 1024
`

7、测试指定数据集精度（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/precision_dataset.jsonl" --output_len 1024 --concurrency 64 --request_rate 4 --test_accuracy
`

8、开启AISBench投机解码指标统计

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/test.jsonl" --output_len 2048 --concurrency 10 --request_rate 0 --spec-decode
`

该开关会将`--spec-decode`原样传递给`ais_bench`。

## 四、结果获取

1、性能结果获取（暂未支持精度结果获取，需在日志中查看）：
`aisbench_result.csv`

2、当前命令aisbench日志：
`aisbench.log`

3、已运行命令的aisbench日志：
`aisbench_all.log` 或者 `outputs/default/时间戳/aisbench.log`

4、命中率获取：
见打屏日志

# FAQ（常见问题）

## 1、出现ERROR日志：生成数据集失败，请清空picked ids

解决方案：删除picked_ids.txt文件

## 2、加载tokenizer报错

解决方案：检查当前transformers版本是否适配模型，如GLM5需更新mindie/vllm镜像内transformers版本

## 3、ais_bench: error: unrecognized arguments: --num-warmups

解决方案：修改aisbench_test.py，搜索并删除 `--num-warmups 0`

※ `--num-warmups`参数为aisbench最新版本功能，使用时需配置为0，详情参考[aisbench github](https://github.com/AISBench/benchmark)官网，文档路径：docs/source_zh_cn/base_tutorials/all_params/cli_args.md

## 4、常用shell固定并发测试脚本

```
bs=(1 8 16 24 32 40 48 56)
for i in ${bs[@]}
do
        python3 aisbench_test.py --input_len 8192 --output_len 1 --data_num $(($i * 4)) --concurrency $i --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.5  --seed $i --prefix_num 1 --prefix_test
done
```

## 5、打屏不显示prefix cache命中率信息

只有开启--prefix_test才会打印命中率信息，其余情况可参考【2）b.发送curl命令】在测试前后分别发送curl命令获取metrics信息，自行计算命中率，计算公式如下：

hit rate = (第二次查询prefix_cache_hits - 第一次查询prefix_cache_hits) / (第二次查询prefix_cache_queries - 第一次查询prefix_cache_queries)

------------解决方案分界线------------

1）检查config.py里的POD_INFO是否配置正确。

PD混部：配置主节点的IP和PORT。

PD分离：单开prefix cache时，配置P节点的IP和对应DP域的PORT；开启池化时，配置每个节点的IP和对应DP域的PORT

2）按照以下步骤手动验证是否能正确获取vllm metrics信息

a. 关闭proxy代理
```
unset http_proxy
unset https_proxy
```
b. 发送curl命令
```
curl -s http://{ip_address}:{port}/metrics | grep prefix
```
正常情况返回vllm:prefix_cache_queries和vllm:prefix_cache_hits信息
