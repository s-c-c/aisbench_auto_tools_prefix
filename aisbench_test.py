import os, errno
import sys
import argparse
import json
import re
import logging
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import *
from generate_dataset import *
from save_file import get_data, save_csv, save_log
from cal_prefix_hit_rate import *
from path_preservation import preserve_file_entry
logging.getLogger().setLevel(logging.INFO)
spec_decode = False


def _parse_bool(value):
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    raise argparse.ArgumentTypeError("expected true, false, 1 or 0")


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_len", "--input-len", type=int,
                        help="input tokens (custom_chat: omit to preserve original messages)")
    parser.add_argument("--output_len", "--output-len", type=str, default="1500", help="maximum output tokens")
    parser.add_argument("--ignore_eos", "--ignore-eos", nargs="?", const=True, type=_parse_bool,
                        metavar="true|false", help="ignore EOS for fixed output, or false to stop at EOS. "
                        "Default: true for GSM8K and fixed input custom_chat, false for raw custom_chat")
    parser.add_argument("--data_num", type=int, help="sample count (default: all for custom_chat, otherwise 8192)")
    parser.add_argument("--concurrency", type=str, default="2048", help="max concurrency")
    parser.add_argument("--request_rate", type=str, default="0", help="request rate")
    parser.add_argument("--test_type", type=str, default="stream", help="text or stream")
    parser.add_argument("--dataset", type=str, default="none", help="dataset path")
    parser.add_argument("--repeat", type=int, default=1, help="number of test repeat times")
    parser.add_argument("--enable_think", action='store_true', default=False, help="enable thinking (including custom_chat)")
    parser.add_argument("--test_accuracy", action='store_true', default=False, help="test accuracy")
    parser.add_argument("--npu_num", type=int, default=1, help="npu numbers")
    parser.add_argument("--dataset_type", default="normal", help="normal, prefix_cache or custom_chat")
    parser.add_argument("--prefix_num", type=int, default=1, help="prefix numbers")
    parser.add_argument("--repeat_rate", type=str, default="0", help="dataset repeat rate")
    parser.add_argument("--prefix_test", action='store_true', default=False, help="test prefix dataset firstly")
    parser.add_argument("--seed", type=int, default=1, help="dataset random seed")
    parser.add_argument("--dp", type=int, default=1, help="dp size")
    parser.add_argument("--length_mean", type=int, default=None, help="gaussian mean for variable length")
    parser.add_argument("--length_std", type=float, default=None, help="gaussian std for variable length")
    parser.add_argument("--length_min", type=int, default=None, help="min length for uniform range or gaussian clip")
    parser.add_argument("--length_max", type=int, default=None, help="max length for uniform range or gaussian clip")
    parser.add_argument("--spec-decode", action='store_true', default=False, help="enable AISBench spec decode metrics")
    args = parser.parse_args()
    if args.ignore_eos is None:
        # Preserve the output policy of commands written before this switch.
        args.ignore_eos = args.dataset_type != "custom_chat" or args.input_len is not None
    if args.dataset_type != "custom_chat":
        if args.input_len is None:
            args.input_len = 3500
        if args.data_num is None:
            args.data_num = 8192
        return args

    if args.input_len is not None and args.input_len < 1:
        parser.error("--input_len must be positive")
    if args.test_accuracy or args.prefix_test:
        parser.error("custom_chat supports perf only, without --prefix_test or --test_accuracy")
    if args.test_type not in ("stream", "text"):
        parser.error("--test_type must be stream or text")
    if args.repeat < 1 or args.npu_num < 1:
        parser.error("--repeat and --npu_num must be positive")
    try:
        args.concurrency = int(args.concurrency)
        args.output_len = int(args.output_len)
        args.request_rate = float(args.request_rate)
    except ValueError:
        parser.error("custom_chat requires integer --concurrency/--output_len and numeric --request_rate")
    if min(args.concurrency, args.output_len) < 1 or not 0 <= args.request_rate <= 64000:
        parser.error("invalid concurrency, output length or request rate")
    if args.data_num is not None and args.data_num < 1:
        parser.error("--data_num must be positive")
    path = Path(args.dataset).expanduser()
    if not path.is_file() or path.suffix != ".jsonl":
        parser.error("custom_chat requires --dataset pointing to an existing .jsonl file")
    # CustomDataset can otherwise silently select fewer prompts than requested.
    count = 0
    with path.open(encoding="utf-8-sig") as source:
        for count, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                parser.error(f"{path}:{count}: {exc}")
            if not isinstance(row, dict) or not row.get("prompt"):
                parser.error(f"{path}:{count}: missing or empty prompt")
            if count == args.data_num:
                break
    if not count or (args.data_num is not None and count < args.data_num):
        parser.error(f"{path}: found {count} rows, expected at least {args.data_num or 1}")
    args.dataset = str(path.resolve())
    return args


def run_custom_chat(args):
    model = dict(
        path=MODEL_PATH, model=MODEL_NAME, host_ip=HOST_IP, host_port=int(HOST_PORT),
        api_key=API_KEY, stream=args.test_type == "stream", batch_size=args.concurrency,
        max_out_len=args.output_len, request_rate=args.request_rate, retry=2,
        generation_kwargs=dict(
            temperature=0.0, top_p=1.0, seed=0, ignore_eos=args.ignore_eos,
            chat_template_kwargs=dict(enable_thinking=args.enable_think),
        ),
    )
    template = Path(__file__).resolve().with_name("custom_chat_perf.py")
    # Replace tokens in one pass so values containing quotes, backslashes
    # or another placeholder are preserved as Python literals.
    prompt = "dict(type=CorpusQAPromptTemplate)"
    if args.input_len is not None:
        prompt = repr(dict(type="fixed_chat_template.FixedLengthChatTemplate",
                           tokenizer_path=MODEL_PATH, input_len=args.input_len,
                           enable_thinking=args.enable_think))
    values = {'"dataset_path_for_replace"': repr(args.dataset), "model_config_for_replace": repr(model),
              "prompt_template_for_replace": prompt}
    rendered = re.sub(
        "|".join(map(re.escape, values)),
        lambda match: values[match[0]],
        template.read_text(encoding="utf-8"),
    )
    with TemporaryDirectory(prefix="aisbench_chat_") as directory:
        config_path = Path(directory) / template.name
        config_path.write_text(rendered, encoding="utf-8")
        run_chat_command(args, config_path)
    save_result(args.request_rate, args.npu_num, blank_missing=True)


def run_chat_command(args, config_path):
    command = [
        "ais_bench", str(config_path),
        "-m", "perf", "--work-dir", OUTPUT_DIR, "--debug", "--num-warmups", "0",
    ]
    if args.data_num is not None:
        command.extend(["--num-prompts", str(args.data_num)])
    if args.spec_decode:
        command.append("--spec-decode")

    env = os.environ.copy()
    if args.input_len is not None:
        # AISBench may load the template in a worker with a different cwd.
        root = str(Path(__file__).resolve().parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    logging.info("custom_chat dataset=%s, prompts=%s, concurrency=%s, input_len=%s, max_out_len=%s, ignore_eos=%s",
                 args.dataset, args.data_num or "all", args.concurrency,
                 args.input_len or "original", args.output_len, args.ignore_eos)
    for index in range(args.repeat):
        logging.info("custom_chat round %d/%d", index + 1, args.repeat)
        # Keep raw metric lines for save_result and propagate the actual AISBench exit code.
        with open("aisbench.log", "a", buffering=1) as log, open("aisbench_all.log", "a", buffering=1) as history:
            with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as process:
                for line in process.stdout:
                    sys.stdout.write(line)
                    log.write(line)
                    history.write(line)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)


def symlink_force(target, link_name):
    logging.info(f"make symlink: {link_name} ==> {target}")
    try:
        os.symlink(target, link_name)
    except OSError as e:
        if e.errno == errno.EEXIST:
            os.remove(link_name)
            os.symlink(target, link_name)
        else:
            raise e

def create_gsm8k_dataset(dataset_type, input_len, data_num, model_path, dataset_path, prefix_num, repeat_rate, seed,
                         length_mean=None, length_std=None, length_min=None, length_max=None):
    if not os.path.exists(dataset_path):
        logging.warning(f"dataset work path {dataset_path} not exist. creating it automatically.")
        os.makedirs(dataset_path, exist_ok=True)
        logging.info(f"dataset work path {dataset_path} created.")

    base_name = os.path.basename(os.path.normpath(model_path))
    if dataset_type == "prefix_cache":
        prefix_jsonl_path, dataset_jsonl_path = create_multi_prefix_dataset(model_path,input_len,data_num,dataset_path,1,dp,repeat_rate,seed,prefix_num,
                                                                             length_mean, length_std, length_min, length_max)
        logging.info("[完成] 数据集已生成：")
        logging.info(f"  - 公共前缀：{prefix_jsonl_path}  (行数={dp*prefix_num})")
        logging.info(f"  - 数据集：  {dataset_jsonl_path} (行数={data_num})")
        logging.info("[信息] 配置：")
        logging.info(f"  tokens(单条长度)={input_len}, prefix_ratio(前缀重复率)={repeat_rate}")
        if length_mean is not None and length_std is not None:
            logging.info(f"  length_dist=gaussian(mean={length_mean}, std={length_std}, min={length_min}, max={length_max})")
        elif length_min is not None and length_max is not None:
            logging.info(f"  length_dist=uniform_int([{length_min}, {length_max}])")
        else:
            logging.info("  length_dist=fixed")
    else:
        dataset_name = "GSM8K-in" + str(input_len) + "-num" + str(data_num) + "-" + base_name + ".jsonl"
        logging.info(f"dataset_name: {dataset_name}")
        dataset_jsonl_path = os.path.join(dataset_path, dataset_name)
        prefix_jsonl_path = ""
        # 判断数据集是否存在
        if not os.path.exists(dataset_jsonl_path):
            logging.warning(f"Dataset {dataset_name} is not exist. Start create dataset")
            # create_data(input_len, data_num, model_path, dataset_path)
            prefix_jsonl_path, dataset_jsonl_path = create_multi_prefix_dataset(model_path,input_len,data_num,dataset_path,0,dp,0,seed,prefix_num,
                                                                                 length_mean, length_std, length_min, length_max)
            logging.info(f"Dataset {dataset_name} created.")
        else:
            logging.info(f"Dataset {dataset_name} exist.")
    return prefix_jsonl_path, dataset_jsonl_path

def generate_aisbench_command(DEFAULT_PERFORMANCE_TEST):
    spec_decode_arg = " --spec-decode" if spec_decode else ""
    if test_accuracy:
        ais_bench_cmd = f"ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf --work-dir {OUTPUT_DIR} --dump-eval-details{spec_decode_arg}"
    else:
        ais_bench_cmd = f"ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf --mode perf --summarizer {DEFAULT_PERFORMANCE_TEST} --work-dir {OUTPUT_DIR} --debug --num-warmups 0{spec_decode_arg} 2>&1 | tee -a aisbench.log | tee -a aisbench_all.log"
    return ais_bench_cmd

def generate_test_dataset(src_file, dst_dir):
    dst_file = os.path.join(dst_dir, "test.jsonl")
    logging.info(f"src_file: {src_file}")
    logging.info(f"dst_file: {dst_file}")
    # 使用软连接
    symlink_force(src_file, dst_file)
    return

def save_result(request_rate, npu_num, *, blank_missing=False):
    aisbench_log_dir = "aisbench.log"
    filename = "aisbench_result.csv"
    ans, log_dir = get_data(aisbench_log_dir, request_rate, npu_num, blank_missing=blank_missing)
    save_log(aisbench_log_dir, log_dir)
    save_csv(ans, filename)

def modify_aisbench_api(concurrency, output_len, request_rate_param=None, *, ignore_eos=True):
    if request_rate_param is None:
        request_rate_param = request_rate
    file_default = open("default_api.py", 'r+')
    file_temp = open("temp_api.py", 'w+')
    logging.info("Api config file:")
    for ss in file_default.readlines():
        tt = re.sub("model_path_for_replace", MODEL_PATH, ss)
        tt = re.sub("model_name_for_replace", MODEL_NAME, tt)
        tt = re.sub("api_key_for_replace", API_KEY, tt)
        tt = re.sub("rr_for_replace", request_rate_param, tt)
        tt = re.sub("test_type_for_replace", api_test_type, tt)
        tt = re.sub("test_abbr_for_replace", api_test_abbr, tt)
        tt = re.sub("ip_for_replace", HOST_IP, tt)
        tt = re.sub("port_for_replace", HOST_PORT, tt)
        tt = re.sub("outputlen_for_replace", output_len, tt)
        tt = re.sub("concurrency_for_replace", concurrency, tt)
        tt = tt.replace("enable_thinking_for_replace", str(enable_think))
        tt = tt.replace("ignore_eos_for_replace", str(ignore_eos))
        print(tt, end='')
        file_temp.write(tt)
    file_default.close()
    file_temp.close()
    symlink_force(
        os.path.join(os.getcwd(), "temp_api.py"),
        os.path.join(WORK_PATH, "ais_bench/benchmark/configs/models/vllm_api/vllm_api_chat_temp.py")
    )

def _fetch_pod_metrics(pod):
    if pod.startswith('['):
        # IPv6 格式: [ip]:port
        ip = pod.split(']:')[0][1:]
        port = pod.split(']:')[1]
    elif pod.count(':') > 1:
        # IPv6 格式无方括号: ip:port
        ip, port = pod.rsplit(':', 1)
    else:
        # IPv4 格式: ip:port
        ip, port = pod.split(":")
    query_token, query_external = get_prefix_queries_total(ip, port)
    hit_token, hit_external = get_prefix_hits_total(ip, port)
    return pod, query_token, query_external, hit_token, hit_external

def get_pod_metrics_info(pod_info):
    query_tokens, query_tokens_external, hit_tokens, hit_tokens_external = {}, {}, {}, {}
    with ThreadPoolExecutor(max_workers=len(pod_info)) as executor:
        futures = [executor.submit(_fetch_pod_metrics, pod) for pod in pod_info]
        for future in as_completed(futures):
            pod, q_n, q_e, h_n, h_e = future.result()
            query_tokens[pod] = q_n
            query_tokens_external[pod] = q_e
            hit_tokens[pod] = h_n
            hit_tokens_external[pod] = h_e
    return query_tokens, query_tokens_external, hit_tokens, hit_tokens_external

def cal_prefix_hit_info(query_tokens, query_tokens_external, hit_tokens, hit_tokens_external, query_tokens_new,
                        query_tokens_external_new, hit_tokens_new, hit_tokens_external_new):
    if not query_tokens:
        logging.warning("No prefix cache metrics found.")
        return

    # 输出格式
    line_width = 118
    scope_width, hbm_rate_width, hbm_detail_width, external_rate_width = 35, 19, 21, 21
    headers = ["scope", "hbm_hit_rate", "hbm(hit/query)", "external_hit_rate", "external(hit/query)"]
    header = (f"{headers[0]:<{scope_width}}{headers[1]:<{hbm_rate_width}}"
              f"{headers[2]:<{hbm_detail_width}}{headers[3]:<{external_rate_width}}{headers[4]}")

    def format_rate(hits, queries):
        return "0.00%" if queries == 0 else format(hits / queries, ".2%")

    def build_row(scope, hbm_hits, hbm_queries, external_hits, external_queries):
        return (f"{scope:<{scope_width}}{format_rate(hbm_hits, hbm_queries):<{hbm_rate_width}}"
                f"{f'{hbm_hits}/{hbm_queries}':<{hbm_detail_width}}"
                f"{format_rate(external_hits, external_queries):<{external_rate_width}}"
                f"{external_hits}/{external_queries}")

    total_hbm_queries = total_hbm_hits = total_external_queries = total_external_hits = 0
    pod_sections, skipped_pods = [], []

    for pod, engines in sorted(query_tokens.items()):
        # 八类指标必须全部存在，且 engine_id 完全一致；
        # 否则无法可靠计算"测试后累计值 - 测试前累计值"，跳过该 POD
        metrics = [query_tokens.get(pod), query_tokens_external.get(pod), hit_tokens.get(pod),
                   hit_tokens_external.get(pod), query_tokens_new.get(pod), query_tokens_external_new.get(pod),
                   hit_tokens_new.get(pod), hit_tokens_external_new.get(pod)]

        if not all(metrics):
            skipped_pods.append(pod)
            continue

        engine_ids = set(engines)
        if any(set(metric) != engine_ids for metric in metrics[1:]):
            skipped_pods.append(pod)
            continue

        # 按 engine_id 升序遍历，为每个 engine 单独生成一行
        engine_rows = []
        for engine_id in sorted(engine_ids):
            engine_scope = f"{pod}/engine{engine_id}"
            engine_hbm_queries = query_tokens_new[pod][engine_id] - query_tokens[pod][engine_id]
            engine_hbm_hits = hit_tokens_new[pod][engine_id] - hit_tokens[pod][engine_id]
            engine_external_queries = query_tokens_external_new[pod][engine_id] \
                - query_tokens_external[pod][engine_id]
            engine_external_hits = hit_tokens_external_new[pod][engine_id] \
                - hit_tokens_external[pod][engine_id]
            engine_rows.append(build_row(engine_scope, engine_hbm_hits, engine_hbm_queries,
                                         engine_external_hits, engine_external_queries))

        # 合并当前 POD 下所有 engine_id 的指标增量，用于 ALL_PODS 汇总
        pod_hbm_queries = sum(query_tokens_new[pod][engine_id] - query_tokens[pod][engine_id]
                              for engine_id in engine_ids)
        pod_hbm_hits = sum(hit_tokens_new[pod][engine_id] - hit_tokens[pod][engine_id]
                           for engine_id in engine_ids)
        pod_external_queries = sum(query_tokens_external_new[pod][engine_id]
                                   - query_tokens_external[pod][engine_id] for engine_id in engine_ids)
        pod_external_hits = sum(hit_tokens_external_new[pod][engine_id]
                                - hit_tokens_external[pod][engine_id] for engine_id in engine_ids)

        # 每个 POD 按 engine 升序输出，POD 之间用分隔线隔开
        pod_sections.append(engine_rows)
        total_hbm_queries += pod_hbm_queries
        total_hbm_hits += pod_hbm_hits
        total_external_queries += pod_external_queries
        total_external_hits += pod_external_hits

    if not pod_sections:
        logging.warning(f"No valid prefix cache metrics found. Skipped PODs: {', '.join(skipped_pods)}")
        return

    all_pods_row = build_row("ALL_PODS", total_hbm_hits, total_hbm_queries,
                             total_external_hits, total_external_queries)
    skipped_pods_line = f"Skipped PODs: {', '.join(skipped_pods)}" if skipped_pods else None

    # 控制台只输出所有有效 POD 的汇总
    console_lines = ["=" * line_width, "Prefix cache hit summary", "=" * line_width, header,
                     "-" * line_width, all_pods_row, "=" * line_width]

    # 日志输出每个 POD 下所有 engine 的详细信息，POD 之间用分隔线隔开
    log_lines = ["=" * line_width, "Prefix cache hit detail", "=" * line_width, header,
                 "-" * line_width]
    for idx, section in enumerate(pod_sections):
        if idx > 0:
            log_lines.append("-" * line_width)
        log_lines.extend(section)
    log_lines.extend(["-" * line_width, all_pods_row, "=" * line_width])

    if skipped_pods_line:
        console_lines.append(skipped_pods_line)
        log_lines.append(skipped_pods_line)

    print("\n".join(console_lines))

    try:
        with open("aisbench.log", "a", encoding="utf-8") as log_file:
            log_file.write("\n" + "\n".join(log_lines) + "\n")
        with open("aisbench_all.log", "a", encoding="utf-8") as all_log_file:
            all_log_file.write("\n" + "\n".join(log_lines) + "\n")
    except OSError as error:
        logging.error(f"Failed to write prefix cache information to log files: {error}")

def setup_logging():
    """配置 Python logging：同时输出到控制台、aisbench.log 和 aisbench_all.log"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # 清除已有 handlers（避免重复），但保留会输出到控制台的 StreamHandler
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # 控制台输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 写入 aisbench.log（本次运行日志）
    file_handler = logging.FileHandler("aisbench.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 写入 aisbench_all.log（所有运行累积日志）
    all_file_handler = logging.FileHandler("aisbench_all.log", mode="a", encoding="utf-8")
    all_file_handler.setFormatter(formatter)
    logger.addHandler(all_file_handler)

if __name__ == '__main__':
    args = parse_arguments()
    input_len = args.input_len
    output_len = args.output_len
    data_num = args.data_num
    concurrency = args.concurrency
    request_rate = args.request_rate
    test_type = args.test_type
    dataset_path_input = args.dataset
    test_times = args.repeat
    enable_think = args.enable_think
    test_accuracy = args.test_accuracy
    npu_num = args.npu_num
    prefix_num = args.prefix_num
    repeat_rate = parse_prefix_ratio(args.repeat_rate)
    prefix_test = args.prefix_test
    dataset_type = args.dataset_type
    seed = args.seed
    dp = args.dp
    length_mean = args.length_mean
    length_std = args.length_std
    length_min = args.length_min
    length_max = args.length_max
    spec_decode = args.spec_decode

    # 初始化日志文件：清空 aisbench.log（新运行覆盖），aisbench_all.log 添加分隔符（续写）
    with open("aisbench.log", "w", encoding="utf-8") as f:
        f.write("")
    with open("aisbench_all.log", "a", encoding="utf-8") as f:
        f.write(f"\n\n{'='*50}\n")
        f.write(f"New run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'='*50}\n\n")

    # 配置日志输出到控制台 + aisbench.log + aisbench_all.log
    setup_logging()
    logging.info("aisbench.log has been cleared for this run.")
    logging.info("aisbench_all.log separator added for this run.")

    if dataset_type == "custom_chat":
        run_custom_chat(args)
        sys.exit(0)

    # 变长参数校验
    if (length_mean is None) ^ (length_std is None):
        raise ValueError("length_mean 和 length_std 必须同时提供或同时不提供")
    if (length_min is None) ^ (length_max is None):
        raise ValueError("length_min 和 length_max 必须同时提供或同时不提供")
    if length_mean is not None and length_mean < 1:
        raise ValueError("length_mean 必须 >= 1")
    if length_std is not None and length_std < 0:
        raise ValueError("length_std 必须 >= 0")
    if length_min is not None and length_min < 1:
        raise ValueError("length_min 必须 >= 1")
    if length_max is not None and length_max < 1:
        raise ValueError("length_max 必须 >= 1")

    logging.info(f"input token length: {input_len}")
    logging.info(f"output token length: {output_len}")
    logging.info(f"number of dataset: {data_num}")
    logging.info(f"concurrency: {concurrency}")
    logging.info(f"request rate: {request_rate}")
    logging.info(f"test type: {test_type}")
    logging.info(f"test_times: {test_times}")
    logging.info(f"enable_think: {enable_think}")
    logging.info(f"ignore_eos: {args.ignore_eos}")
    logging.info(f"accuracy test: {test_accuracy}")
    logging.info(f"npu numbers: {npu_num}")
    logging.info(f"prefix numbers: {prefix_num}")
    logging.info(f"dataset repeat rate: {repeat_rate}")
    logging.info(f"test prefix dataset: {prefix_test}")
    logging.info(f"dataset type: {dataset_type}")
    logging.info(f"seed: {seed}")
    logging.info(f"dp size: {dp}")
    logging.info(f"length_mean: {length_mean}")
    logging.info(f"length_std: {length_std}")
    logging.info(f"length_min: {length_min}")
    logging.info(f"length_max: {length_max}")
    logging.info(f"AISBench spec decode metrics: {spec_decode}")

    # 区分流式和非流式
    if test_type == "text":
        api_test_type = "VLLMCustomAPIChat"
        api_test_abbr = "vllm-api-general-chat"
    elif test_type == "stream":
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"
    else:
        api_test_type = "VLLMCustomAPIChatStream"
        api_test_abbr = "vllm-api-stream-chat"

    if dataset_path_input == "none":
        src_file_prefix,src_file_data = create_gsm8k_dataset(dataset_type, input_len, data_num, MODEL_PATH, DATASET_PATH, prefix_num, repeat_rate, seed,
                                                              length_mean, length_std, length_min, length_max)
    else:
        # 指定数据集路径逻辑
        if not os.path.exists(dataset_path_input):
            logging.error(f"Dataset {dataset_path_input} is not exist.")
            sys.exit(1)
        src_file_data = dataset_path_input
        src_file_prefix = ""

    dst_dir = os.path.join(WORK_PATH, "ais_bench/datasets/gsm8k")

    # 判断 aisbench 的 gsm8k 文件夹是否存在在
    if not os.path.exists(dst_dir):
        logging.info("dataset work path not exist. creating.")
        os.makedirs(dst_dir)
        logging.info("dataset work path created.")
    # 判断 aisbench 的 gsm8k 文件夹是否存在在 train.jsonl 文件
    train_dataset = os.path.join(dst_dir, "train.jsonl")
    if not os.path.exists(train_dataset):
        logging.info("train dataset not exist. creating.")
        file = open(train_dataset, 'w')
        file.close()
        logging.info("train dataset created.")    
    
    test_dataset_path = os.path.join(dst_dir, "test.jsonl")
    logging.info(f"Temporarily replacing AISBench dataset: {test_dataset_path}")
    with preserve_file_entry(test_dataset_path):
        # 生成 aisbench 命令
        ais_bench_cmd = generate_aisbench_command(DEFAULT_PERFORMANCE_TEST)
        logging.info(f"test start, use command: {ais_bench_cmd}")

        # 执行命令
        if dataset_type == "prefix_cache":
            # 前缀数据集测试
            if prefix_test:
                if not POD_INFO:
                    pod_info = [HOST_IP+":"+HOST_PORT]
                else:
                    pod_info = POD_INFO
                logging.info(f"pod_info: {pod_info}")

                logging.info(f"[开始] 前缀数据集测试")
                # 前缀测试: request rate 固定为 0
                modify_aisbench_api(str(dp), "1", request_rate_param="0", ignore_eos=args.ignore_eos)
                dst_file = generate_test_dataset(src_file_prefix, dst_dir)

                # 命中率计算
                query_tokens, query_tokens_external, hit_tokens, hit_tokens_external = get_pod_metrics_info(pod_info)

                subprocess.run(ais_bench_cmd, shell=True, check=True)
                logging.info(f"[完成] 前缀数据集测试完成，结果保存在aisbench_result.csv")

                query_tokens_new, query_tokens_external_new, hit_tokens_new, hit_tokens_external_new = get_pod_metrics_info(pod_info)
                cal_prefix_hit_info(query_tokens, query_tokens_external, hit_tokens, hit_tokens_external,query_tokens_new,
                                    query_tokens_external_new, hit_tokens_new, hit_tokens_external_new)

                # 保存前缀测试结果
                save_result(0, npu_num)
                logging.info(f"[开始] 全量数据集测试")
                # 命中率计算
                query_tokens, query_tokens_external, hit_tokens, hit_tokens_external = get_pod_metrics_info(pod_info)

                modify_aisbench_api(concurrency, str(output_len), ignore_eos=args.ignore_eos)
                dst_file = generate_test_dataset(src_file_data, dst_dir)
                # 执行测试命令
                subprocess.run(ais_bench_cmd, shell=True, check=True)
                logging.info(f"[完成] 全量数据集测试完成，结果保存在aisbench_result.csv")

                query_tokens_new, query_tokens_external_new, hit_tokens_new, hit_tokens_external_new = get_pod_metrics_info(pod_info)
                cal_prefix_hit_info(query_tokens, query_tokens_external, hit_tokens, hit_tokens_external, query_tokens_new,
                                    query_tokens_external_new, hit_tokens_new, hit_tokens_external_new)

            else:
                logging.info(f"[开始] 全量数据集测试")
                modify_aisbench_api(concurrency, str(output_len), ignore_eos=args.ignore_eos)
                dst_file = generate_test_dataset(src_file_data, dst_dir)
                subprocess.run(ais_bench_cmd, shell=True, check=True)
                logging.info(f"[完成] 全量数据集测试完成，结果保存在aisbench_result.csv")

        else:
            logging.info(f"[开始] 全量数据集测试")
            modify_aisbench_api(concurrency, str(output_len), ignore_eos=args.ignore_eos)
            dst_file = generate_test_dataset(src_file_data, dst_dir)
            if test_times > 1:
                for test_time in range(test_times):
                    logging.info(f"Execution rounds: {test_time + 1}")
                    subprocess.run(ais_bench_cmd, shell=True, check=True)
            else:
                subprocess.run(ais_bench_cmd, shell=True, check=True)
            logging.info(f"[完成] 全量数据集测试完成，结果保存在aisbench_result.csv")

        # 保存结果
        save_result(request_rate, npu_num)
    logging.info(f"Restored original AISBench dataset: {test_dataset_path}")
