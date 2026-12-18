from dotenv import load_dotenv
load_dotenv()
import pickle as pkl
from ast import literal_eval
import multiprocessing
from multiprocessing import Pool
import os
from pathlib import Path
import random
import re
import shlex
import time
from datetime import datetime
from tqdm import tqdm
import json
import argparse
# from environment import FreeBaseEnv
from GoG.GoG_env_tools import KGEnv
from GoG import cost
from GoG.prob_propose import THETA
import pandas as pd
# from FlagEmbedding import FlagReranker
# from sentence_transformers import SentenceTransformer

# from evaluate import eval_results
# from kb_interface.freebase_func import convert_name_to_id
from GoG.GoG_llms import run_llm
from threading import Lock
# from datasets import load_dataset
from GoG.utils import (
    format_prompt,
    parse_llm_output_to_list,
    read_file,
    proxy_load_dataset,
    convert_list_to_str,
)
from loguru import logger
import traceback
import sys
from postprocess_predictions import postprocess_prediction_jsonl


multiprocessing.set_start_method('spawn', force=True)

lock = Lock()


def answer_question_without_kg(env: KGEnv, prompt, args):
    answers = env.synthesize_answer(prompt)
    logger.info(answers)
    return answers


def write_results(data, env: KGEnv, prediction, args, error: str = None):
    with lock:
        with open(args.output_file, "a") as f:
            res = {
                "index": data["id"],
                "question": data["question"],
                "prediction": prediction,
                "answers": data["answer"],
                "hard_answer": data['hard_answer'],
                # "ground_truth": list(set(data["answer"] + data['hard_answer'])),
                "generate_call_count": env.generate_call_count,
                "records": env.records,
                "error": error,
                "command": getattr(args, "command", None),
                # Stamped per entry rather than into the filename: the output
                # filename is a fixed 5-field pattern postprocess_predictions.py
                # parses. Without this the two arms merge silently, the way
                # --ablate runs already do.
                "type_check": getattr(args, "type_check", False),
                "include_score": getattr(args, "include_score", False),
                "representative_only": getattr(args, "representative_only", False),
                "local_ppr": getattr(args, "local_ppr", None),
                "predict_mode": getattr(args, "predict_mode", "always"),
                "theta": env.prob_propose.theta,
                "cost": cost.snapshot(),
            }
            if env.llm_output:
                res["llm_output"] = env.llm_output

            f.write(json.dumps(res) + "\n")
        logger.info(
            f"Finished query {data['id']}: generate_call_count={env.generate_call_count}"
        )


def find_answer(process_idx, idxes_to_process, args, datas, env: KGEnv):
    logger.debug(f"{process_idx}, {idxes_to_process[0]}")

    # if args.wiki:
    #     instruction = format_prompt(read_file("prompts2/instruction_wiki"))
    #     example = format_prompt(read_file("prompts2/examples_wiki"))
    # else:
    #     instruction = format_prompt(read_file("prompts2/instruction"))
    #     instruction = format_prompt(read_file("prompts2/instruction"))

    # instruction = format_prompt(read_file("prompts2/instruction"))

    # First of all, determine the base prompt path matched with the current arguments
    example_path: Path = Path(args.prompt_dir)
    if args.no_kg:
        example_path /= "examples_no-kg"
    elif args.ablate_collect:
        example_path /= "examples_no-collect"
    elif args.ablate:
        example_path /= "ablate_examples.txt"
    elif getattr(args, "representative_only", False):
        # Without fan-out, Collect records only the named ids, so the prompt must not promise the siblings.
        if getattr(args, "collect_fanout", True):
            example_path /= "examples_representative"
        elif getattr(args, "n_representatives", 1) > 1:
            example_path /= "examples_representative_no-fanout_multi"
        else:
            example_path /= "examples_representative_no-fanout"
    else:
        example_path /= "examples"

    if not example_path:
        raise ValueError("Cannot determine prompt path with current arguments.")

    if not example_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {example_path}")

    example = format_prompt(read_file(str(example_path)))
    
    # if args.no_kg:
    #     example = format_prompt(read_file(f"{args.prompt_dir}/examples_no-kg"))
    # else:
    #     if args.ablate:
    #         if args.ablate_collect:
    #             example = format_prompt(read_file(f"{args.prompt_dir}/ablate_collect_examples.txt"))
    #         else:
    #             example = format_prompt(read_file(f"{args.prompt_dir}/ablate_examples.txt"))
    #     else:
    #         if args.ablate_collect:
    #             example = format_prompt(read_file(f"{args.prompt_dir}/ablate_collect_examples.txt"))
    #         else:
    #             example = format_prompt(read_file(f"{args.prompt_dir}/examples"))

    t1 = time.time()
    for n, idx in enumerate(idxes_to_process):
        # if n > 9: 
        #     break
        if (n + 1) % 10 == 0:
            t2 = time.time()
            logger.debug(f"{process_idx}: {n / len(idxes_to_process)}, {t2 - t1}")
            t1 = t2

        try:
            logger.info("-----------")
            logger.info(f"Process query {idx} ...")
            data = datas[idx]
            # print("data: ", data)
            if "question" not in data:
                data["question"] = data["ProcessedQuestion"]

            topic_entity_names = sorted(data["q_entity"])
            topic_entity_names_str = "[" + " | ".join(topic_entity_names) + "]"

            base_prompt = (
                example
                + f'Question: {data["question"]}\nTopic Entity: {topic_entity_names_str}\n'
            )

            # print("base_prompt: ", base_prompt)
            # exit()
            logger.info(f"Question: {data['question']}")

            env.assign_query(data)
            # env.mid_crucial_triples = data["mid_crucial_triples"]

            n_calls, n_badcalls, n_expand = 0, 0, 0
            done = False
            prompt = base_prompt

            if args.no_kg:
                prediction = answer_question_without_kg(env, base_prompt, args)
                write_results(data, env, prediction, args)
                continue
            prediction_pool = []
            for _ in range(args.max_steps):
                i = len(env.records) + 1

                n_calls += 1
                cost.add("llm_agent_step")
                thought_action = run_llm(
                    prompt + f"Thought {i}: ",
                    args.temperature,
                    args.max_length,
                    args.opeani_api_keys,
                    args.LLM_type,
                    f"\nObservation",
                )

                legal = False
                n_retry = 0
                is_collect = 0
                while not legal:
                    n_retry += 1
                    if n_retry == 6:
                        thought, action = None, None
                        break

                    try:
                        thought_action = f"Thought {i}: " + thought_action
                        
                        thought_pattern = r'Thought \d+: (.+)'
                        action_pattern = r'Action \d+: (.+)'

                        thought_match = re.search(thought_pattern, thought_action)
                        action_match = re.search(action_pattern, thought_action)

                        thought = thought_match.group(1)
                        action = action_match.group(1)

                        legal = True
                    except:
                        # output final answers directly
                        if 'Collect' in thought_action:
                            thought = action = thought_action
                            legal = True
                        elif 'Finish' in thought_action:
                            done = True
                            legal = True
                        else:
                            logger.debug(f"ohh... {thought_action}")
                            continue

                logger.debug(f"Thought {i}: {thought}")
                logger.debug(f"Action {i}: {action}")

                obs = None
                if not args.ablate_collect:
                    # Detect only -- the collect itself runs after the record is
                    # appended, so KGEnv can attach its fan-out log to it.
                    if re.search(r"Collect(?:ed)?(\[.*\])", action):
                        is_collect = 1

                finish_match = re.search("Finish", action)
                if finish_match:
                    prediction_match = re.search(r"Finish(\[.*\])", action)
                    if prediction_match:
                        prediction = prediction_match.group(1)
                        parsed_prediction = parse_llm_output_to_list(prediction)
                        if parsed_prediction and parsed_prediction != ["unknown"]:
                            prediction_pool.extend(parsed_prediction)
                        obs = f"Finished with answers: {prediction}"
                    else:
                        obs = "Finished the search."
                    done = True
                    # print("prediction: ", prediction)
                    # done = True
                    # if prediction[0].lower() == "unknown":
                    #     # Finish["unkown"]
                    #     # not enough information even after generation
                    #     # expand to 2-hop sub-graph
                    #     logger.debug("roll back and expand")
                    #     while "generate" in env.last_action.lower():
                    #         env.records.pop()
                    #     assert "search" in env.last_action.lower()

                    #     i = len(env.records) + 1

                    #     action = "Search[ALL]"
                    #     n_expand += 1
                    #     if n_expand >= args.max_n_expand:
                    #         logger.debug("max n_expand, break")
                    #         prediction = answer_question_without_kg(env, base_prompt, args)
                    #         done = True
                    # else:
                        # done = True

                env.records.append({"i": i, "thought": thought, "action": action})

                if is_collect:
                    with cost.action("collect"):
                        collected, collect_obs = env.collect_action(action)
                    prediction_pool.extend(collected)
                    logger.info(f"Collected the answers: {collected}")
                    # A Finish on the same action keeps its own observation.
                    if not done:
                        obs = collect_obs

                if done:
                    env.records[-1]["observation"] = obs
                    break
                if args.ablate_collect and action.lower().startswith("collect"):
                    obs = "Collect disabled."
                elif not is_collect:
                    obs = env.step(action, collect_enabled=not args.ablate_collect)
                obs = obs.replace("\\n", "")
                env.records[-1]["observation"] = obs

                logger.debug(obs)

                records_str = env.convert_records_to_str()
                prompt = base_prompt + records_str
                logger.debug(records_str)

            if prediction_pool:
                prediction_pool = list(set(prediction_pool))
                logger.info(f"Finish query {idx} with KG, prediction: {prediction_pool} ...")
                write_results(data, env, prediction_pool, args)
            else:
                logger.warning(f"Finish query {idx} without KG...")
                prediction = answer_question_without_kg(env, prompt, args)
                write_results(data, env, prediction, args)

            logger.info(f"ground truth: {data['answer']}")
        except Exception as e:
            # logger.error(f"{traceback.print_exc()}, trying get answer without kg")
            # prediction = answer_question_without_kg(env, base_prompt, args)
            # write_results(data, env, prediction, args)
            # stack_trace = traceback.format_exc()
            # print(stack_trace)
            write_results(data, env, None, args, error=str(e))
            logger.exception(f"Error processing query {idx} and leave it missing: {e}")

    logger.info(f"{process_idx} finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="brink_dataset/family/test.tsv",
        help="choose the dataset.",
    )
    parser.add_argument(
        "--max_length", type=int, default=256, help="the max length of LLMs output."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="the temperature in exploration stage.",
    )
    parser.add_argument("--width", type=int, default=3, help="choose the search width of ToG.")
    parser.add_argument("--depth", type=int, default=3, help="choose the search depth of ToG.")
    parser.add_argument(
        "--remove_unnecessary_rel",
        type=bool,
        default=True,
        help="whether removing unnecessary relations.",
    )
    parser.add_argument(
        "--LLM_type", type=str, default="gpt-4o-mini", help="base LLM model."
    )
    parser.add_argument(
        "--opeani_api_keys",
        type=str,
        default=None,
        help="if the LLM_type is gpt-3.5-turbo or gpt-4, you need add your own openai api keys.",
    )
    parser.add_argument(
        "--num_retain_entity",
        type=int,
        default=5,
        help="Number of entities retained during entities search.",
    )
    parser.add_argument(
        "--prune_tools",
        type=str,
        default="llm",
        help="prune tools for ToG, can be llm (same as LLM_type), bm25 or sentencebert.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--n_process", type=int, default=1)
    parser.add_argument("--no_kg", action="store_true")
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--max_n_expand", default=3)
    parser.add_argument("--n_related_triples", type=int, default=5,
                        help="cap on observed (direct-edge) candidates shown per selected relation "
                             "*per direction*. Applied after already-shown triples are suppressed, "
                             "so a repeat Propose surfaces this many further edges.")
    parser.add_argument("--direction_blind_observed", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="retrieve observed edges for a selected relation in both directions, "
                             "using the LLM's direction only to steer Predict. "
                             "--no-direction_blind_observed restores direction-gated retrieval "
                             "(the ablation arm).")
    parser.add_argument("--predict_topk", type=int, default=3,
                        help="number of GNN-predicted candidates per selected relation.")
    parser.add_argument("--type_check", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="filter GNN-predicted candidates by entity type: one LLM call per "
                             "predicted entity compares its own relations against the proposed "
                             "relation and drops type-conflicting ones (silently to the agent; "
                             "verdicts land in records[*].predicted[*].type_check). Off by "
                             "default -- it cannot help single-type KGs like family, and it "
                             "multiplies LLM calls per Propose.")
    parser.add_argument("--propose_mode", default="prob", choices=("llm", "prob"),
                        help="'llm': relation selection + direction specification prompts. 'prob': LLM-free "
                             "calibrated P(r,d) x P(e|r,d) (GoG/prob_propose.py); predicted entities are ranked "
                             "and thresholded, observed ones added unranked.")
    parser.add_argument("--prior_variant", default="finetune", choices=("finetune", "pretrain", "noprior"),
                        help="relation prior used by --propose_mode prob: relation_inference/model/"
                             "{dataset}_{finetune,pretrain}.pt, or 'noprior' (lam = 0, k_p = 0). Each variant "
                             "loads its own calibration file.")
    parser.add_argument("--include_score", action=argparse.BooleanOptionalAction, default=False,
                        help="show prob-propose scores in the Propose Observation: p of each selected "
                             "(relation, direction) and of each predicted entity. Off = the agent sees "
                             "relations and entities only; scores still land in records[*].prob_propose.")
    parser.add_argument("--representative_only", dest="representative_only",
                        action="store_true",
                        help="Propose Observation shows one row per selected relation: a single entity drawn "
                             "uniformly from the merged observed + predicted pool, plus the pool size. Unshown "
                             "entities stay drawable by a later Propose; records keep the full pool.")
    parser.add_argument("--n_representatives", type=int, default=1,
                        help="--representative_only: entities drawn per selected (relation, direction), without "
                             "replacement, from the merged pool (observed + predicted that pass theta). Above 1 "
                             "needs --propose_mode prob and --no-collect_fanout: the alternative design that shows "
                             "more entities instead of fanning out.")
    parser.add_argument("--collect_predict", action=argparse.BooleanOptionalAction, default=False,
                        help="Collect fan-out also follows GNN-predicted edges at every hop (top --predict_topk, "
                             "calibrated P(e|r,d)); path score = product of edge confidences, merged by max, "
                             "cut at the prob-propose theta. Off = replay over G_inc only.")
    parser.add_argument("--predict_mode", default="always", choices=("always", "trigger", "off"),
                        help="--propose_mode prob only. When the GNN runs on a selected (relation, direction): "
                             "'always' on every slot; 'trigger' only where the entity has no G_inc edge of that "
                             "slot (Propose, and each --collect_predict replay hop); 'off' never (No-Predict, "
                             "not combinable with --collect_predict). Slot selection is the same in all three.")
    parser.add_argument("--theta", type=float, default=THETA,
                        help="--propose_mode prob only. Threshold on calibrated GNN probability: Propose keeps a "
                             "predicted entity with P(e) >= theta (the top one always), and Collect under "
                             "--collect_predict keeps a predicted arrival whose path score is >= theta.")
    parser.add_argument("--local_ppr", "--local-ppr", dest="local_ppr",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="use the local-push PPR sampler for the GNN. Unset = the dataset's value in "
                             "gnn_config.py (on for wikidata5m, where the matrix sampler cannot run; off for "
                             "family and fb15k_237, whose reported numbers use the matrix sampler).")
    parser.add_argument("--max_selected_relations", type=int, default=3,
                        help="cap on relations Propose may select per call; Predict runs once per relation.")
    parser.add_argument("--max_steps", type=int, default=6,
                        help="maximum Thought/Action/Observation iterations per question.")
    parser.add_argument("--collect_fanout", action=argparse.BooleanOptionalAction, default=True,
                        help="Collect replays the collected entity's relation path and adds the whole frontier "
                             "to R_t. --no-collect_fanout adds only the entities the agent names (fan-out "
                             "ablation); not combinable with --collect_predict, whose GNN runs inside the replay.")
    parser.add_argument("--collect_fanout_max_hops", type=int, default=0,
                        help="max relation-path length Collect will fan out over; 0 = unlimited "
                             "(spec default). Set to 1 to fan out only 1-hop paths, which "
                             "measured F1-positive on family where 2-hop did not.")
    parser.add_argument("--collect_fanout_max_entities", type=int, default=0,
                        help="if a fan-out frontier exceeds this many entities, fall back to "
                             "single-entity collect; 0 = no cap (spec default). Safety valve "
                             "for hub entities on fb15k_237 / wikidata5m.")
    parser.add_argument("--wiki", action="store_true")
    parser.add_argument("--wiki_num", default=3, type=int)
    parser.add_argument("--prompt_dir", default='GoG/prompts_v4', type=str,
                        help="prompts_v4 is the Propose/Collect/Finish set; prompts_v3 is the "
                             "archived Search/Generate set and no longer matches the dispatcher.")
    parser.add_argument("--sc_num", type=int, default=1,
                        help="choose the number of self-consistency check.")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="save results to test_predictions.jsonl (overwrites on each run).")
    parser.add_argument("--run_fail_case", default=None)
    parser.add_argument("--hard_only", action="store_true", help="prune all ez answer in each query")
    parser.add_argument("--ablate", action="store_true", help="ablate the generation module")
    parser.add_argument("--ablate_collect", action="store_true", help="ablate the collect module")
    parser.add_argument("--ver", default=None, type=str, help="version identifier for the experiment")
    # parser.add_argument("start_idx", type=int, default=0, help="the start index of the dataset to process.")

    args = parser.parse_args()
    if args.representative_only:
        for conflict in ("include_score", "ablate_collect", "ablate"):
            if getattr(args, conflict):
                parser.error(f"--representative_only cannot be combined with --{conflict}")
    if args.predict_mode != "always" and args.propose_mode != "prob":
        parser.error(f"--predict_mode {args.predict_mode} requires --propose_mode prob")
    if args.theta != THETA and args.propose_mode != "prob":
        parser.error("--theta requires --propose_mode prob")
    if not 0 <= args.theta <= 1:
        parser.error("--theta must be between 0 and 1")
    if args.predict_mode == "off" and args.collect_predict:
        parser.error("--predict_mode off (No-Predict) cannot be combined with --collect_predict")
    if not args.collect_fanout and args.collect_predict:
        parser.error("--no-collect_fanout cannot be combined with --collect_predict (Predict runs inside the replay)")
    if args.n_representatives < 1:
        parser.error("--n_representatives must be at least 1")
    if args.n_representatives > 1 and (
            not args.representative_only or args.propose_mode != "prob" or args.collect_fanout):
        parser.error("--n_representatives above 1 requires --representative_only, --propose_mode prob "
                     "and --no-collect_fanout")
    # with open("sampled_args/sample_args_finetune_fb15k_237_2.pkl", "wb") as f: 
    #     pkl.dump(args, f)

    # exit(0)
    LOG_LEVEL = "DEBUG" if args.debug else "INFO"
    os.environ["LOG_LEVEL"] = LOG_LEVEL
    logger.remove()
    logger.add(
        sys.stdout,
        level=LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        )
    )
    logger.debug(f"{args}")

    datas = pd.read_csv(args.dataset, sep="\t").to_dict(orient="records")
    for data in datas:
        for k in data.keys():
            if type(data[k]) == str and data[k].startswith("[") and data[k].endswith("]"):
                data[k] = literal_eval(data[k])
        # print(data)
         
    postfix = '_no-kb' if args.no_kg else ""
    dataset_name = args.dataset.split("/")[1]

    # if args.test:
    #     output_file = Path(f"./{args.output_dir}/{args.LLM_type.split('/')[-1]}/{dataset_name}/test_predictions.jsonl")
    # else:
    if args.ver is not None:
        output_prefix: Path = Path(f"./{args.output_dir}/{args.LLM_type.split('/')[-1]}/{dataset_name}")
        output_prefix.mkdir(parents=True, exist_ok=True)
        if args.ablate:
            # output_file = (
            #     Path(f"./{args.output_dir}/{args.LLM_type.split('/')[-1]}/{dataset_name}")
            #     / f"{args.ver}_ablate_2_predictions.jsonl"
            # )
            if args.ablate_collect:
                output_file = output_prefix / f"{args.ver}_no-collect_no-gnn.jsonl"
            else:
                output_file = output_prefix / f"{args.ver}_ablate_2_predictions.jsonl"
        else:
            # output_file = (
            #     Path(f"./{args.output_dir}/{args.LLM_type.split('/')[-1]}/{dataset_name}")
            #     / f"{args.ver}_2_predictions.jsonl"
            # )
            if args.ablate_collect:
                output_file = output_prefix / f"{args.ver}_no-collect_predictions.jsonl"
            else:
                output_file = output_prefix / f"{args.ver}_predictions.jsonl"
    else:
        output_file = (
            Path(f"./{args.output_dir}/{args.LLM_type.split('/')[-1]}/{dataset_name}")
            / f"{args.sc_num}_{args.n_related_triples}_{args.max_n_expand}_{args.temperature}_{Path(args.dataset).stem + postfix}_predictions.jsonl"
        )

    # Record the exact invocation, and give every non-test run its own
    # timestamped files so reruns never overwrite or resume into each other.
    args.command = shlex.join([sys.executable, *sys.argv])
    log_name = f"{args.temperature}_{Path(args.dataset).stem}.log"
    if not args.test:
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = output_file.with_name(f"{output_file.stem}_{run_ts}{output_file.suffix}")
        log_name = f"{Path(log_name).stem}_{run_ts}.log"

    args.output_file = output_file

    output_file.parent.mkdir(parents=True, exist_ok=True)

    logger.add(sink=output_file.parent / log_name, mode="w")
    logger.info(f"Command: {args.command}")

    # print(output_file)

    if args.test:
        # In test mode, always overwrite the file
        with open(output_file, "w") as f:
            pass
    elif os.path.exists(output_file) and not args.force:
        with open(output_file, "r") as f:
            output_datas = [json.loads(line) for line in f.readlines()]
        processed_idxes = set([data["index"] for data in output_datas])

        datas = [data for data in datas if data['id'] not in processed_idxes]

        logger.debug(len(datas))
    else:
        with open(output_file, "w") as f:
            pass

    
    #REMOVE LATER
    # failed_cases = []
    # k = 0
    # f = json.load(open("failed_cases.json", "r"))
    # for q in f:
    #     failed_cases.append(q["index"])
    #     # k += 1
    #     # if k >= 10:  # Limit to first 10 failed cases
    #     #     break
    # datas = [data for data in datas if data['id'] in failed_cases]
    # seed = 42
    # random.seed(seed)
    # random.shuffle(datas)
    if args.test:
        # datas = random.sample(datas, min(3, len(datas)))  # Randomly sample 3 cases for testing 
        datas = datas[:3]  # Limit to first 3 cases for testing
    if args.run_fail_case:
        failed_cases = []

        with open(args.run_fail_case, "r") as f:
            failed_cases = json.load(f)
        failed_id = set([case["index"] for case in failed_cases])
        datas = [data for data in datas if data['id'] in failed_id]
        logger.info(f"Running on {len(datas)} failed cases...")
    print(f"Number of datas to process: {len(datas)}")
    idxes_to_process = range(len(datas))



    num_samples = len(idxes_to_process)
    logger.debug(num_samples)

    n_process = min(args.n_process, num_samples)
    logger.debug(n_process)

    ## Produce a sample_args file
    # import pickle as pkl
    # print("Saving sample_args to sample_args_finetune_family.pkl")
    # with open("sampled_args/sample_args_finetune_family.pkl", "wb") as f:
    #     pkl.dump(args, f)

    env = KGEnv(args)

    if n_process > 1:
        with Pool(processes=n_process) as pool:
            num_samples_in_chunk = num_samples // n_process
            jobs = []
            st = 0
            for i in range(n_process):
                ed = st + num_samples_in_chunk
                ed = min(ed, num_samples)
                jobs.append([i, idxes_to_process[st:ed], args, datas, env])

                st = ed

            results = pool.starmap(find_answer, jobs)
    elif n_process == 1:
        
        find_answer(0, idxes_to_process, args, datas, env)

    try:
        postprocess_outputs = postprocess_prediction_jsonl(output_file)
        logger.info(f"Post-processed predictions: {postprocess_outputs}")
    except Exception as e:
        logger.error(f"Error post-processing predictions: {e}")
