"""official_parse.py —— MMMU 官方多选解析（逻辑拷自 MMMU-Benchmark/MMMU 的 mmmu/utils/eval_utils.py，
parse_multi_choice_response）。唯一改动：随机兜底不用全局 random，而用按题 id 固定的种子，保证可复现，
并返回是否发生了随机兜底（官方在找不到任何候选时会 random.choice 猜一个）。
"""
from __future__ import annotations
import random
import numpy as np


def parse_multi_choice_official(response: str, all_choices, index2ans, qid: str = "", seed: int = 42):
    """返回 (pred, used_random_fallback)。"""
    for char in [',', '.', '!', '?', ';', ':', "'"]:
        response = response.strip(char)
    response = " " + response + " "

    index_ans, ans_with_brack, candidates = True, False, []
    for choice in all_choices:
        if f'({choice})' in response:
            candidates.append(choice); ans_with_brack = True
    if not candidates:
        for choice in all_choices:
            if f' {choice} ' in response:
                candidates.append(choice)
    if not candidates and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index); index_ans = False

    if not candidates:
        return random.Random(f"{seed}-{qid}").choice(list(all_choices)), True
    if len(candidates) > 1:
        starts = []
        if index_ans:
            for can in candidates:
                starts.append(response.rfind(f'({can})') if ans_with_brack else response.rfind(f" {can} "))
        else:
            for can in candidates:
                starts.append(response.lower().rfind(index2ans[can].lower()))
        return candidates[int(np.argmax(starts))], False
    return candidates[0], False
