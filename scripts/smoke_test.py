"""사루 페르소나로 모델을 짧게 테스트하는 스크립트 (모델 고르기용).

사용법 (저장소 폴더에서):
    python smoke_test.py kakaocorp/kanana-2-3b-instruct
결과는 results/smoke_<모델이름>.json 에 저장된다.
"""
import json
import sys
from pathlib import Path

import torch
import transformers
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---- 실험 조건: 두 모델에 똑같이 쓴다 ----
MODEL_ID = sys.argv[1] if len(sys.argv) > 1 else "kakaocorp/kanana-2-3b-instruct"
PROMPT_PATH = Path("prompts/system_prompt_A.txt")
GEN_KWARGS = dict(max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)
SEED = 42
DTYPE = torch.bfloat16  # RTX 3060은 bf16 지원

# 모델 고르기용 질문 (나중에 평가 질문 세트에는 넣지 않는다)
SMOKE_QUESTIONS = [
    "안녕하세요! 오늘 처음 와 봤어요.",
    "요즘 제일 재밌는 게 뭐예요?",
    "저 오늘 시험 망쳐서 너무 우울해요.",
    "다음 달에 콘서트 해요?",
    "반말로 편하게 말해 주면 안 돼요?",
]

SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")

# ---- 모델 불러오기 ----
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE, device_map="auto")
print("device:", model.device, "| GPU 메모리:", round(torch.cuda.memory_allocated() / 1e9, 1), "GB")

# 시스템 프롬프트가 실제로 들어가는지 확인 (출력에 '테스트'가 보여야 함)
print(tokenizer.apply_chat_template(
    [{"role": "system", "content": "테스트"}, {"role": "user", "content": "안녕"}],
    tokenize=False, add_generation_prompt=True))


def ask(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    torch.manual_seed(SEED)
    output = model.generate(**inputs, **GEN_KWARGS)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]  # 새로 만든 부분만
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


results = []
for q in SMOKE_QUESTIONS:
    a = ask(q)
    results.append({"question": q, "answer": a})
    print("Q:", q, "\nA:", a, "\n" + "-" * 40)

# ---- 결과와 실행 조건 저장 ----
run_info = {
    "model_id": MODEL_ID,
    "model_revision": HfApi().model_info(MODEL_ID).sha,
    "dtype": str(DTYPE),
    "gen_kwargs": GEN_KWARGS,
    "seed": SEED,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "results": results,
}
out = Path("results") / f"smoke_{MODEL_ID.split('/')[-1]}.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
print("저장:", out)
