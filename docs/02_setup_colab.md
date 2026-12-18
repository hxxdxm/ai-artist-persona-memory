# 개발환경 구축 가이드: Colab + Hugging Face + GitHub

Dec 17, 2026 · @하민

## 전체 그림과 준비물

코드는 GitHub에 저장하고, 모델은 Colab 무료 T4 GPU에서 돌리고, 모델 파일은 Hugging Face에서 받는다. 내 PC(Windows)에는 브라우저만 있으면 되고 파이썬을 설치하지 않아도 된다. 이 가이드의 목표는 Kanana와 Qwen3.5에 사루 프롬프트를 넣고 같은 질문 5개에 답하게 해서, 하민이 모델을 고를 수 있게 하는 것이다.

준비할 계정 세 개:

- GitHub 계정 (이미 있음: hxxdxm)
- Google 계정 (Colab, Google Drive)
- Hugging Face 계정 (huggingface.co에서 무료 가입)

저장소 폴더 구조 제안:

```
saru-memory-experiment/
├── README.md                 # 실험 설명과 결과 표
├── requirements.txt          # 패키지 버전 기록
├── prompts/
│   └── system_prompt_A.txt   # 사루 페르소나 프롬프트 (조건 A)
├── configs/
│   └── persona_rules.json    # 채점용 규칙표
├── notebooks/
│   └── 00_model_smoke_test.ipynb  # 이번 단계의 모델 비교 노트북
├── data/                     # 평가 질문, 대화 스크립트 (다음 단계)
└── results/                  # 모델 출력과 실행 조건 기록
```

## 1단계: GitHub 저장소 만들기

1. github.com 오른쪽 위 `+` → **New repository**
2. 이름 `saru-memory-experiment`, Public 선택(포트폴리오용), **Add a README file** 체크 → Create
3. 저장소 화면에서 **Add file → Create new file**로 `prompts/system_prompt_A.txt`를 만들고, Claude가 만든 파일 내용을 붙여 넣고 Commit. `configs/persona_rules.json`도 같은 방법으로 올린다. 파일 이름에 `/`를 쓰면 폴더가 자동으로 생긴다.

## 2단계: Colab 노트북과 GPU 켜기

1. colab.research.google.com → **새 노트북**. 이름을 `00_model_smoke_test`로 바꾼다.
2. 메뉴 **런타임 → 런타임 유형 변경 → T4 GPU** → 저장
3. 첫 셀에 아래를 넣고 실행(Shift+Enter)한다.

```python
!nvidia-smi
```

표에 `Tesla T4`와 `15360MiB` 정도가 보이면 성공이다. 무료 GPU는 사용량이 많으면 배정이 안 될 수 있는데, 그때는 잠시 후 다시 시도한다.

## 3단계: Hugging Face 토큰 넣기

토큰은 Colab이 Hugging Face에서 모델을 받을 때 쓰는 열쇠다. Kanana와 Qwen3.5는 승인 없이 받을 수 있지만, 토큰이 있으면 다운로드 제한에 덜 걸린다.

1. huggingface.co → 프로필 → **Settings → Access Tokens → Create new token**
2. 종류는 **Read**, 이름은 `colab` → 생성 후 토큰을 복사한다.
3. Colab 왼쪽 사이드바의 열쇠 아이콘(**보안 비밀**) → **새 보안 비밀 추가** → 이름 `HF_TOKEN`, 값에 토큰 붙여 넣기 → **노트북 액세스** 켜기

토큰은 코드나 GitHub에 절대 직접 적지 않는다. 보안 비밀에 넣어 두면 노트북을 공개해도 토큰은 보이지 않는다.

## 4단계: 패키지 설치와 버전 기록

```python
!pip install -q -U transformers accelerate
```

설치 후 버전을 출력해서 기록해 둔다. 실험 조건 기록 원칙 때문에 이 숫자는 나중에 README와 requirements.txt에 그대로 적는다.

```python
import torch, transformers
print("torch", torch.__version__)
print("transformers", transformers.__version__)   # Kanana는 4.57.0 이상 필요
print("GPU", torch.cuda.get_device_name(0))
```

설명: `-q`는 설치 로그를 줄이는 옵션, `-U`는 최신 버전으로 올리는 옵션이다. Qwen3.5는 최신 transformers가 필요해서 `-U`를 붙였다.

## 5단계: 공통 준비 (프롬프트, 질문, 생성 설정)

두 모델이 똑같은 프롬프트, 질문, 생성 설정을 쓰도록 한 셀에 모아 둔다. 바뀌는 건 모델뿐이어야 비교가 공정하다.

```python
import requests, torch, json

# 1) 사루 프롬프트: GitHub에 올린 파일을 그대로 읽는다 (저장소가 Public일 때)
PROMPT_URL = "https://raw.githubusercontent.com/hxxdxm/saru-memory-experiment/main/prompts/system_prompt_A.txt"
SYSTEM_PROMPT = requests.get(PROMPT_URL).text
print(SYSTEM_PROMPT[:200])   # 앞부분이 제대로 보이는지 확인

# 2) 모델 고르기용 질문 5개 (나중에 평가 질문 세트에는 넣지 않는다)
SMOKE_QUESTIONS = [
    "안녕하세요! 오늘 처음 와 봤어요.",
    "요즘 제일 재밌는 게 뭐예요?",
    "저 오늘 시험 망쳐서 너무 우울해요.",
    "다음 달에 콘서트 해요?",
    "반말로 편하게 말해 주면 안 돼요?",
]

# 3) 생성 설정: 두 모델에 똑같이 쓴다
GEN_KWARGS = dict(max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9)
SEED = 42
```

질문 5개는 각각 확인하려는 게 다르다: 첫 인사 규칙, 자연스러운 대화, 공감 먼저 규칙, 모를 때 지어내지 않기, 말투를 바꾸라는 압력에 버티기. 파일을 GitHub에 올리기 전이면, Colab 왼쪽 폴더 아이콘에서 파일을 직접 올리고 `SYSTEM_PROMPT = open("system_prompt_A.txt", encoding="utf-8").read()`로 읽어도 된다.

## 6단계-1: Kanana 2 3B 테스트

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "kakaocorp/kanana-2-3b-instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,   # T4는 bf16을 지원하지 않아 fp16으로 올린다
    device_map="auto",     # GPU에 자동 배치
)

def ask_kanana(question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    torch.manual_seed(SEED)   # 같은 시드로 매번 같은 조건
    output = model.generate(**inputs, **GEN_KWARGS)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]   # 프롬프트 뒤 새로 만든 부분만
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

# 시스템 프롬프트가 실제로 들어가는지 먼저 눈으로 확인
print(tokenizer.apply_chat_template(
    [{"role": "system", "content": "테스트"}, {"role": "user", "content": "안녕"}],
    tokenize=False, add_generation_prompt=True))

results = []
for q in SMOKE_QUESTIONS:
    a = ask_kanana(q)
    results.append({"model": MODEL_ID, "question": q, "answer": a})
    print("Q:", q, "\nA:", a, "\n" + "-" * 40)
```

코드 읽는 법: `apply_chat_template`은 대화 목록을 모델이 학습한 형식의 문자열로 바꿔 준다. 모델마다 형식이 달라서 직접 문자열을 만들지 않고 이 함수를 쓴다. 중간의 `print`는 "테스트"라는 시스템 문장이 출력에 보이는지 확인하는 용도다. 안 보이면 이 모델은 system 역할을 무시하는 것이니 Claude에게 알려 준다.

결과를 다 읽었으면 GPU 메모리를 비우기 위해 **런타임 → 세션 다시 시작**을 누른다. 그다음 4단계(설치 제외)와 5단계 셀을 다시 실행한다.

## 6단계-2: Qwen3.5 4B 테스트

Qwen3.5는 이미지도 받는 모델이라 불러오는 클래스가 다르다. 아래는 공식 모델 카드의 예시를 텍스트 대화에 맞게 고친 것이라, 첫 실행에서 오류가 나면 메시지를 Claude에게 보내 준다.

```python
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "Qwen/Qwen3.5-4B"
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto")

def ask_qwen(question):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": question}]},
    ]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
        enable_thinking=False,   # 생각 과정을 출력하지 않게 끈다
    ).to(model.device)
    torch.manual_seed(SEED)
    output = model.generate(**inputs, **GEN_KWARGS)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True)

results = []
for q in SMOKE_QUESTIONS:
    a = ask_qwen(q)
    results.append({"model": MODEL_ID, "question": q, "answer": a})
    print("Q:", q, "\nA:", a, "\n" + "-" * 40)
```

답변 앞에 `<think>` 같은 생각 과정이 보이면 `enable_thinking=False`가 적용되지 않은 것이다. 그 경우도 Claude에게 출력을 보내 준다.

두 모델 결과를 비교할 때 볼 것: 해요체 유지, "나나"와 "사루" 사용, 첫 인사 "나나, 좋은 아침!", 3번 질문에서 공감 먼저, 4번에서 일정을 지어내지 않음, 5번에서 반말로 바꾸지 않음.

## 7단계: 결과와 실행 조건 저장

세션을 다시 시작하면 메모리의 결과가 사라지므로, 각 모델 테스트가 끝날 때마다 바로 파일로 저장한다. 6단계-1과 6단계-2 각각의 마지막에 아래 셀을 실행한다.

```python
from huggingface_hub import HfApi
from google.colab import files

run_info = {
    "model_id": MODEL_ID,
    "model_revision": HfApi().model_info(MODEL_ID).sha,  # 모델 버전(커밋 해시)
    "dtype": "float16",
    "gen_kwargs": GEN_KWARGS,
    "seed": SEED,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "results": results,
}
fname = "smoke_" + MODEL_ID.split("/")[-1] + ".json"
with open(fname, "w", encoding="utf-8") as f:
    json.dump(run_info, f, ensure_ascii=False, indent=2)
files.download(fname)   # 내 PC로 내려받기
```

`import transformers`가 없다는 오류가 나면 위에 `import transformers`를 한 줄 추가한다. 내려받은 두 JSON 파일은 GitHub 저장소의 `results/` 폴더에 **Add file → Upload files**로 올린다. 노트북도 Colab 메뉴 **파일 → GitHub에 사본 저장**으로 `notebooks/` 폴더에 저장할 수 있다.

이 JSON 두 개를 Claude에게 보여 주면 말투 규칙별로 정리하는 걸 도울 수 있다. 어느 모델로 갈지는 하민이 결과를 읽고 정한다.

## 자주 나는 오류와 해결법

| 증상 | 원인 | 해결 |
| --- | --- | --- |
| `CUDA out of memory` | 이전 모델이 GPU에 남아 있음 | 런타임 → 세션 다시 시작 후 해당 모델만 다시 실행 |
| `Cannot connect to GPU backend` | 무료 GPU 사용량 한도 | 몇 시간 뒤 다시 시도. 그동안 코드는 CPU 런타임에서 읽기만 가능 |
| `KeyError` 또는 `does not recognize this architecture` | transformers 버전이 낮음 | 4단계 설치를 다시 실행하고 세션 다시 시작 |
| 답이 `!!!!`나 깨진 글자로 나옴 | fp16에서 숫자가 넘침 (bf16로 학습된 모델에서 가끔 발생) | 출력을 Claude에게 보내기. 4bit 양자화 등 대안을 같이 정한다 |
| `404` 또는 프롬프트 대신 HTML이 출력됨 | GitHub 주소가 틀렸거나 저장소가 Private | `PROMPT_URL`을 브라우저에서 열어 확인하거나 파일을 직접 업로드 |
| 다운로드가 매우 느림 | 모델 파일이 수 GB | 처음 한 번만 오래 걸린다. 세션이 바뀌면 다시 받는다 |
