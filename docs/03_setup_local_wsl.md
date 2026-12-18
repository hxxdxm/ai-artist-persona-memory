# 로컬 개발환경 (WSL + RTX 3060)

2026-12-18 · 하민

Colab 대신 내 PC에서 실험을 돌리기로 했다. 코드는 VS Code(WSL)에서 쓰고, 모델도 로컬 GPU에서 돌린다.

## 실행 환경

| 항목 | 값 |
| --- | --- |
| OS | Windows + WSL (Linux) |
| GPU | NVIDIA GeForce RTX 3060, VRAM 12GB |
| RAM | 32GB |
| 정밀도 | bf16 (RTX 3060은 bf16 지원, Colab T4는 미지원이라 fp16이었음) |
| 모델 캐시 위치 | `~/.cache/huggingface/hub/` (모델당 약 8~10GB) |

## 설치 순서

1. VS Code + Python, Jupyter 확장 설치
2. 가상환경
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. PyTorch: https://pytorch.org/get-started/locally/ 에서 Stable, Linux, Pip, Python, 최신 CUDA를 골라 나온 명령어 실행
4. 나머지 패키지
   ```bash
   pip install transformers accelerate huggingface_hub ipykernel
   ```
5. GPU 확인
   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   # True NVIDIA GeForce RTX 3060
   ```
6. Hugging Face 로그인 (선택): `hf auth login`

## 폴더 구조

```
ai-artist-persona-memory/
├── README.md
├── requirements.txt
├── docs/            # 설계 문서 (이 파일 포함)
├── prompts/         # system_prompt_A.txt (조건 A 페르소나 프롬프트)
├── configs/         # persona_rules.json (채점용 규칙표)
├── scripts/         # smoke_test.py 등 실행 스크립트
├── data/            # 평가 질문, 대화 스크립트 (다음 단계)
└── results/         # 모델 출력과 실행 조건 JSON
```

## 모델 비교 실행

저장소 폴더에서 실행한다. 처음 실행할 때 모델을 자동으로 내려받는다.

```bash
python scripts/smoke_test.py kakaocorp/kanana-2-3b-instruct
python scripts/smoke_test.py Qwen/Qwen3.5-4B
```

결과는 `results/smoke_<모델이름>.json`에 모델 버전(커밋 해시), dtype, 생성 설정, 시드, 패키지 버전과 함께 저장된다.

## Git 규칙

- 혼자 진행하므로 main에 바로 커밋한다.
- 커밋은 작게, 메시지는 무엇을 바꿨는지 구체적으로 쓴다.
- 평가 질문과 채점 기준을 확정하면 `git tag eval-v1`을 붙여, 결과를 본 뒤 기준을 바꾸지 않았음을 기록한다.
