# TASKS.md — Claude Code 작업 지시서

같은 폴더의 `DESIGN.md`에 설계 근거가 있다. 이 파일은 실행용 작업 목록이다. 작업은 `T1.1`처럼 ID로 부른다. 하나씩 순서대로 진행하고, 각 작업의 **완료기준(DoD)**을 통과해야 다음으로 넘어간다.

## 0. 프로젝트 한 줄
FOMC 위원들의 발언을 위원별로 모아 톤 변화(delta)를 추적하는 모니터링·리서치 파이프라인. 목표는 알파 발굴이 아니라 수집→점수→델타→검증→알림 풀사이클을 도는 물건을 만드는 것.

## 1. 하드 제약 (반드시 지킬 것)
- `data/raw/`의 원본은 불변(immutable). 절대 덮어쓰거나 수정하지 말 것.
- 비밀키(`OPENAI_API_KEY`, `FRED_API_KEY`, `KAKAO_TOKEN`)는 `.env`로만. 절대 커밋 금지. `.env.example`만 커밋.
- 외부 사이트(federalreserve.gov 등) 크롤링 코드는 작성하되, 실행은 사용자가 로컬에서. robots.txt 확인, rate limit(요청 간 1초 이상), User-Agent 명시 포함.
- 로컬 LLM 안 씀(GPU 없음). LangGraph 안 씀(MVP 선형 파이프라인).
- 모든 스크레이퍼는 멱등(idempotent): URL 해시로 중복 skip, 여러 번 돌려도 결과 동일.

## 2. 기술 스택 (확정)
- Python 3.11+, 패키지매니저 `uv` 또는 `pip`.
- 저장: SQLite(`fomc.db`) + Parquet(`data/processed/`).
- 점수 엔진(MVP): dictionary(베이스라인) + GPT-judge(메인, OpenAI API) + logit-judge(logprobs).
  - DCS는 MVP에서 제외. (hidden state 필요 → 로컬모델 없음) 버퍼 남으면 임베딩 기반 DCS-lite를 별도 작업으로.
- macro: `fredapi`. 라벨: HuggingFace의 Shah et al. 2023 FOMC hawkish-dovish benchmark.
- 테스트: `pytest`. 포맷: `ruff`.

## 3. 생성할 레포 구조
```
fomc-tone-delta/
├─ CLAUDE.md  DESIGN.md  TASKS.md  PREREGISTRATION.md
├─ .env.example  pyproject.toml  README.md
├─ data/{raw,interim,processed}/      # raw는 불변
├─ fomc.db                            # SQLite (코드로 생성)
├─ src/fomc/
│  ├─ collect/{fed_speeches,testimony,macro,fraser}.py
│  ├─ normalize/{schema,clean,segment}.py
│  ├─ score/{dictionary,judge}.py
│  ├─ analyze/{profile,delta}.py
│  ├─ evaluate/{nlp_valid,econ_valid,multiple_comp}.py
│  └─ notify/kakao.py
└─ tests/
```

## 4. 작업 목록 (압축 4주, 6/30 마감)

### W1 — 토대 + 얇은 수직 슬라이스 시작
- **T1.1 레포 부트스트랩** — 디렉터리 구조, `pyproject.toml`(deps: requests, beautifulsoup4, pandas, pyarrow, fredapi, openai, datasets, python-dotenv, pytest, ruff), `.env.example`, `README.md`, `.gitignore`(`.env`, `data/raw/`, `fomc.db`, `__pycache__`). DoD: `pip install -e .` 통과, `import fomc` 됨.
- **T1.2 스키마 + SQLite 초기화** — `normalize/schema.py`에 `Utterance` / `MemberProfile` 데이터클래스. `db.py`에 SQLite 테이블(`utterances`, `scores`, `members`) + upsert. DoD: insert→select 왕복 테스트, url unique 중복 방지.
- **T1.3 사전등록 템플릿** — `PREREGISTRATION.md`(H1~H5, family size, 작성 후 수정 금지 경고). DoD: 파일 생성.
- **T1.4 FRED 수집기** — `collect/macro.py` CPI/PPI YoY + 국채 2/10/20년물 → `data/processed/macro.parquet`. DoD: parquet 생성, 결측 검증 로그.
- **T1.5 Shah 라벨 로더** — HuggingFace FOMC hawkish-dovish 라벨 → `data/processed/labels.parquet`. DoD: 라벨 분포 출력.
- **T1.6 공식 연설 크롤러** — `collect/fed_speeches.py` 이사회+의장/부의장+현 투표위원만, `Utterance`로 정규화→SQLite, 멱등. DoD: dry-run 파싱 테스트, 실제 크롤링은 사용자 로컬.
- **T1.7 정제 + 분할** — `normalize/clean.py`(보일러플레이트 제거), `normalize/segment.py`(문장 분할). DoD: 스냅샷 테스트.
- **T1.8 dictionary 스코어러** — `score/dictionary.py` hawk/dove lexicon [0,1]. DoD: 매파/비둘기 예문 방향 테스트.

### W2 — GPT 스코어러 + 위원별 델타 (end-to-end)
- **T2.1 GPT-judge 스코어러** — `score/judge.py` 구조화 JSON 점수+근거 + logit-judge(logprobs), 재시도/타임아웃, `scores` 저장(스코어러 태그). DoD: 캐싱, 예문 테스트.
- **T2.2 MemberProfile 구축** — `analyze/profile.py` score_history, baseline_score, 정성 프리어 슬롯. DoD: 위원 1명 프로파일, baseline 검증.
- **T2.3 델타 로직** — `analyze/delta.py` delta_vs_self, delta_vs_origin, velocity. DoD: 합성 시계열 부호·크기 검증.
- **T2.4 파이프라인 오케스트레이터** — `run.py` 수집→정제→분할→점수→델타. DoD: end-to-end 1회 완주.

### W3 — 검증 (val까지만, holdout 봉인)
- **T3.1 시간 분할 유틸** — split(train ≤2019 / val 2020-22 / holdout 2023-25), holdout 락. DoD: 분할 경계 + look-ahead 차단 테스트.
- **T3.2 NLP 타당성** — `evaluate/nlp_valid.py` Shah 라벨 대비 accuracy/F1. DoD: dictionary vs GPT-judge 표.
- **T3.3 경제 타당성** — `evaluate/econ_valid.py` CPI/PPI YoY Pearson·Spearman; 금리 회귀 + Newey-West HAC. DoD: 회귀 결과표.
- **T3.4 다중비교 보정 + 벤치마크 관문** — `evaluate/multiple_comp.py` BH FDR + 벤치마크 비교. DoD: 보정 전/후 표, 관문 통과 여부.

### W4 — holdout + 알림 + 문서화
- **T4.1 holdout 1회 평가** — 봉인 해제, T3.2~3.4를 holdout에 단 한 번. DoD: holdout 결과표.
- **T4.2 KakaoTalk 알림** — `notify/kakao.py` REST "나에게 보내기". DoD: 더미 메시지 발송.
- **T4.3 결과 문서화** — `README.md` 사용법 + 결과(null 포함). DoD: 재현 절차.
- **T4.4 (버퍼) DCS-lite** — `text-embedding-3-large` dual-axis+delta-consistency. DoD: 수렴, GPT-judge와 비교.

## 5. 공통 컨벤션
- 모듈은 작게, 순수함수 우선, side-effect(IO)는 가장자리로.
- 모든 외부호출(API/네트워크)은 캐싱 + 재시도 + 타임아웃.
- 모든 작업에 최소 1개 테스트. 랜덤은 시드 고정.
- 커밋은 작업 ID 단위(`T1.2: schema + sqlite init`).
- 큰 파일을 만들기 전에 사용자에게 구조를 먼저 보여주고 확인받기.

## 6. 하지 말 것
- 로컬 LLM 다운로드/구동, LangGraph 도입, 12개 지역 연은 전부 크롤링(현 단계).
- raw 데이터 수정, 비밀키 커밋, holdout 조기 열람.
- 토픽 분해·멀티에이전트 시뮬레이션(Phase 2).
