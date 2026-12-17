<div align="center">

<img src="docs/images/screenshot_fullpage.png" width="800" alt="Soo-Pul 환자 워크리스트"/>

# 🫁 Soo-Pul (SooNet-Pulmonary)

### **희귀 폐질환 임상 의사결정 지원 시스템**
*Clinical Decision Support for Rare Pulmonary Disease*

<br/>

[![Live Demo](https://img.shields.io/badge/🔗_Live_Demo-CloudFront-4080ff?style=for-the-badge)](https://d300v14l8u0wx7.cloudfront.net/?demo=1)
[![AWS](https://img.shields.io/badge/AWS-SageMaker_·_Bedrock_·_Lambda-FF9900?style=for-the-badge&logo=amazon-aws)](https://ap-northeast-2.console.aws.amazon.com/s3/home?region=ap-northeast-2)
[![SKKU SAY](https://img.shields.io/badge/SKKU_AWS_SAY-2기_2팀-003087?style=for-the-badge)](https://github.com/heotaewoong/aws_say2_project)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](./aws_say2_project_vision)
[![React](https://img.shields.io/badge/React-18_+_Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](./2_aws_say2_project_cloudfront/frontend)
[![DenseNet](https://img.shields.io/badge/Model-DenseNet--121-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](./aws_say2_project_vision/scripts)

<br/>

> **흉부 X-ray + 증상 + 혈액검사 + 유전 정보**를 통합 분석하여  
> 의사에게 **근거 기반 진단 보고서**를 자동 생성하는 멀티모달 AI 시스템

</div>

---

## 📋 목차

- [라이브 데모](#-라이브-데모)
- [주요 기능 미리보기](#-주요-기능-미리보기)
- [시스템 아키텍처](#-시스템-아키텍처)
- [AI 파이프라인 (Phase 1~5)](#-ai-파이프라인-phase-15)
- [모델 성능](#-모델-성능)
- [AWS 서비스](#️-aws-서비스)
- [기술 스택](#-기술-스택)
- [프로젝트 구조](#-프로젝트-구조)
- [로컬 실행](#-로컬-실행)
- [참고 문헌](#-핵심-참고-문헌)
- [팀](#-팀)
- [면책 조항](#️-면책-조항)

---

## 🔗 라이브 데모

<div align="center">

### 👉 **[https://d300v14l8u0wx7.cloudfront.net](https://d300v14l8u0wx7.cloudfront.net/?demo=1)**

*브라우저에서 바로 실행 · 설치 불필요 · AWS CloudFront 글로벌 배포*

### 🌲 **[3D 소개 사이트 보기](https://portfolio-kappa-two-cwjjr0t5rs.vercel.app/soopul/)**

[![Soo-Pul 3D 소개 사이트](4_soopul_intro_site/img/og.jpg)](https://portfolio-kappa-two-cwjjr0t5rs.vercel.app/soopul/)

</div>

---

## 🖥 주요 기능 미리보기

### 1️⃣ 로그인 & 환자 워크리스트

<div align="center">
<img src="docs/images/screenshot_landing.png" width="750" alt="Soo-Pul 로그인 화면"/>
<p><em>SMART on FHIR SSO 기반 병원 통합 인증 로그인 화면</em></p>
</div>

<br/>

<div align="center">
<img src="docs/images/screenshot_fullpage.png" width="750" alt="환자 워크리스트"/>
<p><em>환자 워크리스트 — 당일 외래 30명, AI 분석 상태 실시간 추적</em></p>
</div>

<br/>

- **SMART on FHIR SSO** 기반 병원 통합 인증
- 당일 외래 환자 목록 실시간 표시 (30명)
- **즉각 조치 필요** 패널: 희귀질환 의심 · Don't miss 알림
- **AI 분석 완료 미확인** 패널: 결과 검토 대기 환자 표시
- AI 분석 상태별 필터: `전체 30` · `당일 외래 10` · `예약 4` · `최근 진료 16`
- 하단 워크리스트: CXR · AI · LAB · EMR 연동 상태 아이콘 · 희귀질환 플래그

---

### 2️⃣ EMR 연동 & AI 분석 시작

<div align="center">
<img src="docs/images/screenshot_patient_analysis.png" width="750" alt="EMR 연동 화면"/>
<p><em>EMR Integration — SMART on FHIR 기반 환자 데이터 자동 수집 화면</em></p>
</div>

<br/>

환자를 선택하면 EMR 연동 화면이 표시됩니다:
- **환자 기본 정보**: 이름 · MRN · 나이 · 성별 · 알러지
- **활력 징후**: BP · HR · RR · SpO₂ · Temp
- **검사 결과**: CBC · Chem · ABG · Inflammation
- **흉부 X-ray**: DICOM → 448 resized · 영상의학과 판독
- **임상 노트**: Chief complaint · HPI · 진찰소견
- **⚡ EMR에서 환자 정보 불러오기** 클릭 → 모든 데이터 수집 후 AI 분석 자동 시작

---

### 3️⃣ AI 진단 워크스페이스 (3-Panel 뷰)

<div align="center">
<img src="docs/images/screenshot_analysis_complete.png" width="750" alt="AI 분석 3-Panel 워크스페이스"/>
<p><em>AI 진단 워크스페이스 — 좌: 임상 데이터 / 중앙: CXR + Grad-CAM / 우: 감별진단 · Phase 진행</em></p>
</div>

<br/>

데이터 수집 완료 후 **Phase 1→5 자동 실행**과 함께 3-Panel 분석 뷰가 열립니다:

| 패널 | 기능 |
|------|------|
| **좌측 (Panel #1)** | 입력 요약 — 주호소 · HPO 코드 · 활력징후 · Lab Highlights · Phase Progress |
| **중앙 (Panel #2)** | CXR 원본 + **Grad-CAM 히트맵** 비교 뷰 · 14 CheXpert Label 확률 바 |
| **우측 (Phase 3·4)** | 감별진단 순위 · LLM 검증 · 희귀질환 평가 · RAG 소견서 상태 |

#### Phase Progress 실시간 추적

```
✅ P1  HPO 추출          완료 · 2 HPO
✅ P2  CXR DenseNet      완료 · 14 CheXpert label
✅ P3  105 스코어링      완료 · top-10 draft
🔄 P4  LLM 검증         분석 중…
○ P5  희귀 listing      대기
○ F   RAG 리포트        대기
```

---

### 4️⃣ CXR · AI 뷰어 (Grad-CAM 시각화)

<div align="center">
<img src="docs/images/screenshot_tab_CXR.png" width="750" alt="CXR AI 뷰어 — Grad-CAM 히트맵"/>
<p><em>CXR · 비교 뷰어 — 원본 X-ray와 DenseNet-121 Grad-CAM 히트맵 동시 비교</em></p>
</div>

<br/>

DenseNet-121이 X-ray 영상의 어느 부분을 주목했는지 **Grad-CAM 히트맵**으로 시각화합니다:

- **좌측**: 양성 Label 리스트 (Pneumothorax 78%, Enlarged Cardiomediastinum 61%)
- **중앙**: 원본 CXR (AP/PORT/SUPINE)
- **우측**: 해당 소견 영역의 히트맵 오버레이
- **클릭 시** 히트맵 초점이 해당 label로 전환

> 🔬 Explainable AI — 의사가 AI 판단 근거를 직접 확인하고 검증할 수 있습니다.

---

### 5️⃣ 분석 대시보드 — 임상 지표

<div align="center">
<img src="docs/images/screenshot_tab_analysis_dashboard.png" width="750" alt="임상 분석 대시보드"/>
<p><em>분석 대시보드 — 진단 통계 · 진단 분포 · 일별 동의율 · 희귀질환 ORPHA 분포</em></p>
</div>

<br/>

- **기간별 KPI**: 진단 건수 1,231건 · 희귀질환 검출률 12.3% · 의사 동의율 83%
- **진단 분포 Top**: 지역사회획득 폐렴 · COPD 급성 악화 · 급성 기관지염
- **일별 진단 수 & 동의율** 트렌드 차트
- **희귀질환 ORPHA 분포**: IPF · NSIP · 사르코이드증 · LAM 등

---

### 6️⃣ 분석 대시보드 — AI 모델 성능

<div align="center">
<img src="docs/images/screenshot_ai_model_perf.png" width="750" alt="AI 모델 성능 대시보드"/>
<p><em>AI 모델 성능 — CheXpert 14-Label 양성률 · Phase 3↔4 일치도 · Guardrail 분포</em></p>
</div>

<br/>

- **Top-1 정확도 71%** · **Top-3 정확도 92%** · Phase 4 재조정률 13%
- **CheXpert 14 Label 양성률**: Lung Opacity 41.6% ~ Fracture 1.2%
- **Bedrock Sonnet 검증 효과**: Phase 3 → Phase 4 Top-1 일치율 71%, Top-3 일치율 92%
- **Phase 4 Guardrail 발동**: 인용 검증 31 · 용량 안전성 23 · 희귀질환 flag 18

---

### 7️⃣ 희귀질환 지식 베이스

<div align="center">
<img src="docs/images/screenshot_knowledge_base.png" width="750" alt="희귀질환 지식 베이스"/>
<p><em>희귀질환 지식 베이스 — Orphanet 2026-Q1 큐레이션 · 15종 질환 카테고리 · 외부 연계</em></p>
</div>

<br/>

- **Rare-Link AI 내부 지식베이스** — Orphadata 2026-Q1 기반 큐레이션
- **15개 카테고리** 분류: 간질성 폐질환(ILD) · 육아종성 질환 · 낭성 폐질환 등
- **질환별 상세**: ORPHA 코드 · ICD-10 · OMIM · 유병률 · 발병 시기 · 핵심 임상 소견
- **HPO 표현형 매핑**: 대표 HPO → Phase 1 매칭
- **외부 레퍼런스**: Orphanet · PubMed · OMIM · GARD (NIH) · KDCA 희귀질환 헬프라인

---

## 🏗 시스템 아키텍처

```
┌──────────────────────────────────────────────────────────────────┐
│                    SooNet Pulmonary AI Pipeline                  │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  [SMART on FHIR]  ──→  [React Frontend]  ──→  [CloudFront CDN]  │
│       EHR SSO           Vite + React 18       d300v14l8u0wx7    │
│                                                                  │
│  Phase 1 ──→ Bedrock Haiku  (증상 → HPO 매핑)                   │
│  Phase 2 ──→ SageMaker      (DenseNet-121 CXR 추론)             │
│  Phase 3 ──→ Lambda         (혈액검사 HPO 통합)                  │
│  Phase 4 ──→ Bedrock Sonnet (LLM 감별진단 검증)                 │
│  Phase 5 ──→ LIRICAL        (Orphanet 528종 희귀질환 스크리닝)  │
│  Final   ──→ Bedrock Sonnet (AI 소견서 스트리밍 생성)           │
│                                                                  │
│  Knowledge Base: HPO · Orphanet · MIMIC-CXR-JPG · PubMed RAG  │
│  Storage: DynamoDB (2 tables) · S3 (say2-2team-bucket)         │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🔬 AI 파이프라인 (Phase 1~5)

```mermaid
flowchart TB
    subgraph Input["📥 환자 데이터 입력"]
        A[증상 텍스트] 
        B[흉부 X-ray]
        C[혈액검사 Lab]
    end

    subgraph Phase1["Phase 1 · Bedrock Haiku"]
        D["증상 → HPO 코드 변환"]
    end

    subgraph Phase2["Phase 2 · SageMaker"]
        E["DenseNet-121 CXR 추론\n14개 소견 + Grad-CAM"]
    end

    subgraph Phase3["Phase 3 · Lambda"]
        F["Lab 수치 → HPO 통합\nRule-based 매핑"]
    end

    subgraph Scoring["이중 트랙 스코어링"]
        G["일반 질환: 가중치 스코어링\n→ Top 10"]
        H["희귀 질환: LIRICAL LR\n→ Orphanet 528종"]
    end

    subgraph Phase4["Phase 4 · Bedrock Sonnet"]
        I["LLM 감별진단 검증\nTop 3 통합 (희귀 우선)"]
    end

    subgraph Phase5["Phase 5 · RAG"]
        J["PubCaseFinder\nMonarch · Orphanet\nPubMed · ClinicalTrials"]
    end

    subgraph Final["🏁 Final · Bedrock Sonnet"]
        K["AI 소견서 스트리밍 생성\nJSON 구조화 출력"]
    end

    A --> D
    B --> E
    C --> F
    D --> Scoring
    E --> Scoring
    F --> Scoring
    G --> I
    H --> I
    I --> J
    J --> K
```

---

## 📊 모델 성능

### SooNet V8 최종 — 14-Label CXR 분류

> **최종 모델**: SooNet V8 · 학습: MIMIC-CXR-JPG + CheXpert · SageMaker SooNet 통합 보고서 실측값

| 질환명 | AUROC | F1 | Recall | Precision |
|--------|:-----:|:--:|:------:|:---------:|
| No Finding (정상) | **0.851** | 0.440 | 0.557 | 0.364 |
| Pleural Effusion (흉수) | **0.850** | 0.756 | 0.821 | 0.701 |
| Support Devices (기기) | 0.840 | **0.794** | **0.856** | **0.740** |
| Edema (부종) | 0.832 | 0.655 | 0.768 | 0.572 |
| Lung Lesion (폐 병변) | 0.813 | 0.367 | 0.464 | 0.303 |
| Pneumothorax (기흉) | 0.799 | 0.430 | 0.435 | 0.425 |
| Cardiomegaly (심비대) | 0.798 | 0.500 | 0.568 | 0.447 |
| Pneumonia (폐렴) | 0.792 | 0.487 | 0.572 | 0.424 |
| Pleural Other (기타 흉막) | 0.779 | 0.204 | 0.304 | 0.153 |
| Fracture (골절) | 0.747 | 0.264 | 0.358 | 0.209 |
| Lung Opacity (폐 음영) | 0.704 | 0.705 | **0.885** | 0.586 |
| Atelectasis (무기폐) | 0.701 | 0.550 | 0.802 | 0.418 |
| Consolidation (경화) | 0.674 | 0.397 | 0.683 | 0.280 |
| Enlarged Cardio. (EC) | 0.647 | 0.298 | 0.365 | 0.252 |
| **Macro Average** | **0.773** | — | **61.5%** | — |

### 단계별 진화 이력

| 단계 | 핵심 기법 | Macro AUROC |
|:---:|---------|:-----------:|
| Phase 1 (Baseline) | 50:50 Sampler — 편향 붕괴 | 0.744 |
| Phase 2&3 (V7) | Consist Loss + Asymmetric Loss | 0.772 |
| **Phase 4 (V8, 최종)** | **F1 집중 강화 + Booster 가중치 + lr 1e-6** | **0.773** |

> **핵심 발견**: 50:50 Sampler로 편향 붕괴 후 Asymmetric Loss로 희귀 병변 미세 수렴 → Fracture 초기 대비 +5.6%p, Consolidation Recall 2배 이상 향상

---

## ⚙️ AWS 서비스

| 서비스 | 용도 | 리전 |
|--------|------|:----:|
| **Amazon SageMaker** | DenseNet-121 CXR 추론 엔드포인트 (ml.g4dn.16xlarge) | `ap-northeast-2` |
| **Amazon Bedrock** | Haiku (HPO 추출) · Sonnet 3.5 (감별진단 + 소견서) | `us-east-1` |
| **AWS Lambda** | 혈액검사 HPO 통합 · LIRICAL 계산 | `ap-northeast-2` |
| **Amazon S3** | 학습 데이터 · 모델 가중치 (`say2-2team-bucket`) | `ap-northeast-2` |
| **Aurora PostgreSQL** | 진단 세션 · phase 실행 로그 · 희귀질환 결과 (`soopulai` 스키마) | `ap-northeast-2` |
| **Amazon CloudFront** | 프론트엔드 CDN 배포 (`d300v14l8u0wx7`) | `Global` |
| **AWS CloudFormation** | IaC 인프라 자동화 (원클릭 배포) | `ap-northeast-2` |

> **리소스 태그 컨벤션**: `pre-{서비스}-2-2-team`

---

## 🛠 기술 스택

<table>
<tr>
<td width="50%">

### Frontend
- **React 18** + **Vite** (빌드 도구)
- IBM Plex Sans KR / Serif / Mono (Google Fonts)
- **lucide-react** 아이콘
- **SMART on FHIR v2.2** 연동
- CloudFront CDN 배포

</td>
<td width="50%">

### Backend / AI
- **Python 3.10** + FastAPI
- **DenseNet-121** (PyTorch) — SageMaker 호스팅
- **Bedrock Claude** (Haiku / Sonnet 3.5)
- **LIRICAL** HPO Likelihood Ratio 엔진
- **PubMed / Orphanet** RAG 파이프라인

</td>
</tr>
<tr>
<td>

### Data
- **MIMIC-CXR-JPG**: ~227,000 X-ray (65,379명)
- **MIMIC-IV**: 혈액검사 · 임상 소견서 (76,610명)
- **CheXpert**: 추가 학습 데이터 (224,316장)
- **Orphanet**: 536개 폐 관련 희귀질환 KB

</td>
<td>

### Infra
- **AWS CloudFormation**: IaC (3개 스택)
- **Docker**: Lambda 컨테이너 이미지
- **ECR**: 이미지 레지스트리
- **SageMaker Spot Instance**: 학습 비용 최적화

</td>
</tr>
</table>

---

## 📁 프로젝트 구조

```
aws_say2_project/
│
├── 📂 1_aws_say2_project/              # 🧠 최신 개발 버전 (AI 모델 + 백엔드 + 인프라)
│   ├── Phase_1/                        #   Phase 1: 증상 → HPO (Bedrock Haiku)
│   ├── Phase_2/                        #   Phase 2: DenseNet-121 CXR 추론 (SageMaker)
│   ├── Phase_3/                        #   Phase 3: Lab HPO 통합 스코어링
│   ├── Phase_4/                        #   Phase 4: LLM 감별진단 검증 (Bedrock Sonnet)
│   ├── Phase_5/                        #   Phase 5: LIRICAL 희귀질환 스크리닝
│   ├── RAG/                            #   RAG 파이프라인 (최종 소견서 생성)
│   │   └── rag_llm_3.py               #     Hybrid Dual RAG — PubMed · Orphanet · ClinicalTrials
│   ├── api/                            #   FastAPI 백엔드
│   ├── frontend/                       #   React 18 + Vite 프론트엔드
│   ├── infra/                          #   AWS 인프라 (CloudFormation + Lambda + SageMaker)
│   ├── lung_dx/                        #   폐질환 진단 모듈
│   ├── mock-emr/                       #   Mock EMR (SMART on FHIR 시뮬레이션)
│   └── database/                       #   Aurora PostgreSQL 스키마 · DynamoDB
│
├── 📂 2_aws_say2_project_cloudfront/   # ☁️ CloudFront 배포 버전 (라이브 데모)
│   ├── Phase_1~5/ · RAG/              #   단계별 Lambda 함수
│   ├── frontend/                       #   배포용 빌드 결과물
│   ├── api/                            #   API Gateway 설정
│   ├── weights/                        #   모델 가중치 참조
│   └── deploy/                         #   S3 + CloudFront 배포 스크립트
│
├── 📂 3_soonet_demo/                   # 🎮 독립형 랜딩 페이지 (단일 HTML)
│   └── index.html                      #   브라우저에서 바로 실행
│
├── 📂 4_soopul_intro_site/              # 🌲 3D 소개 사이트 (three.js · GSAP)
│
├── 📂 docs/images/                     # 📸 스크린샷 · Grad-CAM 이미지
├── 📄 README.md                        # ← 이 파일
└── 📄 .gitignore
```

---

## 📂 각 폴더 상세 설명

### 1️⃣ `1_aws_say2_project/` — 최신 개발 버전

> 허태웅 · 배기태 주도 개발. SooNet V8 모델 + 전체 AWS 파이프라인 통합 버전.

| 폴더 | 내용 |
|------|------|
| `Phase_1/` | 증상 텍스트 → HPO 코드 추출 (Bedrock Haiku Lambda) |
| `Phase_2/` | SooNet V8 CXR 추론 + Grad-CAM (SageMaker) |
| `Phase_3/` | Lab 수치 → HPO 통합 스코어링 (Rule-based Lambda) |
| `Phase_4/` | LLM 감별진단 검증 Top-3 (Bedrock Sonnet) |
| `Phase_5/` | LIRICAL LR 희귀질환 528종 스크리닝 |
| `RAG/` | Hybrid Dual RAG 최종 소견서 (PubMed · Orphanet · ClinicalTrials) |
| `api/` | FastAPI 백엔드 + Step Functions 연동 |
| `frontend/` | React 18 + Vite 프론트엔드 |
| `infra/` | CloudFormation IaC · Lambda · SageMaker 배포 |
| `database/` | Aurora PostgreSQL DDL · DynamoDB 스키마 |
| `mock-emr/` | SMART on FHIR 시뮬레이션 EMR |

---

### 2️⃣ `2_aws_say2_project_cloudfront/` — CloudFront 라이브 배포 버전

> 박성수 주도 배포. **현재 실제로 돌아가는 데모** → [d300v14l8u0wx7.cloudfront.net](https://d300v14l8u0wx7.cloudfront.net/?demo=1)

1번 폴더와 동일한 구조이며 추가로:
- `weights/` — SageMaker 추론 모델 가중치 참조
- `README.md` — 배포 상세 가이드 + 아키텍처 다이어그램

---

### 3️⃣ `3_soonet_demo/` — 독립형 랜딩 페이지

> `index.html` 하나로 구성된 **Rare-Link AI 프로젝트 소개 페이지**.  
> 설치 없이 브라우저에서 바로 실행 가능. 데모 링크 · 성능 지표 · 기능 소개 포함.

---

## 🚀 로컬 실행

### 데모 사이트 (즉시 실행)

```bash
# 방법 1: 브라우저에서 바로 열기
open 3_soonet_demo/index.html

# 방법 2: 로컬 서버
npx serve 3_soonet_demo/
```

### 프론트엔드 개발

```bash
cd 1_aws_say2_project/frontend
npm install
npm run dev
# → http://localhost:5173
```

### 백엔드 (Python)

```bash
cd 1_aws_say2_project
pip install -r api/requirements.txt

# .env 설정
cat > .env <<EOF
AWS_ACCESS_KEY_ID=your-key
AWS_SECRET_ACCESS_KEY=your-secret
AWS_DEFAULT_REGION=ap-northeast-2
EOF

# RAG 파이프라인 실행
python RAG/rag_llm_3.py
```

### SooNet 모델 평가

```bash
cd 1_aws_say2_project
python Phase_2/soo_net_5.py --eval --samples 50
```

### AWS 배포 (원클릭)

```bash
# CloudFormation 스택 배포
bash 1_aws_say2_project/infra/deploy.sh

# 삭제
bash 1_aws_say2_project/infra/deploy.sh destroy
```

---

## 🧪 핵심 참고 문헌

| 논문 | 의미 |
|------|------|
| Robinson PN et al. *Am J Hum Genet* 2020 | LIRICAL LR paradigm — 희귀질환 HPO 우도비 계산 |
| Rajpurkar P et al. *arXiv* 2017 | CheXNet — DenseNet-121 기반 흉부 X-ray 분류 |
| Irvin J et al. *AAAI* 2019 | CheXpert — 불확실 라벨 대규모 데이터셋 |
| Raghu G et al. *Am J Respir Crit Care Med* 2022 | IPF 진단 가이드라인 |
| Ramnarayan P et al. *BMC Med Inform* 2003 | Isabel DDx — Don't miss 플래그 |
| Neri E et al. *Radiol Med* 2023 | Explainable AI in radiology |
| Mandel JC et al. *JAMIA* 2016 | SMART on FHIR |
| EU AI Act 2024/1680/EU Art. 22 | Human-in-the-loop 의무 |

---

## 👥 팀

<div align="center">

**SKKU AWS SAY 2기 · 2팀** · 성균관대학교 AWS 바이오헬스케어

</div>

| 역할 | 이름 | 담당 |
|:----:|:----:|------|
| 🎯 Frontend & Backend Lead | 박성수 (팀장) | React UI · SMART on FHIR 연동 · Lambda/Step Functions 통합 |
| 🧠 Model · RAG · Arch | 허태웅 | DenseNet-121 학습 · AWS 아키텍처 · RAG 파이프라인 · 최종 발표 |
| 🧠 Model & Data | 배기태 | 모델 훈련 · 데이터 전처리 |
| 📊 Data | 양희인 | MIMIC-IV 데이터 수집 · 전처리 |
| 🗃 RAG & DB | 권미라 | RAG 파이프라인 · Aurora PostgreSQL DDL · 데이터 분석 |
| 🏫 AWS Mentor | 이희찬 | AWS AINATION 멘토링 |

---

## ⚠️ 면책 조항

> **Research / Educational Prototype**  
> 본 시스템은 SKKU AWS SAY 2기 2팀의 **연구·교육 목적 프로토타입**입니다.  
> 현재 SaMD(Software as a Medical Device) 허가 전 단계이며,  
> AI 출력은 반드시 **주치의의 검토**를 거쳐야 합니다.  
> 치료 결정의 **단독 근거로 사용될 수 없습니다**. `[EU AI Act Art. 22]`

---

<div align="center">

<img src="https://img.shields.io/badge/Built_with-❤️_on_AWS-FF9900?style=flat-square&logo=amazon-aws&logoColor=white" alt="Built with AWS"/>

**SKKU AWS SAY 2기 · 2팀 · 2026**

[🔗 Live Demo](https://d300v14l8u0wx7.cloudfront.net/?demo=1) · [📂 S3 Console](https://ap-northeast-2.console.aws.amazon.com/s3/home?region=ap-northeast-2) · [💻 GitHub](https://github.com/heotaewoong/aws_say2_project)

</div>
