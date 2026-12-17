# 4_soopul_intro_site: Soo-Pul 3D 소개 사이트

공개 주소: https://portfolio-kappa-two-cwjjr0t5rs.vercel.app/soopul/

스크롤하면 숨 쉬는 3D 폐가 세 가지 검사 자료와 질환 427종으로 모양을 바꾸며 프로젝트를 설명합니다.

## 보기

```bash
npx serve 4_soopul_intro_site
```

설치 없이 `index.html`을 브라우저로 바로 열어도 됩니다.

## 고치기

| 파일 | 내용 |
| --- | --- |
| `index.html` | 본문 글과 스타일 |
| `src/main.js` | 환자 여정, 질문 목록, 소견 계산, 스크롤 동작 |
| `src/scene.js` | three.js 3D 장면 (폐, 기관지 나무, 질환 원반) |
| `kb.js` | 소견 34개와 희귀 폐질환 123종의 빈도 자료 (지식베이스 v3.1에서 추출) |
| `app.js` | `src/`를 묶은 결과물. 직접 고치지 않습니다 |

`src/`를 고친 뒤에는 다시 묶습니다.

```bash
npm install && npm run build
```

## 알아 둘 점

- 첫 화면과 소견서의 환자는 모두 가상 환자이며, 실제 X선 영상은 싣지 않았습니다.
- "직접 해보기"의 점수는 소견별 우도비의 로그 합입니다. 실제 엔진은 가중치와 유병률도 반영하므로 순위가 다를 수 있습니다.
- 연구와 교육용 시제품이며 진단에 쓸 수 없습니다.

질환 정보: Orphadata, INSERM 1999 (CC BY 4.0), Human Phenotype Ontology. 3D와 모션: three.js, GSAP, Lenis.
