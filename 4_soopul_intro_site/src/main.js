import gsap from 'gsap';import {ScrollTrigger} from 'gsap/ScrollTrigger';import Lenis from 'lenis';import {createScene} from './scene.js';
gsap.registerPlugin(ScrollTrigger);
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)],esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt()+';');
const reduced=matchMedia('(prefers-reduced-motion:reduce)').matches,touch=matchMedia('(pointer:coarse)').matches;
const K=window.KB,fs=[];K.f.forEach(([g,l])=>l.forEach(f=>fs.push({g,id:f[0],n:f[1],b:f[2]})));const nm=d=>d[2]===538?'림프관평활근종증 (LAM)':d[0],LAM=K.d.findIndex(d=>d[2]===538);
const row=(n,v,w,h)=>`<div class="row ${h?'h':''}"><span>${n}</span><b>${v}</b><i style="--w:${w}%"></i></div>`;
const rank=on=>K.d.map((d,k)=>{let s=0,m=[];d[4].forEach(([i,p])=>{if(on.includes(i)){s+=Math.log10(p/fs[i].b);m.push(fs[i].n)}});return{k,s,m}}).filter(r=>r.m.length).sort((a,b)=>b.s-a.s);
const ix=h=>fs.findIndex(f=>f.id===h),t3=rank([ix('HP:0002094'),ix('HP:0002107')]).slice(0,3);
// 환자 여정
const ST=[['진료기록을 읽습니다','문장에서 증상을 찾아 표준 코드로 바꿉니다. 찾은 코드는 공식 목록에 있는지 다시 확인합니다.','<p>3개월 전부터 30분 조깅 시 <mark>호흡곤란</mark>, 점점 짧은 운동에도 발생. 2년 전 우측 자발 <mark>기흉</mark>, 1년 전 좌측 자발 <mark>기흉</mark>. 흡연력 없음.</p>'],
['X선을 읽습니다','폐와 심장만 남긴 다음 14개 소견의 확률을 냅니다. 기록 읽기와 동시에 돌아갑니다.',row('기흉','0.78',78,1)+row('종격동 확장','0.61',61)],
['흔한 병부터 따집니다','증상, 혈액, 영상, 미생물 점수를 더해 104종의 순위를 냅니다.',row('재발성 자발 기흉','0.38',38,1)+row('수포성 폐기종','0.22',22)],
['언어모델이 다시 봅니다','순위가 환자 정보와 맞는지 근거를 달아 검토합니다. 안전 검사를 통과한 답만 씁니다.','<p><b>순위 유지.</b> 재발성 자발 기흉이 첫째입니다. 다만 왜 반복되는지는 설명되지 않습니다.</p>'],
['숨은 병이 드러납니다','같은 증상이 어떤 희귀질환에서 유독 자주 보이는지 따집니다. 호흡곤란과 기흉만으로 LAM이 맨 위로 올라옵니다.',t3.map((r,i)=>row(esc(nm(K.d[r.k])),r.s.toFixed(1),r.s/t3[0].s*100,!i)).join('')+'<p style="font-size:15.5px;color:var(--mut)">소견별 우도비의 로그 합. 혈액의 VEGF-D도 1,200 pg/mL로 기준 800을 넘었습니다.</p>'],
['소견서가 나옵니다','증례와 임상시험을 붙인 한국어 초안입니다. 의사가 고치고 확인하면 기록으로 남습니다.','<h3>권고 검사</h3><ul style="padding-left:1.2em"><li>흉부와 복부 고해상도 CT</li><li>신장 초음파</li><li>심장 초음파로 폐동맥압 확인</li><li>TSC1, TSC2 유전자 검사</li></ul>']];
$('#steps').innerHTML=ST.map(s=>`<div class="st"><div class="wg"><div><h2>${s[0]}</h2><p class="lead">${s[1]}</p></div><div class="card">${s[2]}</div></div></div>`).join('');
$('#dots').innerHTML=ST.map((s,i)=>`<button data-i="${i}" aria-label="${i+1}단계 ${s[0]}"></button>`).join('');
let cs=-1;const step=i=>{if(i===cs)return;cs=i;$$('.st').forEach((e,j)=>{e.classList.toggle('on',j===i);e.classList.toggle('up',j<i)});$$('#dots button').forEach((b,j)=>j===i?b.setAttribute('aria-current','step'):b.removeAttribute('aria-current'))};step(0);
// 성능 막대, 기술 층
$('#au').innerHTML=[['흉수',.850],['폐부종',.832],['폐 병변',.813],['기흉',.799],['심비대',.798],['폐렴',.792]].map((r,i)=>row(r[0],r[1].toFixed(3),r[1]*100,i<2)).join('');
const LY=[['저장',['Aurora','S3','KMS','Secrets'],'Aurora PostgreSQL 16에 원본, 정리본, 단계별 결과, 최종 결과를 네 층으로 나눠 담습니다. 병원 자료는 서로 이어진 표가 많아 DynamoDB 대신 골랐습니다.'],['분석',['Lambda','SageMaker','Bedrock','RAG'],'X선은 SageMaker, 문장은 Bedrock의 Claude가 맡습니다. 나머지 계산은 부를 때만 켜지는 Lambda에서 합니다.'],['흐름',['Step Functions','FastAPI','FHIR','SNS'],'Step Functions가 여섯 단계의 순서, 동시 실행, 재시도를 관리합니다. 컨테이너를 늘 켜 두는 방식보다 이 규모에 맞습니다.'],['화면',['React','CloudFront','WAF','SMART'],'React 화면을 CloudFront로 배포하고 WAF가 공격성 요청을 막습니다. 병원 로그인 안에서 바로 열립니다.']];
$('#iso').innerHTML=LY.map((l,i)=>`<button class="pl" tabindex="-1" data-i="${i}">${l[1].map(x=>`<span>${x}</span>`).join('')}</button>`).join('');
$('#lys').innerHTML=[3,2,1,0].map(i=>`<button data-i="${i}"><b>${LY[i][0]}</b><p><span>${LY[i][2]}</span></p></button>`).join('');
const layer=i=>$$('#iso button,#lys button').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.i===i));layer(3);['#iso','#lys'].forEach(s=>$(s).addEventListener('click',e=>{const b=e.target.closest('button');if(b)layer(+b.dataset.i)}));
const spread=p=>$$('.pl').forEach((b,i)=>b.style.setProperty('--z',((i-1.5)*(30+150*p)).toFixed(1)+'px'));spread(1);
// 질문
const Q=[['임상','의사를 대신하나요?','아닙니다. 놓칠 수 있는 질환과 다음 검사를 정리해 주고, 진단과 치료는 담당 의사가 정합니다.'],['임상','CT가 없어도 되나요?','네. 흉부 X선, 혈액검사, 진료기록만 있으면 됩니다. CT가 필요한 환자를 골라내는 것이 목적입니다.'],['임상','어떤 병까지 다루나요?','일반 폐질환 53종, 관련 질환 51종, 희귀 폐질환 323종의 지식베이스를 갖췄습니다.'],['임상','왜 희귀질환은 따로 계산하나요?','흔한 병과 같은 줄에 세우면 희귀질환은 늘 아래로 밀립니다. 그래서 일반 질환은 순위로, 희귀질환은 의심 목록으로 따로 보여 줍니다.'],['임상','지금 병원에서 쓸 수 있나요?','지금은 연구와 교육용 시제품입니다. 시범 보급으로 임상 자료를 모은 뒤 식약처 디지털의료기기 허가를 받는 순서로 계획하고 있습니다.'],
['모델','X선 모델은 얼마나 정확한가요?','최종 모델의 14개 소견 평균 AUROC는 0.773입니다. 흉수 0.850, 폐부종 0.832가 가장 높습니다.'],['모델','왜 DenseNet-121인가요?','앞 층의 특징을 뒤 층까지 그대로 이어 줘서 희미한 선이나 그림자를 잃지 않습니다. 파라미터도 약 700만 개로 가벼워 운영비를 아낍니다.'],['모델','우도비가 무엇인가요?','어떤 증상이 그 병에서 보이는 빈도를 전체 질환에서 보이는 빈도로 나눈 값입니다. 기흉처럼 드문 증상이 맞으면 크게 오르고, 기침처럼 흔한 증상은 조금만 오릅니다.'],['모델','직접 해보기의 점수는 무엇인가요?','고른 소견의 우도비를 로그로 더한 값이며, 원리를 보여 주려고 만든 체험용입니다. 실제 엔진은 검사별 가중치와 유병률도 함께 반영하므로 순위가 다를 수 있습니다.'],
['언어모델','논문을 지어내지 않나요?','미리 정한 출처만 인용하게 하고, 소견서에 적힌 번호가 PubMed에 실제로 있는지 다시 조회합니다. 문헌의 해석은 의사가 확인합니다.'],['언어모델','같은 환자를 넣으면 같은 답이 나오나요?','언어모델의 온도를 0으로 고정해 흔들림을 줄였습니다. 외부 문헌이 새로 나오면 붙는 근거는 달라질 수 있습니다.'],['언어모델','환자 정보가 모델 학습에 쓰이나요?','Bedrock은 입력과 출력을 모델 학습에 쓰지 않는다고 밝히고 있습니다.'],
['기술','왜 서버를 계속 켜 두지 않나요?','외래가 있는 낮에만 요청이 몰리기 때문입니다. 호출이 없으면 비용도 없는 Lambda가 이 규모에 맞습니다.'],['기술','중간에 한 단계가 실패하면요?','자동으로 다시 시도하고, 그래도 안 되면 그 환자의 분석을 멈추고 알립니다. 일부만 끝난 결과를 완성본처럼 보여 주지 않습니다.'],['기술','병원 전산과 어떻게 연결되나요?','국제 표준인 FHIR와 SMART on FHIR를 씁니다. 공개 데모는 가상 환자 자료로 움직입니다.'],
['사업','한 건에 얼마가 드나요?','분석 원가를 약 280원으로 추정합니다.'],['사업','기존 X선 AI와 무엇이 다른가요?','X선 AI는 사진에 이상이 있는지 답합니다. Soo-Pul은 X선에 혈액검사와 진료기록을 더해 어떤 병을 의심하고 다음에 무엇을 검사할지 답합니다.']];
let qc='전체';const qr=()=>{const w=$('#qs').value.trim().toLowerCase();$('#qt').innerHTML=['전체',...new Set(Q.map(q=>q[0]))].map(c=>`<button class="chip" aria-pressed="${c===qc}" data-c="${c}">${c}</button>`).join('');const r=Q.filter(q=>(qc==='전체'||q[0]===qc)&&(!w||(q[1]+q[2]).toLowerCase().includes(w)));$('#ql').innerHTML=r.map((q,i)=>`<details ${w||!i?'open':''}><summary>${q[1]}</summary><p>${q[2]}</p></details>`).join('');$('#qe').hidden=!!r.length;ScrollTrigger.refresh()};
$('#qs').addEventListener('input',qr);$('#qt').addEventListener('click',e=>{const b=e.target.closest('button');if(b){qc=b.dataset.c;qr()}});
// 3D
const port=innerWidth<=900;let sc=null;try{sc=createScene($('#gl'),{mobile:port||touch,portrait:port,reduced});sc.pin(LAM,-1.75,1.15)}catch(e){console.warn('WebGL 없이 표시합니다')}
const on=new Set(),PR=[['되풀이되는 기흉',['HP:0002094','HP:0002107']],['유미흉과 신장 종양',['HP:0002094','HP:0002107','HP:0010310','HP:0006772']],['폐동맥 고혈압',['HP:0002094','HP:0002092','HP:0001635','HP:0012378']],['모두 지우기',[]]];let lead=-1;
$('#pre').innerHTML='<span class="src">예시</span>'+PR.map((p,i)=>`<button data-p="${i}">${p[0]}</button>`).join('');
$('#chips').innerHTML=K.f.map(([g])=>`<div class="grp"><b>${g}</b><div>${fs.map((f,i)=>f.g===g?`<button class="chip" data-i="${i}" aria-pressed="false">${esc(f.n)}</button>`:'').join('')}</div></div>`).join('');
const calc=()=>{$$('#chips .chip').forEach(b=>b.setAttribute('aria-pressed',on.has(+b.dataset.i)));const R=rank([...on]),mx=R[0]?.s||1,v=new Map(R.map((r,j)=>[r.k,j?.2+.5*(Math.max(r.s,0)/mx)**2:1]));lead=R[0]?R[0].k:-1;sc&&sc.setLeaves(i=>v.get(i)||.1);$('#tag').textContent=lead<0?'':nm(K.d[lead]);
$('#res').innerHTML=R.length?`<div><h3>가장 잘 맞는 희귀 폐질환</h3><small>원리 체험용이며 진단에 쓸 수 없습니다. 점수는 소견별 우도비의 로그 합입니다.</small></div>`+R.slice(0,3).map((r,i)=>`<div class="in-view">${row(esc(nm(K.d[r.k])),r.s.toFixed(1),Math.max(4,r.s/mx*100),!i)}<small>${r.m.map(esc).join(', ')}</small></div>`).join(''):'<div><h3>환자 소견을 골라 보세요</h3></div>'};
const preset=i=>{on.clear();PR[i][1].forEach(h=>on.add(ix(h)));calc()};$('#pre').addEventListener('click',e=>{const b=e.target.closest('button');if(b)preset(+b.dataset.p)});$('#chips').addEventListener('click',e=>{const b=e.target.closest('.chip');if(b){const i=+b.dataset.i;on.has(i)?on.delete(i):on.add(i);calc()}});preset(0);
// 장면 표: 화면이 지날 때마다 카메라와 모양을 섞는다
const P=innerWidth<=900,k=(a,b,c,o)=>({a,b,c,tr:a,x:0,y:0,ry:0,rx:0,z:13,cx:0,cy:0,foc:0,dim:1,...o});
const KF=P?{hero:k(1,0,0,{y:3,z:22}),dive:k(1,0,0,{y:.4,z:8,ry:.7,dim:.8}),three:k(0,1,0,{y:1.1,z:17.5,tr:0}),disc:k(0,0,1,{y:3.2,z:25,rx:.95}),s0:k(0,1,0,{y:1.75,x:2.35,z:14,tr:0}),s1:k(0,1,0,{y:1.75,z:14,tr:0}),s2:k(0,0,1,{y:4,z:25,rx:.8}),s3:k(0,0,1,{y:4,z:22,rx:1.2,ry:1}),s4:k(0,0,1,{y:5,z:18,rx:1,ry:-.666,foc:1}),s5:k(1,0,0,{y:4,z:24}),lab:k(1,0,0,{y:2.6,z:20}),off:k(1,0,0,{y:2.6,z:20}),end:k(1,0,0,{y:.2,z:19,dim:.6,tr:.45})}
:{hero:k(1,0,0,{x:2.95,y:-.4,z:12.3,ry:-.25}),dive:k(1,0,0,{x:2.35,y:-.5,z:5.4,ry:.75,dim:.8}),three:k(0,1,0,{y:-.05,z:15.5,tr:0}),disc:k(0,0,1,{x:3.9,y:-.2,z:14.5,rx:.85}),s0:k(0,1,0,{x:6.6,y:.05,z:10,ry:-.12,tr:0}),s1:k(0,1,0,{x:2.1,y:.05,z:9.2,ry:-.16,tr:0}),s2:k(0,0,1,{x:3.2,y:-.2,z:13,rx:.7}),s3:k(0,0,1,{x:3.2,y:0,z:11.5,rx:1.15,ry:1}),s4:k(0,0,1,{x:2.3,y:1.5,z:9.6,rx:.8,ry:-.666,foc:1}),s5:k(1,0,0,{x:2.9,y:-.3,z:13,ry:-.2}),lab:k(1,0,0,{x:innerWidth<1200?3.5:2.7,y:.35,z:13.6,ry:.1}),off:k(1,0,0,{x:2.7,y:.35,z:13.6}),end:k(1,0,0,{y:-.2,z:10.5,dim:.6,tr:.45})};
let marks=[];const measure=()=>{marks=$$('[data-k]').map(e=>{const r=e.getBoundingClientRect();return{k:e.dataset.k,c:r.top+scrollY+(e.dataset.k==='off'?innerHeight/2:Math.min(r.height,innerHeight*1.2)/2)}});marks.push(...marks.filter(m=>m.k==='off').map(m=>({k:'end',c:marks[marks.length-1].c-innerHeight*.7})));marks.sort((a,b)=>a.c-b.c)};
const cam=()=>{const m=scrollY+innerHeight/2;let i=0;while(i<marks.length-1&&marks[i+1].c<=m)i++;const A=KF[marks[i].k],B=KF[(marks[i+1]||marks[i]).k],d=(marks[i+1]?.c||m+1)-marks[i].c;let t=Math.max(0,Math.min(1,((m-marks[i].c)/d-.22)/.56));t=t*t*(3-2*t);for(const q in A)sc.tgt[q]=A[q]+(B[q]-A[q])*t};
// 움직임
let lenis=null;if(!reduced&&!touch){lenis=new Lenis({lerp:.11});lenis.on('scroll',ScrollTrigger.update);window.__lenis=lenis}
const go=(h,push)=>{const e=document.getElementById(h);if(!e)return;const y=e.id==='how'?e.getBoundingClientRect().top+scrollY+innerHeight*.12:e.getBoundingClientRect().top+scrollY-(/team|qna|evidence|tech|product|plan/.test(h)?0:0);lenis?lenis.scrollTo(y,{duration:1.3}):scrollTo(0,y);if(push)try{history.replaceState(null,'','#'+h)}catch(_){}};
document.addEventListener('click',e=>{const a=e.target.closest('a[href^="#"]');if(a){e.preventDefault();$('#nav').classList.remove('open');$('.menu').setAttribute('aria-expanded',false);go(a.getAttribute('href').slice(1),1)}});
$('.menu').addEventListener('click',()=>{const o=$('#nav').classList.toggle('open');$('.menu').setAttribute('aria-expanded',o);$('.top').classList.add('on')});
$('#dots').addEventListener('click',e=>{const b=e.target.closest('button');if(b){const m=marks.find(m=>m.k==='s'+b.dataset.i);const y=m.c-innerHeight/2;lenis?lenis.scrollTo(y):scrollTo(0,y)}});
const walk=$('#how'),secs=['how','try','product','evidence','tech','plan','qna','team'].map(i=>document.getElementById(i));
const ui=()=>{const y=scrollY;$('.top').classList.toggle('on',y>innerHeight*.6);$('.bar').style.transform=`scaleX(${y/Math.max(1,document.documentElement.scrollHeight-innerHeight)})`;
const r=walk.getBoundingClientRect();if(r.top<innerHeight&&r.bottom>0)step(Math.max(0,Math.min(5,Math.floor((innerHeight/2-(r.top+innerHeight))/(innerHeight*.8)))));
let c='';secs.forEach(s=>{if(s.getBoundingClientRect().top<innerHeight*.4)c=s.id});$$('#nav a').forEach(a=>a.getAttribute('href')==='#'+c?a.setAttribute('aria-current','true'):a.removeAttribute('aria-current'))};
if(!reduced){
 gsap.from('.hero .ln>span',{yPercent:110,duration:1.2,stagger:.13,ease:'power4.out',delay:.25});gsap.from('.hero .lead,.hero .btns',{opacity:0,y:24,duration:1,stagger:.15,delay:.9,ease:'power2.out'});
 $$('[data-n]').forEach(e=>{const v=+e.dataset.n,d=+e.dataset.d,o={v:v*.35};ScrollTrigger.create({trigger:e,start:'top 85%',once:true,onEnter:()=>gsap.to(o,{v,duration:1.5,ease:'power3.out',onUpdate:()=>e.textContent=o.v.toFixed(d),onComplete:()=>e.textContent=v.toFixed(d)})})});
 const mm=gsap.matchMedia();mm.add('(min-width:901px)',()=>{const s=(t,a,b)=>gsap.fromTo(t,a,{...b,ease:'none',scrollTrigger:{trigger:'.show',start:'top 95%',end:'center 48%',scrub:.6}});
 s('.f1',{rotateX:32,rotateY:-14,z:-260,y:150},{rotateX:0,rotateY:7,z:0,y:0});s('.f2',{rotateX:30,rotateY:16,z:-60,y:330},{rotateX:0,rotateY:-9,z:90,y:0});s('.rep',{rotateX:24,rotateY:-20,z:60,y:420},{rotateX:0,rotateY:5,z:170,y:0})});
 const sp={p:0};gsap.to(sp,{p:1,ease:'none',onUpdate:()=>spread(sp.p),scrollTrigger:{trigger:'.stg',start:'top 85%',end:'center 50%',scrub:.6}});
 gsap.fromTo('#road',{'--p':0},{'--p':1,ease:'none',scrollTrigger:{trigger:'#road',start:'top 85%',end:'top 35%',scrub:.5}});
 $$('#seg path').forEach((p,i)=>{const L=p.getTotalLength();gsap.fromTo(p,{strokeDasharray:L,strokeDashoffset:L,fillOpacity:0},{strokeDashoffset:0,fillOpacity:1,duration:1.8,delay:i*.25,ease:'power2.inOut',scrollTrigger:{trigger:'.ring',start:'top 75%'}})});
}
new IntersectionObserver((es,o)=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in-view');o.unobserve(e.target)}}),{threshold:.25}).observe($('.bars'));
if(sc){addEventListener('pointermove',e=>{if(e.pointerType!=='mouse')return;sc.ptr.on=1;sc.ptr.x=e.clientX/innerWidth*2-1;sc.ptr.y=e.clientY/innerHeight*2-1});
 const s=$('#spin');let d=null;s.addEventListener('pointerdown',e=>{d=[e.clientX,e.clientY];s.setPointerCapture(e.pointerId)});s.addEventListener('pointermove',e=>{if(!d)return;sc.drag.y+=(e.clientX-d[0])*.008;if(e.pointerType==='mouse')sc.drag.x=Math.max(-.7,Math.min(.7,sc.drag.x+(e.clientY-d[1])*.005));d=[e.clientX,e.clientY]});['pointerup','pointercancel'].forEach(n=>s.addEventListener(n,()=>d=null))}
let iw=0;const rs=()=>{if(sc)sc.size();iw=innerWidth;measure();ui()};addEventListener('resize',()=>{if(!touch||innerWidth!==iw)rs()});addEventListener('load',()=>{ScrollTrigger.refresh();measure()});new ResizeObserver(measure).observe($('main'));
qr();rs();if(location.hash.length>1)setTimeout(()=>go(location.hash.slice(1)),300);
const tag=$('#tag'),lab=$('#try'),cv=$$('.lite,.drk');let last=performance.now();
const paint=(now,force)=>{const dt=(now-last)/1000;last=now;if(!sc)return;const covered=cv.some(e=>{const r=e.getBoundingClientRect();return r.top<=0&&r.bottom>=innerHeight})||$('#evidence').getBoundingClientRect().top<=innerHeight*.2&&$('#team').getBoundingClientRect().bottom>=innerHeight;if(covered&&!force){$('#tag').style.opacity=0;return}cam();
 const r=lab.getBoundingClientRect(),inLab=r.top<innerHeight*.35&&r.bottom>innerHeight*.75;if(!inLab){sc.drag.x*=.94;sc.drag.y*=.94}sc.frame(dt);
 const onL=inLab&&lead>=0,onD=!inLab&&cs===4&&walk.getBoundingClientRect().bottom>innerHeight&&walk.getBoundingClientRect().top<0&&sc.cur.foc>.6;if(onL||onD){let[x,y]=onL?sc.leafScreen(lead):sc.lamScreen();if(onL&&P&&$('#spin').getBoundingClientRect().bottom<y+40){const z=$('#res').getBoundingClientRect().top<innerHeight-80;x=innerWidth/2;y=z?-99:innerHeight+2}if(onD)tag.textContent='LAM';else tag.textContent=nm(K.d[lead]);const w=tag.offsetWidth;tag.style.transform=`translate(${Math.max(8,Math.min(innerWidth-w-8,x-w/2))}px,${y-58}px)`;tag.style.opacity=1}else tag.style.opacity=0};
window.__sp={sc,cam,paint};
if(reduced&&sc){const f=()=>{for(let i=0;i<40;i++){cam();for(const q in sc.tgt)sc.cur[q]=sc.tgt[q]}paint(performance.now());requestAnimationFrame(f)};requestAnimationFrame(f);addEventListener('scroll',ui,{passive:true})}
else{gsap.ticker.lagSmoothing(0);gsap.ticker.add(()=>{const n=performance.now();lenis&&lenis.raf(n);if(!window.__hold)paint(n)});addEventListener('scroll',ui,{passive:true})}
