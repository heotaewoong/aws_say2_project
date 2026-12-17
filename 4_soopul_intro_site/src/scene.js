import * as THREE from 'three';
import {EffectComposer} from 'three/examples/jsm/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/examples/jsm/postprocessing/RenderPass.js';
import {UnrealBloomPass} from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/examples/jsm/postprocessing/OutputPass.js';

THREE.ColorManagement.enabled=false;let sd=11;const rnd=()=>{sd=sd*16807%2147483647;return sd/2147483647};
const LP=[[[330,150],[300,90,240,80,195,130],[130,205,85,330,78,450],[74,540,90,600,120,615],[170,625,250,590,310,560],[335,545,335,500,333,450],[331,380,345,330,345,280],[345,230,342,180,330,150]],
[[430,150],[460,90,520,80,565,130],[630,205,675,330,682,450],[686,540,670,600,640,615],[590,625,520,595,470,565],[450,550,470,520,462,490],[452,455,425,440,418,400],[412,350,416,230,430,150]]]
.map(p=>{const o=[];let [x,y]=p[0];p.slice(1).forEach(c=>{for(let i=0;i<26;i++){const t=i/26,u=1-t;o.push([((u*u*u*x+3*u*u*t*c[0]+3*u*t*t*c[2]+t*t*t*c[4])-380)/100,(345-(u*u*u*y+3*u*u*t*c[1]+3*u*t*t*c[3]+t*t*t*c[5]))/100])}x=c[4];y=c[5]});return o});
const inside=(P,x,y)=>{let r=false;for(let i=0,j=P.length-1;i<P.length;j=i++){const a=P[i],b=P[j];if((a[1]>y)!==(b[1]>y)&&x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])r=!r}return r};
const near=(P,x,y)=>{let d=1e9,e;for(const p of P){const q=(p[0]-x)**2+(p[1]-y)**2;if(q<d){d=q;e=p}}return[Math.sqrt(d),e]};
const RD=1.15,ZD=1.3;
const surf=(P,x,y)=>{const[d,e]=near(P,x,y),u=1-Math.min(d/RD,1),c=Math.sqrt(1-u*u),k=d||1;return{z:ZD*c,n:[(e[0]-x)/k*u,(e[1]-y)/k*u,c]}};
const box=[[-3.1,-.3],[.3,3.1]];

export function createScene(canvas,{mobile,portrait,reduced}){
  const R=new THREE.WebGLRenderer({canvas,antialias:mobile,powerPreference:'high-performance'});
  const BG=new THREE.Color('#04110c');R.setClearColor(BG);
  let pr=Math.min(devicePixelRatio||1,mobile?1.6:1.5);R.setPixelRatio(pr);
  R.toneMapping=THREE.NoToneMapping;R.outputColorSpace=THREE.LinearSRGBColorSpace;
  const S=new THREE.Scene(),cam=new THREE.PerspectiveCamera(35,1,.05,80),G=new THREE.Group();S.add(G);
  const N=mobile?17000:34000;
  // A: 숨 쉬는 폐 표면
  const A=new Float32Array(N*3),Nm=new Float32Array(N*3),B=new Float32Array(N*3),C=new Float32Array(N*3),cb=new Float32Array(N),cc=new Float32Array(N*2),rd=new Float32Array(N);
  for(let i=0;i<N;){const s=rnd()<.52?0:1,[a,b]=box[s],x=a+rnd()*(b-a),y=-2.75+rnd()*5.4;if(!inside(LP[s],x,y))continue;const q=surf(LP[s],x,y);if(rnd()>Math.min(1/q.n[2],5)/5)continue;const f=rnd()<.5?-1:1;A.set([x,y,q.z*f],i*3);Nm.set([q.n[0],q.n[1],q.n[2]*f],i*3);rd[i]=rnd();i++}
  // B: 진료기록, X선, 혈액검사 세 장
  const gap=portrait?2.35:4.3,sc=portrait?.62:1,rows=[];for(let r=0;r<15;r++)rows.push([.35+rnd()*.6,r%5===0]);
  for(let i=0;i<N;i++){const p=i%3;let x,y,h=0,z=(rnd()-.5)*.05;
    if(p!==1&&rnd()<.16||p===1&&rnd()<.1){const t=rnd()*4|0,u=rnd()*2-1;x=t<2?u*1.55:(t===2?-1.55:1.55);y=t<2?(t?2.05:-2.05):u*2.05;h=.15}
    else if(p===0){const r=rnd()*15|0,[w,k]=rows[r];x=-1.25+rnd()*2.5*w;y=1.7-r*.24+(rnd()-.5)*.075;h=k?1:.35}
    else if(p===1){const s=rnd()<.5?0:1,[a,b]=box[s];let X,Y;do{X=a+rnd()*(b-a);Y=-2.75+rnd()*5.4}while(!inside(LP[s],X,Y)||(rnd()>.28&&near(LP[s],X,Y)[0]>.16));
      if(rnd()<.34){const k=rnd()*8|0,t=rnd()*Math.PI,sg=rnd()<.5?-1:1;X=sg*(.25+Math.sin(t)*2.75);Y=2.1-k*.55+Math.cos(t)*.55-.2}
      x=X*.46;y=Y*.62;h=.3;if(Math.hypot(x-.75,y-.8)<.45)h=1}
    else{const r=rnd()*5|0;if(rnd()<.45){x=-1.25+rnd()*2.5;y=1.45-r*.72+(rnd()-.5)*.02;h=.12}else{const t=rnd();x=-1.25+t*2.5;y=1.45-r*.72+(Math.sin(t*9+r*2)*.13+Math.sin(t*23+r)*.06)*(r===2?2:1);h=r===2?1:.45}}
    B.set([(x+(p-1)*gap/sc)*sc,y*sc,z+(p===1?.5:0)],i*3);cb[i]=h}
  // C: 질환 427종 원반
  const D=427,per=N/D,LAM=236,lamPos=new THREE.Vector3();
  for(let i=0;i<N;i++){const k=Math.min(D-1,i/per|0),r=.215*Math.sqrt(k+1.5),t=k*2.399963,q=.012+.06*Math.pow(rnd(),.6),a=rnd()*6.283,b=Math.acos(2*rnd()-1);const X=r*Math.cos(t),Z=r*Math.sin(t),Y=Math.cos(r*1.3)*.28;if(k===LAM)lamPos.set(X,Y,Z);
    C.set([X+q*Math.sin(b)*Math.cos(a),Y+q*Math.cos(b),Z+q*Math.sin(b)*Math.sin(a)],i*3);cc.set([k<53?0:k<104?1:2,k===LAM?1:0],i*2)}
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(A,3));[['nrm',Nm,3],['pb',B,3],['pc',C,3],['cb',cb,1],['cc',cc,2],['rd',rd,1]].forEach(([n,a,s])=>g.setAttribute(n,new THREE.BufferAttribute(a,s)));
  const U={t:{value:0},w:{value:new THREE.Vector3(1,0,0)},br:{value:0},px:{value:1},foc:{value:0},intro:{value:reduced?1:0},dim:{value:1},ptr:{value:new THREE.Vector3(99,99,0)}};
  const pm=new THREE.ShaderMaterial({uniforms:U,transparent:true,depthWrite:false,blending:THREE.AdditiveBlending,vertexShader:`
attribute vec3 nrm,pb,pc;attribute float cb,rd;attribute vec2 cc;uniform float t,br,px,foc,intro,dim;uniform vec3 w,ptr;varying vec3 vc;varying float va;
vec3 sw(vec3 p){return vec3(sin(p.y*1.7+t*.5)+cos(p.z*2.1-t*.3),sin(p.z*1.9+t*.4)+cos(p.x*1.6+t*.35),sin(p.x*2.2-t*.45)+cos(p.y*1.8+t*.25));}
void main(){vec3 a=position+nrm*(.05+.075*br)+nrm*.03*sin(position.y*5.-t*1.6);
vec3 p=a*w.x+pb*w.y+pc*w.z;float mx=4.*(w.x*w.y+w.y*w.z+w.x*w.z);
p+=sw(p+rd*4.)*mx*(.25+rd*.55);
float I=clamp(intro*1.7-rd*.7,0.,1.);I=I*I*(3.-2.*I);p+=(1.-I)*(normalize(position+vec3(.01))*(2.+rd*7.)+sw(position*.7)*1.6);
vec4 W=modelMatrix*vec4(p,1.);vec2 dv=W.xy-ptr.xy;float pd=exp(-dot(dv,dv)*2.2)*w.x;W.xyz+=vec3(normalize(dv+.001)*.22,.25)*pd;
vec4 v=viewMatrix*W;gl_Position=projectionMatrix*v;
vec3 nn=normalize(normalMatrix*nrm);float fr=pow(1.-abs(dot(nn,normalize(v.xyz))),1.6);
vec3 green=vec3(.30,.78,.60),pink=vec3(1.,.50,.44),mist=vec3(.80,.96,.89);
vec3 ca=mix(green*.6,mist,fr*.7)+pink*pd*1.3;float aa=.2+fr*.8+pd*.5;
vec3 cB=mix(green,cb>.9?pink:mist,smoothstep(.2,1.,cb));float ab=.28+cb*.5;
vec3 cC=cc.x<.5?mist:(cc.x<1.5?green:pink*.82);float ac=.72;float hi=cc.y*foc;cC=mix(cC,vec3(1.,.72,.66),hi);ac=mix(ac*(1.-.72*foc*(1.-cc.y)),1.,hi);
vc=ca*w.x+cB*w.y+cC*w.z;va=(aa*w.x+ab*w.y+ac*w.z)*dim*mix(.25,1.,I);
gl_PointSize=px*(1.35+rd*1.5+w.z*.9+pd*1.5+hi*2.5*w.z)*(10.5/-v.z);}`,fragmentShader:`varying vec3 vc;varying float va;void main(){float d=length(gl_PointCoord-.5);if(d>.5)discard;gl_FragColor=vec4(vc,va*smoothstep(.5,.12,d));}`});
  const cloud=new THREE.Points(g,pm);cloud.frustumCulled=false;G.add(cloud);
  // 기관지 나무
  const pts=[0,1].map(s=>{const n=s?151:172,o=[];while(o.length<n){let best,bd=-1;for(let k=0;k<10;){const[a,b]=box[s],x=a+rnd()*(b-a),y=-2.7+rnd()*5.2;if(!inside(LP[s],x,y))continue;const q=surf(LP[s],x,y);if(q.z<.5)continue;k++;const z=(rnd()*2-1)*q.z*.82,d=Math.min(1e9,...o.map(v=>(v.x-x)**2+(v.y-y)**2+(v.z-z)**2));if(d>bd){bd=d;best=new THREE.Vector3(x*.97,y*.97,z)}}o.push(best)}return o});
  const vp=[],vn=[],vt=[],ix=[];const tube=(a,m,b,r0,r1,t0,t1,seg=6)=>{const cv=new THREE.QuadraticBezierCurve3(a,m,b),ra=7,base=vp.length/3;let up=new THREE.Vector3(.3,.2,1).normalize();for(let i=0;i<=seg;i++){const u=i/seg,p=cv.getPoint(u),T=cv.getTangent(u).normalize(),X=new THREE.Vector3().crossVectors(up,T).normalize(),Y=new THREE.Vector3().crossVectors(T,X),r=r0+(r1-r0)*u;for(let j=0;j<ra;j++){const q=j/ra*6.2832,n=X.clone().multiplyScalar(Math.cos(q)).addScaledVector(Y,Math.sin(q));vp.push(p.x+n.x*r,p.y+n.y*r,p.z+n.z*r);vn.push(n.x,n.y,n.z);vt.push(t0+(t1-t0)*u)}}for(let i=0;i<seg;i++)for(let j=0;j<ra;j++){const k=base+i*ra+j,l=base+i*ra+(j+1)%ra;ix.push(k,l,k+ra,l,l+ra,k+ra)}};
  const V=(x,y,z=0)=>new THREE.Vector3(x,y,z),rad=n=>.0095*Math.pow(n,.56)+.004;
  const grow=(P,s,dir,t,r)=>{if(P.length===1){tube(s,s.clone().addScaledVector(dir,s.distanceTo(P[0])*.4),P[0],r,.005,t,t+s.distanceTo(P[0]),4);return}
    const bb=new THREE.Box3().setFromPoints(P),z=bb.getSize(V(0,0)),ax=z.x>z.y&&z.x>z.z?'x':z.y>z.z?'y':'z',Q=[...P].sort((a,b)=>a[ax]-b[ax]),m=Q.length>>1;
    [Q.slice(0,m),Q.slice(m)].forEach(H=>{const c=H.reduce((a,p)=>a.add(p),V(0,0)).divideScalar(H.length),e=s.clone().lerp(c,H.length>40?.45:.52),L=s.distanceTo(e),mid=s.clone().addScaledVector(dir,L*.5),r1=Math.min(r*.94,rad(H.length));tube(s,mid,e,r,r1,t,t+L);grow(H,e,e.clone().sub(mid).normalize(),t+L,r1)})};
  for(let i=0;i<26;i++)tube(V(0,3.9-i*.1),V(0,3.85-i*.1),V(0,3.8-i*.1),i%2?.135:.118,i%2?.118:.135,-2.5+i*.1,-2.4+i*.1,1);
  const car=V(0,1.32),lb=V(-.66,.72,.02),rb=V(.66,.72,.02);tube(car,V(-.08,1.02),lb,.12,.1,.1,1);tube(car,V(.08,1.02),rb,.12,.1,.1,1);
  grow(pts[0],lb,V(-.8,-.6).normalize(),1,.1);grow(pts[1],rb,V(.8,-.6).normalize(),1,.1);
  const tg=new THREE.BufferGeometry();tg.setAttribute('position',new THREE.Float32BufferAttribute(vp,3));tg.setAttribute('normal',new THREE.Float32BufferAttribute(vn,3));tg.setAttribute('pt',new THREE.Float32BufferAttribute(vt,1));tg.setIndex(ix);
  const TU={t:U.t,op:{value:1},gr:{value:reduced?1:0}};
  const tree=new THREE.Mesh(tg,new THREE.ShaderMaterial({uniforms:TU,transparent:true,vertexShader:`attribute float pt;varying float vt;varying vec3 n,v;void main(){vt=pt;n=normalize(normalMatrix*normal);vec4 p=modelViewMatrix*vec4(position,1.);v=normalize(-p.xyz);gl_Position=projectionMatrix*p;}`,fragmentShader:`uniform float t,op,gr;varying float vt;varying vec3 n,v;void main(){if(vt>-2.6+gr*9.)discard;vec3 N=normalize(n);float f=pow(1.-max(dot(N,v),0.),2.),l=.35+.65*max(dot(N,normalize(vec3(-.4,.8,.6))),0.);float q=fract(vt*.16-t*.16);float pulse=smoothstep(.86,1.,q)+smoothstep(.06,0.,q);vec3 c=mix(vec3(.16,.42,.32),vec3(.42,.47,.40),smoothstep(2.2,5.2,vt))*l+vec3(.45,.85,.70)*f*.55+vec3(1.,.62,.55)*pulse*.3;gl_FragColor=vec4(c,op);}`}));G.add(tree);
  // 잎 323개
  const lv=[...pts[0],...pts[1]],ord=lv.map((p,i)=>[rnd(),i]).sort((a,b)=>a[0]-b[0]).map(x=>lv[x[1]]);
  const lg=new THREE.BufferGeometry(),lp=new Float32Array(323*3),ls=new Float32Array(323).fill(.12),lt=new Float32Array(323).fill(.12);
  const setLeaf=()=>{ord.forEach((p,i)=>lp.set([p.x,p.y,p.z],i*3))};setLeaf();
  lg.setAttribute('position',new THREE.BufferAttribute(lp,3));lg.setAttribute('s',new THREE.BufferAttribute(ls,1));
  const leaves=new THREE.Points(lg,new THREE.ShaderMaterial({uniforms:{px:U.px,op:TU.op,gr:TU.gr},transparent:true,depthWrite:false,depthTest:false,blending:THREE.AdditiveBlending,vertexShader:`attribute float s;uniform float px,gr;varying float k;void main(){k=s;vec4 p=modelViewMatrix*vec4(position,1.);gl_Position=projectionMatrix*p;gl_PointSize=px*(7.+78.*s*s+16.*s)*(10.5/-p.z)*smoothstep(.55,1.,gr);}`,fragmentShader:`uniform float op;varying float k;void main(){float d=length(gl_PointCoord-.5)*2.;if(d>1.)discard;float core=smoothstep(.3,.2,d),halo=pow(1.-d,2.4);vec3 c=mix(vec3(.45,.80,.66),vec3(1.,.55,.48),smoothstep(.13,.3,k));gl_FragColor=vec4(mix(c,vec3(1.,.93,.9),core*smoothstep(.5,1.,k)),(core*.85+halo*.6)*op*(.45+.55*smoothstep(.1,.6,k)));}`}));leaves.frustumCulled=false;G.add(leaves);
  const gl=new THREE.Mesh(new THREE.PlaneGeometry(17,15),new THREE.ShaderMaterial({uniforms:{t:U.t,o:U.br,d:U.dim},transparent:true,depthWrite:false,depthTest:false,vertexShader:'varying vec2 u;void main(){u=uv*2.-1.;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'uniform float o,d;varying vec2 u;void main(){float r=length(u);float a=pow(max(1.-r,0.),2.2);vec3 c=mix(vec3(.05,.30,.21),vec3(.34,.15,.12),smoothstep(.45,-.35,u.y+.35)*.45);float n=fract(sin(dot(gl_FragCoord.xy,vec2(12.9,78.2)))*43758.5)/160.;gl_FragColor=vec4(c+n,a*(.55+.14*o)*d);}'}));gl.renderOrder=-2;gl.position.z=-3;S.add(gl);
  // 멀리 떠다니는 포자
  const dn=mobile?220:520,dp=new Float32Array(dn*3);for(let i=0;i<dn;i++)dp.set([(rnd()-.5)*26,(rnd()-.5)*16,-9+rnd()*15],i*3);const dg=new THREE.BufferGeometry();dg.setAttribute('position',new THREE.BufferAttribute(dp,3));const dust=new THREE.Points(dg,new THREE.PointsMaterial({color:'#7fd0ad',size:.028,transparent:true,opacity:.42,depthWrite:false,blending:THREE.AdditiveBlending}));S.add(dust);
  let comp,bloom;if(!mobile){comp=new EffectComposer(R,new THREE.WebGLRenderTarget(256,256,{type:THREE.HalfFloatType,samples:2}));comp.addPass(new RenderPass(S,cam));bloom=new UnrealBloomPass(new THREE.Vector2(256,256),.42,.65,.4);comp.addPass(bloom);comp.addPass(new OutputPass());}
  const cur={a:1,b:0,c:0,tr:1,x:0,y:0,ry:0,rx:0,z:13,cx:0,cy:0,foc:0,dim:1},tgt={...cur},ptr={x:0,y:0,on:0},drag={y:0,x:0};
  let W=1,H=1;const size=()=>{W=canvas.clientWidth;H=canvas.clientHeight;R.setPixelRatio(pr);R.setSize(W,H,false);if(comp){comp.setPixelRatio(pr);comp.setSize(W,H);bloom.setSize(W*pr/2,H*pr/2)}cam.aspect=W/H;cam.updateProjectionMatrix();U.px.value=pr*H/900*1.25};size();
  let T=0,Tr=0,acc=0,fr=0,lev=0;const degrade=()=>{lev++;if(lev===1){pr=Math.min(pr,1);size()}else if(lev===2){if(comp)bloom.enabled=false}else if(lev===3){pr=.75;size();g.setDrawRange(0,N>>1)}};const tmp=new THREE.Vector3();let lead=-1;
  let spin=0;const frame=(dt)=>{if(!window.__hold&&dt<.6){acc+=dt;fr++;if(acc>.9&&fr>2){if(acc/fr>.03&&lev<3)degrade();acc=fr=0}}Tr+=Math.min(dt,.5);dt=Math.min(dt,.1);T+=dt;if(tgt.foc>.05||cur.c<.05){const z=Math.round(spin/6.28319)*6.28319;spin+=(z-spin)*(1-Math.exp(-dt*3))}else spin+=dt*.05;U.t.value=reduced?0:T;const k=1-Math.exp(-dt*5);for(const q in cur)cur[q]+=(tgt[q]-cur[q])*(q==='z'?k*.8:k);
    const b=reduced?0:Math.sin(T*1.15);U.br.value=b*.5+.5;U.w.value.set(cur.a,cur.b,cur.c);U.foc.value=cur.foc;U.dim.value=cur.dim;TU.op.value=cur.tr;tree.visible=leaves.visible=cur.tr>.02;
    if(!reduced){U.intro.value=Math.min(1,Tr/2.3);TU.gr.value=Math.min(1,Math.max(0,(Tr-.3)/2.3))}
    G.scale.setScalar(1+.014*b);gl.position.set(cur.x,cur.y,-3);G.position.set(cur.x,cur.y,0);G.rotation.set(cur.rx+drag.x+(reduced?0:ptr.y*.06),cur.ry+drag.y+(reduced?0:ptr.x*.14+Math.sin(T*.22)*.16*cur.a+spin),0);
    cam.position.set(cur.cx,cur.cy,cur.z);cam.lookAt(cur.cx,cur.cy,-40);dust.rotation.y=T*.012;dust.position.y=Math.sin(T*.2)*.3;
    for(let i=0;i<323;i++)ls[i]+=(lt[i]-ls[i])*k;lg.attributes.s.needsUpdate=true;
    if(ptr.on){tmp.set(ptr.x,-ptr.y,.5).unproject(cam).sub(cam.position).normalize();const q=-cam.position.z/tmp.z;U.ptr.value.set(cam.position.x+tmp.x*q,cam.position.y+tmp.y*q,0)}
    comp?comp.render():R.render(S,cam);
    };
  const leafScreen=i=>{tmp.copy(ord[i]).applyMatrix4(G.matrixWorld).project(cam);return[(tmp.x+1)/2*W,(1-tmp.y)/2*H]};
  const pin=(i,x,y)=>{const j=ord.reduce((b,p,n)=>p.z>.1&&(p.x-x)**2+(p.y-y)**2<(ord[b].x-x)**2+(ord[b].y-y)**2?n:b,0);[ord[i],ord[j]]=[ord[j],ord[i]];setLeaf();lg.attributes.position.needsUpdate=true};
  return{frame,size,tgt,cur,ptr,drag,leafScreen,setLeaves:f=>{for(let i=0;i<323;i++)lt[i]=f(i)},pin,lamPos,lamScreen:()=>{tmp.copy(lamPos).applyMatrix4(G.matrixWorld).project(cam);return[(tmp.x+1)/2*W,(1-tmp.y)/2*H]}};
}
