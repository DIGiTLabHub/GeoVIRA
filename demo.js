'use strict';
const $ = id => document.getElementById(id);
const colors=['#ffa84a','#30ebc8','#90adff'];
const titles={latent:'Latent',aligned:'Aligned',global:'Global',rage:'RAGE · geometry only'};
const angleNames={cobb:'Cobb angle',hva:'Hallux valgus angle (HVA)',ima:'Intermetatarsal angle (IMA)'};
const tabs=[...$('tabs').children];
const studies=[...window.CASES].sort((a,b)=>a.id.localeCompare(b.id));
const saved=new Map();
let current,state,zoom=1,overlay=true;
const defaultModel=()=>current.task==='cobb'?'latent':'aligned';
const model=()=>current.models[state.model];
const keys=()=>current.task==='cobb'?['cobb']:['hva','ima'];
const estimates=m=>Object.fromEntries(keys().map(k=>[k,current.models[m].angles[k].toFixed(2)]));
const summary=vals=>keys().map(k=>(k==='cobb'?'Cobb':k.toUpperCase())+' '+vals[k]+'°').join(' · ');
const normalize=t=>t.replace(/\r\n?/g,'\n').trim();

function page(index){
 tabs.forEach((tab,i)=>{
  tab.setAttribute('aria-pressed',i===index);
  $(['read','angles','draft'][i]).hidden=i!==index;
 });
 if(index===2) check();
}
tabs.forEach((tab,i)=>tab.onclick=()=>page(i));
$('measure').onclick=()=>page(1);
$('compose').onclick=()=>page(2);

function choose(c){
 current=c;
 if(!saved.has(c.id))saved.set(c.id,{
  findings:c.findings,model:defaultModel(),values:estimates(defaultModel()),
  report:c.report,revision:null
 });
 state=saved.get(c.id);
 for(const b of $('cases').children)b.setAttribute('aria-pressed',b.dataset.id===c.id);
 $('name').textContent=c.label+' · '+(c.task==='cobb'?'Cobb':'HVA / IMA');
 $('image').setAttribute('aria-label',c.label+' radiograph');
 $('film').setAttribute('href',c.image);
 $('model').replaceChildren(...Object.entries(titles).map(([id,name])=>new Option(name+(id===defaultModel()?' · paper choice':''),id)));
 $('model').value=state.model;
 $('findings').value=state.findings;
 $('report').value=state.report;
 $('measure').textContent=c.task==='cobb'?'Measure Cobb angle →':'Measure HVA and IMA →';
 $('correct').hidden=normalize(c.findings)===normalize(c.reviewed);
 reading();fields();page(0);magnify(1);
 $('findings').scrollTop=$('report').scrollTop=0;
}
function reading(){
 const original=normalize(state.findings)===normalize(current.findings);
 const reviewed=normalize(state.findings)===normalize(current.reviewed);
 $('source').textContent=(original?'Saved MedGemma findings':reviewed?'Example edit':'Your findings')+' · editable';
 $('correct').disabled=reviewed;
 $('original').disabled=original;
 $('advice').className=original&&!reviewed?'alert':'';
 $('advice').textContent=original&&!reviewed?
   'MedGemma labeled this spine study “Other MSK.” Compare it with the image, then edit the findings or use the example correction.':
   'Verify the findings against the image. Changes here cannot regenerate the saved Qwen4 report.';
 check();
}
$('findings').oninput=e=>{state.findings=e.target.value;reading()};
function fillFindings(t){$('findings').value=state.findings=t;$('findings').scrollTop=0;reading()}
$('original').onclick=()=>fillFindings(current.findings);
$('correct').onclick=()=>fillFindings(current.reviewed);

function fields(){
 $('values').replaceChildren();
 for(const k of keys()){
  const label=document.createElement('label'),input=document.createElement('input');
  label.htmlFor=input.id=k;
  label.textContent=angleNames[k]+' (°)';
  input.type='number';input.step='any';input.min=0;input.max=180;input.required=true;
  input.value=state.values[k];
  input.oninput=()=>{state.values[k]=input.value;check()};
  $('values').append(label,input);
 }
 $('details').textContent='Saved prediction · '+summary(estimates(state.model))+
  '. Seed '+model().seed+'. '+(current.task==='cobb'?'Detector indices '+model().selected_vertebrae.join(' and ')+'. ':'')+
  'Changing models restores the selected estimates.';
 draw();check();
}
$('model').onchange=()=>{state.model=$('model').value;state.values=estimates(state.model);fields()};
$('reset').onclick=()=>{state.values=estimates(state.model);fields()};

function draw(){
 const m=model(),spine=current.task==='cobb',points=m.landmarks;
 $('image').setAttribute('viewBox','0 0 '+m.width+' '+m.height);
 $('film').setAttribute('width',m.width);$('film').setAttribute('height',m.height);
 $('marks').replaceChildren();$('legend').replaceChildren();
 const add=(tag,attrs)=>{
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [attr,v] of Object.entries(attrs))el.setAttribute(attr,v);
  $('marks').append(el);
 };
 const size=Math.max(m.width,m.height);
 const groups=spine?['Upper corners','Lower corners']:['Axis 1','Axis 2','Axis 3'];
 groups.forEach((label,i)=>{
  const span=document.createElement('span');span.textContent=label;span.style.setProperty('--dot',colors[i]);$('legend').append(span);
  const stroke={stroke:colors[i],'stroke-width':size*.0028,fill:'none'};
  if(spine)add('polygon',{...stroke,points:[0,1,3,2].map(j=>points[i*4+j].join(',')).join(' ')});
  const [a,b]=spine?m.primitives[i]:points.slice(2*i,2*i+2);
  add('line',{...stroke,x1:a[0],y1:a[1],x2:b[0],y2:b[1]});
 });
 points.forEach(([cx,cy],i)=>add('circle',{cx,cy,r:size*.006,fill:colors[Math.floor(i/(spine?4:2))],stroke:'#142532','stroke-width':size*.001}));
}
function magnify(z){
 const frame=$('frame');
 const x=(frame.scrollLeft+frame.clientWidth/2)/frame.scrollWidth,y=(frame.scrollTop+frame.clientHeight/2)/frame.scrollHeight;
 zoom=z;
 $('image').style.width=$('image').style.height=z*100+'%';
 $('fit').textContent=z*100+'%';
 $('minus').disabled=z<=1;$('plus').disabled=z>=4;
 frame.scrollLeft=x*frame.scrollWidth-frame.clientWidth/2;
 frame.scrollTop=y*frame.scrollHeight-frame.clientHeight/2;
}
$('fit').onclick=()=>magnify(1);
$('plus').onclick=()=>magnify(zoom+.5);
$('minus').onclick=()=>magnify(zoom-.5);
$('overlay').onclick=()=>{
 overlay=!overlay;
 $('overlay').setAttribute('aria-pressed',overlay);
 $('marks').style.display=overlay?'':'none';
 $('legend').style.visibility=overlay?'visible':'hidden';
};
$('expand').onclick=()=>{
 const big=$('viewer').classList.toggle('big');
 $('expand').textContent=big?'✕  Close':'⛶  Expand';
 document.querySelectorAll('header,aside,article,footer').forEach(el=>el.inert=big);
 magnify(1);
};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('viewer').classList.contains('big'))$('expand').click()});

const signature=()=>JSON.stringify([normalize(state.findings),state.model,keys().map(k=>Number(state.values[k]))]);
function check(){
 const valid=keys().every(k=>$(k)?.checkValidity())&&normalize(state.findings)&&normalize(state.report);
 const base=estimates(defaultModel());
 const match=normalize(state.findings)===normalize(current.reviewed)&&state.model===defaultModel()&&keys().every(k=>Number(state.values[k])===Number(base[k]));
 const edited=normalize(state.report)!==normalize(current.report);
 const degrees=[...state.report.matchAll(/(-?\d+(?:\.\d+)?)\s*°/g)].map(m=>Number(m[1]));
 const expected=keys().map(k=>Number(state.values[k]));
 const mismatch=expected.some(n=>!degrees.includes(n))||degrees.some(n=>!expected.includes(n));
 const stale=edited?state.revision!==signature():!match;
 $('basis').textContent='Saved Qwen4 input · '+(current.reviewed===current.findings?'Original findings':'Example edit')+' and '+titles[defaultModel()]+' estimates ('+summary(base)+').';
 $('warning').className=stale||mismatch||!valid?'alert':'';
 $('warning').textContent=!valid?'Enter findings, valid angles (0–180°) and report text before downloading.':
  stale?'Inputs differ. Revise the draft before downloading. Current values · '+titles[state.model]+' · '+summary(state.values)+'.':
  mismatch?'Check the degree values in the report. Include each current angle with a ° symbol and remove outdated values. Current measurements · '+summary(state.values)+'.':
  edited?'Manually edited. Check the wording and every angle before download.':
  current.id==='cobb-1'?'Qwen4 attributes the example edit to MedGemma. Correct the source before relying on the draft.':'Inputs match the saved run. Verify all statements and measurements.';
 $('reportLabel').textContent=edited?'Your report · editable':'Saved report · editable';
 $('download').disabled=!!stale||mismatch||!valid;
 $('restore').disabled=state.report===current.report;
}
$('report').oninput=e=>{state.report=e.target.value;state.revision=signature();check()};
$('restore').onclick=()=>{$('report').value=state.report=current.report;state.revision=null;check()};
$('download').onclick=()=>{
 check();if($('download').disabled)return;
 const text=['# GeoVIRA · '+current.label,'Research demonstration only. No clinical endorsement. Precomputed outputs from a selected example.',
 '## Current findings',state.findings,'## Current measurements',model().model+' · seed '+model().seed+' · '+summary(state.values),
 'Saved estimate · '+summary(estimates(state.model)),$('basis').textContent,
 '## '+(normalize(state.report)===normalize(current.report)?'Saved Qwen4 draft':'Manually edited draft'),state.report].join('\n\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/markdown'}));
 a.download='GeoVIRA-'+current.id+'.md';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
const video=$('video').querySelector('video');
$('watch').onclick=()=>{$('video').showModal();video.play().catch(()=>{})};
$('close').onclick=()=>$('video').close();
$('video').onclose=()=>video.pause();

for(const c of studies){
 const b=document.createElement('button'),img=document.createElement('img'),name=document.createElement('div'),info=document.createElement('span');
 b.dataset.id=c.id;img.src=c.image;img.alt='';name.textContent=c.label;info.textContent=c.task==='cobb'?'Cobb':'HVA / IMA';
 name.append(info);b.append(img,name);b.onclick=()=>choose(c);$('cases').append(b);
}
choose(studies[0]);

const bibText=document.querySelector('#citation code').textContent+'\n';
$('bib').href='data:application/x-bibtex;charset=utf-8,'+encodeURIComponent(bibText);
function showCitation(copyFailed){
 $('copy-help').hidden=!copyFailed;
 $('citation').showModal();
}
$('view-citation').onclick=()=>showCitation(false);
let copyTimer;
$('cite').onclick=async()=>{
 const bubble=$('copy-status');
 clearTimeout(copyTimer);
 bubble.textContent='';
 try {
  await navigator.clipboard.writeText(bibText);
  bubble.textContent='BibTeX copied!';
  copyTimer=setTimeout(()=>{bubble.textContent=''},2200);
 } catch {
  showCitation(true);
 }
};
