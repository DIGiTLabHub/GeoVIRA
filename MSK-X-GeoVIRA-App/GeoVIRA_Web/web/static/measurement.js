async function shuffledExamples(task, current) {
  const params = new URLSearchParams({task, shuffle:"1"});
  for (const id of current) params.append("exclude",id);
  const response = await fetch("/api/examples?"+params,{cache:"no-store"});
  if (!response.ok) throw Error("Could not shuffle examples. Check the local server.");
  return (await response.json()).examples;
}

async function predictAngles(file, task, signal) {
  const body = new FormData();
  body.append('image', file);
  body.append('task', task);
  const choice = document.getElementById('angle-model').value;
  const expected = choice === 'paper' ? (task === 'foot' ? 'aligned' : 'latent') : choice;
  body.append('interface', choice);
  const response = await fetch('/api/predict', {method:'POST', body, signal});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || 'Measurement failed.');
  const keys = task === 'foot' ? ['hva', 'ima'] : ['cobb'];
  if (data.interface !== expected || data.task !== task || !keys.every(key => Number.isFinite(data.angles?.[key])) ||
      data.landmarks?.length !== (task === 'foot' ? 6 : 8)) {
    throw Error('Unexpected measurement response.');
  }
  return data;
}

function drawLandmarks(layer, data) {
  const mode = data.task;
  layer.replaceChildren();
  const ns = 'http://www.w3.org/2000/svg', colors = ['#eeae6c','#68d2b3','#9aaff4'];
  const add = (type,attributes) => { const el=document.createElementNS(ns,type); for(const [key,value] of Object.entries(attributes))el.setAttribute(key,value); layer.appendChild(el); return el; };
  if (mode === 'cobb') {
    for(let group=0;group<2;group++) {
      const points=data.landmarks.slice(group*4,group*4+4);
      add('polygon',{points:[0,1,3,2].map(i=>points[i].join(',')).join(' '),fill:'none',stroke:colors[group],'stroke-width':1.5,'vector-effect':'non-scaling-stroke'});
      const [a,b]=data.primitives[group]; add('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:colors[group]});
    }
  } else {
    for(let axis=0;axis<3;axis++) {const [a,b]=data.landmarks.slice(axis*2,axis*2+2);add('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:colors[axis]});}
  }
  data.landmarks.forEach((point,index)=>{
    const color=colors[Math.floor(index/(mode==='cobb'?4:2))];
    add('circle',{cx:point[0],cy:point[1],r:Math.max(data.width,data.height)*.006,fill:color});
    if(mode==='cobb'){const label=add('text',{x:point[0]+Math.max(data.width,data.height)*.009,y:point[1]-Math.max(data.width,data.height)*.008,fill:color,'font-size':Math.max(data.width,data.height)*.018,stroke:'#10232e','stroke-width':Math.max(data.width,data.height)*.001,'paint-order':'stroke'});label.textContent=String(index+1);}
  });
}
