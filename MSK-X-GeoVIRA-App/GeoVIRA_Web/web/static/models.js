"use strict";
const byId = id => document.getElementById(id);
const roles = {med:"Read radiographs and draft findings", qwen:"Compose the report from reviewed inputs",openmed:"Optional image reader · manual use"};
const rows = new Map();
let pending = false, refreshing = false, version = 0, problem = "";
const mode = byId("mode");
byId("address").textContent = location.host;

function render(data) {
  const busy = pending || !!data.activity;
  mode.disabled = busy;
  mode.setAttribute("aria-checked", String(data.automatic));
  mode.textContent = data.automatic ? "On" : "Off";
  byId("explanation").textContent = data.automatic ?
    "Read starts MedGemma. Compose starts Qwen4. Each app-managed model is released after its request." :
    "Start the model you need below. It stays loaded until you stop it, switch models or quit Flask. Use automatic mode for feedback across both models.";
  const message = byId("message");
  message.classList.toggle("problem",!!problem);
  message.textContent = problem || data.activity || (pending ? "Updating…" : "Local language servers");
  for(const model of data.models){
    if(!rows.has(model.key)){
      const el = byId("row").content.firstElementChild.cloneNode(true);
      el.id = model.key;
      el.querySelector("h2").textContent = model.name;
      el.querySelector(".role").textContent = roles[model.key];
      el.querySelector(".mono").textContent = model.alias+" · 127.0.0.1:"+model.port;
      byId("models").append(el);
      rows.set(model.key,el);
    }
    const row = rows.get(model.key);
    const external = !model.owned && model.status!=="off";
    const button = row.querySelector("button");
    button.textContent = model.owned ? "Stop" : external ? "External" : "Start";
    button.setAttribute("aria-label",button.textContent+" "+model.name);
    button.classList.toggle("stop",model.owned);
    button.disabled = busy || external;
    button.onclick = () => change({action:model.owned?"stop":"start",key:model.key});
    row.querySelector(".dot").className = "dot "+({ready:"on",conflict:"off",loading:"checking"}[model.status]||"");
    row.querySelector("strong").textContent = {ready:"Ready",off:"Off",conflict:"Port conflict",loading:"Loading…"}[model.status];
    row.querySelector(".state small").textContent = model.error || (external ? "Started elsewhere" : model.owned ? "App managed" : "~/bin/"+model.launcher);
  }
}
async function refresh(){
  if(pending || refreshing) return;
  const id = version;
  refreshing = true;
  try {
    const [models,geo] = await Promise.all(["/api/models","/api/status"].map(async url=>{
      const response = await fetch(url,{cache:"no-store",signal:AbortSignal.timeout(6500)});
      if(!response.ok) throw Error("Local status unavailable.");
      return response.json();
    }));
    if(id!==version) return;
    render(models);
    byId("geo").textContent = geo.cobb_ready ? "Ready" : "Foot only";
    byId("geo").previousElementSibling.className = "dot on";
  } catch {
    if(id!==version) return;
    byId("message").textContent = "Cannot reach the local app. Check Flask and refresh.";
    byId("geo").textContent = "Unavailable";
    byId("geo").previousElementSibling.className = "dot off";
    byId("models").replaceChildren();
    rows.clear();
    mode.disabled = true;
  } finally { refreshing=false; }
}
async function change(body){
  if(pending) return;
  pending=true;
  version++;
  problem="";
  mode.disabled=true;
  rows.forEach(row=>row.querySelector("button").disabled=true);
  byId("message").textContent="Updating…";
  try {
    const response = await fetch("/api/models",{method:"POST",redirect:"error",
      headers:{"Content-Type":"application/json","X-GeoVIRA":"workbench"},body:JSON.stringify(body)});
    if(!response.ok) throw Error((await response.json()).error);
  } catch(error){ problem=error.message; }
  finally { pending=false; refresh(); }
}
mode.onclick = () => change({action:"mode",automatic:mode.getAttribute("aria-checked")!=="true"});
byId("refresh").onclick = () => {problem="";refresh();};
refresh();
setInterval(()=>{if(!document.hidden) refresh();},2000);
document.addEventListener("visibilitychange",refresh);
