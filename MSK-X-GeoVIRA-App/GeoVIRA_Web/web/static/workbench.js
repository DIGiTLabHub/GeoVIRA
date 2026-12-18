
(function(){
  "use strict";
  const SERVERS = {med:{online:null}, qwen:{online:null}};
  let automatic = true;
  var state = {
    current:null, prior:null,           // {name,size,w,h,dataUrl,url}
    findings:"", findingsEdited:false, findingsAt:null,
    report:"",   reportEdited:false,   reportAt:null, reportStale:false,
    busy:null,                          // "med" | "qwen" | "pipeline" | null
    abort:null, signed:null,            // {name, at, decision, comments}
    category:null,                      // MedGemma-detected: Spine | Foot | Other MSK | Non-MSK | Uncertain
    iteration:1, feedbackHistory:[],    // HITL loop: [{forRun, at, text}]
    measurements:{ cobb:"", cobbLevels:"", cobbDirection:"", footSide:"", hva:"", ima:"",
                   otherName:"", otherValue:"", run:"" }
  };
  function $(id){ return document.getElementById(id); }
  var els = {
    notes:$("notes"), exam:$("exam"), error:$("error-box"), runNote:$("run-note"),
    btnPipeline:$("btn-pipeline"), btnCancel:$("btn-cancel"), btnClear:$("btn-clear"),
    btnMed:$("btn-med"), btnQwen:$("btn-qwen"),
    btnEditMed:$("btn-edit-med"), btnEditQwen:$("btn-edit-qwen"),
    outMed:$("out-med"), outQwen:$("out-qwen"),
    editMed:$("edit-med"), editQwen:$("edit-qwen"),
    metaMed:$("meta-med"), metaQwen:$("meta-qwen"),
    thinkMedWrap:$("think-med-wrap"), thinkMed:$("think-med"),
    thinkQwenWrap:$("think-qwen-wrap"), thinkQwen:$("think-qwen"),
    stale:$("badge-stale"), reviewer:$("reviewer"), btnSignoff:$("btn-signoff"),
    clinicianComments:$("clinician-comments"), endorsement:$("endorsement"),
    categoryChip:$("category-chip"), geoCategory:$("geo-category"),
    geoSelect:$("geo-category-select"), measureSummary:$("measure-summary"),
    btnFeedback:$("btn-feedback"), runHistory:$("run-history"), iterationBadge:$("iteration-badge"),
    signedBox:$("signed-box"), signedText:$("signed-text"),
    btnDownload:$("btn-download"), btnCopy:$("btn-copy"), exportNote:$("export-note")
  };

  /* ---------------- category routing & GeoVIRA measurement ---------------- */
  function examCategory(){
    var v = els.exam.value;
    if(v.indexOf("Spine")===0) return "Spine";
    if(v.indexOf("Foot")===0) return "Foot";
    if(v.indexOf("Other MSK")===0) return "Other MSK";
    if(v.indexOf("MSK")===0) return null;              // auto: wait for MedGemma
    return "Non-MSK";
  }
  function effectiveCategory(){
    var override = els.geoSelect.value;
    if(override !== "auto") return override;
    if(state.category) return state.category;
    return examCategory();
  }
  function categorySource(){
    if(els.geoSelect.value !== "auto") return "manual selection"+(state.category ? " · findings indicate "+state.category : "");
    if(state.category) return "identified by MedGemma";
    if(examCategory()) return "from the exam type you selected — MedGemma will confirm";
    return null;
  }
  function protocolFor(cat){
    if(cat==="Spine") return "Cobb angle";
    if(cat==="Foot") return "HVA & IMA";
    if(cat==="Other MSK") return "other geometric quantity";
    return "no GeoVIRA angle protocol";
  }
  function parseCategory(text){
    var m = (text||"").match(/Category:\s*\**\s*(Spine|Foot|Other MSK|Non-MSK|Uncertain)\b/i);
    if(!m) return null;
    var v = m[1].toLowerCase();
    if(v==="spine") return "Spine";
    if(v==="foot") return "Foot";
    if(v==="other msk") return "Other MSK";
    if(v==="non-msk") return "Non-MSK";
    return "Uncertain";
  }
  function angleText(v){ return v===""||v===null||v===undefined ? null : v+"°"; }
  function measurementLines(){
    var m = state.measurements, cat = effectiveCategory(), lines = [];
    if(cat==="Spine"){
      if(m.cobb!=="") lines.push("Cobb angle: "+angleText(m.cobb)+
        (m.cobbLevels ? " ("+m.cobbLevels+")" : "")+
        (m.cobbDirection ? ", "+m.cobbDirection : ""));
      else if(m.cobbLevels || m.cobbDirection)
        lines.push("Cobb angle: not recorded yet"+
          (m.cobbLevels ? " ("+m.cobbLevels+")" : "")+
          (m.cobbDirection ? ", "+m.cobbDirection : ""));
    } else if(cat==="Foot"){
      var side = m.footSide ? m.footSide+" — " : "";
      if(m.hva!=="") lines.push(side+"HVA (hallux valgus angle): "+angleText(m.hva));
      if(m.ima!=="") lines.push(side+"IMA (intermetatarsal angle): "+angleText(m.ima));
    } else if(m.otherName || m.otherValue){
      lines.push((m.otherName||"Geometric quantity")+": "+(m.otherValue||"not recorded yet"));
    }
    return lines;
  }
  function hasMeasurement(){
    var m = state.measurements, cat = effectiveCategory();
    if(cat==="Spine") return m.cobb!=="";
    if(cat==="Foot") return m.hva!=="" && m.ima!=="";
    return !!(m.otherName && m.otherValue);
  }
  function measurementText(){
    var lines = measurementLines(), m = state.measurements;
    if(!lines.length) return null;
    return measurementSource()+"\n"+lines.join("\n") + (m.run ? "\nGeoVIRA run: "+m.run : "");
  }
  const renderViewer = createViewer($);
  let tasks = [];
  function routeConflict(){
    return !!(els.geoSelect.value==="auto" && examCategory() && state.category && examCategory()!==state.category);
  }
  function renderGeo(){
    var cat = effectiveCategory(), src = categorySource();
    if(state.route !== cat) {
      resetMeasurement();
      state.route = cat;
    }
    renderViewer(state.current,state.prediction);
    const task = taskForCategory(cat);
    $("angle-model").disabled = !!state.busy;
    $("measure").disabled = routeConflict() || !!state.busy || !state.current || !tasks.includes(task);
    $("measure").textContent = task && !tasks.includes(task) ? "Protocol offline · manual entry available" :
      task ? "Measure "+protocolFor(cat) : "Measure current image";
    $("geo-spine").classList.toggle("hidden", cat!=="Spine");
    $("geo-foot").classList.toggle("hidden", cat!=="Foot");
    $("geo-other").classList.toggle("hidden", !(cat==="Other MSK" || cat==="Non-MSK"));
    if(cat){
      els.geoCategory.innerHTML = '<div class="big">'+esc(cat)+' image → GeoVIRA: '+esc(protocolFor(cat))+"</div>"+
        "<div>Category "+esc(src||"")+".</div>";
    } else {
      els.geoCategory.innerHTML = '<div class="big">Category not identified yet</div>'+
        "<div>Run MedGemma in the left column — or set the category manually below.</div>";
    }
    const warning = $("route-warning");
    warning.classList.toggle("hidden",!routeConflict());
    if(routeConflict()) warning.textContent = "Exam specifies "+examCategory()+". Findings indicate "+state.category+". Check the image and select the category manually.";
    if(state.category){
      els.categoryChip.classList.remove("hidden");
      els.categoryChip.innerHTML = "<strong>MedGemma category: "+esc(state.category)+"</strong>"+
        (state.category==="Spine" ? " → GeoVIRA measures the <strong>Cobb angle</strong> (middle panel)."
        : state.category==="Foot" ? " → GeoVIRA measures <strong>HVA &amp; IMA</strong> (middle panel)."
        : " → no standard GeoVIRA angle protocol for this category.");
    } else {
      els.categoryChip.classList.add("hidden");
      els.categoryChip.innerHTML = "";
    }
    var lines = measurementLines(), m = state.measurements;
    var bad = invalidAngles();
    if(bad){
      els.measureSummary.className = "measure-summary";
      els.measureSummary.textContent = "Check the angle values — an angle should be between 0° and 180°.";
    } else if(lines.length){
      els.measureSummary.className = "measure-summary ready";
      els.measureSummary.innerHTML = '<span class="vals">'+lines.map(esc).join("<br>")+"</span>"+
        (hasMeasurement() ? "<br>Recorded — will be included in the Qwen4 report and export."
                          : "<br>Partially recorded — complete the remaining value(s) if GeoVIRA produced them.");
    } else {
      els.measureSummary.className = "measure-summary";
      els.measureSummary.textContent = cat
        ? "No GeoVIRA measurement recorded yet for this "+cat.toLowerCase()+" image."
        : "No GeoVIRA measurement recorded yet.";
    }
  }
  function taskForCategory(cat){
    return cat==="Foot" ? "foot" : cat==="Spine" ? "cobb" : null;
  }
  function resetMeasurement(){
    for(const key of Object.keys(state.measurements)) state.measurements[key] = "";
    document.querySelectorAll('[id^="m-"]').forEach(el => el.value="");
    state.prediction = null;
    $("measure-status").textContent = "";
  }
  function measurementSource(){
    if(!measurementLines().length) return "No measurement";
    const result = state.prediction;
    if(!result) return "Manual entry";
    return result.model+" · seed "+result.seed+" · "+result.device+
      (result.selected_vertebrae ? " · detector indices "+result.selected_vertebrae.join(", ") : "")+
      (result.edited ? " · edited by reviewer" : "");
  }
  function invalidAngles(){
    return ["cobb","hva","ima"].some(key => {
      const field = $("m-"+key);
      return !field.validity.valid;
    });
  }
  $("angle-model").addEventListener("change", () => {
    resetMeasurement();
    if(state.report) state.reportStale = true;
    invalidateSignoff();
    updateUI();
  });
  $("measure").addEventListener("click", async function(){
    const image = state.current, task = taskForCategory(effectiveCategory());
    if(!image || !task || state.busy) return;
    clearError();
    invalidateSignoff();
    if(state.report) state.reportStale = true;
    resetMeasurement();
    setBusy("measure");
    $("measure-status").textContent = "Measuring…";
    try {
      const result = await predictAngles(image.file, task, state.abort.signal);
      state.abort.signal.throwIfAborted();
      if(image !== state.current || task !== taskForCategory(effectiveCategory())) return;
      if(result.width !== image.w || result.height !== image.h) throw Error("Image dimensions disagree.");
      if(result.image_sha256 !== image.digest) throw Error("Measurement belongs to a different file.");
      result.measuredAt = new Date().toISOString();
      result.iteration = state.iteration;
      state.prediction = result;
      for(const key of task==="foot" ? ["hva","ima"] : ["cobb"]){
        state.measurements[key] = $("m-"+key).value = result.angles[key].toFixed(2);
      }
      $("measure-status").textContent = measurementSource()+". Check the landmarks and values.";
    } catch(error){
      $("measure-status").textContent = error.name==="AbortError" ? "Cancelled." : error.message;
    } finally { setBusy(null); }
  });
  [["m-cobb","cobb"],["m-cobb-levels","cobbLevels"],["m-cobb-direction","cobbDirection"],
   ["m-foot-side","footSide"],["m-hva","hva"],["m-ima","ima"],
   ["m-other-name","otherName"],["m-other-value","otherValue"],["m-run","run"]
  ].forEach(function(pair){
    $(pair[0]).addEventListener("input", function(){
      if(state.prediction && ["hva","ima","cobb"].includes(pair[1])){
        state.prediction.edited = true;
        $("measure-status").textContent = "Edited manually. Overlay shows the original prediction.";
      }
      state.measurements[pair[1]] = this.value.trim();
      if(state.report) state.reportStale = true;
      invalidateSignoff("GeoVIRA measurement changed after endorsement — please review and endorse again.");
      renderGeo(); updateUI();
    });
  });
  els.geoSelect.addEventListener("change", function(){
    if(state.report) state.reportStale = true;
    invalidateSignoff("Measurement category changed after endorsement — please review and endorse again.");
    renderGeo(); updateUI();
  });
  els.exam.addEventListener("change", function(){ resetOutputs(); updateUI(); });
  [els.clinicianComments,els.reviewer,els.endorsement].forEach(el =>
    el.addEventListener("input", () => { invalidateSignoff(); updateUI(); }));
  els.clinicianComments.addEventListener("input", function(){ updateUI(); });
  function renderHistory(){
    els.iterationBadge.textContent = "Run "+state.iteration+(state.iteration===1 ? " · initial" : " · after clinician feedback");
    var rows = ["Review "+state.iteration+
      (state.signed ? " · "+esc(state.signed.decision)+" · "+esc(state.signed.name) : " · awaiting decision")];
    state.feedbackHistory.forEach(function(f){
      rows.push("Feedback → Run "+f.forRun+" ("+f.at.toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"})+"): “"+esc(f.text)+"”");
    });
    els.runHistory.innerHTML = rows.join("<br>");
  }

  /* ---------------- markdown (small, safe) ---------------- */
  function esc(s){ return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }
  function inline(s){
    return esc(s)
      .replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\n]+)\*/g,"$1<em>$2</em>")
      .replace(/`([^`]+)`/g,"<code>$1</code>");
  }
  function renderMd(src){
    var lines = src.split(/\r?\n/), html = "", list = null, para = [];
    function flushPara(){ if(para.length){ html += "<p>"+para.map(inline).join("<br>")+"</p>"; para=[]; } }
    function closeList(){ if(list){ html += "</"+list+">"; list=null; } }
    for(var i=0;i<lines.length;i++){
      var line = lines[i], t = line.trim();
      if(!t){ flushPara(); closeList(); continue; }
      var h = t.match(/^(#{1,4})\s+(.*)$/);
      if(h){ flushPara(); closeList(); var lv=h[1].length; html += "<h"+lv+">"+inline(h[2])+"</h"+lv+">"; continue; }
      if(/^([-*_])(\s*\1){2,}$/.test(t)){ flushPara(); closeList(); html += "<hr>"; continue; }
      if(t.charAt(0)===">" ){ flushPara(); closeList(); html += "<blockquote>"+inline(t.replace(/^>\s?/,""))+"</blockquote>"; continue; }
      if(t.charAt(0)==="|" && t.charAt(t.length-1)==="|"){
        flushPara(); closeList();
        var cells = t.slice(1,-1).split("|").map(function(c){return c.trim();});
        if(cells.every(function(c){return /^:?-{2,}:?$/.test(c);})) continue;
        var tag = html.indexOf("<table>")>-1 && !/<\/table>\s*$/.test(html) ? "td" : "th";
        if(tag==="th") html += "<table>";
        html += "<tr>"+cells.map(function(c){return "<"+tag+">"+inline(c)+"</"+tag+">";}).join("")+"</tr>";
        var next = (lines[i+1]||"").trim();
        if(!(next.charAt(0)==="|" && next.charAt(next.length-1)==="|")) html += "</table>";
        continue;
      }
      var ul = t.match(/^[-*•]\s+(.*)$/), ol = t.match(/^\d+[.)]\s+(.*)$/);
      if(ul || ol){
        flushPara();
        var want = ul ? "ul" : "ol";
        if(list !== want){ closeList(); html += "<"+want+">"; list = want; }
        html += "<li>"+inline((ul||ol)[1])+"</li>";
        continue;
      }
      closeList(); para.push(t);
    }
    flushPara(); closeList();
    return html;
  }
  function showOutput(el, text, streaming){
    el.innerHTML = '<div class="md">'+renderMd(text)+(streaming?'<span class="cursor"></span>':"")+"</div>";
  }

  /* ---------------- server status ---------------- */
  let checkVersion = 0;
  async function checkLanguageModels(){
    const version = ++checkVersion;
    let data;
    try {
      const response = await fetch("/api/models",{cache:"no-store",signal:AbortSignal.timeout(6000)});
      if(response.ok) data = await response.json();
    } catch { /* Flask is unavailable */ }
    if(version!==checkVersion) return;
    if(data) automatic = data.automatic;
    for(const key of Object.keys(SERVERS)){
      const box = $("srv-"+key), model = data?.models.find(item => item.key===key);
      const onDemand = model?.status==="off" && data.automatic;
      SERVERS[key].online = model?.status==="ready" || onDemand;
      box.querySelector(".dot").className = "dot "+(model?.status==="ready" ? "on" :
        model?.status==="loading" ? "checking" : onDemand ? "" : "off");
      box.querySelector(".state").textContent = onDemand ? "on demand" : model?.status || "offline";
      box.title = model ? model.alias+" · "+model.port : "Check the local server";
    }
    updateUI();
  }
  async function checkServers(){
    checkLanguageModels();
    try {
      const response = await fetch("/api/status",{cache:"no-store",signal:AbortSignal.timeout(3000)});
      const data = await response.json();
      tasks = response.ok && data.ready && Array.isArray(data.tasks) ? data.tasks : [];
    } catch { tasks = []; }
    const box = $("srv-geo");
    box.querySelector(".dot").className = tasks.length ? "dot on" : "dot off";
    box.querySelector(".state").textContent = tasks.length===2 ? "ready" : tasks.length ? "foot only" : "offline";
    updateUI();
  }
  window.addEventListener("focus",checkServers);
  $("btn-refresh").addEventListener("click", checkServers);
  setInterval(function(){ if(!state.busy) checkServers(); }, 20000);

  /* ---------------- images ---------------- */
  function fmtSize(n){ return n>1048576 ? (n/1048576).toFixed(1)+" MB" : Math.max(1,Math.round(n/1024))+" KB"; }
  const versions = {current:0,prior:0};
  $("shuffle").onclick = async function(){
    this.disabled = true;
    try {
      const batches = await Promise.all(["foot","cobb"].map(async task=>{
        const buttons = [...document.querySelectorAll('[data-sample][data-task="'+task+'"]')];
        const items = await shuffledExamples(task, buttons.map(button=>button.dataset.sample));
        return buttons.map((button,i)=>({button, item:items[i]}));
      }));
      for(const {button,item} of batches.flat()){
        button.dataset.sample = item.id;
        const img = button.querySelector("img");
        img.src = "/api/example?task="+item.task+"&id="+item.id;
        button.replaceChildren(img,item.label);
      }
    } catch(error) { showError(error.message); }
    finally { this.disabled=false; }
  };
  document.querySelectorAll("[data-sample]").forEach(button => {
    button.onclick = async () => {
      const version = ++versions.current;
      const {task,sample} = button.dataset;
      try {
        const response = await fetch("/api/example?task="+task+"&id="+sample);
        if(!response.ok) throw Error("Could not load example.");
        const file = new File([await response.blob()],sample+".jpg",{type:"image/jpeg"});
        if(version===versions.current) handleFile(file,"current",task);
      } catch(error) { if(version===versions.current) showError(error.message); }
    };
  });
  function handleFile(file, slot, sampleTask){
    if(state.busy) return;
    if(!file) return;
    if(!["image/jpeg","image/png"].includes(file.type)){ showError("That file is not an image ("+(file.type||"unknown type")+"). Drop a PNG or JPEG study image."); return; }
    clearError();
    const version = ++versions[slot];
    var url = URL.createObjectURL(file);
    var img = new Image();
    img.onload = async function(){
      let digest;
      try {
        const hash = await crypto.subtle.digest("SHA-256",await file.arrayBuffer());
        digest = Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2,"0")).join("");
      } catch {
        URL.revokeObjectURL(url);
        showError("Image verification failed. Open the workbench on 127.0.0.1.");
        return;
      }
      if(state.busy || version!==versions[slot]){ URL.revokeObjectURL(url); return; }
      var maxDim = 2048, scale = Math.min(1, maxDim/Math.max(img.naturalWidth,img.naturalHeight));
      var w = Math.round(img.naturalWidth*scale), h = Math.round(img.naturalHeight*scale);
      var canvas = document.createElement("canvas"); canvas.width=w; canvas.height=h;
      var ctx = canvas.getContext("2d");
      ctx.fillStyle="#000"; ctx.fillRect(0,0,w,h);
      ctx.drawImage(img,0,0,w,h);
      var dataUrl = canvas.toDataURL("image/jpeg",0.92);
      if(state[slot] && state[slot].url) URL.revokeObjectURL(state[slot].url);
      if(slot==="current" && (state.current || sampleTask)) els.btnClear.click();
      else if(slot==="prior") resetOutputs();
      if(sampleTask) els.exam.value = sampleTask==="foot" ? "Foot X-ray" : "Spine X-ray";
      if(slot==="prior") document.querySelector(".extra").open = true;
      state[slot] = { file, digest, name:file.name, size:file.size, w:img.naturalWidth, h:img.naturalHeight, dataUrl:dataUrl, url:url };
      $("img-"+slot).src = url;
      $("img-"+slot).classList.remove("inverted");
      $("name-"+slot).textContent = file.name;
      $("dims-"+slot).textContent = img.naturalWidth+"×"+img.naturalHeight+" · "+fmtSize(file.size);
      $("drop-"+slot).classList.add("hidden");
      $("prev-"+slot).classList.remove("hidden");
      invalidateSignoff("Study image changed after endorsement — please review and endorse again.");
      updateUI();
    };
    img.onerror = function(){ URL.revokeObjectURL(url); showError("Could not read that image file. Try a PNG or JPEG export of the study."); };
    img.src = url;
  }
  function removeImage(slot){
    versions[slot]++;
    $("img-"+slot).removeAttribute("src");
    if(state[slot] && state[slot].url) URL.revokeObjectURL(state[slot].url);
    state[slot] = null;
    $("prev-"+slot).classList.add("hidden");
    $("drop-"+slot).classList.remove("hidden");
    $("file-"+slot).value = "";
    invalidateSignoff("Study image changed after endorsement — please review and endorse again.");
    updateUI();
  }
  ["current","prior"].forEach(function(slot){
    var drop = $("drop-"+slot), input = $("file-"+slot);
    drop.addEventListener("click", function(){ input.click(); });
    drop.addEventListener("keydown", function(e){ if(e.key==="Enter"||e.key===" "){ e.preventDefault(); input.click(); } });
    input.addEventListener("change", function(){ handleFile(input.files[0], slot); });
    ["dragenter","dragover"].forEach(function(ev){
      drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.add("over"); });
    });
    ["dragleave","drop"].forEach(function(ev){
      drop.addEventListener(ev, function(e){ e.preventDefault(); drop.classList.remove("over"); });
    });
    drop.addEventListener("drop", function(e){
      var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      handleFile(f, slot);
    });
  });
  document.addEventListener("paste", function(e){
    var items = (e.clipboardData && e.clipboardData.items) || [];
    for(var i=0;i<items.length;i++){
      if(items[i].type.indexOf("image/")===0){
        var f = items[i].getAsFile();
        if(f){ handleFile(f, state.current ? "prior" : "current"); }
        break;
      }
    }
  });
  document.querySelectorAll("[data-act]").forEach(function(btn){
    btn.addEventListener("click", function(){
      var slot = btn.getAttribute("data-slot"), act = btn.getAttribute("data-act");
      if(act==="remove" && !state.busy){
        if(slot==="current") els.btnClear.click();
        else { removeImage(slot); resetOutputs(); updateUI(); }
      }
      if(act==="invert") $("img-"+slot).classList.toggle("inverted");
      if(act==="zoom" && state[slot]){
        var lb = $("lightbox-img");
        lb.src = state[slot].url;
        lb.className = $("img-"+slot).classList.contains("inverted") ? "inverted" : "";
        $("lightbox").classList.add("show");
      }
    });
  });
  $("lightbox-close").addEventListener("click", function(){ $("lightbox").classList.remove("show"); });
  $("lightbox").addEventListener("click", function(e){ if(e.target===this) this.classList.remove("show"); });
  document.addEventListener("keydown", function(e){ if(e.key==="Escape") $("lightbox").classList.remove("show"); });

  /* ---------------- prompts ---------------- */
  function medMessages(){
    var exam = els.exam.value, notes = els.notes.value.trim();
    var sys = "You are MedGemma, a medical vision-language model assisting with research and education. " +
      "You describe what is visible in medical images carefully and honestly. You do not make definitive diagnoses; " +
      "you draft findings for a clinician to verify. State uncertainty plainly and never invent history, " +
      "measurements, or findings that are not visible.";
    var ask = "Examine this " + exam.toLowerCase() + " (first image: current study" +
      (state.prior ? "; second image: prior study for comparison" : "") + "). " +
      "This is run " + state.iteration + " of a human-in-the-loop MSK measurement workflow. " +
      "First identify the category of X-ray, because the category selects the geometric measurement " +
      "our GeoVIRA deep-learning model performs next: a spine image is measured for the Cobb angle; " +
      "a foot image is measured for HVA (hallux valgus angle) and IMA (intermetatarsal angle). " +
      "Then draft structured findings.\n\n" +
      "Use exactly these sections:\n" +
      "## Image category\n" +
      "Category: <exactly one of: Spine | Foot | Other MSK | Non-MSK | Uncertain>\n" +
      "Basis: the anatomy that determines the category, in one or two sentences.\n" +
      "GeoVIRA measurement indicated: <Cobb angle | HVA and IMA | none — no standard protocol for this category>\n" +
      "## Technique & limitations\nView/projection if determinable, image quality, and anything that limits interpretation.\n" +
      "## Findings\nSystematic description of what is visible (for spine: alignment and curvature, vertebral levels, disc spaces, soft tissues; for foot: metatarsals and phalanges, joint alignment including the first ray, soft tissues; for chest: lungs, pleura, heart and mediastinum, bones and soft tissues, any tubes/lines/devices). Describe location, size character, and density of any abnormality. Do not report angle measurements — GeoVIRA measures those; describe alignment qualitatively only. If a region looks unremarkable, say so briefly.\n" +
      (state.prior ? "## Comparison with prior\nWhat has changed, appeared, or resolved since the prior study.\n" : "") +
      "## Impression (draft)\nA short numbered list of the key findings, most important first, each with your confidence (high / moderate / low).\n" +
      "## Uncertainties\nAnything you cannot determine from this image and what additional view or information would help.\n\n" +
      "Rules: describe only what is visible; do not state a definitive diagnosis; do not recommend treatment; " +
      "if something could need urgent human attention, flag it neutrally as 'for prompt human review'.";
    if(notes){
      ask += "\n\nThe human reviewer provided these notes (their words, not findings — address their question if the image lets you, and say explicitly where you agree or disagree):\n\"\"\"\n"+notes+"\n\"\"\"";
    }
    if(state.feedbackHistory.length){
      ask += "\n\nCLINICIAN FEEDBACK FROM PREVIOUS RUN(S) — this re-run exists because of it. " +
        "Re-examine the image, re-check the category from scratch, and address every point explicitly: " +
        "state where you agree, where you disagree and why, and what you changed. Do not simply repeat the previous read.";
      state.feedbackHistory.forEach(function(f){
        ask += "\n\nFeedback that triggered run "+f.forRun+" (clinician's words):\n\"\"\"\n"+f.text+"\n\"\"\"";
      });
      var prevMeasure = measurementText();
      if(prevMeasure){
        ask += "\n\nGeoVIRA measurement recorded on the previous run (context only — do not copy it as your own finding; " +
          "say whether the image category still matches this measurement protocol):\n"+prevMeasure;
      }
    }
    var content = [{type:"text", text:ask}, {type:"image_url", image_url:{url:state.current.dataUrl}}];
    if(state.prior) content.push({type:"image_url", image_url:{url:state.prior.dataUrl}});
    return [{role:"system",content:sys},{role:"user",content:content}];
  }
  function qwenMessages(){
    var notes = els.notes.value.trim();
    var sys = "You are Qwen, composing a structured research report from another model's draft findings. " +
      "You have NOT seen the image. You must not introduce any finding, measurement, or diagnosis that is not in the " +
      "source material below. Use at most 300 words. Copy the recorded angles exactly with ° units. Never add reference values, cutoffs, normal ranges or new interpretations of angles. Every factual statement must be traceable: end each bullet with its source tag, " +
      "[MedGemma], [GeoVIRA], [Human notes], or [Clinician feedback]. If the sources conflict or are ambiguous, say so rather than resolving it silently.";
    var cat = effectiveCategory();
    var ask = "Compose the report to the clinician for this " + els.exam.value.toLowerCase() +
      " (run " + state.iteration + " of the human-in-the-loop workflow) from the source material only.\n\n" +
      "Use exactly these sections:\n" +
      "## Structured report\n**Exam:** … **Image category:** "+(cat||"not yet identified")+" ("+categorySource()+") **Technique & limitations:** … **Findings:** (bullets, each ending with a source tag) **GeoVIRA measurement:** (the recorded geometric measurement verbatim, tagged [GeoVIRA]; if none was recorded, state that the GeoVIRA measurement is still pending — do not estimate any angle) **Impression:** (numbered, each ending with a source tag, preserving MedGemma's confidence levels)\n" +
      "## Plain-language summary\n3–6 sentences a non-clinician can understand, without adding anything new and without stating a definitive diagnosis.\n" +
      "## Consistency check\nCheck the draft against itself, the human notes, the GeoVIRA measurement protocol for this category (spine → Cobb angle; foot → HVA and IMA), and any clinician feedback: list contradictions, unsupported statements, missing regions, category/measurement mismatches, or places where confidence seems overstated. If you find none, say 'No inconsistencies found' and briefly why. End with what the clinician should double-check on the image before endorsing.\n\n" +
      "--- SOURCE 1: MedGemma 2 category & draft findings (verbatim) ---\n" + state.findings + "\n--- END SOURCE 1 ---";
    var measure = measurementText();
    if(measure && (!state.prediction || state.prediction.edited)){
      ask = ask.replace("tagged [GeoVIRA]", "tagged [Human notes] and identified as manually entered or edited");
    }
    ask += "\n\n--- SOURCE 2: GeoVIRA geometric measurement ---\n" +
      (measure || "(No GeoVIRA measurement recorded yet for category: "+(cat||"unidentified")+".)") +
      "\n--- END SOURCE 2 ---";
    if(notes) ask += "\n\n--- SOURCE 3: Human reviewer notes (verbatim) ---\n" + notes + "\n--- END SOURCE 3 ---";
    else ask += "\n\n(No human notes were provided.)";
    if(state.feedbackHistory.length){
      ask += "\n\n--- SOURCE 4: Clinician feedback that triggered this run (verbatim) ---";
      state.feedbackHistory.forEach(function(f){
        ask += "\nFeedback for run "+f.forRun+": "+f.text;
      });
      ask += "\n--- END SOURCE 4 ---";
    }
    return [{role:"system",content:sys},{role:"user",content:ask}];
  }

  /* ---------------- llama-server call (streaming) ---------------- */
  async function chatStream(key, messages, temp, maxTokens, onText, onThink, signal){
    return fetch("/api/models", {
      method:"POST", redirect:"error",
      headers:{"Content-Type":"application/json","X-GeoVIRA":"workbench"},
      signal:signal,
      body:JSON.stringify({
        action:"chat", key,
        messages: messages,
        temperature: temp, top_p: 0.9, max_tokens: maxTokens,
        chat_template_kwargs:{enable_thinking:false},
        stream: true
      })
    }).then(function(res){
      if(!res.ok){
        return res.json().then(data=>{throw Error(data.error || "Model request failed.");});
      }
      var reader = res.body.getReader(), decoder = new TextDecoder(), buf = "";
      function pump(){
        return reader.read().then(function(r){
          if(r.done) throw Error("Incomplete model stream.");
          buf += decoder.decode(r.value, {stream:true});
          var lines = buf.split("\n"); buf = lines.pop();
          let complete = false;
          lines.forEach(function(line){
            line = line.trim();
            if(line===": loading" || line===": ready"){
              const name = key==="med" ? "MedGemma" : "Qwen4";
              $("activity-label").textContent = (line===": loading" ? "Loading " : "Running ")+name+"…";
              const box = $("srv-"+key);
              box.querySelector(".state").textContent = line===": loading" ? "loading" : "ready";
              box.querySelector(".dot").className = line===": loading" ? "dot checking" : "dot on";
            }
            if(line.indexOf("data:")!==0) return;
            var payload = line.slice(5).trim();
            if(payload==="[DONE]"){ complete=true; return; }
            if(!payload) return;
            try{
              var j = JSON.parse(payload);
              if(j.error) throw Error(typeof j.error==="string" ? j.error : "Model server error.");
              if(j.choices?.[0]?.finish_reason==="length") throw Error("Model output reached its token limit.");
              var d = j.choices && j.choices[0] && j.choices[0].delta;
              if(d){
                if(d.reasoning_content) onThink(d.reasoning_content);
                if(d.content) onText(d.content);
              }
            }catch(e){ if(e instanceof SyntaxError) throw Error("Invalid model stream."); throw e; }
          });
          if(!complete) return pump();
        });
      }
      return pump();
    });
  }
  function friendlyError(key, err){
    var name = key==="med" ? "MedGemma 2 (:8083)" : "Qwen4 (:8080)";
    if(err && err.name==="AbortError") return null;
    if(err instanceof TypeError){
      return "Lost contact with the local app. Check Flask and Manage models.";
    }
    return name+" error: "+(err && err.message ? err.message : String(err));
  }
  function showError(msg){ els.error.innerHTML = "<strong>Problem:</strong> "+esc(msg); els.error.classList.add("show"); }
  function clearError(){ els.error.classList.remove("show"); els.error.textContent=""; }

  /* ---------------- run steps ---------------- */
  function nowTime(){ return new Date().toLocaleTimeString([], {hour:"2-digit",minute:"2-digit",second:"2-digit"}); }
  function runStep(key){
    var isMed = key==="med";
    invalidateSignoff();
    state.reportStale = !!state.report;
    els.endorsement.selectedIndex = 0;
    if(isMed) state.findings = els.editMed.value = "";
    else state.report = els.editQwen.value = "";
    updateUI();
    var outEl = isMed?els.outMed:els.outQwen, metaEl = isMed?els.metaMed:els.metaQwen;
    var thinkWrap = isMed?els.thinkMedWrap:els.thinkQwenWrap, thinkEl = isMed?els.thinkMed:els.thinkQwen;
    var text = "", think = "", started = Date.now(), rafPending = false;
    thinkEl.textContent = ""; thinkWrap.classList.add("hidden");
    showOutput(outEl, "", true);
    metaEl.textContent = "generating… 0s";
    var ticker = setInterval(function(){
      metaEl.textContent = "generating… "+Math.round((Date.now()-started)/1000)+"s · "+text.length+" chars";
    }, 500);
    function scheduleRender(){
      if(rafPending) return; rafPending = true;
      requestAnimationFrame(function(){ if(!rafPending) return; rafPending=false; showOutput(outEl, text, true); });
    }
    $("activity-label").textContent = isMed ? "Preparing MedGemma…" : "Preparing Qwen4…";
    var messages = isMed ? medMessages() : qwenMessages();
    return chatStream(key, messages, isMed?0.2:0.3, isMed?3072:2200,
      function(chunk){ text += chunk; scheduleRender(); },
      function(chunk){ think += chunk; thinkWrap.classList.remove("hidden"); thinkEl.textContent = think; },
      state.abort.signal
    ).then(function(){
      clearInterval(ticker); rafPending=false;
      text = text.trim();
      if(!text) throw new Error("The model returned no text. It may still be loading, or the image format was rejected — try again, or check the llama-server Terminal for errors.");
      showOutput(outEl, text, false);
      var secs = ((Date.now()-started)/1000).toFixed(1);
      metaEl.textContent = nowTime()+" · "+secs+"s";
      if(isMed){
        state.findings = text; state.findingsEdited = false; state.findingsAt = new Date();
        state.category = parseCategory(text);
        els.editMed.value = text;
        if(state.report){ state.reportStale = true; }
        renderGeo();
      } else {
        state.report = text; state.reportEdited = false; state.reportAt = new Date(); state.reportStale = false;
        els.editQwen.value = text;
      }
      invalidateSignoff("New model output after endorsement — please review and endorse again.");
    }).catch(function(err){
      clearInterval(ticker); rafPending=false;
      if(isMed) state.category = null;
      var msg = friendlyError(key, err);
      if(msg===null){ /* user cancelled */
        metaEl.textContent = "stopped";
        outEl.textContent = "Generation cancelled. Run again.";
        throw { cancelled:true };
      }
      metaEl.textContent = "failed";
      outEl.innerHTML = '<div class="empty"><div class="big">No output</div>The request did not complete — see the message in the Study panel.</div>';
      showError(msg);
      checkLanguageModels();
      throw err;
    });
  }
  function setBusy(kind){
    state.busy = kind;
    if(kind){
      versions.current++;
      versions.prior++;
      state.abort = new AbortController();
      for(const button of [els.btnEditMed,els.btnEditQwen]){
        if(button.textContent==="Done editing") button.click();
      }
    }
    updateUI();
  }
  function runPipeline(){
    /* Initial step: MedGemma classifies + drafts. GeoVIRA entry (middle) and
       report composition (right) follow, so the measurement is in the report. */
    if(!state.current || state.busy) return;
    clearError(); setBusy("med");
    runStep("med")
      .catch(function(){})
      .then(function(){ setBusy(null); checkServers(); });
  }
  function runFeedback(){
    var text = els.clinicianComments.value.trim();
    if(!state.current || state.busy || !text) return;
    clearError();
    const oldCategory = effectiveCategory();
    state.feedbackHistory.push({ forRun: state.iteration+1, at: new Date(), text: text });
    state.iteration += 1;
    els.clinicianComments.value = "";
    invalidateSignoff("Clinician feedback sent — pipeline re-running for run "+state.iteration+". Endorse the updated report when satisfied.");
    setBusy("pipeline");
    runStep("med")
      .then(function(){
        if(routeConflict() || effectiveCategory()!==oldCategory || (taskForCategory(oldCategory) && !hasMeasurement())){
          $("measure-status").textContent = "Review the protocol and measure before composing a new report.";
          return;
        }
        if(!automatic && !SERVERS.qwen.online){
          $("measure-status").textContent = "Reread complete. Start Qwen4 in Manage models, then compose the report.";
          return;
        }
        return runStep("qwen");
      })
      .catch(function(){})
      .then(function(){ setBusy(null); checkServers(); });
  }
  function runSingle(key){
    if(state.busy) return;
    if(key==="med" && !state.current) return;
    if(key==="qwen" && els.btnQwen.disabled) return;
    clearError(); setBusy(key);
    runStep(key).catch(function(){}).then(function(){ setBusy(null); checkServers(); });
  }
  els.btnPipeline.addEventListener("click", runPipeline);
  els.btnFeedback.addEventListener("click", runFeedback);
  els.btnMed.addEventListener("click", function(){ runSingle("med"); });
  els.btnQwen.addEventListener("click", function(){ runSingle("qwen"); });
  els.btnCancel.addEventListener("click", function(){ if(state.abort) state.abort.abort(); });

  /* ---------------- editing ---------------- */
  function wireEdit(btn, area, out, apply){
    btn.addEventListener("click", function(){
      var editing = !area.classList.contains("hidden");
      if(editing){
        area.classList.add("hidden"); out.classList.remove("hidden");
        btn.textContent = btn.getAttribute("data-label");
      } else {
        area.classList.remove("hidden"); out.classList.add("hidden");
        btn.textContent = "Done editing";
        area.focus();
      }
    });
    area.addEventListener("input", function(){ apply(area.value); });
  }
  els.btnEditMed.setAttribute("data-label","Edit findings");
  els.btnEditQwen.setAttribute("data-label","Edit report");
  wireEdit(els.btnEditMed, els.editMed, els.outMed, function(v){
    state.findings = v; state.findingsEdited = true;
    state.category = parseCategory(v);
    showOutput(els.outMed, v, false);
    renderGeo();
    if(state.report) state.reportStale = true;
    invalidateSignoff("Findings edited after endorsement — please review and endorse again.");
    updateUI();
  });
  wireEdit(els.btnEditQwen, els.editQwen, els.outQwen, function(v){
    state.report = v; state.reportEdited = true;
    showOutput(els.outQwen, v, false);
    invalidateSignoff("Report edited after endorsement — please review and endorse again.");
    updateUI();
  });
  els.notes.addEventListener("input", function(){
    if(state.report) state.reportStale=true;
    updateUI();
    invalidateSignoff("Notes changed after endorsement — please review and endorse again.");
  });

  /* ---------------- sign-off & export ---------------- */
  function invalidateSignoff(reason){
    if(!state.signed) return;
    state.signed = null;
    els.signedBox.classList.remove("show");
    els.exportNote.textContent = reason || "Record a decision to unlock export.";
    updateUI();
  }
  els.btnSignoff.addEventListener("click", function(){
    if(els.btnSignoff.disabled) return;
    state.signed = { name: els.reviewer.value.trim() || "Unnamed reviewer", at: new Date(),
                     decision: els.endorsement.value, comments: els.clinicianComments.value.trim(),
                     run: state.iteration };
    els.signedText.textContent = state.signed.decision+" — "+state.signed.name+" · run "+state.signed.run+
      " · "+state.signed.at.toLocaleString()+
      (state.reportStale ? " — note: findings or measurement changed after this report was composed." : "");
    els.signedBox.classList.add("show");
    els.exportNote.textContent = "Ready to download. The file records who produced each part.";
    updateUI();
  });
  function buildMarkdown(){
    var lines = [];
    lines.push("# "+els.exam.value+" — MSK measurement research report (human-in-the-loop, run "+state.iteration+")");
    lines.push("");
    lines.push("> **Research use only.** Recorded decision — "+state.signed.decision);
    lines.push("");
    lines.push("## Provenance");
    lines.push("");
    lines.push("| Part | Produced by | When |");
    lines.push("|---|---|---|");
    lines.push("| Study image | Local file: "+(state.current?state.current.name:"—")+(state.prior?" · prior: "+state.prior.name:"")+" | — |");
    lines.push("| Image category | "+(effectiveCategory()||"not identified")+" ("+(categorySource()||"—")+") | — |");
    lines.push("| Draft findings | MedGemma 2 E4B via llama-server 127.0.0.1:8083"+(state.findingsEdited?" (then edited by human)":"")+" | "+(state.findingsAt?state.findingsAt.toLocaleString():"—")+" |");
    lines.push("| Geometric measurement | "+measurementSource()+" | — |");
    lines.push("| Report | Qwen4-35B via llama-server 127.0.0.1:8080"+(state.reportEdited?" (then edited by human)":"")+" | "+(state.reportAt?state.reportAt.toLocaleString():"—")+" |");
    lines.push("| Recorded decision | "+(state.signed?state.signed.decision+" — "+state.signed.name+" (run "+state.signed.run+")":"—")+" | "+(state.signed?state.signed.at.toLocaleString():"—")+" |");
    lines.push("");
    lines.push("## Study and measurement record", "");
    lines.push("- Current SHA-256: "+state.current.digest);
    if(state.prior) lines.push("- Prior SHA-256: "+state.prior.digest);
    const prediction = state.prediction;
    if(prediction){
      lines.push("- Measured on run "+prediction.iteration+" at "+prediction.measuredAt);
      lines.push("- Detector SHA-256: "+prediction.checkpoint_sha256.detector);
      for(const key of ["rage","fusion","encoder","config"]){
        const hash = prediction.checkpoint_sha256[key];
        if(hash) lines.push("- "+(key==="rage" ? "RAGE" : key)+" SHA-256: "+hash);
      }
      lines.push("- Original prediction (degrees): "+JSON.stringify(prediction.angles));
      lines.push("- Angle edited by reviewer: "+(prediction.edited ? "yes" : "no"));
    }
    lines.push("", "## Human notes (verbatim)");
    lines.push("");
    lines.push(els.notes.value.trim() || "_(none provided)_");
    lines.push("");
    lines.push("## MedGemma 2 category & draft findings (verbatim"+(state.findingsEdited?", as edited by human":"")+")");
    lines.push("");
    lines.push(state.findings || "_(none)_");
    lines.push("");
    lines.push("## GeoVIRA geometric measurement");
    lines.push("");
    lines.push(measurementText() || "_(no GeoVIRA measurement recorded)_");
    lines.push("");
    lines.push("## Qwen4 report to clinician"+(state.reportEdited?" (as edited by human)":""));
    lines.push("");
    lines.push(state.report || "_(none)_");
    lines.push("");
    lines.push("## Clinician feedback history (human-in-the-loop)");
    lines.push("");
    if(state.feedbackHistory.length){
      state.feedbackHistory.forEach(function(f){
        lines.push("- Feedback triggering run "+f.forRun+" ("+f.at.toLocaleString()+"): "+f.text);
      });
    } else lines.push("_(no feedback rounds)_");
    lines.push("");
    const discrepancy = checkDegrees(state.report,effectiveCategory(),state.measurements);
    if(discrepancy) lines.push("**Degree check:** "+discrepancy, "");
    lines.push("## Clinician comments & endorsement");
    lines.push("");
    lines.push(state.signed ? "**"+state.signed.decision+"** — "+state.signed.name+", "+state.signed.at.toLocaleString() : "_(not endorsed)_");
    lines.push("");
    lines.push((state.signed && state.signed.comments) || "_(no final comments)_");
    lines.push("");
    lines.push("---");
    lines.push("Generated locally: image and notes were sent only to 127.0.0.1 on this machine.");
    return lines.join("\n");
  }
  els.btnDownload.addEventListener("click", function(){
    if(!state.signed || state.reportStale || state.busy) return;
    var blob = new Blob([buildMarkdown()], {type:"text/markdown"});
    var a = document.createElement("a");
    var stamp = new Date().toISOString().slice(0,16).replace(/[:T]/g,"-");
    a.href = URL.createObjectURL(blob);
    a.download = "xray-report-"+stamp+".md";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function(){ URL.revokeObjectURL(a.href); }, 4000);
  });
  els.btnCopy.addEventListener("click", function(){
    if(!state.signed) return;
    var md = buildMarkdown();
    function done(){ els.btnCopy.textContent = "Copied"; setTimeout(function(){ els.btnCopy.textContent="Copy markdown"; },1600); }
    if(navigator.clipboard && navigator.clipboard.writeText){
      navigator.clipboard.writeText(md).then(done).catch(function(){ fallback(); });
    } else fallback();
    function fallback(){
      var ta = document.createElement("textarea");
      ta.value = md; ta.style.position="fixed"; ta.style.opacity="0";
      document.body.appendChild(ta); ta.select();
      try{ document.execCommand("copy"); done(); }catch(e){}
      ta.remove();
    }
  });

  /* ---------------- clear ---------------- */
  els.btnClear.addEventListener("click", function(){
    if(state.busy) return;
    removeImage("current"); removeImage("prior");
    els.notes.value = "";
    els.exam.selectedIndex = 0;
    document.querySelector(".extra").open=false;
    resetOutputs();
  });
  function resetOutputs(){
    resetMeasurement();
    els.endorsement.selectedIndex = 0;
    els.thinkMed.textContent = els.thinkQwen.textContent = "";
    els.signedText.textContent = "";
    $("lightbox-img").removeAttribute("src");
    for(const button of [els.btnEditMed,els.btnEditQwen]){
      if(button.textContent==="Done editing") button.click();
    }
    state.findings = ""; state.report = ""; state.findingsEdited = state.reportEdited = false;
    state.findingsAt = state.reportAt = null; state.reportStale = false;
    state.category = null; state.iteration = 1; state.feedbackHistory = [];
    els.geoSelect.value = "auto";
    els.clinicianComments.value = "";
    els.outMed.innerHTML = '<div class="empty"><div class="big">No category or findings yet</div>Run MedGemma and it will name the X-ray category first, then draft findings.</div>';
    els.outQwen.innerHTML = '<div class="empty"><div class="big">No report yet</div>Review the findings and measurements before composing the report.</div>';
    els.editMed.value = ""; els.editQwen.value = "";
    els.metaMed.textContent = ""; els.metaQwen.textContent = "";
    els.thinkMedWrap.classList.add("hidden"); els.thinkQwenWrap.classList.add("hidden");
    state.signed = null; els.signedBox.classList.remove("show");
    els.exportNote.textContent = "Record a decision to unlock export.";
    clearError(); updateUI();
  }

  /* ---------------- UI state ---------------- */
  function setStep(id, cls){ $(id).className = "step"+(cls?" "+cls:""); }
  function updateUI(){
    var busy = !!state.busy;
    document.querySelectorAll('input,textarea,select,[data-act="remove"]').forEach(el => el.disabled=busy);
    document.querySelectorAll("[data-sample]").forEach(el=>el.disabled=busy);
    $("activity").classList.toggle("hidden", !busy);
    if(!busy || !$("activity-label").textContent) $("activity-label").textContent = busy ? ({measure:"Measuring angles…",med:"Reading image…",qwen:"Drafting report…",pipeline:"Updating from feedback…"})[state.busy] : "";
    const medUnavailable = !automatic && !SERVERS.med.online;
    const qwenUnavailable = !automatic && !SERVERS.qwen.online;
    els.btnPipeline.disabled = busy || !state.current || medUnavailable;
    els.btnPipeline.textContent = medUnavailable ? "Start MedGemma in Manage models" : "Read with MedGemma";
    els.btnMed.disabled = busy || !state.current || medUnavailable;
    renderGeo();
    const pending = !!taskForCategory(effectiveCategory()) && !hasMeasurement();
    els.btnQwen.disabled = qwenUnavailable || routeConflict() || busy || !state.findings || pending || invalidAngles();
    els.btnQwen.title = pending ? "Complete the active angle protocol first" : "";
    els.btnQwen.textContent = routeConflict() ? "Confirm category first" : pending ? "Awaiting measurements" : qwenUnavailable ? "Start Qwen4 in Manage models" : "Compose report with Qwen4";
    els.btnCancel.classList.toggle("hidden", !busy);
    els.btnClear.disabled = busy;
    els.btnEditMed.classList.toggle("hidden", !state.findings || busy);
    els.btnEditQwen.classList.toggle("hidden", !state.report || busy);
    const mismatch = state.reportStale ? "" : checkDegrees(state.report,effectiveCategory(),state.measurements);
    $("angle-check").classList.toggle("hidden",!mismatch);
    $("angle-check").textContent = mismatch ? mismatch+". Correct the report before endorsement, or record a negative decision." : "";
    const rejected = els.endorsement.value.startsWith("Do not endorse");
    els.btnSignoff.disabled = routeConflict() || busy || pending || (!!mismatch && !rejected) || !els.endorsement.value || !state.report || state.reportStale || invalidAngles() || !els.clinicianComments.value.trim();
    els.btnFeedback.disabled = medUnavailable || busy || !state.report || invalidAngles() || !state.current || !els.clinicianComments.value.trim();
    els.btnDownload.disabled = !state.signed;
    els.btnCopy.disabled = !state.signed;
    els.stale.classList.toggle("hidden", !(state.report && state.reportStale));
    renderHistory();

    if(state.busy==="measure") els.runNote.textContent="Running GeoVIRA…";
    else if(busy) els.runNote.textContent = state.busy==="qwen" ? "Qwen4 is composing the report…" :
      state.busy==="med" ? "MedGemma is identifying the category and reading the image (run "+state.iteration+")…" :
      "Feedback loop running (run "+state.iteration+"): MedGemma re-reads with clinician feedback, then Qwen4 composes the updated report.";
    else if(!state.current) els.runNote.textContent = "Add a current study image to begin.";
    else if(SERVERS.med.online===false || SERVERS.qwen.online===false)
      els.runNote.textContent = "Open Manage models to check service status. Angle measurement works independently.";
    else if(!state.findings) els.runNote.textContent = "Ready. MedGemma identifies the category (spine → Cobb; foot → HVA/IMA) and drafts findings.";
    else if(!hasMeasurement()) els.runNote.textContent = "Category identified — record the GeoVIRA measurement in the middle panel, then compose the report.";
    else if(!state.report) els.runNote.textContent = "Measurement recorded — compose the report for the clinician.";
    else if(state.reportStale) els.runNote.textContent = "Inputs changed. Recompose before sign-off.";
    else if(!state.signed) els.runNote.textContent = "Report ready for the clinician: send feedback to re-run, or endorse when satisfied.";
    else els.runNote.textContent = "Review recorded on run "+state.iteration+". Download or copy the report.";

    setStep("step1", state.findings ? "done" : "active");
    setStep("step2", hasMeasurement() ? "done" : (state.findings ? "active" : ""));
    setStep("step3", state.report && !state.reportStale ? "done" : (state.findings ? "active" : ""));
    setStep("step4", state.signed ? "done" : (state.report ? "active" : ""));
  }

  checkServers();
  updateUI();
})();
