const $ = id => document.getElementById(id);
const fileInput = $('file-input');
let file = null, imageURL = null, result = null, busy = false, mode = 'foot', cobbReady = false, imageWidth = 0, imageHeight = 0, selectedExample = null, imageLoadVersion = 0;
const examplesByTask = {foot: [], cobb: []};
const show = (id, yes) => $(id).classList.toggle('hidden', !yes);
function message(text, error = false) { $('status').textContent = text; $('status').classList.toggle('error', error); }
function clearResults() { result = null; $('cobb').textContent = '—'; $('hva').textContent = '—'; $('ima').textContent = '—'; $('axis-layer').replaceChildren(); $('show-axes').disabled = true; show('download', false); $('result-note').textContent = 'Ready when you are.'; updateExampleReference(); }
function clearImage() {
  imageLoadVersion++;
  if (imageURL) URL.revokeObjectURL(imageURL);
  imageURL = null; file = null; selectedExample = null;
  imageWidth = 0; imageHeight = 0; fileInput.value = '';
  for (const attribute of ['href', 'width', 'height']) $('xray-image').removeAttribute(attribute);
  $('image-stage').removeAttribute('viewBox');
  $('file-meta').textContent = 'No image selected';
  show('image-stage', false); show('replace', false); show('empty-state', true);
  show('scan-overlay', false); clearResults(); $('analyze').disabled = true;
}
function selectFile(next, exampleInfo = null) {
  if (busy) return;
  if (!next || !['image/jpeg', 'image/png'].includes(next.type)) { message('Choose a JPG or PNG image.', true); return; }
  if (next.size > 16 * 1024 * 1024) { message('Image must be smaller than 16 MB.', true); return; }
  const loadVersion = ++imageLoadVersion;
  const nextURL = URL.createObjectURL(next), img = new Image();
  img.onload = () => {
    if (busy || loadVersion !== imageLoadVersion) { URL.revokeObjectURL(nextURL); return; }
    if (imageURL) URL.revokeObjectURL(imageURL);
    imageURL = nextURL; file = next; selectedExample = exampleInfo; imageWidth = img.naturalWidth; imageHeight = img.naturalHeight; clearResults();
    $('image-stage').setAttribute('viewBox', `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
    $('xray-image').setAttribute('href', imageURL);
    $('xray-image').setAttribute('width', img.naturalWidth); $('xray-image').setAttribute('height', img.naturalHeight);
    $('file-meta').textContent = `${next.name} · ${img.naturalWidth} × ${img.naturalHeight}`;
    show('empty-state', false); show('image-stage', true); show('replace', true);
    $('analyze').disabled = false; updateReadiness();
  };
  img.onerror = () => { URL.revokeObjectURL(nextURL); if (loadVersion === imageLoadVersion) message('This image could not be opened.', true); };
  img.src = nextURL;
}
$('choose').onclick = $('replace').onclick = () => { if (!busy) fileInput.click(); };
fileInput.onchange = () => { selectFile(fileInput.files[0]); fileInput.value = ''; };
['dragenter','dragover'].forEach(name => $('drop-zone').addEventListener(name, e => { e.preventDefault(); if (!busy) $('drop-zone').classList.add('dragging'); }));
['dragleave','drop'].forEach(name => $('drop-zone').addEventListener(name, e => { e.preventDefault(); $('drop-zone').classList.remove('dragging'); }));
$('drop-zone').addEventListener('drop', e => selectFile(e.dataTransfer.files[0]));
$('example').onclick = async () => {
  if (busy) return;
  if (!examplesByTask[mode].length) await loadExampleGallery();
  if (examplesByTask[mode].length) await chooseExample(examplesByTask[mode][0]);
};
$('analyze').onclick = async () => {
  if (!file || busy || (mode === 'cobb' && !cobbReady)) return;
  imageLoadVersion++; busy = true; $('angle-model').disabled = true; clearResults(); $('analyze').disabled = true; $('replace').disabled = true; $('mode-foot').disabled = true; $('mode-cobb').disabled = true;
  $('analyze').textContent = 'Measuring…'; show('scan-overlay', true); message(mode === 'foot' ? 'Running the trained detector and selected angle model.' : 'Detecting 68 corners, selecting 8, and predicting Cobb angle.');
  try {
    const data = await predictAngles(file, mode);
    result = data;
    if (mode === 'cobb') $('cobb').textContent = data.angles.cobb.toFixed(2);
    else { $('hva').textContent = data.angles.hva.toFixed(2); $('ima').textContent = data.angles.ima.toFixed(2); }
    drawLandmarks($('axis-layer'), data); updateExampleReference(data.angles);
    $('show-axes').disabled = false; $('axis-layer').style.display = $('show-axes').checked ? '' : 'none';
    $('result-note').textContent = data.model + ' · seed ' + data.seed + ' · degrees'; message(mode === 'cobb' ? 'Analysis complete. Eight predicted corners are shown.' : 'Analysis complete.'); show('download', true);
  } catch (error) { message(error.message || 'Unable to reach the local model server.', true); $('result-note').textContent = 'Try another image or measure again.'; }
  finally { busy = false; $('angle-model').disabled = false; $('analyze').disabled = !file || (mode === 'cobb' && !cobbReady); $('replace').disabled = false; $('mode-foot').disabled = false; $('mode-cobb').disabled = false; $('analyze').textContent = 'Measure angles'; show('scan-overlay', false); }
};
$('show-axes').onchange = () => { $('axis-layer').style.display = $('show-axes').checked ? '' : 'none'; };
$('download').onclick = () => {
  if (!result || !file) return;
  const quoted = value => '"' + String(value).replaceAll('"','""') + '"';
  const csv = 'filename,hva_deg,ima_deg,cobb_deg,model,seed\n' + [file.name,result.angles.hva ?? '',result.angles.ima ?? '',result.angles.cobb ?? '',result.model,result.seed ?? ''].map(quoted).join(',') + '\n';
  const url = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8;'}));
  const a = document.createElement('a'); a.href = url; a.download = 'geovira_measurements.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
};

function updateModelNote() {
  const choice = $('angle-model').value;
  const name = choice === 'paper' ? (mode === 'foot' ? 'GeoVIRA-Aligned' : 'GeoVIRA-Latent')
                                  : $('angle-model').selectedOptions[0].text;
  $('model-note').textContent = name + ' · seed 17';
}
$('angle-model').onchange = () => { clearResults(); updateModelNote(); updateReadiness(); };
updateModelNote();

function updateReadiness() {
  $('analyze').disabled = !file || (mode === 'cobb' && !cobbReady);
  if (mode === 'cobb' && !cobbReady) {
    $('result-note').textContent = 'Cobb automatic model is not loaded.';
    message('Load the paired Cobb detector and angle-model checkpoints to enable automatic measurement.');
  } else message(file ? 'Image ready. Select Measure angles.' : 'Select a JPG or PNG radiograph.');
}
function setMode(next) {
  if (busy || next === mode) return;
  mode = next; clearImage();
  for (const name of ['foot','cobb']) { $('mode-' + name).classList.toggle('selected', mode === name); $('mode-' + name).setAttribute('aria-pressed', String(mode === name)); }
  show('hva-card', mode === 'foot'); show('ima-card', mode === 'foot'); show('cobb-card', mode === 'cobb');
  $('measurement-title').textContent = mode === 'foot' ? 'HVA & IMA' : 'Cobb angle';
  $('upload-note').textContent = mode === 'foot' ? 'Drop a foot radiograph here or select one from your computer.' : 'Drop a spine radiograph here or select one from your computer.';
  $('task-footer').textContent = mode === 'foot' ? 'Foot · 6 predicted points' : 'Spine · 8 selected points';
  updateModelNote();
  $('process-note').innerHTML = '<span class="mini-label">HOW IT WORKS</span><p>' + (mode === 'foot' ? 'The landmark detector locates six endpoints. The selected model predicts HVA and IMA together.' : 'The detector predicts 68 vertebral corners. Auto-EV selects two vertebrae and their eight corners. The selected model uses those points to predict Cobb angle; the selected points are displayed on the image.') + '</p>';
  $('legend').innerHTML = mode === 'foot' ? '<span><i class="toe"></i>Great toe</span><span><i class="mt1"></i>MT1</span><span><i class="mt2"></i>MT2</span>' : '<span><i class="toe"></i>Upper vertebra · 4 points</span><span><i class="mt1"></i>Lower vertebra · 4 points</span>';
  updateReadiness(); loadExampleGallery();
}
$('mode-foot').onclick=()=>setMode('foot'); $('mode-cobb').onclick=()=>setMode('cobb');
fetch('/api/status').then(r=>r.json()).then(data=>{cobbReady=data.cobb_ready===true;updateReadiness();}).catch(()=>message('Unable to reach the local model server.',true));

function updateExampleReference(predicted = null) {
  show('reference-card', Boolean(selectedExample && selectedExample.task === mode));
  if (!selectedExample || selectedExample.task !== mode) return;
  const reference = selectedExample.reference_angles;
  $('reference-values').textContent = Object.entries(reference).map(([key,value]) => `${key.toUpperCase()} ${value.toFixed(2)}°`).join(' · ');
  $('example-errors').textContent = predicted ? 'Absolute error: ' + Object.entries(reference).map(([key,value]) => `${key.toUpperCase()} ${Math.abs(predicted[key]-value).toFixed(2)}°`).join(' · ') : 'Measure to compare with the reference.';
}
async function chooseExample(example) {
  if (busy) return;
  const task = mode, requestedVersion = imageLoadVersion;
  $('example').disabled = true;
  try {
    const response = await fetch('/api/example?task=' + task + '&id=' + encodeURIComponent(example.id));
    if (!response.ok) throw Error('The example could not be opened.');
    const blob = await response.blob();
    if (mode !== task || busy || requestedVersion !== imageLoadVersion) return;
    selectFile(new File([blob], example.source_identifier, {type:'image/jpeg'}), example);
  } catch(error) { message(error.message,true); }
  finally { $('example').disabled = false; }
}
let galleryVersion = 0;
$('shuffle').onclick = () => loadExampleGallery(true);
async function loadExampleGallery(shuffle = false) {
  const version = ++galleryVersion;
  $('shuffle').disabled = true;
  const task = mode, gallery = $('example-gallery');
  try {
    let items;
    if (shuffle) {
      items = await shuffledExamples(task, examplesByTask[task].map(item=>item.id));
    } else {
      gallery.textContent = 'Loading examples…';
      const response = await fetch('/api/examples?task=' + task);
      if (!response.ok) throw Error('Examples could not be loaded.');
      items = (await response.json()).examples;
    }
    if (version !== galleryVersion || mode !== task) return;
    examplesByTask[task] = items;
    gallery.replaceChildren();
    for (const example of items) {
      const button = document.createElement('button'); button.type='button'; button.className='example-tile';
      const image = document.createElement('img'); image.src='/api/example?task=' + task + '&id=' + encodeURIComponent(example.id); image.alt=example.label; image.loading='lazy';
      const label = document.createElement('strong'); label.textContent=example.label;
      const reference = document.createElement('span'); reference.textContent=Object.entries(example.reference_angles).map(([key,value])=>`${key.toUpperCase()} ${value.toFixed(1)}°`).join(' · ');
      button.append(image,label,reference); button.onclick=()=>chooseExample(example); gallery.appendChild(button);
    }
  } catch(error) { if(version===galleryVersion) message(error.message,true); }
  finally { if(version===galleryVersion) $("shuffle").disabled=false; }
}
loadExampleGallery();
