// Both the radiograph and the annotations share one original-pixel SVG viewBox.
function createViewer(get) {
  const frame = get("viewer"), viewport = get("viewport"), svg = get("overlay");
  const axes = get("axes"), scan = get("overlay-image"), toggle = get("toggle-axes");
  let current, prediction, zoom = 1;

  function resize(value) {
    const center = ["Left", "Top"].map((axis,i) => {
      const size = i ? "Height" : "Width";
      return (viewport["scroll"+axis] + viewport["client"+size]/2) / viewport["scroll"+size];
    });
    zoom = Math.min(6, Math.max(1, value));
    svg.style.width = svg.style.height = zoom*100+"%";
    viewport.scrollLeft = center[0]*viewport.scrollWidth - viewport.clientWidth/2;
    viewport.scrollTop = center[1]*viewport.scrollHeight - viewport.clientHeight/2;
    get("fit").textContent = Math.round(zoom*100)+"%";
    get("zoom-out").disabled = zoom===1;
    get("zoom-in").disabled = zoom===6 || !current;
    get("fit").disabled = !current;
  }
  function expand(on) {
    frame.classList.toggle("expanded",on);
    get("expand").textContent = on ? "Close" : "Expand";
    document.body.classList.toggle("viewing", on);
    resize(1);
  }
  get("zoom-in").onclick = () => resize(zoom+0.5);
  get("zoom-out").onclick = () => resize(zoom-0.5);
  get("fit").onclick = () => resize(1);
  get("expand").onclick = () => expand(!frame.classList.contains("expanded"));
  document.addEventListener("keydown", e => {
    if(e.key==="Escape" && frame.classList.contains("expanded")) expand(false);
  });
  toggle.onclick = () => toggle.setAttribute("aria-pressed",
    String(!axes.classList.toggle("hidden")));

  return function render(image, result) {
    if(image === current && prediction === result) return;
    current = image;
    prediction = result;
    expand(false);
    get("placeholder").classList.toggle("hidden", !!image);
    get("expand").disabled = !image;
    svg.classList.toggle("hidden", !image);
    axes.replaceChildren();
    axes.classList.remove("hidden");
    toggle.disabled = !result;
    toggle.setAttribute("aria-pressed", "true");
    get("legend").replaceChildren();
    if(!image) { scan.removeAttribute("href"); return; }
    svg.setAttribute("viewBox", `0 0 ${image.w} ${image.h}`);
    scan.setAttribute("href",image.url);
    scan.setAttribute("width",image.w);
    scan.setAttribute("height",image.h);
    if(!result) return;
    drawLandmarks(axes,result);
    const labels = result.task==="foot" ? ["Great toe","Metatarsal 1","Metatarsal 2"] : ["Upper corners","Lower corners"];
    for(const label of labels) {
      const item = document.createElement("span");
      item.textContent = label;
      get("legend").append(item);
    }
  };
}
