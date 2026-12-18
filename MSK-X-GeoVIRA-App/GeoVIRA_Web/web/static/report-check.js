// Numerical consistency only. This does not check assignment to anatomy or clinical claims.
function checkDegrees(report, category, values) {
  const keys = category === "Foot" ? ["hva","ima"] : category === "Spine" ? ["cobb"] : [];
  if (!keys.length || !report) return "";
  const expected = new Set(keys.filter(k => values[k] !== "").map(k => Number(values[k])));
  const seen = new Set(Array.from(report.matchAll(/[-+−]?\d+(?:[.,]\d+)?\s*(?:°|degrees?\b)/gi),
    m => parseFloat(m[0].replace(",",".").replace("−","-"))));
  const describe = numbers => numbers.map(n => n+"°").join(", ");
  const extra = [...seen].filter(n => !expected.has(n));
  const missing = [...expected].filter(n => !seen.has(n));
  return [extra.length ? "Additional degree values in draft — "+describe(extra) : "",
          missing.length ? "Recorded values missing from draft — "+describe(missing) : ""]
    .filter(Boolean).join(". ");
}
if (typeof module !== "undefined") module.exports = checkDegrees;
