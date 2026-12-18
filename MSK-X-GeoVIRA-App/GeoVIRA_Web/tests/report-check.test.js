const assert = require("node:assert/strict");
const check = require("../web/static/report-check.js");
const foot = {hva:"37.11",ima:"15.08"};
assert.equal(check("37.11° and 15.08 degrees","Foot",foot),"");
assert.match(check("37.11°, 15.08°, ~15°, ~9°","Foot",foot),/15°, 9°/);
assert.match(check("37.11°","Foot",foot),/missing.*15.08°/);
assert.match(check("No values","Spine",{cobb:"40.00"}),/missing.*40°/);
assert.equal(check("Cobb 40.0°","Spine",{cobb:"40.00"}),"");
assert.equal(check("Other 20°","Other MSK",foot),"");
