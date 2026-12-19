// Exercise the static, offline page. jsdom is a testing-only dependency.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {JSDOM, VirtualConsole} = require("jsdom");
const errors = [];
const downloads = [];
const v = new VirtualConsole();
v.on("jsdomError", e => errors.push(e.message));
const dom = new JSDOM(fs.readFileSync(process.argv[2], "utf8"), {
  runScripts: "dangerously", url: "https://draftfree.test/results/", virtualConsole: v,
  beforeParse(w) {
    w.URL.createObjectURL = blob => {downloads.push(blob);return "blob:test"};
    w.URL.revokeObjectURL = () => {};
    w.HTMLAnchorElement.prototype.click = function() {assert(this.download.endsWith(".json"))};
  }
});
const w = dom.window, d = w.document, $ = id => d.getElementById(id);
const data = JSON.parse($("data").textContent);
const change = (id,val) => {
  $(id).value = String(val);
  $(id).dispatchEvent(new w.Event("change", {bubbles: true}));
};
const texts = () => [...d.querySelectorAll(".card .body")].map(e=>e.textContent);
for (const [i, study] of data.studies.entries()) {
  change("study", i);
  for (const [j, pair] of study.choices.entries()) {
    change("pair", j);change("filter","all");
    assert.equal($("opening").textContent,study.rows[0].prompt);
    const first = study.rows[0], arms = [pair.a,pair.b];
    assert.deepEqual(texts(),arms.map(k=>first.endings[first.order[k]]));
    const options=[...new Set(study.promptOnly.map(k=>first.endings[first.order[k]]))];
    assert.deepEqual([...d.querySelectorAll(".alternative")].map(x=>x.textContent),options);
    assert(!study.promptOnly.some(k=>["reference","assisted","fused_5","assisted64"].includes(k)));
    assert.equal(d.querySelectorAll(".result").length,2);
    for(const threshold of ["natural","plausible"]){
      $(threshold).click();
      assert.equal($(threshold).getAttribute("aria-pressed"),"true");
      assert.deepEqual([...d.querySelectorAll(".score")].map(el=>el.textContent),
        arms.map(k=>study.counts[k][threshold]+" / "+pair.total));
      const hits=threshold==="natural"?pair.natural:pair;
      assert($("available").textContent.includes(study.available[threshold]+" of "+pair.total+" openings"));
      assert($("paired").textContent.includes("Only A was "+threshold+" on "+hits.only_first+","));
      if(study.sensitivity)assert($("scope").textContent.includes(threshold+" on "+study.sensitivity[threshold][pair.a]));
    }
    $("prev").click();
    assert.equal($("opening").textContent,study.rows.at(-1).prompt);
    $("next").click();change("number",2);
    assert.equal($("opening").textContent,study.rows[1].prompt);
    d.dispatchEvent(new w.KeyboardEvent("keydown", {key:"ArrowLeft"}));
    assert.equal($("opening").textContent,study.rows[0].prompt);
    d.dispatchEvent(new w.KeyboardEvent("keydown", {key:"ArrowRight"}));
    assert.equal($("opening").textContent,study.rows[1].prompt);
    change("filter","changed");
    assert.equal($("empty").hidden, pair.changed > 0);
    if (pair.changed) {
      const row = study.rows.find(r=>r.order[pair.a]!==r.order[pair.b]);
      $("blind").click();
      assert($("studyField").hidden && $("pairField").hidden && $("results").hidden);
      assert($("variants").hidden && !$("alternatives").childElementCount);
      assert.equal(d.querySelectorAll(".rating").length,0);
      assert.deepEqual(texts(),(row.flip?arms.slice().reverse():arms).map(k=>row.endings[row.order[k]]));
      d.querySelector(".choose").click();$("blind").click();
      assert.equal(d.querySelectorAll(".choose")[Number(row.flip)].getAttribute("aria-pressed"),"true");
      $("export").click();$("clear").click();assert($("export").disabled);
    }
    $("tie").click();
    assert.equal($("tie").getAttribute("aria-pressed"), pair.changed ? "true" : "false");
    if (pair.changed) $("clear").click();
    for (const [filter,total] of [["top",study.available.natural],["none",pair.total-study.available.plausible]]){
      change("filter",filter);
      if(total)assert.equal(Number($("number").max),total);
      else assert(!$("empty").hidden);
    }
    if(study.sensitivity){
      change("filter","new");
      assert.equal(Number($("number").max),study.sensitivity.n);
    }
  }
}
assert.deepEqual(errors,[]);
assert.equal(downloads.length, data.studies.reduce((k,s)=>k+s.choices.filter(p=>p.changed).length,0));
console.log("Review page OK",data.studies.length,"studies,",downloads.length,"nonidentical comparisons");
dom.window.close();
