// Local DOM contract for the self-contained viewer, using jsdom 26.1 in Node.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const {JSDOM, VirtualConsole} = require("jsdom");
const html = fs.readFileSync(process.argv[2], "utf8");
const errors = [], downloads = [];
const log = new VirtualConsole();
log.on("jsdomError", error=> errors.push(error));
function simulate(url) {
 const ui = new JSDOM(html, {runScripts:"dangerously", url, virtualConsole:log, beforeParse(w) {
   w.URL.createObjectURL = file=>{downloads.push(file);return "blob:unit"};
   w.URL.revokeObjectURL=()=>{};
   w.HTMLAnchorElement.prototype.click = function(){assert.ok(this.download.endsWith(".csv") || this.download.endsWith(".json"))};
 }});
 const w=ui.window, d=w.document, $=sel=>d.querySelector(sel);
 const db = JSON.parse($("#dataset").textContent), n = db.rows.length;
 function update(selector, value, type="change") {
   let el=$(selector);el.value=value;el.dispatchEvent(new w.Event(type,{bubbles:true}));
 }
 assert.equal($("#opening").textContent,db.rows[0].prompt);
 assert.equal(d.querySelectorAll("#numbers tr").length,Object.keys(db.methods).length);
 assert.equal($("#pair .storybody").textContent,db.rows[0].values[db.main].text||"No text generated.");
 $("#prev").click();
 assert.equal($("#opening").textContent,db.rows[n-1].prompt);
 $("#next").click();
 update("#num",5);
 assert.equal($("#opening").textContent,db.rows[4].prompt);
 $("#blind").click();
 assert.equal($("#pair select"),null);
 assert.equal($("#ref").hidden,true);
 assert.equal($("#aiGrades").hidden,true);
 assert.equal($("#aiGradeList").childElementCount,0);
 assert.equal($("#pool").hidden,true);
 assert.equal($("#presets").hidden,true);
 let side=db.default[db.rows[4].flip?1:0];
 assert.equal($("#pair .storybody").textContent,w.maskedText(db.rows[4].values[side].text)||"No text generated.");
 assert.equal(w.maskedText("It ’ s   FINE."),"it's fine.");
 $('[data-vote="0"]').click();
 assert.equal($("#vcount").textContent,"1 / "+n+" rated");
 if (url.startsWith("file:")) assert.match($("#vstatus").textContent,/Session only/);
 else {
   const saved=Object.values(JSON.parse(w.localStorage.getItem(w.localStorage.key(0))));
   assert.equal(saved[0].choice,side);
   assert.equal(saved[0].hiddenAtVote,true);
 }
 $("#export").click();
 $("#reveal").click();
 assert.equal($("#pair select").value,side);
 assert.ok($("#tally").textContent.includes(db.methods[side].name+" 1"));
 assert.equal($("#ref").hidden,false);
 assert.equal($("#answer").textContent,db.rows[4].reference);
 $("#undo").click();
 assert.ok($("#undo").disabled);
 const ballot={story:5,a:db.default[0],b:db.default[1],choice:"tie",hiddenAtVote:true};
 const saved={split:db.key,edition:db.edition,ratings:[ballot]};
 assert.throws(()=>w.importVotes({...saved,edition:"wrong"}));
 assert.throws(()=>w.importVotes({...saved,ratings:[ballot,{...ballot,choice:"invalid"}]}));
 assert.equal(w.importVotes(saved),1);
 assert.equal(w.importVotes({...saved,ratings:[{...ballot,choice:ballot.a}]}),0);
 assert.equal($('[data-vote="tie"]').getAttribute("aria-pressed"),"true");
 $("#undo").click();
 $("#blind").click();
 if(db.rows[4].pool){
   assert.equal($("#pool").hidden,false);
   const pool=db.rows[4].pool;
   $("#pool").open=true;
   w.renderPool();
   assert.equal(d.querySelectorAll("#poolBody article").length,pool.words.length);
   assert.equal($("#poolBody .winner p").textContent,db.rows[4].values.selected.text);
   assert.equal($("#poolBody p").textContent,db.rows[4].values.selected.text);
   update("#sortPool","short");
   assert.equal(d.querySelectorAll("#poolBody article").length,8);
   update("#sortPool","draw");
   assert.equal($("#poolBody p").textContent,db.rows[4].values.single.text);
   $("#blind").click();
   assert.equal($("#poolBody").childElementCount,0);
   $("#blind").click();
   $('#presets [data-model="single"]').click();
   assert.equal(d.querySelectorAll("#pair select")[1].value,"single");
   w.location.hash="#story=7&b=no_flow";
   w.readLocation();
   assert.equal($("#opening").textContent,db.rows[6].prompt);
   assert.equal(d.querySelectorAll("#pair select")[1].value,"no_flow");
   w.location.hash="#story=5";w.readLocation();
 }
 const alt=Object.keys(db.methods).find(k=>!db.default.includes(k));
 update("#pair select",alt);
 assert.equal($("#pair select").value,alt);
 update("#query","____no_story_match___","input");
 assert.ok($("#reader").hidden && !$("#none").hidden);
 update("#query",db.rows[1].prompt,"input");
 assert.equal($("#opening").textContent,db.rows[1].prompt);
 update("#query","","input");
 for (const [key,matches] of Object.entries({
    repeat:m=>m.adjacent||m.repeated_4,copy:m=>m.prompt_5gram||m.training_8,
    low:m=>m.semantic_win<.85,short:m=>!m.terminal
 })) {
   update("#filter",key);
   const count=db.rows.filter(row=>matches(row.values[alt])).length;
   assert.equal($("#found").textContent,count===n?"":count+" matches");
 }
 update("#filter","missing");
 $('[data-vote="neither"]').click();
 assert.equal($("#found").textContent,(n-1)+" matches");
 $('[data-tab="scores"]').click();
 assert.ok($("#stories").hidden && !$("#scores").hidden);
 if(db.insights){
   const totalBars=db.insights.panels.reduce((t,p)=>t+Object.keys(p.counts).length,0);
   assert.equal(d.querySelectorAll("#readPanels .qualityTrack").length,totalBars);
   assert(totalBars>=(db.insights.followup?5:6));
   assert.equal(d.querySelectorAll("#latency div").length,db.insights.latency?4:0);
   assert.equal($("#timingTitle").hidden,!db.insights.latency);
   for(const b of d.querySelectorAll("#readActions button")){
     const cases=db.insights.cases[b.dataset.review];
     b.click();
     assert.equal($("#num").value,String(cases[0]));
     assert.equal($("#found").textContent,cases.length+" matches");
     assert.equal($("#stories").hidden,false);
     if(b.dataset.review==="matched"){
       assert.equal(d.querySelectorAll("#pair select")[1].value,"fused_5");
       assert.equal(cases.length,96);
     }
     if(["pool","missed"].includes(b.dataset.review)){
       assert.equal($("#pool").open,true);
       assert.equal(d.querySelectorAll("#poolBody article").length,32);
       const group=db.rows[cases[0]-1].pool;
       if(group.grades){
         assert(!$("#ratedOption").disabled);
         update("#sortPool","rated");
         assert.equal(d.querySelectorAll("#poolBody article .row").length,32);
         assert.match($("#poolBody article .row").textContent,new RegExp("AI · "+Math.max(...group.grades)+" / 3"));
       }
     }
     if(db.insights.grades?.[String(cases[0])]){
       assert.equal($("#aiGrades").hidden,false);
       assert.equal($("#aiGradeList").childElementCount,Object.keys(db.insights.grades[String(cases[0])]).length);
       $("#aiGrades").open=true;
     }
     $("#blind").click();
     assert.equal($("#filter").value,"all");
     assert.equal($("#aiGrades").hidden,true);
     assert.equal($("#aiGradeList").childElementCount,0);
     assert.equal($("#ratedOption").disabled,true);
     assert.equal($("#pool").hidden,true);
     $("#blind").click();
     $('[data-tab="scores"]').click();
   }
 }
 if(db.insights?.paired){
   $("#factTab").click();
   assert.equal($("#changes").hidden,false);
   assert.equal($("#stories").hidden,true);
   const cases=db.insights.paired.rows;
   assert.equal(cases.length,16);
   assert.equal($("#factGrid mark").textContent,cases[0].facts[0]);
   assert.equal($("#factGrid .storybody").textContent,cases[0].ending.words[0]);
   $("#factBack").click();
   assert.equal($("#factNumber").textContent,"16 / 16");
   update("#factMode","first_draw");
   assert.equal($("#factGrid .storybody").textContent,cases[15].first_draw.words[0]);
   $("#factNext").click();
   assert.equal($("#factNumber").textContent,"1 / 16");
   w.location.hash="pair=7";w.readLocation();
   assert.equal($("#factGrid mark").textContent,cases[6].facts[0]);
   if(db.insights.paired.audit){
     assert.equal($("#factExplorer").hidden,false);
     update("#factMode","recovery");
     assert.equal($("#factGrid .storybody").textContent,cases[6].recovery.words[0]);
     assert.match($("#factSummary").textContent,/32 openings/);
     $("#factExplorer").open=true;
     update("#factSort","all");
     assert.equal(d.querySelectorAll("#factAlternates article").length,64);
     assert.equal($("#factAlternates article p").textContent,cases[6].pool[0].text[0]);
     update("#factSort","both");
     assert.equal(d.querySelectorAll("#factAlternates .pair").length,
       cases[6].pool[0].grade.filter((g,i)=>g==="A"&&cases[6].pool[1].grade[i]==="B").length);
     update("#factSort","picks");
     assert.ok(d.querySelectorAll("#factAlternates .pair").length<=4);
     update("#factMode","ending");
     assert.match($("#factSummary").textContent,/16 pairs/);
   }else{
     assert.equal($("#factExplorer").hidden,true);
   }
   $('[data-tab="scores"]').click()
 }
 $("#download").click();
 $('[data-tab="guide"]').click();
 assert.equal($("#guide").hidden,false);
 if(db.insights?.contrast){
   const rows=d.querySelectorAll("#auditTable button");
   assert.equal(rows.length,5);
   for(const button of rows){
     const arm=button.dataset.audit;
     const ids=db.insights.cases["audit_"+arm];
     assert.equal(button.disabled,ids.length===0);
     if(!ids.length)continue;
     button.click();
     assert.equal($("#num").value,String(ids[0]));
     assert.equal(d.querySelectorAll("#pair select")[1].value,arm);
     assert.equal($("#filter").value,"review_audit_"+arm);
     $("#blind").click();assert.equal($("#filter").value,"all");
     $("#blind").click();$('[data-tab="guide"]').click();
   }
 }
 assert.ok($("#setup").textContent);
 assert.equal(d.querySelectorAll("#methods .method").length,Object.keys(db.methods).length);
 assert.deepEqual(errors,[]);
 ui.window.close();
 console.log(db.label, n, url,"passed");
}
simulate("https://local.invalid/");
simulate("file:///offline.html");
assert.equal(downloads.length,4);
assert.ok(downloads.every(x=>x.size>25));
