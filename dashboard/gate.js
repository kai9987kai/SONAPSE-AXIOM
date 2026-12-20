"use strict";
const $ = id => document.getElementById(id);
const names = {
  frame:"Memory off",axf:"Original AXF1",strict251:"Strict · 251 sets",free155:"Unrestricted",
  strict155:"Only swap unheard",rank:"Fixed rank gate",repeat:"Repeat counter",
  rank_wide:"Two-byte gate",bayes:"FP64 reference",constrained:"Learned gate",budget_control:"Equal-budget search"
};
const pct = x => (100*x).toFixed(2)+"%";
const points = x => (x > 0 ? "+" : "")+(x*100).toFixed(2);
const fmt = x => Number(x).toLocaleString("en-US");
const label = x => [6,4,2,0].map(shift=>data.key[(x>>shift)&3]);
const asText = x => label(x).join(" ");
let data = null, active = 0, mirror = false, generation = 0;
const statusLine = (s,ok=false) => {
  $("status").textContent = s;
  $("status").classList.toggle("ok",ok);
};
function el(type,content,cls="") {
  const x = document.createElement(type);
  if (content !== undefined) x.textContent = content;
  if (cls) x.className = cls;
  return x;
}
function numbers(id,word,mask,answer) {
  $(id).replaceChildren(...label(word).map((x,i)=>{
    const chip = el("div",x,"digit");
    chip.classList.toggle("unheard",mask[i]);
    chip.classList.toggle("miss",Boolean(answer && x !== answer[i]));
    chip.setAttribute("aria-label","Stop "+(i+1)+", "+x+(mask[i]?", unheard":""));
    return chip;
  }));
}
function feature(p,absent,visual) {
  const top = p.indexOf(Math.max(...p));
  const chip = el("div",undefined,visual?"tile":"voice"+(absent?" absent":""));
  const line = el("div");
  line.append(el("span",absent?"?":data.key[top]),el("strong",absent?"Unheard":Math.round(p[top]*100/512)+"%"));
  if (visual) chip.append(line);
  else chip.append(...line.childNodes);
  return chip;
}
function signals(row) {
  const cells = row.camera.map((p,i)=>{
    const chip = feature(p,false,true);
    const canvas = el("canvas");
    canvas.width = canvas.height = 8;
    canvas.role = "img";
    canvas.setAttribute("aria-label","Handwriting sample "+(i+1));
    const ctx = canvas.getContext("2d");
    row.pixels[i].forEach((value,n)=>{
      ctx.fillStyle = "rgba(216,202,255,"+(value/16)+")";
      ctx.fillRect(n%8,Math.floor(n/8),1,1);
    });
    chip.prepend(canvas);
    return chip;
  });
  $("images").replaceChildren(...cells);
  $("voices").replaceChildren(...row.voice.map((p,i)=>feature(p,row.mask[i],false)));
}
function bitView(row) {
  const b = row.byte;
  const binary = b.incoming.toString(2).padStart(8,"0");
  $("bits").replaceChildren(...[...binary].map(x=>el("span",x,x==="1"?"set":"")));
  $("state").textContent = b.incoming+" → "+b.post;
  $("state").setAttribute("aria-label","Incoming byte "+binary+", updated byte "+b.post);
  $("assignments").textContent = b.size===1 ? "One candidate wiring in memory." :
     b.size+" possible wirings in memory.";
  [...$("levels").children].forEach((node,i)=>node.classList.toggle("lit",i<=b.level));
  $("level").textContent = "Level "+b.level+" of 4";
  $("nextLevel").textContent = "Next level "+b.nextLevel;
  const open = b.level===4;
  $("gate").textContent = open?"Gate open":"Restricted";
  $("gate").className = "tag"+(open?" good":"");
  $("reason").textContent = open ? (row.orders.constrained===row.orders.strict155?
    "The gate allowed any order. Its best answer was still inside the pair." :
    "The gate allowed any order. Its best answer was outside the two-order set.") :
    (row.orders.constrained===row.orders.frame?"Memory kept the baseline order.":
     "Memory reversed the two unheard stops. Both orders tie without the previous byte.");
  const previous = b.incoming < 155 ? b.incoming : (b.incoming-155)%24;
  const post = b.post < 155 ? b.post : (b.post-155)%24;
  const rank = b.rank/2;
  const [advance,stay] = data.program;
  const threshold = b.level===4 ? "hold through rank "+stay[b.level] :
    "advance through rank "+advance[b.level]+(stay[b.level]>advance[b.level]?", hold through "+stay[b.level]:"");
  $("old").textContent = !rank?"No single prediction to test. The new reading starts at level zero.":
    (previous!==post?"The assignment changed. The new reading resets the level.":
    "This reading ranked "+rank+" of 12. At level "+b.level+", "+threshold+".")+
    " The update applies on the next trip.";
}
function draw() {
  if (!data) return;
  const bar = $("history");
  const {width:w,height:h} = bar.getBoundingClientRect();
  const ratio = Math.max(1,window.devicePixelRatio||1);
  bar.width = Math.round(w*ratio); bar.height = Math.round(h*ratio);
  const ctx = bar.getContext("2d");
  ctx.scale(ratio,ratio);
  const delta = w/data.rows.length;
  data.rows.forEach((row,i)=>{
    const level = row.byte.level;
    const size = Math.round(6+level*(h-17)/4);
    ctx.fillStyle = i===active?"#282240":level===4?"#248c73":level?"#8b70e0":"#deddeb";
    ctx.fillRect(Math.floor(i*delta),h-size-3,Math.max(1,Math.floor(delta)-1),size);
  });
  ctx.fillStyle = "#27223e";
  const mid = (active+.5)*delta;
  ctx.fillRect(mid-0.7,1,1.4,h);
  ctx.beginPath(); ctx.moveTo(mid-4,0); ctx.lineTo(mid+4,0); ctx.lineTo(mid,5); ctx.fill();
}
function describe(node,entries) {
  $(node).replaceChildren(...entries.flatMap(([key,value])=>[el("dt",key),el("dd",value)]));
}
function audit(row) {
  const proof = data.audit;
  describe("audit",[
    ["Inference assets",fmt(proof.asset_bytes)+" bytes · EXG1 + AXF1"],
    ["Instructions",proof.program.match(/../g).join(" ")],
    ["Packet SHA-256",row.packet_sha256],
    ["Gate SHA-256",proof.files["rank.exg"].sha256],
    ["Sensors SHA-256",proof.files["model.axf"].sha256],
    ["Evaluation archive SHA-256",data.archive_sha256]
  ]);
  const format = s => BigInt(s).toLocaleString("en-US");
  describe("scores",[
    ["Without memory · "+asText(row.orders.frame),format(row.scores.frame_score)],
    ["Swapped · "+asText(row.byte.alternate),format(row.scores.mirror_score)],
    ["Unrestricted · "+asText(row.orders.free155),format(row.scores.free_score)],
    ["Incoming / updated EXG1 state",row.byte.incoming+" / "+row.byte.post],
    ["Original AXF1 updated state",row.byte.original],
    ["Fixed gate updated state",row.byte.fixed]
  ]);
  $("risk").textContent = "From reset, if each trip independently redraws a uniform wiring, the learned rule may leave the pair with probability at most "+proof.bound+" per trip. This bounds expected order loss under hidden-slot exchangeability. It does not guarantee a timely delivery or cover an abrupt switch from a trusted state.";
}
function graph() {
  const history = data.history;
  const order = ["frame","axf","strict155","free155","rank","repeat","constrained","budget_control","bayes","strict251","rank_wide"];
  const adjusted = history.rates.find(r=>r.name==="constrained");
  const base = history.rates.find(r=>r.name==="frame");
  const ns = "http://www.w3.org/2000/svg";
  $("bars").replaceChildren(...order.map(name=>{
    const record = history.rates.find(r=>r.name===name);
    const item = el("div",undefined,"stat"+(name===$("policy").value?" chosen":""));
    const svg = document.createElementNS(ns,"svg");
    svg.setAttribute("viewBox","0 0 1000 12"); svg.setAttribute("preserveAspectRatio","none");
    svg.setAttribute("aria-hidden","true");
    [1000,record.mean*1000].forEach((w,k)=>{
      const block = document.createElementNS(ns,"rect");
      block.setAttribute("width",w); block.setAttribute("height","12"); block.setAttribute("rx","6");
      block.setAttribute("fill",!k?"#f0eff7":name==="constrained"?"#237b68":
                           name===$("policy").value?"#6043c9":"#bcb0e8");
      svg.append(block);
    });
    item.append(el("span",names[name]),svg,el("strong",pct(record.mean)));
    return item;
  }));
  $("difference").textContent = points(adjusted.mean-base.mean)+" pp vs memory off";
  $("interval").textContent = "Learned gate minus memory off. The paired 95% working interval runs from "+points(history.vsFrame[0])+" to "+points(history.vsFrame[1])+" percentage points.";
  $("counts").textContent = fmt(history.count)+" decisions per method for this digit set and wiring condition. All 20 sensor seeds see the same 160 streams. The replay above uses seed "+data.seed+".";
  $("secondary").textContent = adjusted.conditional===null?
    "The mirror is an adverse diagnostic under drift. Averaging both truths would change this experiment.":
    "Averaging both hidden orientations gives "+pct(adjusted.conditional)+" for the learned gate and "+pct(base.conditional)+" without memory. This is a separate analysis of the same missions.";
}
function render() {
  if (!data) return;
  const row = data.rows[active], policy = $("policy").value;
  $("trip").value = active+1; $("slider").value = active+1;
  $("prev").disabled = active===0; $("next").disabled = active===127;
  $("slider").setAttribute("aria-valuetext","Trip "+(active+1)+", incoming confidence "+row.byte.level+" of 4");
  const chosen = row.orders[policy], truth = row.truth[Number(mirror)];
  $("actual").setAttribute("aria-pressed",String(!mirror));
  $("mirror").setAttribute("aria-pressed",String(mirror));
  const right = chosen===truth;
  const ok = right && row.returned[Number(mirror)];
  $("choiceLabel").textContent = names[policy]+" · trip "+(active+1);
  $("result").textContent = ok?"Delivered":right?"Deadline missed":"Wrong order";
  $("result").className = "tag "+(ok?"good":"bad");
  numbers("predicted",chosen,row.mask);
  numbers("target",truth,row.mask,label(chosen));
  $("counter").textContent = mirror?
    (row.truth[0]===row.truth[1]?"Both hidden digits are identical. Swapping them leaves the true order unchanged.":
     "The unheard stops traded places. The packet, saved byte and prediction stayed identical."):
    (right&&!ok?"The order is correct, but the simulated courier failed to return by the deadline.":
     "Violet marks the two unheard stops. Switch to Mirror to exchange their hidden contents.");
  $("zero").textContent = asText(row.orders.frame);
  $("swap").textContent = asText(row.byte.alternate);
  signals(row); bitView(row); draw(); audit(row);
}
function go(n) {
  if (!data) return;
  if (!Number.isInteger(n) || n<1 || n>128) {
    $("trip").value = active+1;
    return;
  }
  active = n-1; $("notice").hidden = true; render();
}
function jump(event) {
  const what = event.target.value; event.target.value = "";
  if (!data || !what) return;
  const rule = $("policy").value;
  const index = Number(mirror);
  for (let i=1;i<=128;i++) {
    const t = (active+i)%128, row = data.rows[t];
    const y = row.orders, target = row.truth[index];
    const criteria = {
      helps:y[rule]===target && y.frame!==target, hurts:y[rule]!==target && y.frame===target,
      allowed:row.byte.level===4, outside:y.constrained!==y.strict155,
      differs:y.constrained!==y.rank, late:!row.returned[index] && y[rule]===target
    };
    if (criteria[what]) { go(t+1); return; }
  }
  $("notice").textContent = "No matching event for this stream and selection. Try another stream or decision rule.";
  $("notice").hidden = false;
}
async function load() {
  const counter = ++generation;
  const stream = Number($("stream").value);
  if (!Number.isInteger(stream)||stream<1||stream>160) {
    $("stream").value = data?.stream || 1;
    return load();
  }
  const params = new URLSearchParams({key:$("key").value,schedule:$("schedule").value,stream});
  $("work").setAttribute("aria-busy","true");
  statusLine("Running"); $("error").hidden = true; $("notice").hidden = true; $("export").disabled = true;
  try {
    const response = await fetch("/api/gate?"+params.toString());
    const value = await response.json();
    if (counter!==generation) return;
    if (!response.ok||!value.traceVerified) throw new Error(value.error||"Trace did not verify");
    data = value; mirror = false;
    // Choose an illustrative packet using the model's state and output alone.
    const firstOpen = data.rows.findIndex(r=>r.byte.level===4);
    const distinct = data.rows.findIndex(r=>r.byte.level===4 && r.orders.frame!==r.byte.alternate);
    active = distinct>=0 ? distinct : Math.max(0,firstOpen);
    $("work").hidden = false; $("track").hidden = false;
    $("opening").textContent = distinct>=0 ? "First open pair · trip "+(distinct+1) :
      (firstOpen===-1?"No opening in this stream":"First opening · trip "+(firstOpen+1));
    graph(); render();
    $("work").setAttribute("aria-busy","false");
    $("runtime").textContent = "Live CPU replay · "+data.model_ms.toFixed(1)+" ms for 128 packets · all six outputs checked per trip";
    $("export").disabled = false;
    statusLine("Live · verified",true);
  } catch (e) {
    if (counter!==generation) return;
    data = null;
    $("work").hidden = true; $("track").hidden = true;
    $("error").textContent = e.message; $("error").hidden = false;
    $("runtime").textContent = "Replay unavailable";
    statusLine("Offline");
  }
}
for (const key of ["key","schedule","stream"]) $(key).addEventListener("change",load);
$("policy").addEventListener("change",()=>{ if (data) { $("notice").hidden = true; graph(); render(); }});
$("find").addEventListener("change",jump);
$("trip").addEventListener("change",()=>go(Number($("trip").value)));
$("slider").addEventListener("input",()=>go(Number($("slider").value)));
$("prev").onclick=()=>go(active); $("next").onclick=()=>go(active+2);
$("actual").onclick=()=>{mirror=false; go(active+1);};
$("mirror").onclick=()=>{mirror=true; go(active+1);};
$("export").onclick=()=>{
  if (!data) return;
  const trace = {key:data.key,schedule:data.schedule,stream:data.stream,seed:data.seed,trip:active+1,
    policy:$("policy").value,mirror,scope:data.scope,trace_verified:data.traceVerified,
    archive_sha256:data.archive_sha256,audit:data.audit,packet:data.rows[active],attribution:data.attribution};
  const url = URL.createObjectURL(new Blob([JSON.stringify(trace,null,2)+"\n"],{type:"application/json"}));
  const tag = el("a"); tag.href = url; tag.download = "EXG1-"+data.key+"-"+data.stream+"-"+(active+1)+".json";
  document.body.append(tag); tag.click(); tag.remove(); setTimeout(()=>URL.revokeObjectURL(url),3000);
};
window.addEventListener("resize",draw);
load();
