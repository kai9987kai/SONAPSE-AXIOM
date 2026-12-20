"use strict";
const by = id => document.getElementById(id);
const names = {
  ordinal: "Ordinal", frame: "No history", mask: "Intersection", confidence: "Confidence",
  byte: "251 groups", graph: "Graph", uniform_set: "Uniform set", union: "Mixed code", bayes: "Bayesian"
};
const sizes = {ordinal:3, frame:0, mask:3, confidence:1, byte:1, graph:2, uniform_set:3, union:3, bayes:192};
const palette = ["#a3edd9", "#ffe184", "#ffb8cb", "#c5c0ff"];
for (const [method, name] of Object.entries(names)) {
  by("method").add(new Option(name+" · "+sizes[method]+" B", method));
}
let data, block = -1, timer = 0, request = 0;
const percentage = x => (100*x).toFixed(2)+"%";
const symbol = i => i === -1 ? "—" : data.config.alphabet[i];
const stops = list => list.map(symbol).join(" · ");
const element = (kind, text, css) => {
  const e = document.createElement(kind);
  if (css) e.className = css;
  if (text !== null) e.textContent = text;
  return e;
};
function svg(parent, tag, attrs, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k,v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.append(e);
  return e;
}
function drawBoard(tick) {
  const w = data.world, t = data.history[Math.max(tick-1,0)], root = by("board");
  const side = w.side, unit = 440/side;
  const at = n => 10+(n+.5)*unit;
  const point = p => [at(p[0]),at(p[1])];
  const matches = (p,q) => p[0] === q[0] && p[1] === q[1];
  root.replaceChildren();
  const defs = svg(root,"defs",{});
  const pattern = svg(defs,"pattern",{id:"hazard",patternUnits:"userSpaceOnUse",width:9,height:9,patternTransform:"rotate(45)"});
  svg(pattern,"rect",{width:9,height:9,fill:"#925449"});
  svg(pattern,"rect",{width:4,height:9,fill:"#faab75"});
  const square = (p,size,color,stroke="none") => {
    const [x,y] = point(p), s = size*unit;
    return svg(root,"rect",{x:x-s/2,y:y-s/2,width:s,height:s,rx:unit*.13,fill:color,stroke,"stroke-width":1.4});
  };
  for (let y=0;y<side;y++) for (let x=0;x<side;x++) {
    const p = [x,y], wall = w.walls.some(q=>matches(q,p)), known = t.known.some(q=>matches(q,p));
    const hidden = wall && by("reveal").checked;
    square(p,.91,known?"#777592":hidden?"#484662":"#2e2b49", known?"#9696b2":"none");
    if (!known && hidden) {
      const [cx,cy]=point(p), d=unit*.12;
      svg(root,"path",{d:"M"+(cx-d)+" "+(cy-d)+"l"+2*d+" "+2*d+"m0 "+(-2*d)+"l"+(-2*d)+" "+2*d,stroke:"#a19db8","stroke-width":1.3});
    }
  }
  const positions = [w.start,...data.history.slice(0,tick).map(f=>f.position)];
  const coords = positions.map(p=>point(p).join(",")).join(" ");
  const trail = {points:coords,fill:"none","stroke-linecap":"round","stroke-linejoin":"round"};
  svg(root,"polyline",{...trail,stroke:"#15283d","stroke-width":unit*.23});
  svg(root,"polyline",{...trail,stroke:"#7defcb","stroke-width":unit*.115});
  for (const g of w.gate) {
    const [x,y]=point(g);
    svg(root,"circle",{cx:x,cy:y,r:2,fill:"#f7b284",opacity:.55});
  }
  square(t.gate, .82, "url(#hazard)", "#ffc497");
  const station = (i,p) => {
    const [cx,cy]=point(p);
    svg(root,"circle",{cx,cy,r:unit*.364,fill:palette[i],stroke:"#201d39","stroke-width":2});
    svg(root,"text",{x:cx,y:cy+unit*.135,"font-size":unit*.42,"font-weight":750,fill:"#211f37","text-anchor":"middle"},symbol(i));
  };
  w.stations.forEach((p,i)=>station(i,p));
  const [dx,dy]=point(w.depot);
  const d=unit*.58;
  svg(root,"rect",{x:dx-d/2,y:dy-d/2,width:d,height:d,fill:"white",rx:unit*.09,transform:"rotate(45 "+dx+" "+dy+")"});
  svg(root,"text",{x:dx,y:dy+unit*.11,"text-anchor":"middle","font-size":unit*.32,"font-weight":750,fill:"#211f37"},"D");
  const last = positions[positions.length-1];
  const [sx,sy]=point(w.start), [cx,cy]=point(last);
  svg(root,"circle",{cx:sx,cy:sy,r:unit*.155,fill:"#201d39",stroke:"#79e9c7","stroke-width":2});
  const marker = matches(last,w.depot)||w.stations.some(p=>matches(last,p));
  const x=cx+(marker ? .28*unit : 0), y=cy+(marker ? .27*unit : 0);
  svg(root,"circle",{cx:x,cy:y,r:unit*.355,fill:"#64f2d1",opacity:.21});
  svg(root,"circle",{cx:x,cy:y,r:unit*.226,fill:"#7defcb",stroke:"#132b40","stroke-width":unit*.078});
  svg(root,"circle",{cx:x,cy:y,r:unit*.069,fill:"#162a39"});
  const cargo = tick ? t.cargo : 0;
  by("counter").textContent=tick+" / "+data.history.length;
  by("prevStep").disabled=!tick;
  by("step").disabled=tick>=data.history.length;
  by("tick").value=tick;
  by("stats").replaceChildren();
  for (const [label,value] of [["Action",tick?t.action:"Start"],["Picked up",cargo+" / 4"],["Walls known",t.known.length],["Time left",w.limit-tick]]) {
    const span=element("span",label);
    span.append(element("b",value));
    by("stats").append(span);
  }
  root.setAttribute("aria-label",side+" by "+side+" map. Step "+tick+". Courier at column "+(last[0]+1)+", row "+(last[1]+1)+". Cargo "+cargo+" of four.");
}
function pause() {
  clearInterval(timer);
  timer=0;
  by("play").textContent="▶ Replay";
}
function seek(i) {
  if (!data) return;
  pause();
  drawBoard(Math.min(data.history.length,Math.max(0,i)));
}
by("play").onclick=()=>{
  if (!data) return;
  if (timer) return pause();
  if (+by("tick").value>=data.history.length) drawBoard(0);
  by("play").textContent="Ⅱ Pause";
  timer=setInterval(()=>{
    const next=+by("tick").value+1;
    drawBoard(next);
    if (next>=data.history.length) pause();
  },200);
};
by("prevStep").onclick=()=>seek(+by("tick").value-1);
by("step").onclick=()=>seek(+by("tick").value+1);
by("tick").oninput=()=>seek(+by("tick").value);
by("reveal").onchange=()=>{if(data) drawBoard(+by("tick").value);};
function readings() {
  if (data.config.method!=="fixed") return data.sensors;
  const top=counts=>counts.indexOf(Math.max(...counts));
  const p=data.integer;
  return {...data.sensors, camera:p.camera_counts.map(top),
          voice:p.voice_counts.map((row,i)=>data.sensors.voice[i]===-1?-1:top(row))};
}
function itinerary() {
  const d=data.decision, outcome=data.methods[data.config.method];
  by("verdict").textContent=outcome.success?"Delivered":!outcome.reached?"Timed out":"Wrong order";
  by("verdict").className="chip "+(outcome.success?"right":"wrong");
  by("itinerary").replaceChildren();
  for (const [name,row] of [["Heard",readings().voice],["Predicted",d.stations],["Requested",data.truth]]) {
    const line=element("div",null,name==="Predicted"?"prediction":"");
    line.append(element("span",name));
    row.forEach((v,i)=>{
      const color=name==="Predicted"?"station-"+v:name==="Requested"&&v!==d.stations[i]?"mismatch":"";
      line.append(element("b",symbol(v),color));
    });
    by("itinerary").append(line);
  }
  by("reason").textContent=data.sensors.frames+" trip"+(data.sensors.frames===1?"":"s")+" used · "+percentage(d.mass)+" route weight";
  by("lag").textContent=data.lag===null?"No change in this stream":data.lag===0?"Wiring just changed":"Changed "+data.lag+(data.lag===1?" trip ago":" trips ago");
}
function picture(image,index,digit) {
  const host=element("div",null,"picture");
  const c=element("canvas",null);
  c.height=c.width=8;
  const ctx=c.getContext("2d");
  image.forEach((v,i)=>{
    const a=v/16;
    ctx.fillStyle="rgb("+Math.round(36+201*a)+","+Math.round(30+194*a)+","+Math.round(66+189*a)+")";
    ctx.fillRect(i%8,Math.floor(i/8),1,1);
  });
  c.setAttribute("aria-label","Image "+(index+1)+", classified as "+symbol(digit));
  c.setAttribute("role","img");
  host.append(c,document.createTextNode("Img "+(index+1)+" · "+symbol(digit)));
  return host;
}
function connections() {
  const root=by("connections"), d=data.decision, s=readings();
  const m=data.config.method;
  by("state").textContent=data.methods[m].state_bytes+" B state";
  const hard=["ordinal","mask"].includes(m);
  by("interpret").textContent=(hard?"Equal weights across compatible wirings":"Weights before the current images")+" · "+d.support+" of 24 active. Each row shows how the decision links a stop to the four images.";
  root.replaceChildren(element("div","Stop / heard","origin"));
  s.images.forEach((img,i)=>root.append(picture(img,i,s.camera[i])));
  d.matrix.forEach((row,i)=>{
    const start=element("div","#"+(i+1),"voice");
    start.append(element("b",s.voice[i]<0?"Lost":symbol(s.voice[i]),s.voice[i]<0?"lost":""));
    root.append(start);
    row.forEach((v,j)=>{
      const key=i*4+j;
      const button=element("button",block===key?"×":Math.round(v*100)+"%","level"+Math.min(4,Math.ceil(4*v)));
      button.setAttribute("aria-label","Stop "+(i+1)+" to image "+(j+1)+", "+percentage(v)+". "+(block===key?"Restore":"Block")+" link");
      button.setAttribute("aria-pressed",String(block===key));
      button.title=percentage(v);
      button.onclick=()=>{block=block===key?-1:key; refresh("cell",key);};
      root.append(button);
    });
  });
  by("unblock").disabled=block===-1;
  by("intervention").textContent=block===-1?"Select a cell to block a link for this decision.":"Blocked stop "+(1+Math.floor(block/4))+" → image "+(1+block%4)+". Memory stays unchanged.";
  const notes=[];
  if (d.fallback) notes.push("No selected wiring survived. Using all unblocked wirings.");
  if (s.inconsistent) notes.push("The digit readings conflict. Ordinal memory skipped this update.");
  by("warning").hidden=!notes.length;
  by("warning").textContent=notes.join(" ");
}
function comparison() {
  const host=by("methods"), head=element("div",null,"method-line");
  host.replaceChildren(head);
  for (const name of ["Method","State","Stop order","Delivery","Steps","Recorded"]) head.append(element("span",name));
  for (const [key,result] of Object.entries(data.methods)) {
    const button=element("button",null,"method-line");
    button.setAttribute("aria-pressed",String(key===data.config.method));
    button.dataset.method=key;
    const name=element("b",names[key]);
    const delivery=result.success?"Success":result.reached?"Incorrect":"Timeout";
    const old=element("span",null,"history-score");
    if (result.historical) {
      const meter=element("meter",null);
      meter.value=result.historical.mean;
      meter.setAttribute("aria-label",names[key]+" archived mean");
      old.append(meter,element("span",percentage(result.historical.mean)));
      old.title="95% CI across training seeds "+result.historical.ci95.map(percentage).join(" to ");
    } else old.append(element("span","—"));
    button.append(name,element("span",result.state_bytes+" B"),element("span",stops(result.stations)),
                  element("span",delivery,result.success?"success":"failure"),element("span",result.ticks),old);
    button.onclick=()=>{by("method").value=key; refresh("row",key);};
    host.append(button);
  }
}
function crossed() {
  by("crossing").hidden=!data.crossed;
  if (!data.crossed) return;
  const each = data.crossed[by("opponent").value];
  const format = (v, decimals=2) => (v>0?"+":"")+(100*v).toFixed(decimals);
  by("deliveryChange").textContent=format(each.mean)+" pp";
  by("deliveryChange").className=each.mean<0?"loss":each.mean>0?"win":"";
  by("interval").textContent=each.working_ci95.map(v=>format(v)).join(" to ");
  by("wins").textContent=each.streams.wins+" / 40";
  const host=by("streamTiles");
  host.replaceChildren();
  each.streams.differences.forEach((v,i)=>{
    const button=element("button",format(v,1),v>0?"win":v<0?"loss":"");
    const trip=128*i+1;
    button.setAttribute("aria-label","Stream "+(1+i)+", gain "+format(v)+" percentage points. Open trip "+trip);
    button.setAttribute("aria-pressed",String(data.config.case>=trip && data.config.case<trip+128));
    button.title="Stream "+(i+1)+" · trip "+trip;
    button.onclick=()=>{
      by("case").value=trip;
      by("method").value="byte";
      by("reset").checked=false;
      by("map").value="local";
      block=-1;
      refresh();
      by("case").focus();
    };
    host.append(button);
  });
}
by("opponent").onchange=crossed;
function audit() {
  const s=data.sensors, plot=by("rankTrail");
  by("evidence").textContent="The selected method is "+names[data.config.method]+". Ordinal reference uses the same observations and is shown before link blocking.";
  plot.replaceChildren();
  const count=s.active_history.length;
  const graph=svg(plot,"svg",{viewBox:"0 0 "+(10*count)+" 25",preserveAspectRatio:"none",role:"img","aria-label":"Tied best wiring counts "+s.active_history.join(", ")});
  s.active_history.forEach((v,i)=>{
    const bar=svg(graph,"rect",{x:i*10,y:25-v,width:Math.min(9,count*.65),height:v,fill:i===count-1?"#5532b5":"#a490e4"});
    svg(bar,"title",{},"Trip "+(data.config.case-count+i+1)+" · "+v+" tied");
  });
  by("receipt").replaceChildren();
  for (const [label,value] of [["Previous bytes",s.prior_code],["New bytes",s.ordinal_code],["State ID",s.ordinal_id],["Tied sets",s.ranks.length],["Best wirings",s.active_history.at(-1)]]) {
    const span=element("span",label+" ");
    span.append(element("code",value));
    by("receipt").append(span);
  }
  by("hash").textContent="AXW1 · SHA-256 "+s.model_sha256;
}
function proof() {
  const p=data.integer, active=data.config.method==="fixed";
  by("routeProof").hidden=!p;
  if (!p) return;
  if (!names.fixed) {
    names.fixed="AXF1 integer";
    sizes.fixed=1;
    by("method").add(new Option("AXF1 integer · 1 B","fixed"));
  }
  by("proofStatus").textContent=p.strict?"Strict winner":"Full search";
  by("proofStatus").className="chip "+(p.strict?"right":"");
  const why=p.strict?"The proposed route beats an upper bound on every other score. The native decoder can accept it immediately.":
    "The bound leaves more than one possibility. The native decoder compares all 256 scores and takes the first maximum.";
  const result=p.candidate_mass===p.rival_mass?" The proposal ties its strongest rival.":"";
  by("proofExplanation").textContent="AXF1 proposes "+stops(p.orders.candidate)+". "+why+
    result+" It selects "+stops(p.orders.selected)+".";
  by("proofState").textContent="State "+p.before+" → "+p.after+" · "+p.wire_count+
    (p.wire_count===1?" wiring retained":" wirings retained")+". The score verifies the search only. Sensor and delivery errors remain possible.";
  by("useFixed").hidden=active;
  const max=Math.max(Number(p.upper),Number(p.candidate_mass));
  const bars=by("proofBars");
  bars.replaceChildren();
  for (const [label,value,kind] of [
      ["Proposal · "+stops(p.orders.candidate),p.candidate_mass,"proposal"],
      ["Upper bound for rivals",p.upper,"bound"],
      ["Best rival · "+stops(p.orders.rival),p.rival_mass,"rival"]]) {
    const line=element("div",null,"proof-line "+kind);
    const head=element("div",null,"row");
    head.append(element("span",label),element("code",BigInt(value).toLocaleString("en-US")));
    const meter=element("meter",null);
    meter.value=Number(value)/max;
    meter.setAttribute("aria-label",label+" · score "+value);
    line.append(head,meter);
    bars.append(line);
  }
  by("proofNote").textContent="Live comparison with seed 211. The inspector checks every itinerary independently. "+
    "The next state represents permutation indices "+p.active.join(", ")+". Scores use integer counts after the sensor layers."+
    (data.config.block>=0?" This intervention removes wirings from the current decision only.":"");
  by("proofHash").textContent="AXF1 · SHA-256 "+p.sha256;
  by("axf").href="/api/courier/axf?alphabet="+data.config.alphabet;
}
by("useFixed").onclick=async()=>{
  by("method").value="fixed";
  await refresh();
  by("board").scrollIntoView({block:"center"});
};
async function example(tie) {
  block=-1;
  by("alphabet").value="0123";
  by("corpus").value="crossed";
  by("schedule").value=tie?"independent":"drift";
  by("map").value="local";
  by("reset").checked=false;
  by("method").value="fixed";
  by("case").value=tie?5120:25;
  await refresh();
  by("itinerary").scrollIntoView({block:"center"});
}
by("wrongWinner").onclick=()=>example(false);
by("tiedWinner").onclick=()=>example(true);
function show() {
  by("boardLabel").textContent="Simulation · "+data.world.side+" × "+data.world.side;
  by("tick").max=data.history.length;
  by("model").href="/api/courier/model?alphabet="+data.config.alphabet;
  by("timing").textContent="Live · "+data.inference_ms.toFixed(1)+" ms for "+Object.keys(data.methods).length+" methods and checks · excludes motion and file reads";
  if (data.corpora?.includes("crossed") && !by("corpus").querySelector('[value="crossed"]')) {
    by("corpus").add(new Option("40 streams", "crossed"));
  }
  by("trips").textContent=(data.cases || 512).toLocaleString("en-US");
  drawBoard(data.history.length);
  proof(); itinerary(); connections(); comparison(); audit(); crossed();
  by("back").disabled=data.config.case<=1;
  by("next").disabled=data.config.case>=(data.cases || 512);
}
async function refresh(focus,key) {
  pause();
  const id=++request;
  const longer=by("corpus").value==="crossed";
  for (const opt of by("schedule").options) {
    opt.disabled=longer && !["drift","independent"].includes(opt.value);
  }
  if (by("schedule").selectedOptions[0].disabled) by("schedule").value="drift";
  by("case").max=longer?5120:512;
  by("countLabel").textContent=longer?"Trip out of 5,120":"Trip out of 512";
  const cfg={block, reset:by("reset").checked};
  for (const control of ["alphabet","schedule","corpus","method","map"]) cfg[control]=by(control).value;
  const n=Number(by("case").value);
  cfg.case=Math.max(1,Math.min(Number(by("case").max),Number.isInteger(n)?n:1));
  by("case").value=cfg.case;
  by("workspace").setAttribute("aria-busy","true");
  by("export").disabled=true;
  by("error").hidden=true;
  by("status").textContent="Computing";
  by("status").className="";
  try {
    const res=await fetch("/api/courier/trial",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(cfg)});
    const result=await res.json();
    if (id!==request) return;
    if (!res.ok) throw new Error(result.error||"Unable to load the trip");
    data=result;
    pause();
    show();
    by("workspace").hidden=false;
    by("status").textContent="Live · CPU";
    by("status").className="ready";
    by("export").disabled=false;
    if (focus==="cell") by("connections").querySelectorAll("button")[key].focus({preventScroll:true});
    if (focus==="row") by("methods").querySelector('[data-method="'+key+'"]').focus({preventScroll:true});
  } catch (e) {
    if (id!==request) return;
    by("status").textContent="Offline";
    by("error").hidden=false;
    by("error").textContent=e.message+". Change any setting to retry.";
    by("workspace").hidden=true;
  } finally {
    if (id===request) by("workspace").setAttribute("aria-busy","false");
  }
}
for (const id of ["alphabet","schedule","case","corpus","method","map","reset"]) by(id).onchange=()=>refresh();
by("back").onclick=()=>{by("case").stepDown(); refresh();};
by("next").onclick=()=>{by("case").stepUp(); refresh();};
by("unblock").onclick=()=>{block=-1; refresh();};
by("restoreAll").onclick=()=>{
  block=-1;
  by("reset").checked=false;
  by("reveal").checked=true;
  by("map").value="local";
  by("method").value="ordinal";
  refresh();
};
by("export").onclick=()=>{
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  const a=document.createElement("a");
  a.href=url;
  a.download="axiom-courier-"+data.config.alphabet+"-"+data.config.case+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
};
refresh();
