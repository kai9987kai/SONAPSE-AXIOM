"use strict";
const $ = id => document.getElementById(id);
const text = (id, s) => { $(id).textContent = s; };
const pct = (x, d=1) => (x*100).toFixed(d)+"%";
const winner = row => row.indexOf(Math.max(...row));
const node = (tag, content, cls) => {
  const e = document.createElement(tag);
  if (content !== undefined) e.textContent = content;
  if (cls) e.className = cls;
  return e;
};
const vector = (type, fields) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg",type);
  for (const [name,value] of Object.entries(fields)) e.setAttribute(name, value);
  return e;
};
function save(data, name, type="application/json") {
  const a = node("a");
  a.href = URL.createObjectURL(new Blob([type === "application/json" ? JSON.stringify(data,null,2) : data],{type}));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),1000);
}
function bar(label, fraction, output, top=false) {
  const p = node("progress");
  p.setAttribute("aria-label",label);
  p.value = fraction;
  const row = node("div",undefined,top ? "bar top" : "bar");
  row.append(node("span",label),p,node("strong",output));
  return row;
}
function table(id,rows) {
  $(id).replaceChildren();
  for (const cells of rows) {
    const row = $(id).insertRow();
    for (const v of cells) row.insertCell().textContent = v;
  }
}
const methods = {
  mixture:"Order model", voice:"Speech only", paired:"Trust pairing",
  rotation:"Assume rotation", permutation:"Assume shuffle", fallback:"Drop conflicts",
  marginals:"Separate beliefs", oracle:"Link oracle"
};
const why = {
  mixture:"Average over four possibilities for how the images arrived. Each assignment keeps the same meaning across both appearances of a letter.",
  voice:"Ignore all four images. Every repeated letter uses the same spoken digit.",
  paired:"Assume the order is correct. Multiply speech and image probabilities at the same position.",
  rotation:"Average over the four circular shifts, including the original order.",
  permutation:"Average over all 24 ways to arrange the images, with equal prior weight.",
  fallback:"Use speech alone if any pair of top guesses disagree. Otherwise trust the pairing.",
  marginals:"Compute the order model, then discard dependence between the four letters. This tests how much the joint distribution matters.",
  oracle:"Privileged control. Restore the original links for related images and ignore unrelated images. This control knows information unavailable to the model."
};
const sections = {
  sensor:["Speech × handwriting","When signals ","disagree","Four spoken digits set the rules for a calculation. The writing might be in the wrong order. Can AXIOM still find the answer?"],
  lesson:["Handwriting × supervision","Learn from ","answers","A simulator returns the result of a calculation. Watch AXIOM recover labels from those replies and train a small classifier on the spot."],
  evidence:["Archived experiment · 20 seeds","Does ","order matter?","Compare the same spoken programs under four correspondence conditions. The full study includes helpful, misleading and irrelevant evidence."]
};
const operators = ["Add","XOR","Min","Max"];
const letters = "ABCD";
const initialOrder = () => [0,1,2,3];
let page = "sensor", request = 0, chosen = null, order = initialOrder(), showTruth = false;
let sensor, lesson, evidence;
for (const [k,name] of Object.entries(methods)) {
  $("method").add(new Option(name,k));
  if (k !== "mixture") $("hist-control").add(new Option(name,k));
}
function drawGrid(values, speech) {
  const canvas = node("canvas");
  const width = speech ? 13 : 8;
  canvas.width = width*18;
  canvas.height = 8*18;
  const ctx = canvas.getContext("2d");
  values.forEach((v,i) => {
    if (speech) {
      const intensity = .12+.88*Math.min(1,Math.abs(v)/2.4);
      ctx.fillStyle = (v >= 0 ? "rgba(208,181,255," : "rgba(94,222,210,") + intensity + ")";
    } else ctx.fillStyle = "rgba(170,248,221,"+(.035+.965*v/16)+")";
    ctx.fillRect((i%width)*18,Math.floor(i/width)*18,16,16);
  });
  return canvas;
}
function tile(d, i, speech) {
  const field = speech ? "voice" : "visual";
  const p = d[field][i], k = winner(p), digit = d.alphabet[k];
  const group = node(speech?"figure":"button",undefined,"tile");
  const row = node("div",undefined,"row");
  const name = speech ? letters[i] : "Ink "+(i+1);
  row.append(node("b",name+" · "+digit),node("small",pct(p[k],0)));
  const grid = drawGrid((speech ? d.standardized : d.blocks)[i],speech);
  group.append(row,grid);
  const info = name+", "+(speech?"speech":"handwriting")+" read as "+digit+". "+pct(p[k],2);
  group.setAttribute("aria-label",info);
  group.title = p.map((v,j)=>d.alphabet[j]+"   "+pct(v,3)).join("\n");
  if (speech) group.title += "\nTime runs downwards. Purple is above the training mean and mint is below.";
  if (!speech) {
    group.setAttribute("aria-pressed",String(chosen===i));
    group.onclick = () => {
      if (chosen === null || chosen === i) {
        chosen = chosen === i ? null : i;
        paintSelection();
        return;
      }
      [order[chosen],order[i]] = [order[i],order[chosen]];
      chosen = null;
      refresh();
    };
  }
  return group;
}
function paintSelection() {
  Array.from($("images").children).forEach((e,i)=>e.setAttribute("aria-pressed",String(chosen===i)));
  text("instruction", chosen===null ? "Choose two images to swap their positions. The speech stays fixed." :
    "Image "+(chosen+1)+" selected. Choose a second image to swap, or select it again to cancel.");
}
function links(d) {
  const g = $("links");
  g.replaceChildren();
  g.setAttribute("aria-label","Speech above and handwriting below. Lines show agreement between individual predictions, not known links.");
  for (let a=0;a<4;a++) for (let b=0;b<4;b++) {
    const score = d.voice[a].reduce((s,p,i)=>s+p*d.visual[b][i],0);
    const x=80+160*a, y=80+160*b;
    const line = vector("path",{d:"M"+x+" 1 C"+x+" 28 "+y+" 24 "+y+" 51",
      fill:"none",stroke:score>.5?"#8cdfcf":"#af9bfc","stroke-width":.65+2*score,
      opacity:.115+score*.76});
    const tip=vector("title",{});
    tip.textContent=letters[a]+" and image "+(b+1)+" · agreement "+pct(score);
    line.append(tip);
    g.append(line);
  }
}
function renderProgram(d) {
  const target = $("equation");
  target.replaceChildren(node("b",d.operands[0]));
  const ops = showTruth ? d.codes : d.symbols.map(winner);
  d.layout.forEach((v,i) => {
    const op = node("span",letters[v],"operator c"+v);
    op.append(node("small",operators[ops[v]]));
    const term = node("div",undefined,"term");
    term.append(op,node("b",d.operands[i+1]));
    target.append(term);
  });
  text("rule",(showTruth?"True operators. ":"Most likely operator per letter. The answer sums over all assignments and may differ from this single reading. ")+
    "Read left to right. Addition wraps at 8. "+operators.map((s,i)=>d.alphabet[i]+" = "+s).join(" · ")+".");
  text("reveal",showTruth ? "Show model estimates" : "Reveal true operators");
  $("reveal").setAttribute("aria-pressed",String(showTruth));
  $("steps").replaceChildren(...d.trace.map((row,i) => {
    const k = winner(row);
    const label = (!i ? "Start" : i+" · "+letters[d.layout[i-1]]+" with "+d.operands[i])+" → "+k;
    const e = bar(label,row[k],pct(row[k]),i===8);
    e.title = row.map((x,n)=>n+" · "+pct(x,4)).join("\n");
    return e;
  }));
}
const readNames={five:"Quick test", optimal_discrete:"Planned", information:"Information", fixed:"Left to right",
  full:"Read all", threshold:"99% confidence"};
function renderReading(d) {
  const a=d.acquisition;
  $("reading").hidden=!a;
  if (!a) return;
  const quick=a.plans.five, planned=a.plans.optimal_discrete;
  text("read-summary","Answer "+quick.answer+" · "+planned.requests.length+" of 4 images with planning");
  text("read-reason", (quick.requests.length ?
      "The quick test asked for all four images." :
      "The quick test settled the answer from speech alone.")+
    " All four policies matched the full order model. "+(quick.answer===d.truth ?
      "This answer was correct." : "This answer was wrong. Stopping preserves the decision, including its mistakes."));
  $("requests").replaceChildren(...Object.entries(a.plans).map(([name,p])=>{
    const row=node("div");
    row.append(node("b",readNames[name]));
    for (let i=0;i<4;i++) row.append(i<p.requests.length ? node("span",p.requests[i]+1,"read") : node("span","–"));
    row.append(node("small",p.requests.length+"/4"),node("strong","→ "+p.answer));
    row.setAttribute("aria-label",readNames[name]+", reads "+(p.requests.map(i=>i+1).join(", ")||"none")+", answer "+p.answer);
    return row;
  }));
  text("bounds","The quick test's lower bound on the word lead was "+quick.margin.toPrecision(5)+
    ". The planner's final minimum answer lead was "+planned.margin.toPrecision(5)+
    ". These are unnormalised differences, with a stopping threshold of "+a.guard+". A failed check asks for more evidence.");
  $("model-download").href="/api/studio/model?alphabet="+d.alphabet;
  text("model-download","Save AXJ1 · "+a.bytes.toLocaleString("en-US")+" bytes ↓");
}
function renderSensor(d) {
  sensor=d;
  chosen=null;
  $("case").value = d.case+1;
  $("voices").replaceChildren(...order.map((_,i)=>tile(d,i,true)));
  $("images").replaceChildren(...order.map((_,i)=>tile(d,i,false)));
  paintSelection();
  links(d);
  $("restore").disabled=d.frozen_replay;
  text("source",d.frozen_replay?"Live · frozen inputs":"Live · manual swap");
  const p=d.predictions[d.method], good=p.answer===d.truth;
  text("answer",p.answer);
  text("mass",pct(p.scores[p.answer],2)+" probability");
  text("expected","Correct answer "+d.truth);
  text("verdict",good?"Correct":"Miss");
  $("verdict").className=good?"chip right":"chip wrong";
  $("choices").replaceChildren(...p.scores.map((v,i)=>{
    const bin=node("div",undefined,i===p.answer?"bin top":"bin");
    const plot=vector("svg",{viewBox:"0 0 32 54",preserveAspectRatio:"none"});
    plot.append(vector("rect",{x:0,y:54-v*54,width:32,height:54*v,rx:3,fill:i===p.answer?"#6841d6":"#b2a5db"}));
    bin.title="Answer "+i+" · "+pct(v,5);
    bin.setAttribute("aria-label",bin.title);
    bin.append(plot,node("span",i));
    return bin;
  }));
  $("regimes").replaceChildren(...["Aligned","Rotated","Shuffled","Unrelated"].map((s,i)=>
    bar(s,d.regimes[i],pct(d.regimes[i]),winner(d.regimes)===i)));
  renderReading(d);
  renderProgram(d);
  $("methods").replaceChildren(...Object.entries(methods).map(([k,label])=>{
    const m=d.predictions[k], value=m.scores[d.truth];
    const item=node("button",undefined,k===d.method?"method top":"method");
    item.setAttribute("aria-pressed",String(k===d.method));
    const pr=node("progress"); pr.value=value; pr.setAttribute("aria-label","Probability of correct answer");
    item.append(node("span",label),node("b",m.answer,m.answer===d.truth?"right":"wrong"),pr,node("strong",pct(value)));
    item.title=why[k];
    item.onclick=()=>{$("method").value=k; refresh();};
    return item;
  }));
  text("explanation",why[d.method]);
  text("filtered",d.filter_size ? d.filter_size+" matching cases in this condition. Case numbers start at 1." : "");
  $("proof").replaceChildren(...d.certificates.map(p=>{
    const card=node("div");
    card.append(node("b",methods[p.method]+" → "+p.answer+" · "+p.bits+"-bit check"),
      node("span","Assignments visited "+p.visited+" · leader ≥ "+(Math.floor(p.lower*10000)/100).toFixed(2)+
        "% · rival ≤ "+(Math.ceil(p.upper_rival*10000)/100).toFixed(2)+"%"));
    return card;
  }));
  text("provenance","Speech row IDs: "+d.voice_ids.join(", ")+"\nImage row IDs: "+d.visual_ids.join(", ")+
    "\nOrder: "+d.order.join(", ")+"\nSeed: "+d.model.seed+"\nVoice SHA-256: "+d.model.voice+
    "\nVisual SHA-256: "+d.model.visual+"\nFixture SHA-256: "+d.archive_sha256+
    (d.acquisition?"\nAXJ1 SHA-256: "+d.acquisition.sha256:""));
}

function stroke(d, i) {
  const known = d.domains[i].length===1;
  const fig=node("figure",undefined,known?"resolved":"");
  const canvas=node("canvas"); canvas.width=canvas.height=128;
  const ctx=canvas.getContext("2d");
  ctx.strokeStyle=known?"#165e4e":"#453181";
  ctx.lineWidth=6; ctx.lineJoin=ctx.lineCap="round"; ctx.beginPath();
  d.points[i].forEach(([x,y],k)=>k?ctx.lineTo(14+x,114-y):ctx.moveTo(14+x,114-y));
  ctx.stroke();
  ctx.fillStyle="#d67438";ctx.beginPath();ctx.arc(14+d.points[i][0][0],114-d.points[i][0][1],5,0,2*Math.PI);ctx.fill();
  const cap=node("figcaption");
  const options=d.domains[i].map(k=>d.alphabet[k]);
  cap.append(node("span",i+1),node("b",known?options[0]:"?"));
  fig.append(canvas,cap);
  fig.title="Item "+(i+1)+" · possible labels "+options.join(", ")+" · UCI row "+d.rows[i];
  fig.setAttribute("aria-label",fig.title);
  return fig;
}
function renderLesson(d) {
  lesson=d;
  text("known",d.known+" of "+d.n+" recovered");
  text("spent",d.step+" "+(d.step===1?"reply":"replies")+" used");
  $("strokes").replaceChildren(...d.points.map((_,i)=>stroke(d,i)));
  const done=d.step===d.steps;
  $("ask").disabled=$("finish").disabled=done;
  $("save-packet").disabled=!done;
  $("undo").disabled=$("restart").disabled=!d.step;
  text("round",done?"All labels recovered. The full packet independently decodes to the same exchange." :
    "Item numbers appear at bottom left. Hover to see the remaining possibilities. Orange marks the start of each stroke.");
  text("read-question","Each item stands for an operation. "+operators.map((m,i)=>d.alphabet[i]+" = "+m).join(" · ")+
    ". Read left to right. Addition wraps at "+(2**d.width)+".");
  table("log",d.questions.map(([i,j,a,b,c,y],k)=>[k+1,(i+1)+" · "+(j+1),[a,b,c].join(", "),y,d.log[k]]));
  if (!d.step) table("log",[["—","—","—","—",0]]);
  const scoreLabels={adaptive:"Recovered",single:"One per reply",bits:"Equal raw bits"};
  $("learned").replaceChildren(...Object.entries(d.scores).map(([m,v])=>{
    const label=scoreLabels[m]+" · "+(v?.support||0);
    return bar(label,v?v.correct/v.n:0,v?pct(v.correct/v.n):"—",m==="adaptive");
  }));
  text("heldout",d.step?(d.known?"":"No label is certain yet. Only the controls can train. ")+
    "Scores cover "+d.scores.single.n.toLocaleString("en-US")+" held-out trajectories. Each row shows how many items were used. The raw-bit control has at most "+d.n+" available items.":"Ask for a reply to fit the first model.");
  $("cost").replaceChildren(...[
    ["Fixed-width replies",d.raw_bits+" bits"],["Prefix-coded replies",d.coded_bits+" bits"],
    ["Complete packet",done ? d.packet.length/2+" bytes":"Pending"]].map(([label,value])=>{
      const row=node("div");row.append(node("span",label),node("b",value));return row;
    }));
  text("framing","AXR1");
  table("theory",d.theory.map(v=>[v.width+" bits",v.expected.toFixed(2),v.asymptotic_rate]));
}
function renderEvidence(d) {
  evidence=d;
  const condition=$("hist-regime").value, control=$("hist-control").value;
  const data=d.rows[$("hist-alphabet").value], block=data[condition];
  $("summary").replaceChildren(...Object.keys(methods).map(k=>
    bar(methods[k],block.accuracy[k].mean,pct(block.accuracy[k].mean,2), k==="mixture")));
  text("delta-heading","Order model vs "+methods[control]);
  const diff=block.delta[control], pp=x=>(x>0?"+":"")+(x*100).toFixed(2);
  text("delta",pp(diff.mean)+" pp");
  $("delta").classList.toggle("negative",diff.mean<0);
  text("interval","95% interval from "+pp(diff.ci95[0])+" to "+pp(diff.ci95[1])+" percentage points");
  text("wins",diff.wins+" seeds better · "+diff.losses+" worse · "+diff.ties+" tied");
  const names={aligned:"Aligned",rotation:"Rotated",permutation:"Shuffled",unrelated:"Unrelated",average:"Average"};
  table("conditions",Object.keys(names).map(k=>{
    const {accuracy,brier}=data[k];
    return [names[k], ...["mixture","voice","paired"].map(m=>pct(accuracy[m].mean,2)), brier.mixture.mean.toFixed(4)];
  }));
  $("read-study").hidden=!d.acquisition;
  if (d.acquisition) {
    const key=$("hist-alphabet").value, row=d.acquisition.rows[key];
    text("read-population","Digit set "+key+" · All four conditions combined, regardless of the condition selected above. "+
      "The separate test used "+row.programs+" new programs per condition and 20 models. The quick test skipped all images "+
      pct(row.skip.mean,2)+" of the time. Counts compare answers with full inference, including incorrect answers.");
    const rows=Object.entries(row.policies).map(([k,v])=>[readNames[k],v.reads.mean.toFixed(3),v.changed]);
    rows.splice(1,0,[readNames.five,(4*(1-row.skip.mean)).toFixed(3),row.changed]);
    table("read-history",rows);
  }
}
async function refresh(extra={}) {
  const id=++request, pane=page;
  const isSensor=pane==="sensor", isLesson=pane==="lesson";
  const reset=extra.find && extra.find!=="any";
  if (reset) {
    order=initialOrder();
    $("method").value="mixture";
  }
  const payload = isSensor ? {
    case:Number($("case").value)-1, alphabet:$("alphabet").value,
    regime:$("regime").value,method:$("method").value,order,...extra
  } : isLesson ? {
    alphabet:$("lesson-alphabet").value,width:Number($("width").value),seed:Number($("seed").value),
    n:Number($("items").value),step:0,...extra
  } : null;
  text("status","Computing…");
  $(pane).setAttribute("aria-busy","true");
  $("error").hidden=true;
  if (isSensor) {
    $("export").disabled=true;
    $("model-download").removeAttribute("href");
  }
  if (isLesson) for (const k of ["ask","undo","restart","finish","save-packet","save-lesson"]) $(k).disabled=true;
  try {
    const response=await fetch("/api/studio/"+pane,payload ? {
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)
    }:{});
    const d=await response.json();
    if (id!==request) return;
    if (!response.ok) throw new Error(d.error||"No data received");
    if (isSensor) {renderSensor(d); $("export").disabled=false;}
    else if (isLesson) {renderLesson(d); $("save-lesson").disabled=false;}
    else renderEvidence(d);
    $("status").className="ready";
    text("status",pane==="evidence"?"Archive loaded":"Local CPU online");
  } catch (e) {
    if (id!==request) return;
    $("status").className="";
    text("status","Check inputs");
    $("error").hidden=false;
    text("error","Could not update the displayed results. "+e.message);
  } finally {
    if (id===request) $(pane).setAttribute("aria-busy","false");
  }
}
function activate(section) {
  page=section;
  const [category,start,end,intro]=sections[section];
  text("category",category);
  $("title").replaceChildren(start,node("em",end));
  text("intro",intro);
  for (const k of Object.keys(sections)) $(k).hidden=k!==page;
  for (const button of document.querySelectorAll("[data-page]")) button.setAttribute("aria-pressed",String(button.dataset.page===page));
  refresh(page==="lesson" && lesson ? {step:lesson.step} : {});
}
for (const button of document.querySelectorAll("[data-page]")) button.onclick=()=>{
  const section=button.dataset.page;
  history.replaceState(null,"","#"+section);
  activate(section);
};
for (const button of document.querySelectorAll("[data-find]")) button.onclick=()=>refresh({find:button.dataset.find});
function changeCase(delta=0) {
  order=initialOrder();
  if (delta) $("case").value=((Number($("case").value)-1+delta+2048)%2048)+1;
  refresh();
}
$("back").onclick=()=>changeCase(-1);
$("next").onclick=()=>changeCase(1);
$("restore").onclick=()=>changeCase();
$("read-example").onclick=()=>{
  $("alphabet").value="0123";
  $("regime").value="permutation";
  $("case").value=3;
  $("method").value="mixture";
  changeCase();
};
for (const k of ["case","alphabet","regime"]) $(k).onchange=()=>changeCase();
$("method").onchange=()=>refresh();
$("reveal").onclick=()=>{if(sensor){showTruth=!showTruth;renderProgram(sensor);}};
$("export").onclick=()=>save(sensor,"axiom-sensor-"+sensor.alphabet+"-"+(sensor.case+1)+".json");
for (const k of ["lesson-alphabet","items","width","seed"]) $(k).onchange=()=>refresh();
$("shuffle").onclick=()=>{$("seed").value=(Number($("seed").value)+1)%100000;refresh();};
$("restart").onclick=()=>refresh();
$("ask").onclick=()=>refresh({step:lesson.step+1});
$("undo").onclick=()=>refresh({step:lesson.step-1});
$("finish").onclick=()=>refresh({step:lesson.steps});
$("save-lesson").onclick=()=>save(lesson,"axiom-replies-"+lesson.seed+".json");
$("save-packet").onclick=()=>save(Uint8Array.from(lesson.packet.match(/../g),x=>parseInt(x,16)),
  "axiom-"+lesson.alphabet+"-"+lesson.width+"bit.axr","application/octet-stream");
for (const k of ["hist-alphabet","hist-control","hist-regime"]) $(k).onchange=()=>{if(evidence)renderEvidence(evidence);};
$("save-data").onclick=()=>save(evidence,"axiom-alignment-summary.json");
activate(Object.keys(sections).includes(location.hash.slice(1)) ? location.hash.slice(1) : "sensor");
