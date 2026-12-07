"use strict";
const by = id => document.getElementById(id);
let state, recorded, runResult, playback, revision = 0;
const names = {prototype:"Matched filter",decoder:"Learned decoder",connectome:"Connectome",plasticity:"Plasticity",memory:"Memory",compiler:"Circuit",software:"Software"};

async function api(path, body) {
  const response = await fetch(path, body === undefined ? undefined : {
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}

function options(select, values, format = x => x) {
  const selected = select.value;
  select.replaceChildren(...values.map(value => new Option(format(value), value)));
  if (values.includes(selected)) select.value = selected;
}

function modelURL() {
  by("download").href = "/api/export?id=" + encodeURIComponent(by("model").value);
}

function modelOptions(models) {
  options(by("model"), models, name => name.startsWith("exports/") ? name.split("/").at(-1) : name);
}

function showModules() {
  const enabled = state.variant_modules?.[by("variant").value] || state.modules;
  for (const input of by("modules").querySelectorAll("input")) {
    input.disabled = !enabled.includes(input.value);
    input.parentElement.hidden = input.disabled;
  }
}

function progress(latest) {
  const pending = new Map();
  for (const seed of latest.progress) {
    const profile = seed.split("/")[0];
    if (!latest.records.includes(profile)) pending.set(profile, 1+(pending.get(profile)||0));
  }
  by("progress").hidden = pending.size === 0;
  by("progress").textContent = [...pending].map(([profile,n])=>profile+" · "+n+" completed seeds").join(" | ");
  if(latest.job){
    const status=by("training-status");
    status.hidden=false;
    status.textContent="Smoke run "+latest.job.status+(latest.job.error ? " · "+latest.job.error : "");
    by("train").disabled=latest.job.status==="training";
  }
}

async function prepare(preferred) {
  state = await api("/api/state");
  modelOptions(state.models);
  const selected = preferred || state.models.find(name=>name.startsWith("exports/"));
  if (selected) by("model").value = selected;
  options(by("variant"), state.models.length ? state.variants : ["A3","A4"]);
  by("variant").value = state.models.length ? "A11" : "A4";
  options(by("record"), state.records);
  progress(state);
  by("modules").replaceChildren(...state.modules.map(module => {
    const label = document.createElement("label");
    label.className = "check";
    const input = document.createElement("input");
    input.type = "checkbox"; input.value = module; input.checked = true;
    label.append(input, document.createTextNode(names[module]));
    return label;
  }));
  showModules();
  by("connection").textContent = "Local runtime online";
  by("connection").classList.add("on");
  modelURL();
  if (state.records.length) {
    try { await getRecord(); }
    catch (error) { by("bars").textContent=error.message; }
  }
  else by("bars").textContent = state.progress.length ? "Completed seeds · " + state.progress.join(", ") : "Benchmark receipts will appear after a run.";
}

function chart(canvas, draw) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "12px Segoe UI";
  draw(ctx, canvas.width, canvas.height);
}

function dot(ctx, x, y, radius, color) {
  ctx.beginPath(); ctx.arc(x,y,radius,0,Math.PI*2); ctx.fillStyle=color; ctx.fill();
}

function edge(ctx, a, b, color, width=1) {
  ctx.strokeStyle=color; ctx.lineWidth=width;
  ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
}

function drawGraph(graph, decision) {
  chart(by("graph"), (ctx,w,h) => {
    const xy = graph.nodes.map((_,i) => [w/2+Math.cos(i*2*Math.PI/graph.nodes.length-.8)*86,h/2+Math.sin(i*2*Math.PI/graph.nodes.length-.8)*65]);
    graph.edges.forEach(e => {
      if (e.source === e.target) {
        const [x,y]=xy[e.source];ctx.beginPath();ctx.arc(x+12,y-10,15,0,Math.PI*2);ctx.strokeStyle="#b9a7f0";ctx.stroke();
      } else edge(ctx,xy[e.source],xy[e.target],e.weight<0 ? "#da7184" : "#a798df",1+Math.abs(e.weight)*9);
    });
    const picked = decision.operations.at(-1);
    const activities = decision.activations.filter(x => x.routing?.length).at(-1)?.routing.at(-1);
    graph.nodes.forEach((name,i) => {
      const [x,y]=xy[i], active=name===picked;
      dot(ctx,x,y,23,active?"#573ebb":activities?.[i] > 0.2 ? "#d4c5fa" : "#ece6fc");
      ctx.fillStyle=active?"#fff":"#3a287c";ctx.textAlign="center";ctx.fillText(name,x,y+4);
    });
    ctx.textAlign="left";
  });
  by("graph-caption").textContent = graph.edges.length + " synapses · violet excitation · rose inhibition";
}

function drawCircuit(graph) {
  chart(by("circuit"), (ctx,w,h) => {
    const depth=Array(graph.inputs).fill(0), columns=new Map();
    for(const n of graph.nodes) depth[n.id]=1+Math.max(0,...n.inputs.map(i=>depth[i]));
    depth.forEach((d,i) => { if(!columns.has(d))columns.set(d,[]); columns.get(d).push(i); });
    const points=[];
    columns.forEach((nodes,d)=>nodes.forEach((id,i)=>points[id]=[14+(w-28)*d/(columns.size-1 || 1),13+(h-26)*(i+1)/(nodes.length+1)]));
    graph.nodes.forEach(n=>n.inputs.forEach(i=>edge(ctx,points[i],points[n.id],"#cbc2e8")));
    points.forEach(([x,y],id)=>dot(ctx,x,y,graph.outputs.includes(id)?4:2.4,id<graph.inputs?"#197e71":"#6146bf"));
  });
  by("circuit-raw").textContent = JSON.stringify({purpose:graph.purpose,gates:graph.gates,depth:graph.depth,precision:graph.precision,nodes:graph.nodes},null,2);
}

function showWorld() {
  if (!runResult) return;
  const env=runResult.environment, i=Number(by("tick").value), frame=env.timeline[i];
  const legend = env.success ? "Completed" : "Budget exhausted";
  by("tick-label").firstChild.nodeValue = "Tick "+(i+1)+"/"+env.timeline.length+" · "+legend;
  chart(by("world-view"), (ctx,w,h) => {
    const size=env.world.size, cell=Math.floor(Math.min(w-24,h-20)/size);
    const marginX=(w-cell*size)/2, marginY=(h-cell*size)/2;
    function square([x,y],color){ctx.fillStyle=color;ctx.fillRect(marginX+x*cell,marginY+y*cell,cell-1,cell-1);}
    function marker([x,y],color){dot(ctx,marginX+(x+.5)*cell,marginY+(y+.5)*cell,cell*.29,color);}
    for(let x=0;x<size;x++)for(let y=0;y<size;y++)square([x,y],"#e9e9f4");
    env.world.obstacles.forEach(p=>square(p,"#c6cbdc"));
    frame.known_obstacles.forEach(p=>square(p,"#596883"));
    square(env.world.home,"#c4e8dc");
    env.world.resources.forEach((p,k)=>marker(p,k===frame.instruction?"#146852":"#91bcad"));
    marker(frame.hazard,"#d65772");marker(frame.agent,"#6146bf");
  });
}

function render(r) {
  clearInterval(playback); playback=null; by("play").textContent="Play";
  runResult=r;
  by("expected").textContent=r.case.expected;by("answer").textContent=r.decision.answer;
  by("control").textContent=r.control.answer;by("work").textContent=r.decision.work;
  by("trace-status").textContent=r.trace_verified?"Trace verified":"Trace failed";
  by("task").textContent="Operands "+r.case.operands.join(" · ")+" | decoded "+r.decision.operations.join(" → ")+" | expected "+r.case.operations.join(" → ");
  by("routes").replaceChildren(...r.decision.records.map(event=>{
    const node=document.createElement("li"), label=document.createElement("strong"), detail=document.createElement("small");
    label.textContent=names[event.module] || event.module;
    detail.textContent=" · "+event.reason+" · "+event.work;
    node.append(label,detail); return node;
  }));
  by("activations").textContent=JSON.stringify({precision:r.precision,memory:r.memory,activations:r.decision.activations},null,2);
  by("tick").max=r.environment.timeline.length-1;by("tick").value=0;
  drawGraph(r.connectome,r.decision);drawCircuit(r.circuit);showWorld();
}

async function run() {
  const request = ++revision;
  const body={};
  for(const id of ["model","variant","split","topology","scale"]) body[id]=by(id).value;
  for(const id of ["case","world","grid","bits"]) body[id]=Number(by(id).value);
  body.disabled=[...by("modules").querySelectorAll("input:not(:checked)")].map(x=>x.value);
  body.calibrate=by("calibrate").checked;
  by("run").disabled=true;
  try {
    const result = await api("/api/run",body);
    if (request === revision) render(result);
  }
  catch (error) {if (request === revision) by("task").textContent=error.message;}
  finally {if (request === revision) by("run").disabled=false;}
}

function drawBars() {
  if (!recorded) return;
  const items=recorded.summaries.filter(x=>(x.family==="shared"||x.family===by("budget").value)&&x.split===by("measure").value);
  items.sort((x,y)=>Number(x.variant.match(/\d+/)[0])-Number(y.variant.match(/\d+/)[0]) || x.variant.localeCompare(y.variant));
  by("bars").replaceChildren(...items.map(row=>{
    const wrapper=document.createElement("div"), name=document.createElement("span"), value=document.createElement("span"), bar=document.createElement("progress");
    wrapper.className="bar-row";name.textContent=row.variant;bar.value=row.mean;bar.max=1;bar.setAttribute("aria-label",row.variant+" mean accuracy");
    value.textContent=(row.mean*100).toFixed(1)+"%";
    if(row.ci95)wrapper.title="95% CI "+row.ci95.map(x=>(x*100).toFixed(1)+"%").join(" to ");
    wrapper.append(name,bar,value);return wrapper;
  }));
}

async function getRecord() {
  if (!by("record").value) return;
  recorded=await api("/api/record?id="+encodeURIComponent(by("record").value));
  by("record-details").textContent=JSON.stringify({config:recorded.config,training:recorded.training,precision:recorded.precision,native:recorded.native},null,2);
  drawBars();
}

by("trial").addEventListener("submit",event=>{event.preventDefault();run();});
by("modules").addEventListener("change",run);
by("variant").addEventListener("change",()=>{showModules();run();});
by("model").addEventListener("change",()=>{modelURL();run();});
by("tick").addEventListener("input",showWorld);
by("play").addEventListener("click",()=>{
  if(!runResult)return;
  if(playback){clearInterval(playback);playback=null;by("play").textContent="Play";return;}
  by("play").textContent="Pause";by("tick").value=0;showWorld();
  playback=setInterval(()=>{
    if(Number(by("tick").value)>=Number(by("tick").max)){by("play").click();return;}
    by("tick").value=Number(by("tick").value)+1;showWorld();
  },170);
});
by("audit").addEventListener("click",async()=>{
  try {
    const data=await api("/api/audit",{model:by("model").value});
    by("audit-summary").textContent=(data.package?.ok?"Package verified. ":data.package?.failure || "No package selected. ")+data.compiler.operand_cases.toLocaleString()+" circuit operand cases checked.";
    by("audit-raw").hidden=false;by("audit-raw").textContent=JSON.stringify(data,null,2);
  }catch(error){by("audit-summary").textContent=error.message;}
});
by("import").addEventListener("change",async()=>{
  try {
    const file=by("import").files[0];if(!file)return;
    if(file.size>36000)throw new Error("Archive exceeds upload limit");
    const raw=new Uint8Array(await file.arrayBuffer());
    const imported=await api("/api/import",{archive:btoa(String.fromCharCode(...raw))});
    await prepare(imported.model);await run();
    by("audit-summary").textContent="Imported and verified";
  }catch(error){by("audit-summary").textContent=error.message;}
  finally{by("import").value="";}
});
by("record").addEventListener("change",()=>getRecord().catch(error=>{by("bars").textContent=error.message;}));
by("train").addEventListener("click",async()=>{
  const status=by("training-status");
  by("train").disabled=true;
  status.hidden=false;
  try {
    await api("/api/experiments",{});
    status.textContent="Smoke run training";
  }catch(error){
    status.textContent=error.message;
    by("train").disabled=false;
  }
});
for(const id of ["budget","measure"])by(id).addEventListener("change",drawBars);
prepare().then(run).catch(error=>{by("connection").textContent=error.message;});
setInterval(async ()=>{
  try {
    const latest=await api("/api/state");
    if (!state) return;
    progress(latest);
    if (latest.records.join()!==state.records.join()) {
      options(by("record"),latest.records);
      if(!recorded)await getRecord();
    }
    if (latest.models.join()!==state.models.join()) {
      modelOptions(latest.models);
      modelURL();
    }
    state=latest;
  }catch(error){by("progress").textContent=error.message;}
},10000);
