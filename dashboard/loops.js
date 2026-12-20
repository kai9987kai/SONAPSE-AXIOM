"use strict";
const $ = id => document.getElementById(id);
const names = {local:"Original planner",six:"Six-move detector",four:"Four-move control",wait:"Wait when blocked"};
const moves = ["South", "East", "North", "West", "Wait", "Collect"];
const signs = ["↓","→","↑","←","Ⅱ","+"];
const buttons = {
  rescued:["First rescue","six",12],
  triggered_but_failed:["Late recovery","six",12],
  missed:["Undetected failure","six",12],
  four_intervenes_on_success:["Early intervention","four",12],
  four_loses:["Four moves lose","four",12],
  wait_loses:["Waiting loses","wait",12],
  four_loses_at_4:["Four moves lose · 4×","four",4],
  four_loses_at_6:["Four moves lose · 6×","four",6],
  wait_loses_at_4:["Waiting loses · 4×","wait",4],
  wait_loses_at_6:["Waiting loses · 6×","wait",6],
  wait_later:["Waiting takes longer","wait",12]
};
const state = {arm:"six", factor:12, t:0, full:true, packet:null, summary:null, request:0, timer:null};
const num = x => x.toLocaleString("en-US");
const pct = x => (100*x).toFixed(2)+"%";
const pp = x => (x>0?"+":"")+(100*x).toFixed(3);
const set = (id,s) => {$(id).textContent=s;};
const eq = (p,q) => p && q && p[0]===q[0] && p[1]===q[1];
const indexOf = (frame,n) => frame[1]*n+frame[0];
const offset = () => state.packet.source==="6789"?6:0;
const deadline = () => state.factor * state.packet.board.side;
const returned = a => a.returned && a.ticks<=deadline();
const end = a => Math.min(deadline(),a.ticks);
const finish = a => returned(a) ? "Tick "+a.ticks : "Missed at "+deadline();
const selected = () => state.packet.arms[state.arm];
const baseline = () => state.packet.arms[state.base||"local"];
const replayEnd = () => Math.max(end(selected()),end(baseline()));
const pressed = (id,v) => $(id).setAttribute("aria-pressed",String(v));
function badge(id,text,style=""){
  $(id).className="badge "+style;
  set(id,text);
}
function element(tag,text,cls=""){
  const e = document.createElement(tag);
  e.className=cls;
  e.textContent=text;
  return e;
}
function draw(id,arm,color){
  const a = state.packet.arms[arm], b = state.packet.board, n=b.side;
  const t=Math.min(state.t,end(a)), row=a.history[t-1];
  const at = row?row.after:b.start, cargo = row?row.cargo:0;
  const cells = new Set();
  const walls=new Set(b.walls.map(w=>indexOf(w,n)));
  const points=[b.start];
  for(let i=0;i<t;i++){
    const f=a.history[i];
    const [x,y]=f.before;
    for(const [u,v] of [[x,y],[x+1,y],[x-1,y],[x,y+1],[x,y-1]]){
      if(u>=0&&v>=0&&u<n&&v<n) cells.add(v*n+u);
    }
    if(!eq(f.after,points[points.length-1]))points.push(f.after);
  }
  cells.add(indexOf(at,n));
  const dim=n*44, svg=$(id);
  svg.setAttribute("viewBox","0 0 "+dim+" "+dim);
  svg.setAttribute("aria-label",names[arm]+", tick "+t+", courier at "+at.join(", ")+", "+cargo+" collected");
  const frag=document.createDocumentFragment();
  function add(tag,attrs,text=null){
    const obj=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [key,value] of Object.entries(attrs))obj.setAttribute(key,value);
    if(text!==null)obj.textContent=text;
    frag.appendChild(obj);
  }
  const x=p=>p[0]*44+22, y=p=>p[1]*44+22;
  const point=p=>x(p)+","+y(p);
  for(let i=0;i<n*n;i++){
    const col=i%n,r=Math.floor(i/n),seen=cells.has(i),filled=walls.has(i)&&(state.full||seen);
    add("rect",{x:col*44+1.2,y:r*44+1.2,width:41.6,height:41.6,rx:5.4,
        fill:filled?(seen?"#46425e":"#87839b"):(seen?"#e8e7f2":"#f3f3f9")});
    if(!state.full && !seen)add("circle",{cx:col*44+22,cy:r*44+22,r:1.5,fill:"#d5d4e4"});
  }
  if(state.full)add("polyline",{points:b.gate.map(point).join(" "),fill:"none",stroke:"#e59669","stroke-width":1.5,"stroke-dasharray":"2 4"});
  add("polyline",{points:points.map(point).join(" "),fill:"none",stroke:color,opacity:.38,
                  "stroke-width":5.5,"stroke-linecap":"round","stroke-linejoin":"round"});
  if(points.length>1)add("polyline",{points:points.slice(-2).map(point).join(" "),fill:"none",stroke:color,
      "stroke-width":5.5,"stroke-linecap":"round"});
  const label=(p,text,ink,dy=5,dx=0,size=15)=>add("text",{x:x(p)+dx,y:y(p)+dy,"text-anchor":"middle",
    "font-size":size,"font-weight":700,fill:ink},text);
  for(const [i,p] of [...b.stations,b.depot].entries()){
    const active=cargo===4?i===4:i===state.packet.order[cargo];
    if(eq(p,at))continue;
    add("rect",{x:x(p)-13,y:y(p)-13,width:26,height:26,rx:i===4?4:13,fill:active?"#6045c9":"#fff",
      stroke:i===4?"#312d47":"#907bdf","stroke-width":1.4});
    if(active)add("circle",{cx:x(p),cy:y(p),r:17,stroke:"#907bdf",fill:"none","stroke-width":1.4});
    label(p,i===4?"D":i+offset(),active?"white":"#443685");
  }
  if(!eq(b.start,at))label(b.start,"S","#868199",5,0,13);
  const gate=state.full?b.gate[Math.max(0,t-1)%b.gate.length]:row?.gate_seen;
  if(gate){
    const shift=eq(gate,at)||b.stations.some(p=>eq(gate,p))||eq(gate,b.depot);
    const cx=x(gate)+(shift?12:0), cy=y(gate)-(shift?12:0), s=shift?12:21;
    add("rect",{x:cx-s/2,y:cy-s/2,width:s,height:s,rx:3,fill:"#dc6627",stroke:"white","stroke-width":1.6,
      transform:"rotate(45 "+cx+" "+cy+")"});
    if(!shift)add("path",{d:"M"+(cx-5)+" "+cy+"h10",stroke:"white","stroke-width":2.5,"stroke-linecap":"round"});
  }
  add("circle",{cx:x(at),cy:y(at),r:13,fill:color,stroke:"#fff","stroke-width":2.7});
  const station=b.stations.findIndex(p=>eq(at,p));
  if(station!==-1||eq(at,b.depot))label(at,station<0?"D":station+offset(),"white",4,0,13);
  else add("circle",{cx:x(at),cy:y(at),r:4,fill:"white"});
  svg.replaceChildren(frag);
  set(id+"Action",row?moves[row.action]+" · "+cargo+"/4":"Ready · 0/4");
  set(id+"Score",(row?.known||0)+" walls known");
  const done=t===end(a);
  if(done)badge(id+"State",returned(a)?"On time":"Timed out",returned(a)?"good":"bad");
  else if(row?.fallback||row?.active)badge(id+"State","Wait rule","good");
  else badge(id+"State",row?"En route":"At start");
}
function inspect(){
  const a=selected(), t=Math.min(end(a),state.t), row=a.history[t-1];
  const six=state.arm==="six", wait=state.arm==="wait", fired=a.trigger>0&&t>=a.trigger;
  const span=six?6:4, last=row?.outgoing||0;
  const through=fired?a.trigger:t;
  const count=fired?span:Math.floor(last/4);
  badge("phase",wait?"No monitor":fired?"Triggered":six?"Watching":"Early control",fired?"good":"");
  set("headline",wait?"Wait for a clear step":fired?(six?"Loop detected":"Early switch"):"Watching for reversals");
  set("why",wait?"Plan around remembered walls. If the gate blocks the next step, wait for it to move.":
      fired?(six?"The wall map stayed fixed for six alternating moves. Switch to waiting when the next step is blocked.":
      "Four moves can prompt a switch on a route that would have succeeded. This control has no guarantee."):
      "Each reversal extends the run. A pickup, a pause or a newly discovered wall breaks the sequence.");
  const arrows=$("arrows"); arrows.replaceChildren();
  for(let i=through-span;i<through;i++){
    const e=a.history[i];
    const node=element("span",e?signs[e.action]:"·",!wait&&i>=through-count?(fired?"end":"active"):"");
    if(e){node.title="Tick "+e.tick+" · "+moves[e.action];node.setAttribute("aria-label",node.title);}
    arrows.appendChild(node);
  }
  set("event",wait?"Most recent actions":fired?"Count reached "+span+" at tick "+a.trigger:
      count+" of "+span+" moves"+(row?.wall_change?" · New wall":""));
  $("bits").replaceChildren(...last.toString(2).padStart(5,"0").split("").map(b=>element("span",b,b==="1"?"on":"")));
  $("bits").hidden=wait;
  set("bitLabel",wait?"Current gate":six?"Five-bit state":"Control state");
  set("stateCode",wait?(row?.gate_seen?"Adjacent":"Out of view"):String(row?.incoming||0)+" → "+last);
  set("signals",six&&row?[...row.activations].filter(x=>x==="1").length+" / "+row.activations.length+
     " gates active · INT8 verified":wait?"The next free step follows the static route.":
     six?"Ready for the first movement.":"Four-move heuristic · software only");
  set("finishOld",finish(baseline()));
  set("finishNew",finish(a));
}
function render(){
  if(!state.packet)return;
  state.t=Math.max(0,Math.min(state.t,replayEnd()));
  $("tick").max=replayEnd(); $("tick").value=state.t;
  set("count","Tick "+state.t+" / "+deadline());
  set("armLabel",names[state.arm]);
  pressed("full",state.full);pressed("observed",!state.full);
  set("visibility",state.full?"Full terrain for inspection only":"Sensed cells and known stops · gate visible only when adjacent");
  $("previous").disabled=state.t===0;
  $("next").disabled=state.t===replayEnd();
  $("trigger").disabled=!selected().trigger||selected().trigger>deadline();
  draw("left",state.base||"local","#205cb2");
  draw("right",state.arm,"#127d66");
  (state.inspector||inspect)();
}
function pause(){
  clearInterval(state.timer);state.timer=null;set("play","▶ Play");
}
function go(t){
  pause();state.t=t;render();
}
function start(){
  const at=selected().trigger;
  go(at&&at<=deadline()?at+2:Math.min(16,deadline()));
}
function report(){
  if(!state.summary)return;
  $("study").hidden=false;
  for(const btn of $("horizons").querySelectorAll("button"))btn.setAttribute("aria-pressed",String(+btn.dataset.h===state.factor));
  const data=state.summary.fresh.deadlines[state.factor];
  const table=document.createElement("table"),titles=document.createElement("tr");
  for(const name of ["Policy","On time","Gained","Lost","Avg ticks"])titles.appendChild(element("th",name));
  table.append(titles);
  for(const k of Object.keys(names)){
    const x=data[k], tr=document.createElement("tr");
    if(k===state.arm)tr.className="active";
    for(const text of [names[k],pct(x.rate),k==="local"?"–":num(x.wins),k==="local"?"–":num(x.losses),x.mean_ticks.toFixed(1)]){
      tr.appendChild(element("td",text));
    }
    table.append(tr);
  }
  $("table").replaceChildren(table);
  const entry=data[state.arm], e=entry.difference_vs_local;
  set("lift",pp(e.mean)+" percentage points");
  set("interval",names[state.arm]+" versus original. Paired 95% interval over 32 blocks from "+pp(e.ci95[0])+" to "+pp(e.ci95[1])+" points.");
  set("contrast",num(entry.wins)+" extra returns and "+num(entry.losses)+" original successes lost. This table uses assigned orders on fresh maps. The deadline is "+state.factor+" times the grid width.");
}
function summaryView(){
  const f=state.summary.fresh;
  for(const [key,entry] of Object.entries(buttons)){
    if(f.first_examples[key]!==null&&f.first_examples[key]!==undefined){
      $("examples").add(new Option(entry[0],key));
    }
  }
  const proof=state.summary.audit;
  set("cert","The compiled monitor uses "+proof.graph.gates+" gates, with "+proof.partition_sizes.at(-1)+
      " distinct states. All "+proof.encoding_cases+" input patterns were checked against the reference. The recurrence argument is a mathematical proof under the simulator rules.");
  report();
}
function fields(){
  const key=$("source").value;
  const custom=key==="custom", neural=!custom&&key!=="fresh";
  $("number").max=neural?20480:32768;
  if(+($("number").value)>Number($("number").max))$("number").value=1;
  for(const [field,hide] of [["numField",custom],["pickField",key!=="fresh"||!state.summary],["wireField",!neural],
      ["seedField",!custom],["sizeField",!custom],["orderField",!custom]]){
    $(field).hidden=hide; $(field).querySelector("input,select").disabled=hide;
  }
}
function input(){
  const key=$("source").value, params=new URLSearchParams({source:key});
  for(const id of (key==="fresh"?["number"]:key==="custom"?["seed","side","word"]:["number","schedule"])){
    params.set(id,$(id).value);
  }
  return params;
}
async function json(url){
  const response=await fetch(url),data=await response.json();
  if(!response.ok)throw new Error(data.error||"Request failed");
  return data;
}
function error(message){
  set("error",message);$("error").hidden=false;
}
async function refresh(){
  if(!$("controls").reportValidity())return;
  pause();
  const request=++state.request, params=input(), now=performance.now();
  $("error").hidden=true;
  $("save").disabled=true;$("status").className="";set("status","Computing");
  $("scene").hidden=true;
  try{
    const reply=await json("/api/loops?"+params);
    if(request!==state.request)return;
    state.packet=reply;
    const b=reply.board, learned=reply.model;
    set("case",reply.number?"Mission "+num(reply.number):"Custom mission");
    set("geometry",b.side+" × "+b.side+" · seed "+reply.seed);
    set("orderLabel",learned?"EXG1 predicts":"Collect in order");
    $("stations").replaceChildren(...reply.order.map(x=>element("b",x+offset())));
    set("decision",learned?(learned.prediction_correct?"Correct order":"Target "+reply.target.map(x=>x+offset()).join(" ")):"");
    set("scope",(learned?"EXG1 seed 211, stream "+learned.stream+", trip "+learned.trip+". ":"")+
      (reply.matched_saved_routes?"All four recomputed paths match the saved actions. ":
       learned?"New paths for a wrong prediction. A return earns no delivery credit. ":"New simulation. Excluded from the results below. ")+
      "The deadline applies to both paths. Map reveal never changes a decision.");
    set("timing","Live simulation · "+Math.round(performance.now()-now)+" ms including request · INT8 state checked at each tick");
    $("scene").hidden=false;
    $("save").disabled=false;
    $("status").className="online";set("status",reply.matched_saved_routes?"Live · verified":"Live · simulation");
    history.replaceState(null,"","/loops?"+params);
    start();report();
  }catch(e){
    if(request===state.request){state.packet=null;set("status","Unavailable");error(e.message);}
  }
}
function setupLoop(){
$("controls").onsubmit=event=>{event.preventDefault();refresh();};
$("arm").onchange=()=>{state.arm=$("arm").value;if(state.packet)start();report();};
$("examples").onchange=()=>{
  const key=$("examples").value;
  if(!key)return;
  $("number").value=state.summary.fresh.first_examples[key]+1;
  state.arm=$("arm").value=buttons[key][1];state.factor=buttons[key][2];refresh();
};
$("source").onchange=()=>{
  $("examples").value="";$("number").value=1;fields();refresh();
};
$("schedule").onchange=refresh;
$("number").onchange=()=>{$("examples").value="";refresh();};
}
// Both motion pages use the same tick controls, map and deadline convention.
function bindTransport(onHorizon){
$("observed").onclick=()=>{state.full=false;render();};
$("full").onclick=()=>{state.full=true;render();};
$("play").onclick=()=>{
  if(state.timer)return pause();
  if(state.t===replayEnd())state.t=0;
  set("play","Ⅱ Pause");
  state.timer=setInterval(()=>{state.t++;render();if(state.t>=replayEnd())pause();},270);
};
$("previous").onclick=()=>go(state.t-1);
$("next").onclick=()=>go(state.t+1);
$("tick").oninput=()=>go(+$("tick").value);
$("trigger").onclick=()=>go(selected().trigger);
$("horizons").onclick=e=>{
  if(!e.target.dataset.h)return;
  pause();state.factor=+e.target.dataset.h;
  render();onHorizon();
};
}
function setupLoopExport(){
$("save").onclick=()=>{
  const data={...state.packet,view:{arm:state.arm,deadline:deadline(),tick:state.t,full_map:state.full}};
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+"\n"],{type:"application/json"}));
  a.download="axiom-loop-"+data.source+"-"+(data.number||data.seed)+".json";
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
};
}
async function init(){
  try{state.summary=await json("/api/loops/summary");summaryView();}
  catch(e){$("pickField").hidden=true;set("cert","Historical report unavailable.");}
  const params=new URLSearchParams(location.search);
  if(!params.has("source")){
    if(state.summary)$("number").value=(state.summary.fresh.first_examples.rescued??0)+1;
    else $("source").value="custom";
  }
  for(const key of ["source","number","schedule","side","seed","word"])if(params.has(key))$(key).value=params.get(key);
  if(!$("source").value)$("source").value="fresh";
  fields();await refresh();
}
if(!document.body.hasAttribute("data-contacts")){
  setupLoop();
  bindTransport(report);
  setupLoopExport();
  init();
}
