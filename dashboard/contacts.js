"use strict";
// Shares the SVG renderer, clock, intervention controls and tick convention with Motion lab.
(() => {
  Object.assign(names,{first:"First contact",streak:"Contact streak",count:"Count all",
                       hybrid:"Hybrid count",bank:"Packed bank"});
  const policies=["local","six","wait","first","streak","count","hybrid","bank"];
  const examples={
    first_recovered:[320,"six","first"],first_lost:[18,"six","first"],
    bank_gain:[1090,"six","bank"],bank_late:[14447,"local","bank"],
    count_recovered:[6485,"six","count"],streak_lost:[30,"six","streak"],
    hybrid_lost:[18,"six","hybrid"],wait_lost:[9044,"local","wait"],
    timeout:[22165,"local","bank"]
  };
  const descriptions={
    first:"Keep the first contact label. Switch on its third appearance, even if other labels intervene.",
    streak:"Switch after three matching contacts in a row. Ticks without a contact don’t break the run.",
    count:"Count every contact. Switch when there have been more contacts than two for every possible label.",
    hybrid:"Watch the first label. If a different one appears, keep a total count instead.",
    bank:"Keep a separate count for every label. Switch as soon as any count reaches three.",
    local:"Remember walls and plan around an adjacent gate. Replan at each step, even when the route repeats."
  };
  const triggerVisible = a => a.trigger>0 && a.trigger<=deadline();
  function selectPair(base,arm){
    state.base=$("base").value=base;
    state.arm=$("arm").value=arm;
    for(const o of $("arm").options)o.disabled=o.value===base;
    set("baseLabel",names[base]);
  }
  function queryString(){
    return new URLSearchParams({number:state.packet.number,base:state.base,arm:state.arm,h:state.factor});
  }
  function showWitness(a){
    const w=a.witness;
    $("witness").hidden=!(w && triggerVisible(a));
    $("witnessTicks").replaceChildren();
    if($("witness").hidden)return;
    const [first,last]=w.repeat;
    set("proofText","Label "+w.symbol+" appeared three times. Before ticks "+first+" and "+last+
        " the position, map, cargo and hidden phase matched.");
    for(let i=0;i<3;i++){
      const tick=w.ticks[i],button=element("button","Tick "+tick+" · φ"+w.phases[i]);
      button.title="Inspect tick "+tick+", hidden phase "+w.phases[i]+" of "+state.packet.period+" (zero-based)";
      button.setAttribute("aria-pressed",String(tick===state.t));
      button.onclick=()=>go(tick);
      $("witnessTicks").append(button);
    }
  }
  function explain(code,z,mode){
    if(!code)return "Empty memory";
    if(code===255)return "Latched until the courier finishes or times out";
    if(mode==="count"||code>2*z)return (code>2*z?code-2*z:code)+" contacts counted · switch at "+(2*z+1);
    return "Label "+((code-1)%z)+" saved · "+(code>z?"seen twice":"seen once");
  }
  function inspection(){
    const a=selected(), k=state.arm, t=Math.min(end(a),state.t), row=a.history[t-1];
    const bits=$("bits"), arrows=$("arrows");
    bits.classList.toggle("packed",k==="bank");
    showWitness(a);
    if(k==="six"||k==="wait"){
      inspect();
      return;
    }
    const fired=triggerVisible(a)&&t>=a.trigger;
    const used=fired?a.trigger:t;
    const active=a.history[used-1];
    const noMemory=k==="local";
    badge("phase",noMemory?"No monitor":fired?"Triggered":"Watching",fired?"good":"");
    set("headline",noMemory?"Replan locally":fired?"Loop confirmed":row?.token!=null?"Next step blocked":"Watching for contacts");
    set("why",fired?"The detector switched at tick "+a.trigger+
        ". Wait if the next preferred step is blocked. The detector stays on for the rest of this trip.":descriptions[k]);
    set("finishOld",finish(baseline()));
    set("finishNew",finish(a));
    bits.hidden=noMemory;
    arrows.replaceChildren();
    if(noMemory){
      for(let i=t-6;i<t;i++)arrows.append(element("span",a.history[i]?signs[a.history[i].action]:"·"));
      set("event","Recent movements");
      set("bitLabel","Local observation");
      set("stateCode",row?.gate_seen?"Gate visible":"No gate");
      set("signals","The original policy uses no recovery state.");
      return;
    }
    const contacts=[];
    for(let i=0;i<used;i++){
      const step=a.history[i];
      if(step.wall_change||step.action===5)contacts.length=0;
      if(step.token!=null)contacts.push(step);
    }
    const line=contacts.slice(-6);
    const saved=active?parseInt(active.outgoing.slice(0,2),16):0;
    const z=3*state.packet.board.side;
    const hot=fired?a.witness.symbol:k==="bank"?line.at(-1)?.token:
      k!=="count"&&saved>0&&saved<=2*z?(saved-1)%z:null;
    for(let i=line.length-6;i<line.length;i++){
      const item=line[i], chip=element("span",item?.token??"·",item&&item.token===hot?(fired?"end":"active"):"");
      if(item)chip.title="Tick "+item.tick+" · contact "+item.token;
      arrows.append(chip);
    }
    set("event",contacts.length+" contact"+(contacts.length===1?"":"s")+" since reset"+
      (fired?" · frozen at switch":active?.wall_change?" · new wall":active?.action===5?" · pickup":contacts.length>6?" · latest six":""));
    const after=row?.outgoing||"00".repeat(a.bytes), before=row?.incoming||after;
    set("bitLabel",a.bytes+" byte"+(a.bytes>1?"s":"")+" · hex");
    bits.replaceChildren();
    if(k==="bank"){
      const bytes=after.match(/../g);
      const occupied=bytes.reduce((count,b,idx)=>{
        for(let i=0;i<5&&idx*5+i<z;i++)count+=(Math.floor(parseInt(b,16)/(3**i))%3)>0?1:0;
        return count;
      },0);
      set("stateCode",fired?"Latched":occupied+" / "+z+" labels");
      bytes.forEach((hex,i)=>{
        const node=element("span",hex.toUpperCase(),hex==="ff"?"latched":hex!=="00"?"on":"");
        node.title=fired?"Latched":"Labels "+(5*i)+"–"+Math.min(5*i+4,z-1);
        bits.append(node);
      });
      set("signals",fired?"FF in byte 1 signals a switch. Other bytes are now clear.":"Each byte holds up to five counts in base three. Each count can be 0, 1 or 2.");
    }else{
      set("stateCode",before.toUpperCase()+" → "+after.toUpperCase());
      for(const b of parseInt(after,16).toString(2).padStart(8,"0"))bits.append(element("span",b,b==="1"?"on":""));
      set("signals",explain(parseInt(after,16),z,k));
    }
  }
  function table(){
    if(state.packet)history.replaceState(null,"","/contacts?"+queryString());
    if(!state.summary)return;
    $("study").hidden=false;
    const data=state.summary.deadlines[state.factor], six=state.base==="six";
    const gains=six?"gains_vs_six":"gains", losses=six?"losses_vs_six":"losses";
    const listing=document.createElement("table"), titles=document.createElement("tr");
    for(const name of ["Policy","On time","Gained","Lost","Avg ticks"])titles.append(element("th",name));
    listing.append(titles);
    for(const key of policies){
      const x=data[key], base=key===state.base, tr=document.createElement("tr");
      if(key===state.arm)tr.className="active";
      const columns=[names[key],pct(x.rate),base?"–":num(x[gains]),base?"–":num(x[losses]),x.ticks.toFixed(1)];
      for(const value of columns)tr.append(element("td",value));
      listing.append(tr);
    }
    $("table").replaceChildren(listing);
    const selectedRow=data[state.arm], effect=selectedRow[six?"vs_six":"vs_local"];
    set("lift",pp(effect.mean)+" percentage points");
    set("interval",names[state.arm]+" versus "+names[state.base]+". The paired 95% interval across 32 blocks runs from "+
        pp(effect.ci95[0])+" to "+pp(effect.ci95[1])+" points.");
    set("contrast",num(selectedRow[gains])+" gained, "+num(selectedRow[losses])+" lost. All counts use "+
        names[state.base]+" as the reference at "+state.factor+" × side.");
    const registered=state.summary.deadlines["12"].first;
    set("registered","Primary test "+(state.summary.primary_passed?"passed":"missed its target")+
        ". At 12 × side, first contact gained "+registered.gains_vs_six+" returns and lost "+registered.losses_vs_six+
        " against six moves. Its lower confidence limit had to exceed +0.100 points. Other tests are descriptive.");
    const long=state.summary.deadlines["12"][state.arm];
    set("cost","At the long deadline, "+names[state.arm]+" used "+long.mean_searches.toFixed(2)+
        " route searches per mission, with "+num(long.additional_searches)+" second searches on obstructed steps. The tick budget excludes computing time.");
    for(const b of $("horizons").querySelectorAll("button"))b.setAttribute("aria-pressed",String(+b.dataset.h===state.factor));
  }
  function openPair(){
    if(!state.packet)return;
    const a=selected(), b=baseline();
    set("subtitle",a.bytes?"Watch a courier recognise a repeated obstruction using "+(a.bytes===1?"one byte":a.bytes+" bytes")+" of extra state.":
        state.arm==="six"?"Watch the five-bit motion detector react to repeated reversals.":"Compare how a courier adapts to a moving gate.");
    const t=triggerVisible(a)?a.trigger:triggerVisible(b)?b.trigger:Math.min(end(a),end(b));
    go(t);
    table();
  }
  async function refresh(){
    if(!$("controls").reportValidity())return;
    pause();
    const id=++state.request, start=performance.now();
    state.packet=null;
    $("status").className="";set("status","Replaying");
    $("error").hidden=true;$("scene").hidden=true;$("save").disabled=true;
    try{
      const body=await json("/api/contacts?number="+encodeURIComponent($("number").value));
      if(id!==state.request)return;
      if(!body.matched_saved_routes||body.summary_sha256!==state.summary.summary_sha256)throw new Error("Evidence version mismatch");
      state.packet=body;
      set("case","Mission "+num(body.number));
      const n=body.board.side;
      set("geometry",n+" × "+n+" · seed "+body.seed+" · start phase "+body.phase+" of "+body.period+" (0-based)");
      $("stations").replaceChildren(...body.order.map(x=>element("b",x)));
      set("scope","All eight routes match the recorded actions. The full terrain and phase are for review only. The courier sees adjacent cells and remembers walls.");
      set("timing","Live simulation · "+Math.round(performance.now()-start)+" ms including request · assigned order");
      openPair();
      $("scene").hidden=false;$("save").disabled=false;
      $("status").className="online";set("status","Live · verified");
    }catch(e){
      if(id===state.request){state.packet=null;set("status","Unavailable");error(e.message);}
    }
  }
  function setup(){
    state.inspector=inspection;
    bindTransport(table);
    $("number").oninput=()=>{$("examples").value="";};
    $("controls").onsubmit=e=>{e.preventDefault();refresh();};
    $("examples").onchange=()=>{
      const choice=examples[$("examples").value];
      if(!choice)return;
      $("number").value=choice[0];
      selectPair(choice[1],choice[2]);
      state.factor=12;
      refresh();
    };
    $("arm").onchange=$("base").onchange=()=>{
      $("examples").value="";
      const base=$("base").value, arm=$("arm").value;
      selectPair(base,base===arm?state.base:arm);
      if(state.packet)openPair();else table();
    };
    $("save").onclick=()=>{
      const trace={...state.packet,view:{base:state.base,arm:state.arm,tick:state.t,deadline:deadline(),full_map:state.full}};
      const link=document.createElement("a");
      link.href=URL.createObjectURL(new Blob([JSON.stringify(trace,null,2)+"\n"],{type:"application/json"}));
      link.download="axiom-contacts-"+trace.number+".json";
      link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1500);
    };
    const params=new URLSearchParams(location.search);
    const base=params.get("base")==="local"?"local":"six";
    const arm=params.get("arm");
    selectPair(base,policies.includes(arm)&&arm!==base?arm:"first");
    state.factor=[4,6,12].includes(+params.get("h"))?+params.get("h"):12;
    if(params.has("number")){
      const number=params.get("number");
      if(/^[0-9]{1,5}$/.test(number)&&+number>=1&&+number<=32768)$("number").value=+number;
      else $("number").value="";
    }
    if(!params.size)$("examples").value="first_recovered";
  }
  async function boot(){
    setup();
    try{
      state.summary=await json("/api/contacts/summary");
      const audit=state.summary.audit;
      set("cert","The Python and C99 checks covered "+num(audit.scalar)+" scalar transitions and "+
          num(audit.bank_per_byte)+" transitions of individual packed bytes. The 12-byte lower bound applies to detecting every first triplicate over unrestricted 60-label streams. A particular map can need less.");
      table();
      if(!$("number").value){
        set("status","Choose a mission");
        error("Enter a mission number from 1 to 32,768 and select Replay.");
        return;
      }
      await refresh();
    }catch(e){
      set("status","Unavailable");error(e.message);
      $("controls").onsubmit=e=>{e.preventDefault();location.reload();};
    }
  }
  boot();
})();
