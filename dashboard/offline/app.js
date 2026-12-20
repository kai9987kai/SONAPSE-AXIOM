"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const set=(id,text)=>{$(id).textContent=text;};
  const cases=JSON.parse($("examples").textContent);
  const labels={local:"Original planner",six:"Six moves",wait:"Always wait",first:"First contact",
    streak:"Contact streak",count:"Count all",hybrid:"Hybrid count",bank:"Packed bank"};
  const notes={local:"Replan around the gate whenever it is next to the courier.",
    six:"After six alternating moves on one edge, wait when the preferred step is blocked.",
    wait:"Follow the static shortest plan. Wait whenever the gate blocks the preferred step.",
    first:"Switch on the third appearance of the first contact label since reset.",
    streak:"Switch when three successive contacts share a label.",
    count:"Switch when the number of contacts exceeds six times the grid width.",
    hybrid:"Track the first label. After a mismatch, count all contacts instead.",
    bank:"Switch when any contact label appears a third time. A pickup or a new wall clears the counts."};
  const commands=["South","East","North","West","Wait","Collect"];
  let name="focus",pos=0,key="bank",current=null,inspected=[],tick=0,full=true,timer=null;
  const group=()=>cases[name];
  const currentMap=()=>group().boards[pos];
  const offset=()=>group().key==="6789"?6:0;
  const digits=value=>MotionCheck.order(value).map(x=>x+offset()).join("");
  const selected=()=>inspected.find(v=>v.policy===key);
  function options(id,items,active){
    $(id).replaceChildren(...items.map(([value,title])=>new Option(title,value)));
    $(id).value=String(active);
  }
  function notice(message,failure=false){
    $("notice").hidden=failure||!message;
    $("error").hidden=!failure||!message;
    set(failure?"error":"notice",message);
  }
  function stop(){
    clearInterval(timer);timer=null;set("play","▶ Play");
  }
  function draw(){
    const b=current.board,n=b.n;
    const ctx=$("grid").getContext("2d");
    const size=900/n,u=x=>x%n*size,y=x=>Math.floor(x/n)*size;
    const row=current.rows[tick-1],p=row?.p??b.start,gate=row?.gate??b.track[0];
    const cargo=row?.cargo??0,at=cargo===4?b.depot:b.stops[current.task[cargo]];
    const path=current.rows.slice(0,tick),observed=new Set([b.start,p]);
    for(const step of path)for(const v of step.observation)if(v>=0)observed.add(v);
    function square(cell,radius,fill,inset=.035){
      ctx.fillStyle=fill;
      ctx.beginPath();
      ctx.roundRect(u(cell)+size*inset,y(cell)+size*inset,size*(1-2*inset),size*(1-2*inset),size*radius);
      ctx.fill();
    }
    function circle(cell,r,color){
      ctx.fillStyle=color;ctx.beginPath();
      ctx.arc(u(cell)+size/2,y(cell)+size/2,r*size,0,2*Math.PI);ctx.fill();
    }
    function label(cell,text,color){
      ctx.fillStyle=color;ctx.textAlign="center";ctx.textBaseline="middle";
      ctx.font="bold "+Math.floor(.38*size)+"px Segoe UI, sans-serif";
      ctx.fillText(text,u(cell)+size/2,y(cell)+size*.51);
    }
    ctx.clearRect(0,0,900,900);
    for(let j=0;j<n*n;j++){
      const seen=observed.has(j),wall=b.closed.has(j)&&(full||seen);
      square(j,.10,wall?(seen?"#96b1b5":"#62878c"):seen?"#29515a":"#1b3d43");
      if(!seen&&!full)circle(j,.035,"#477279");
    }
    function line(points,color,thickness){
      ctx.strokeStyle=color;ctx.lineWidth=size*thickness;ctx.lineCap=ctx.lineJoin="round";ctx.beginPath();
      points.forEach((v,i)=>ctx[i?"lineTo":"moveTo"](u(v)+size/2,y(v)+size/2));ctx.stroke();
    }
    if(full){
      ctx.setLineDash([size*.07,size*.12]);
      line(b.track,"#cf8657",.05);
      ctx.setLineDash([]);
    }
    line([b.start,...path.map(x=>x.p)],"#59a892",.13);
    if(row&&row.p!==row.old)line([row.old,p],"#9bf4bf",.14);
    if(p!==b.start)label(b.start,"S","#9fc0bb");
    for(const [i,cell] of [...b.stops,b.depot].entries()){
      if(p===cell)continue;
      if(cell===at)circle(cell,.435,"#e5ddff");
      if(i===4)square(cell,.05,"#bddad9",.20);
      else circle(cell,.333,cell===at?"#ad9cf1":"#bddad9");
      label(cell,i===4?"D":String(offset()+i),"#163337");
    }
    circle(p,.355,"#e7fff3");circle(p,.296,"#80edac");
    if(b.stops.includes(p))label(p,String(offset()+b.stops.indexOf(p)),"#102d32");
    else if(p===b.depot)label(p,"D","#102d32");
    else circle(p,.095,"#0b6652");
    if(full||row?.visible){
      const shift=gate===p||b.stops.includes(gate)||b.depot===gate||b.start===gate;
      const r=size*(shift ? .14 : .23);
      ctx.save();ctx.translate(u(gate)+size*(shift ? .76 : .5),y(gate)+size*(shift ? .25 : .5));
      ctx.rotate(Math.PI/4);ctx.fillStyle="#ffa86d";ctx.fillRect(-r,-r,2*r,2*r);ctx.restore();
    }
    $("grid").setAttribute("aria-label","Tick "+tick+", at column "+p%n+", row "+Math.floor(p/n)+", "+cargo+" of 4 collected");
  }
  function seek(t,manual=true){
    if(manual)stop();
    if(!current)return;
    tick=Math.min(current.rows.length,Math.max(0,t));
    $("tick").value=tick;
    set("at","Tick "+tick+" / "+current.rows.length);
    $("prev").disabled=!tick;$("next").disabled=tick===current.rows.length;
    const row=current.rows[tick-1];
    set("decision",row?[commands[row.action],row.cargo+"/4 stops",row.known+" walls known",
        row.token!==null?"Blocked step · label "+row.token:row.visible?"Gate adjacent":"Gate out of view",
        row.trigger===tick?"Switched now":row.trigger?"Wait rule active":null].filter(Boolean).join("   ·   "):
        "Start · The courier knows the stops and learns adjacent walls as it moves.");
    $("jump").value=String(tick);
    if($("jump").selectedIndex<0)$("jump").value="";
    draw();
  }
  function paint(){
    current=selected();
    const [returned,ticks,moves,cargo,walls,trigger,searches]=current.metrics;
    const g=group(), decision=g.orders[pos],truth=g.truth[pos],assigned=!g.key;
    const user=name==="user",correct=truth===current.value;
    const b=current.board;
    const type=user?"Imported output":assigned?"Assigned order":"EXG1 · "+(offset()?"6–9":"0–3")+" · drift";
    set("board",b.n+" × "+b.n+" grid · "+(user?"Custom":(assigned?"Mission ":"Trip ")+g.ids[pos]));
    set("source",type);
    set("policyName",labels[key]);
    set("predictionTitle",user?"Order code":assigned?"Assigned":"Predicted");
    set("predicted",digits(current.value));
    set("expected",user?"Unknown":digits(truth));
    set("byte",assigned?"—":g.states[pos]+" → "+decision[1]);
    const success=returned&&(user||correct);
    $("outcome").className="pill"+(success?"":" warn");
    set("outcome",!returned?"Timed out":user?"Returned":correct?"Delivered":"Wrong order");
    let explain=user?"No request label was imported. Returning to the depot alone cannot confirm delivery.":
      !correct?"The model chose a different order. Even an on-time return earns no delivery credit.":
      !returned?"The order is correct. The courier missed the deadline for this policy.":
      assigned?"A supplied itinerary isolates the motion policy. No model ran for this case.":
      "The predicted order matches the request. The courier reached the depot in "+ticks+" ticks.";
    if(!assigned)explain+=" EXG1 entered at level "+decision[5]+" of 4.";
    set("explanation",explain);
    set("budget","Deadline · "+b.limit+" ticks");
    set("distinct",notes[key]);
    const table=$("paths");table.replaceChildren();
    for(const arm of inspected){
      const row=document.createElement("tr"),first=document.createElement("td"),button=document.createElement("button");
      const on=key===arm.policy;
      if(on)row.className="active";
      button.textContent=labels[arm.policy];button.setAttribute("aria-pressed",String(on));
      button.onclick=()=>change(arm.policy);
      first.append(button);row.append(first);
      for(const i of [1,5,2,6]){
        const td=document.createElement("td"),miss=i===1&&!arm.metrics[0];
        td.textContent=miss?"Miss":i===5&&!arm.metrics[i]?"—":String(arm.metrics[i]);
        if(miss)td.className="warn";
        row.append(td);
      }
      table.append(row);
    }
    set("passed","Actions match");
    set("count",ticks+" ticks · "+moves+" moves · "+searches+" searches");
    set("what",user?"The JavaScript planner matched the supplied line. Its input order and origin are unverified.":
        "An independent JavaScript replay matched the saved actions and metrics for all eight policies. The neural prediction is recorded.");
    $("tick").max=ticks;
    $("events").replaceChildren();
    const jumps=[["","Choose an event"],[0,"Start"]];
    for(const row of current.rows){
      const label=row.tick===trigger?"Switch":row.token!==null?"Obstruction":row.action===5?"Pickup":null;
      if(label){
        const pin=document.createElement("i");
        pin.className=row.tick===trigger?"change":row.action===5?"pick":"";
        pin.style.left=(100*row.tick/ticks)+"%";$("events").append(pin);
        jumps.push([row.tick,label+" · tick "+row.tick]);
      }
    }
    if(jumps.at(-1)[0]!==ticks)jumps.push([ticks,"End · tick "+ticks]);
    options("jump",jumps,0);
    $("detect").disabled=!trigger;
    $("scene").hidden=false;$("save").disabled=false;
    $("map").setAttribute("aria-pressed",String(full));$("local").setAttribute("aria-pressed",String(!full));
    seek(trigger||Math.min(ticks,Math.max(1,Math.floor(ticks*.6))));
  }
  function change(next){
    stop();
    key=next;$("policy").value=key;paint();
  }
  function show(nextName,nextPos,policy){
    stop();
    try{
      const g=cases[nextName],board=g.boards[nextPos];
      const models=g.routes[nextPos].map(line=>MotionCheck.verify(board,line));
      if(models.some(r=>r.value!==g.orders[nextPos][0]))throw new Error("Recorded order mismatch");
      name=nextName;pos=nextPos;inspected=models;
      options("group",["focus","0123","6789","assigned","user"].filter(k=>cases[k]).map(k=>[k,cases[k].title]),name);
      options("case",g.ids.map((id,i)=>[i,name==="user"?"Imported":(g.key?"Trip ":"Mission ")+id]),pos);
      $("forward").disabled=pos===g.ids.length-1;$("back").disabled=pos===0;
      key=models.some(v=>v.policy===policy)?policy:models[0].policy;
      options("policy",models.map(v=>[v.policy,labels[v.policy]]),key);
      set("status","Offline · checked");$("status").className="";
      notice("");paint();
    }catch(e){
      set("status","Mismatch");$("status").className="warn";notice(e.message,true);
      current=null;$("scene").hidden=true;$("save").disabled=true;
    }
  }
  $("group").onchange=()=>show($("group").value,0,key);
  $("case").onchange=()=>show(name,+$("case").value,key);
  $("back").onclick=()=>show(name,pos-1,key);
  $("forward").onclick=()=>show(name,pos+1,key);
  $("policy").onchange=()=>change($("policy").value);
  $("jump").onchange=()=>{if($("jump").value!=="")seek(+$("jump").value);};
  $("tick").oninput=()=>seek(+$("tick").value);
  $("prev").onclick=()=>seek(tick-1);
  $("next").onclick=()=>seek(tick+1);
  $("detect").onclick=()=>seek(current.metrics[5]);
  for(const id of ["map","local"])$(id).onclick=()=>{
    full=id==="map";
    $("map").setAttribute("aria-pressed",String(full));$("local").setAttribute("aria-pressed",String(!full));draw();
  };
  $("play").onclick=()=>{
    if(timer)return stop();
    if(tick===current.rows.length)seek(0);
    set("play","Ⅱ Pause");
    timer=setInterval(()=>{seek(tick+1,false);if(tick===current.rows.length)stop();},230);
  };
  $("verify").onclick=async()=>{
    stop();$("verify").disabled=true;
    try{
      let count=0,actions=0;
      for(const k of ["focus","0123","6789","assigned"]){
        notice("Checking "+cases[k].title+"…");
        await new Promise(resolve=>setTimeout(resolve,16));
        const result=MotionCheck.confirm(cases[k]);
        count+=result.count;actions+=result.actions;
      }
      notice(count+" recorded routes matched, including "+actions.toLocaleString("en-US")+" actions across all example groups.");
    }catch(e){notice(e.message,true);}
    finally{$("verify").disabled=false;}
  };
  $("save").onclick=()=>{
    const plain=currentMap()+"\n"+current.line+"\n";
    const file=document.createElement("a");
    file.href=URL.createObjectURL(new Blob([plain],{type:"text/plain"}));
    file.download="axiom-"+name+"-"+group().ids[pos]+"-"+key+".txt";
    file.click();setTimeout(()=>URL.revokeObjectURL(file.href),1200);
  };
  $("copy").onclick=()=>{
    if(!current)return;
    $("inputMap").value=currentMap();$("inputRoute").value=current.line;$("issue").hidden=true;
  };
  $("import").onclick=()=>{
    stop();
    try{
      const map=$("inputMap").value.trim(),line=$("inputRoute").value.trim();
      const result=MotionCheck.verify(map,line);
      cases.user={title:"Imported · one policy",boards:[map],ids:["AXN1"],routes:[[line]],key:null,truth:[null],
                  states:[null],orders:[[result.value]]};
      $("issue").hidden=true;
      show("user",0,result.policy);
      $("transfer").open=false;
      $("scene").scrollIntoView({block:"start"});
    }catch(e){
      set("issue",e.message+" The current case is unchanged.");$("issue").hidden=false;
    }
  };
  show(name,pos,key);
})();
