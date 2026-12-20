"use strict";
(() => {
  const $=id=>document.getElementById(id);
  const put=(id,value)=>{$(id).textContent=value;};
  const num=n=>n.toLocaleString("en-US");
  const rate=(a,b)=>(100*a/b).toFixed(3)+"%";
  const points=x=>(x>0?"+":"")+(100*x).toFixed(3);
  const read=(ok,message)=>{if(!ok)throw Error(message);};
  const policies={
    local:["Original planner","Replan around the moving gate on every step."],
    six:["Six moves","After six alternating moves on an unchanged map, switch to waiting when the preferred step is blocked."],
    wait:["Always wait","Plan through remembered terrain. Wait if the gate blocks the next step."],
    first:["First contact","Switch on the third occurrence of the first blocked-step label."],
    streak:["Streak","Switch on three consecutive contacts with the same label."],
    count:["Count","Switch after six times the board side plus one blocked contacts."],
    hybrid:["Hybrid","Track the first contact until a different label appears, then count all contacts."],
    bank:["Packed bank","Count each blocked-step label separately. Switch as soon as any label occurs three times. The counts use 3 to 12 bytes."]
  };
  const keys=Object.keys(policies);
  const info=JSON.parse($("records").textContent);
  let groups, opener;
  function validate(){
    const lines=info.csv.trimEnd().split("\n");
    read(lines.shift()==="digits,schedule,seed,stream,policy,n,correct_order,returned,delivered,wrong_order_returns,gained,lost,actions,triggers","CSV schema");
    read(lines.length===5120,"stream count");
    const result={};
    for(const a of ["0123","6789"])for(const b of ["drift","independent"]){
      result[a+"-"+b]=Object.fromEntries(keys.map(k=>[k,Array(160).fill(null)]));
    }
    for(const line of lines){
      const row=line.split(",");
      const [alphabet,schedule,seed,index,arm]=row, set=result[alphabet+"-"+schedule];
      const i=Number(index)-1, numbers=row.slice(5).map(Number);
      read(row.length===14&&set&&keys.includes(arm)&&seed==="211"&&set[arm][i]===null&&
           numbers.every(x=>Number.isSafeInteger(x)&&x>=0),"invalid stream");
      const [n,correct,returned,delivered,wrong,gained,lost,actions,triggers]=numbers;
      read(n===128&&delivered+wrong===returned&&returned<=n&&correct<=n&&delivered<=correct&&
           wrong<=n-correct&&triggers<=n&&gained+lost<=n,"invalid score");
      set[arm][i]={n,correct,returned,delivered,wrong,gained,lost,actions,triggers};
    }
    for(const g of Object.values(result))for(const key of keys)for(const [i,d] of g[key].entries()){
      const original=g.local[i];
      read(d&&d.correct===original.correct&&d.delivered-original.delivered===d.gained-d.lost,"pair mismatch");
    }
    return result;
  }
  function totals(panel){
    const sets=panel==="all"?Object.values(groups):[groups[panel]];
    const scores={};
    for(const key of keys){
      const rows=sets.flatMap(g=>g[key]);
      const d={};
      for(const field of Object.keys(rows[0]))d[field]=rows.reduce((s,row)=>s+row[field],0);
      const diffs=rows.map(x=>(x.gained-x.lost)/x.n);
      d.delta=d.gained-d.lost;
      d.mean=d.delta/d.n;
      d.interval=1.9749962127674756*Math.sqrt(diffs.reduce((s,x)=>s+(x-d.mean)**2,0)/(diffs.length-1)/diffs.length);
      scores[key]=d;
    }
    return scores;
  }
  function update(){
    const panel=$("panel").value,key=$("policy").value;
    const data=totals(panel), selected=data[key];
    put("size",num(selected.n)+" trip instances · "+num(selected.n/128)+" streams");
    put("delivered",num(selected.delivered));
    put("returned",num(selected.returned));
    put("wrong",num(selected.wrong));
    put("timeout",num(selected.n-selected.returned));
    put("accuracy",rate(selected.delivered,selected.n)+" of trips");
    put("late",num(selected.correct-selected.delivered)+" with a correct order");
    const bar=$("segments");
    bar.replaceChildren();
    for(const v of [selected.delivered,selected.wrong,selected.n-selected.returned]){
      const part=document.createElement("span");
      part.style.width=(100*v/selected.n)+"%";
      bar.append(part);
    }
    put("limit","The model misread "+num(selected.n-selected.correct)+" requests. Of the "+num(selected.correct)+
        " correct orders, "+num(selected.correct-selected.delivered)+" missed the deadline.");
    put("name",policies[key][0]);
    put("method",policies[key][1]);
    put("ceiling",num(selected.correct));
    put("paired",num(selected.gained)+" / "+num(selected.lost));
    put("triggers",["wait","local"].includes(key)?"—":num(selected.triggers));
    put("actions",num(selected.actions));
    const effect=key==="local"?"Reference for all paired comparisons.":
       panel==="all"?"Choose one test group for a paired interval. The two schedules reuse the same missions.":
       points(selected.mean)+" percentage points vs original. Paired 95% interval from "+
       points(selected.mean-selected.interval)+" to "+points(selected.mean+selected.interval)+" points.";
    put("interval",effect);
    for(const arm of keys){
      const r=$("row-"+arm),d=data[arm];
      r.className=arm===key?"on":"";
      r.querySelector("button").setAttribute("aria-pressed",String(arm===key));
      r.cells[1].textContent=num(d.delivered);
      r.cells[2].textContent=rate(d.delivered,d.n);
      r.cells[3].textContent=arm==="local"?"—":(d.delta>0?"+":"")+num(d.delta);
    }
  }
  function save(name,body,type){
    const url=URL.createObjectURL(new Blob([body],{type:type+";charset=utf-8"}));
    const a=document.createElement("a");
    a.download=name;a.href=url;a.click();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  function openTrip(id){
    const picked=info.cases[id];
    read(picked,"unknown recording");
    put("title","Trip "+num(Number(id)));
    $("view").srcdoc=picked.content;
    $("separate").onclick=()=>save(picked.file,picked.content,"text/html");
    $("replay").showModal();
    $("close").focus();
  }
  try{
    groups=validate();
    const all=totals("all");
    read(all.bank.returned===81912&&all.wait.returned===81912&&all.wait.delivered===all.bank.delivered+1,
         "study examples");
    for(const arm of keys){
      const label=policies[arm][0], r=$("rows").insertRow();
      r.id="row-"+arm;
      $("policy").add(new Option(label,arm));
      const b=document.createElement("button");
      b.type="button";b.textContent=label;
      b.onclick=()=>{$("policy").value=arm;update();};
      r.insertCell().append(b);
      for(let i=0;i<3;i++)r.insertCell();
    }
    $("policy").value="bank";
    $("policy").onchange=$("panel").onchange=update;
    $("csv").onclick=()=>save("streams.csv",info.csv,"text/csv");
    document.querySelector('a[href="#methods"]').onclick=()=>{$("methods").open=true;};
    put("digest",info.sha256);
    for(const b of document.querySelectorAll("[data-case]")){
      b.onclick=()=>{opener=b;openTrip(b.dataset.case);};
    }
    $("close").onclick=()=>$("replay").close();
    $("replay").onclose=()=>{
      $("view").removeAttribute("srcdoc");$("separate").onclick=null;
      if(opener)opener.focus();
    };
    update();
  }catch(e){
    put("error","The embedded results could not be verified. "+e.message);
    $("error").hidden=false;
    document.querySelectorAll("button,select").forEach(e=>{e.disabled=true;});
  }
})();
