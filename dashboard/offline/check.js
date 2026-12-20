"use strict";
// Independent reference for one EXG1 prediction and a matched AXN1 simulator board.
// It stores unlimited history for checking. It does not execute model weights.
const MotionCheck=(()=>{
  const policies=["local","six","wait","first","streak","count","hybrid","bank"];
  const letters="SENW.P";
  function check(ok,msg){ if(!ok)throw new Error(msg); }
  function number(s,max){
    check(typeof s==="string"&&/^[0-9]+$/.test(s)&&Number(s)<=max,"Invalid integer or out of range");
    return Number(s);
  }
  function parse(text){
    check(typeof text==="string"&&text.length<640&&text.startsWith("AXN1 "),"Expected a single AXN1 board");
    const values=text.split(/[ \t]+/);
    check(values.length===14,"Expected twelve board numbers and the wall mask");
    const [n,factor,start,depot,...tail]=values.slice(1,-1).map(v=>number(v,399));
    const stops=tail.slice(0,4),[col,top,bottom,phase]=tail.slice(4);
    const walls=values[13],period=2*(bottom-top);
    check(n>=5&&n<=20&&factor>=1&&factor<=50,"Unsupported board size or deadline");
    check(col<n&&bottom<n&&top<bottom&&phase<period,"Invalid vertical gate");
    check(walls.length===n*n&&/^[01]+$/.test(walls),"Wrong wall mask");
    const sites=[start,depot,...stops];
    check(new Set(sites).size===6&&sites.every(p=>walls[p]==="0"),"Invalid sites");
    const track=Array.from({length:period},(_,i)=>{
      const j=(phase+i)%period;
      return (top+Math.min(j,period-j))*n+col;
    });
    check(track.every(p=>walls[p]==="0"),"Wall on the gate track");
    const near=Array.from({length:n*n},(_,p)=>[
      p+n<n*n?p+n:-1,p%n<n-1?p+1:-1,p>=n?p-n:-1,p%n>0?p-1:-1]);
    const closed=new Set([...walls].flatMap((v,p)=>v==="1"?[p]:[]));
    const board={n,limit:factor*n,start,depot,stops,track,col,period,phase,near,closed};
    check(sites.slice(1).every(p=>next(board,start,p,closed,-1)!==start),"Unreachable site");
    return board;
  }
  // Reverse wavefront from the goal. Choose the shortest neighbour in compass order.
  function next(b,pos,target,walls,gate){
    if(target===gate||target===pos)return pos;
    const distances=new Int16Array(b.n*b.n).fill(-1),front=[target];
    distances[target]=0;
    for(let i=0;i<front.length;i++){
      const p=front[i];
      if(p===pos)break;
      for(const v of b.near[p]){
        if(v<0||v===gate||walls.has(v)||distances[v]!==-1)continue;
        distances[v]=distances[p]+1;
        front.push(v);
      }
    }
    if(distances[pos]===-1)return pos;
    return b.near[pos].find(v=>v>=0&&distances[v]===distances[pos]-1);
  }
  function order(value){
    check(Number.isInteger(value)&&value>=0&&value<=255,"Invalid order");
    return [6,4,2,0].map(shift=>(value>>shift)&3);
  }
  function simulate(b,value,policy){
    check(policies.includes(policy),"Unknown route policy");
    const task=order(value),known=new Set();
    const rows=[],contacts=[],edges=[];
    let p=b.start,cargo=0,moves=0,trigger=0,searches=0,senses=0,done=false;
    const detector=policies.indexOf(policy)>=3;
    for(let i=0;i<b.limit&&!done;i++){
      const old=p,target=cargo<4?b.stops[task[cargo]]:b.depot;
      const gate=b.track[i%b.period],visible=b.near[p].includes(gate);
      const count=known.size;
      for(const x of b.near[p]){
        if(x===-1)continue;
        if(b.closed.has(x))known.add(x);
      }
      if(visible)senses++;
      const discovered=count!==known.size;
      const pickup=p===target&&cargo<4;
      if(discovered||pickup){ contacts.length=0; edges.length=0; }
      let action,token=null;
      if(pickup){
        cargo++;
        action=5;
      }else{
        const preferred=next(b,p,target,known,-1);
        const contact=visible&&preferred===gate;
        searches++;
        if(contact){
          token=3*Math.floor(old/b.n)+old%b.n-b.col+1;
          contacts.push(token);
          if(detector&&!trigger){
            const three=x=>contacts.filter(i=>i===x).length>=3;
            const late=contacts.length>6*b.n;
            const open={
              first:three(contacts[0]),
              streak:contacts.length>=3&&contacts.slice(-3).every(x=>x===token),
              count:late,
              hybrid:late||(contacts.length>=3&&contacts.slice(0,3).every(x=>x===contacts[0])),
              bank:three(token)
            };
            if(open[policy])trigger=i+1;
          }
        }
        if(contact&&!trigger&&policy!=="wait"){
          p=next(b,p,target,known,gate);
          if(detector)searches++;
        }else if(!contact)p=preferred;
        action=p===old?4:b.near[old].indexOf(p);
        check(action>=0&&(!b.closed.has(p))&&(action===4||p!==gate),"Illegal move");
        if(action<4){
          moves++;
          edges.push([old,p]);
          if(policy==="six"&&!trigger&&edges.length>=6&&
              edges.slice(-6).every(([a,c])=>(a===old&&c===p)||(a===p&&c===old)))trigger=i+1;
        }else edges.length=0;
      }
      done=cargo===4&&p===b.depot;
      rows.push({tick:i+1,p,old,gate,visible,target,cargo,action,token,discovered,
                 known:known.size,searches,trigger,observation:b.near[old]});
    }
    const tape=rows.map(row=>letters[row.action]).join("");
    const metrics=[+done,rows.length,moves,cargo,known.size,trigger,searches,senses];
    return {rows,task,value,policy,tape,metrics,line:[policy,value,...metrics,tape].join(" ")};
  }
  function verify(map,record){
    const board=parse(map);
    check(typeof record==="string"&&record.length<=1200,"Expected one result line");
    const [policy,raw]=record.split(" ");
    const live=simulate(board,number(raw,255),policy);
    check(record===live.line,"Route mismatch. One or more actions or metrics differ from recomputation.");
    return {board,...live};
  }
  function confirm(group){
    check(group.boards.length===group.routes.length&&group.orders.length===group.boards.length,
          "Mismatched board and output counts");
    let count=0,actions=0;
    for(const [i,map] of group.boards.entries()){
      check(group.routes[i].length===policies.length,"Missing policy");
      for(const [j,line] of group.routes[i].entries()){
        const result=verify(map,line);
        check(result.policy===policies[j]&&result.value===group.orders[i][0],"Inconsistent prediction or policy");
        count++;actions+=result.rows.length;
      }
    }
    return {count,actions};
  }
  return {policies,letters,order,verify,confirm};
})();
