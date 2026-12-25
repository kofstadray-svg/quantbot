const fs=require('fs'),vm=require('vm'),assert=require('assert');
class El{constructor(){this.children=[];this.textContent='';this.value=''}append(x){this.children.push(x)}replaceChildren(){this.children=[]}}
const els={};for(const id of ['worker','period','cost','status','results'])els[id]=new El();
els.worker.value='All';els.period.value='common_ready';els.cost.value='10';
const document={getElementById:id=>els[id],createElement:()=>new El(),querySelectorAll:()=>[]};
const folder=require('path').join(__dirname,'../dashboard/');const html=fs.readFileSync(folder+'index.html','utf8');
const script=html.match(/<script>([\s\S]*)<\/script>/)[1];
const ctx=vm.createContext({document,Date,fetch:async path=>({ok:true,json:async()=>JSON.parse(fs.readFileSync(folder+path,'utf8'))})});
vm.runInContext(script,ctx);
setTimeout(()=>{assert.equal(els.results.children.length,2);els.worker.value='Five-Stock Breakout';els.cost.value='25';vm.runInContext('render()',ctx);assert.equal(els.results.children.length,1);assert.equal(els.results.children[0].children[2].textContent,'100.02%');els.period.value='trailing_year';vm.runInContext('render()',ctx);assert.equal(els.results.children[0].children[2].textContent,'61.36%');console.log('Dashboard JS loading and worker/window/cost filters passed.');},0);
