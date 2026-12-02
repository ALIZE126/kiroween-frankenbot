// Execute the real browser renderer against controlled telemetry.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(process.argv[2],'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes={};
function element(){return {textContent:'',hidden:false,style:{},dataset:{},children:[],classList:{toggle(){return true}},setAttribute(name,value){this[name]=value},append(...items){this.children.push(...items)},replaceChildren(...items){this.children=items}}}
function node(id){return nodes[id]||(nodes[id]=element())}
const context={document:{getElementById:node,createElement:element,querySelector(){return{content:'TOKEN'}},body:element()},setInterval(){},setTimeout(){},clearTimeout(){},fetch:async()=>({ok:true,json:async()=>({ready:false})}),console};
vm.createContext(context);vm.runInContext(script,context);
const first={ready:true,runtime:{status:'running',backend:'llm',started:true,service:{name:'test',model:'test',vision:true}},agent:{vision:{frames:[{frame_id:'frameB',camera:'vlm_front',size:[960,540],sim_time:2}]},pending_llm:[{id:2,age_s:1}],stats:{llm_calls:2},events:[]},input_request:{request_id:2,frame_id:'frameB'},model_exchange:{request_id:1,call:'plan',frames:[{frame_id:'frameA'}],ok:true,latency_s:1,parsed:{decision:'continue',reason:'<script>untrusted</script>'},llm_output:'{"ok":true}'}};
context.fixture=first;vm.runInContext('render(fixture)',context);
assert(nodes['vlm-image'].src.includes('frameB'));
assert(nodes['input-frame'].textContent.includes('Request #2'));
assert(nodes['response-request'].textContent.includes('Previous response #1'));
assert(nodes['response-request'].textContent.includes('frameA'));
assert.strictEqual(nodes['response-reason'].textContent,'<script>untrusted</script>');
first.presentation={task:{goal:'Collect the green ball.',constraint:'Do not push crates with a fragile marking.'},assessment:{attribute:'fragile_marking',request_id:2,frame_id:'frameB',rows:[{object_id:'c01',value:'absent'},{object_id:'c02',value:'present'}]},decision:{title:'Push c01 −x 1.1 m to clear the route.',avoid:'Avoid c02.'}};
first.challenge={drop_observed:true,replan_requested:true,push_dispatched:false,goal_verified:false};
vm.runInContext('render(fixture)',context);
assert(nodes['task-constraint'].textContent.includes('fragile marking'));
assert(nodes['visual-assessment'].children[1].textContent.includes('c02'));
assert(nodes['visual-assessment'].children[1].textContent.includes('FRAGILE'));
assert(nodes['accepted-action'].textContent.includes('Push c01'));
assert(nodes['challenge-stages'].children[1].dataset.done==='true');
first.recovery_decision={request_id:2,title:'Push c01 −x 1.1 m to clear the route.',avoid:'Avoid c02.'};
first.presentation.decision={title:'Finish: task done.'};
vm.runInContext('render(fixture)',context);
assert(nodes['accepted-action'].textContent.includes('RECOVERY #2'));
assert(nodes['accepted-action'].textContent.includes('Push c01'));
console.log('VLM request/frame lineage and untrusted response rendering passed');
