'use strict';
const $=id=>document.getElementById(id),token=document.querySelector('meta[name="workstation-token"]').content;
let lang=localStorage.getItem('pool_bo_language')||'zh',tab='capabilities',state={},panelKey='',messageKey='',selected='',smiles='',lastJob='',viewData=null,landscape=null,interpretationData=null,interpretationSession=null,interpretationLoading=false,requesting=false;
const interpretationOpenFeatures=new Set(),interpretationOpenModels=new Set();
let interpretationShowAll=false,knownSession=null,interpretationAttempted=false,interpretationError='';
const tx=(zh,en)=>lang==='zh'?zh:en;
function headLabel(value){const labels={'1':['铵基','Ammonium'],'2':['脒基','Amidinium'],'3':['胍基','Guanidinium'],'4':['双胍基','Biguanidinium']};return labels[String(value)]?tx(...labels[String(value)]):String(value??'');}
let availableModels=[],modelEndpoint=null;
// A select shows the whole catalog; manual IDs use the existing settings form.
const modelInput=$('model'),modelSelect=document.createElement('select');
modelSelect.id='model';modelSelect.setAttribute('aria-label','Model');
modelInput.replaceWith(modelSelect);$('models').remove();
modelSelect.parentElement.classList.add('model-controls');
function renderModels(){
  const endpoint=state.settings?.base_url||'';
  if(modelEndpoint!==null&&modelEndpoint!==endpoint)availableModels=[];
  modelEndpoint=endpoint;
  const current=state.settings?.model||'';
  const ids=[...new Set([...availableModels,...(current?[current]:[])])];
  const signature=JSON.stringify([ids,current]);
  if(modelSelect.dataset.signature!==signature){
    modelSelect.replaceChildren(...ids.map(id=>{const option=el('option',id);option.value=id;return option;}));
    modelSelect.value=current;modelSelect.dataset.signature=signature;
  }
}
const tabs={capabilities:['项目能力','Capabilities'],start:['分子结果','Molecule results'],molecule:['分子绘制','Molecule drawing'],exploration:['探索记录','Exploration history'],sandbox:['隔离箱','Sandbox'],landscape:['全库结果与查看器','Full-pool results and viewers'],interpretation:['结果解读','Results interpretation']};
let sandboxRecords=null,sandboxSelection=null;
function el(tag,text='',cls=''){const n=document.createElement(tag);n.textContent=text;if(cls)n.className=cls;return n;}
function button(zh,en,fn,primary=false){if(state.workspace_scope==='test'&&en.startsWith('Promote')){zh='入测试库';en='Promote to test library';}const n=el('button',tx(zh,en),primary?'primary':'');n.onclick=()=>guard(fn);return n;}
function notice(text){$('notice').textContent=text;$('notice').hidden=!text;}
async function guard(fn){try{return await fn();}catch(e){notice(e.message);}}
async function api(op,data){const r=await fetch('/api/'+op,{method:data===undefined?'GET':'POST',headers:{'X-Workstation-Token':token,...(data!==undefined?{'Content-Type':'application/json'}:{})},body:data===undefined?undefined:JSON.stringify(data),cache:'no-store'});const body=await r.json();if(!r.ok||body.error)throw Error(body.error||`HTTP ${r.status}`);return body;}
async function refresh(){const next=await api('state');state=next.state||next;renderState();if(state.job&&state.job.id!==lastJob&&!['running','pending','queued'].includes(state.job.status)){lastJob=state.job.id;processJob(state.job);}}
async function run(op,data={}){if(requesting||state.busy)throw Error(tx('请等待当前任务完成。','Wait for the active task to finish.'));requesting=true;try{const r=await api(op,data);await refresh();return r;}finally{requesting=false;}}
function confirmFull(title,text,payload){return new Promise(resolve=>{$('confirmTitle').textContent=title;$('confirmText').textContent=text;$('confirmPayload').textContent=typeof payload==='string'?payload:JSON.stringify(payload,null,2);$('confirmCancel').textContent=tx('取消','Cancel');$('confirmYes').textContent=tx('确认','Confirm');const done=v=>{$('confirmation').close();resolve(v);};$('confirmCancel').onclick=()=>done(false);$('confirmYes').onclick=()=>done(true);$('confirmation').oncancel=e=>{e.preventDefault();done(false);};$('confirmation').showModal();});}
function settings(){document.querySelector('label[for="settingsModel"]').textContent=tx('模型','Model');const s=state.settings||{};$('endpoint').value=s.base_url||'';$('settingsModel').value=$('model').value||s.model||'';$('apiKey').value='';$('saveKey').checked=false;$('settings').showModal();}
async function ensureKey(){if(!(state.settings||{}).key_present){settings();notice(tx('请先配置模型服务与 API 密钥，然后重新发送。','Configure the provider and API key, then send again.'));return false;}return true;}
let lastChatRequest=null;
async function selectedGoalSmiles(){
  if(tab==='molecule'){
    const typed=$('smiles')?.value.trim();
    if(typed)return typed;
    const editor=$('editor')?.contentWindow?.ketcher;
    return editor ? await editor.getSmiles().catch(()=> '') : '';
  }
  if(tab==='sandbox')return sandboxSelection?.canonical_smiles||'';
  if(tab==='start')return state.result?.input?.canonical_cation_smiles||'';
  return '';
}
async function send(kind){
  if((kind||state.goal?.status!=='awaiting_approval')&&!await ensureKey())return;
  let text=$('input').value.trim(),preview_id;
  if(kind){
    const p=await api('preview',{kind});
    if(!await confirmFull(tx('确认提交给智能助手','Confirm sharing with assistant'),tx('以下完整内容将发送给您配置的模型服务，可能包含本地路径。','The complete content below will be sent to your configured model provider and may contain local paths.'),p.payload))return;
    preview_id=p.preview_id;
    text=text||tx(kind==='execution'?'请解读本次检查结果，说明具体发现、缺失或失败以及下一步建议。':'请分析当前分子的预测结果及其局限。',kind==='execution'?'Explain these check results, findings, missing or failed records, and next steps.':'Analyze this molecule prediction and its limitations.');
  }
  if(!text)return;
  const fields={text,language:lang,session_id:state.session_id,share_result:kind==='result',share_execution:kind==='execution'};
  if(!kind){
    fields.selected_smiles=await selectedGoalSmiles();
    fields.goal_id=state.goal?.id||null;
    const signature=JSON.stringify(fields);
    if(lastChatRequest?.signature!==signature)lastChatRequest={signature,id:crypto.randomUUID()};
    fields.request_id=lastChatRequest.id;
  }
  await run('chat',{...fields,...(preview_id?{preview_id,confirmed:true}:{})});
  lastChatRequest=null;
  $('input').value='';
}
async function shareInterpretation(){
  if(!await ensureKey())return;
  const preview=await api('preview',{kind:'interpretation'});
  if(!await confirmFull(tx('确认提交全局结果解读','Confirm sharing global interpretation'),tx('以下内容来自当前加载的全局模型解读，将发送给您配置的模型服务。','The currently loaded global model interpretation below will be sent to your configured model provider.'),preview.payload))return;
  const text=$('input').value.trim()||tx('请解读全局原始特征排名，分别说明强度和稳定性的重要特征、方法限制，以及这些排名不能代表什么。不要把它解释为某个分子的局部贡献。','Explain the global original-feature rankings for Strength and Stability, including important features, method limitations, and what the rankings do not mean. Do not present them as local contributions for one molecule.');
  await run('chat',{text,language:lang,share_interpretation:true,preview_id:preview.preview_id,confirmed:true});
  $('input').value='';
}
function translate(){document.documentElement.lang=lang;document.title=tx('钙钛矿钝化剂筛选 Agent','Perovskite Passivator Screening Agent');$('brand').textContent=document.title;$('language').value=lang;$('languageLabel').textContent=tx('Language','语言');const labels={chatTitle:['智能助手','Assistant'],newSession:['新对话','New'],deleteSession:['删除','Delete'],fetchModels:['获取模型','Fetch models'],settingsButton:['设置','Settings'],send:['发送','Send'],shareResult:['解读当前结果','Explain result'],professionalToggle:['专业视图','Professional view'],professionalTitle:['任务日志与执行输出','Job logs and execution output'],composerHint:['Enter 换行，点击发送。模型只建议，执行须由您确认。','Enter adds a line. The model proposes; you confirm execution.'],settingsTitle:['模型服务设置','Model provider settings'],endpointLabel:['服务地址','Base URL'],keyLabel:['API 密钥（留空保留现有密钥）','API key (leave blank to retain existing key)'],saveLabel:['保存密钥，下次无需输入','Save key for future sessions'],keyHint:['密钥不会写入对话。Linux 使用项目外的权限保护文件明文保存，不是加密；Windows 仅本次会话可用。','Keys are not stored in chat. Linux uses permission-protected plaintext outside the project, not encryption. Windows is session-only.'],settingsCancel:['取消','Cancel'],settingsSave:['应用','Apply']};for(const [id,v]of Object.entries(labels))$(id).textContent=v[lang==='zh'?0:1];$('input').placeholder=tx('例如：我有一个新分子，想知道它的效果怎么样？','For example: I have a new molecule. How can I assess it?');$('tabs').replaceChildren(...Object.entries(tabs).map(([key,v])=>{const b=el('button',v[lang==='zh'?0:1],key===tab?'active':'');b.onclick=()=>{tab=key;viewData=null;renderPanel();translateTabs();};return b;}));panelKey='';messageKey='';renderState();}
function translateTabs(){for(const [i,key]of Object.keys(tabs).entries())$('tabs').children[i].classList.toggle('active',key===tab);}
const originalRenderState=renderState;
renderState=function(){
  renderModels();
  const session=state.session_id||null;
  if(knownSession!==session){
    knownSession=session;interpretationData=null;interpretationSession=null;interpretationLoading=false;interpretationAttempted=false;interpretationError='';
    interpretationOpenFeatures.clear();interpretationOpenModels.clear();interpretationShowAll=false;
  }
  originalRenderState();
};
function renderState(){const busy=Boolean(state.busy);$('connection').textContent=busy?tx('任务进行中','Working'):tx('本地连接','Local connection');for(const id of ['newSession','deleteSession','sessions','fetchModels','settingsButton','send','shareResult','model'])$(id).disabled=busy;$('shareResult').disabled=busy||!state.result;const sessions=state.sessions||[],signature=JSON.stringify(sessions);if($('sessions').dataset.signature!==signature){$('sessions').replaceChildren(...sessions.map(s=>{const o=el('option',s.title||s.id||s.session_id);o.value=s.id||s.session_id;return o;}));$('sessions').dataset.signature=signature;}$('sessions').value=state.session_id||'';if(document.activeElement!==$('model'))$('model').value=state.settings?.model||'';const msgs=state.messages||[],mk=lang+JSON.stringify(msgs);if(mk!==messageKey){messageKey=mk;$('messages').replaceChildren(...msgs.map(m=>{const n=el('div','','message '+m.role);n.append(el('b',m.role==='user'?tx('用户','You'):m.role==='assistant'?tx('助手','Assistant'):tx('系统','System')),document.createTextNode(String(m.content||'').split('\n\nAPPROVED_EXECUTION_PACKET:')[0]));return n;}));$('messages').scrollTop=$('messages').scrollHeight;}renderAction();$('logs').textContent=JSON.stringify(state.job||{},null,2);const key=lang+tab+JSON.stringify([state.result,state.exploration,state.candidates,state.capabilities,tab==='capabilities'?state.busy:null]);if(panelKey!==key){panelKey=key;renderPanel();}}
const actionNames={
  check_paths:['检查资源路径','Check resource paths'],
  check_model_interfaces:['检查模型接口','Check model interfaces'],
  verify_shared_quantum_cache:['检查量子缓存','Check quantum cache'],
  verify_stable_molecule_ids:['检查分子身份','Check molecular identities'],
  run_pipeline:['正式流程预检查','Pipeline preflight']
};
const operationNames={
  session_new:['新建对话','New conversation'],session_select:['切换对话','Switch conversation'],session_delete:['删除对话','Delete conversation'],
  configure:['保存模型设置','Save model settings'],models:['获取模型列表','Fetch models'],chat:['智能助手分析','Assistant analysis'],
  propose:['准备行动建议','Prepare action proposal'],execute:['本地只读检查','Local read-only check'],validate:['校验分子结构','Validate molecule'],
  predict:['快速预测','Fast prediction'],explore_generate:['随机分子探索','Generate candidates'],explore_select:['打开探索分子','Open explored molecule'],
  enrich_plan:['准备隔离箱计划','Prepare sandbox plan'],enrich:['隔离箱量子计算','Sandbox quantum calculation'],
  promote_plan:['准备正式入库计划','Prepare promotion plan'],promote:['隔离箱结果入库','Promote sandbox result'],
  landscape:['加载预测空间','Load prediction landscape'],artifacts:['加载结果记录','Load result records'],
  interpretation:['加载结果解读','Load results interpretation'],
  viewer:['加载分子查看器','Load molecule viewer'],repair_tag:['保存人工标注','Save manual tag']
};
const goalWorkflows={
  fast:['快速预测','Fast prediction'],
  sandbox:['xTB / Multiwfn 复核','xTB / Multiwfn review'],
  fast_then_sandbox:['快筛达标后隔离箱复核','Fast screen and conditional sandbox review'],
  basic:['基本量化流水线','Basic molecular pipeline'],
};
const goalPhases={
  preparing_geometry:['生成初始结构','Prepare initial geometry'],
  xtb_preopt:['xTB 预优化','xTB preoptimization'],
  crest:['CREST 构象搜索','CREST conformer search'],
  gaussian:['Gaussian 优化与单点','Gaussian optimization and single point'],
  extract_properties:['导出结构和电子性质','Export geometry and electronic properties'],
  fast_prediction:['快速预测','Fast prediction'],
  cache_check:['读取或复用量子缓存','Read or reuse quantum data'],
  conformers:['构象搜索','Conformer search'],
  xtb:['xTB 计算','xTB calculation'],
  multiwfn:['Multiwfn 提取性质','Multiwfn analysis'],
  final_prediction:['预测强度和稳定性','Predict Strength and Stability'],
};
function renderMolecularGoal(goal,job){
  let card=$('goalCard');
  if(!goal){card?.remove();return;}
  if(!card){
    card=el('section','','message molecular-goal');
    card.id='goalCard';
    $('messages').append(card);
  }
  const phase=job?.operation==='chat'&&job.phase||goal.phase;
  const signature=JSON.stringify([lang,goal,phase]);
  if(card.dataset.signature===signature)return;
  card.dataset.signature=signature;
  const statuses={
    awaiting_approval:['等待授权。回复“可以”即可执行，回复“取消”可结束。','Awaiting approval. Reply “yes” to run or “cancel” to end.'],
    running:['正在计算','Running'], complete:['计算已完成','Calculation complete'],
    partial:['计算部分完成','Calculation partially complete'], failed:['计算失败','Calculation failed'],
    cancelled:['任务已取消','Task cancelled'], interrupted:['上次运行已中断','Previous run interrupted'],
  };
  const workflow=goalWorkflows[goal.workflow];
  const status=tx(...statuses[goal.status]);
  card.replaceChildren(el('strong',tx(...workflow)),el('p',goal.molecule.canonical_smiles),el('p',status));
  if(goal.workflow==='basic'&&goal.status==='awaiting_approval')
    card.append(el('p',tx('xTB 预优化、CREST 搜索、Gaussian 优化及单点，随后导出电子性质。','xTB preoptimization, CREST search, Gaussian optimization and single point, then property export.')));
  if(goal.workflow==='fast_then_sandbox'&&goal.status==='awaiting_approval')
    card.append(el('p',tx('仅当两个预测均值同时达到 Strength > 0 和相对 REF 的 Stability_AUC > 1 时继续复核。','Review only if both predicted means satisfy Strength > 0 and REF-relative Stability_AUC > 1.')));
  if(goal.status==='running'&&goalPhases[phase])card.append(el('p',tx(...goalPhases[phase])));
  if(goal.condition_met===false)card.append(el('p',tx('两项均值未同时超过 REF，已停在快筛。','Stopped after fast screening because both means did not exceed REF.')));
  for(const [key,label] of [['fast',tx('快筛','Fast screen')],['sandbox',tx('复核','Sandbox review')]]){
    const result=goal.results?.[key];
    if(!result)continue;
    const strength=result.Strength,stability=result.Stability_AUC;
    const reference=result.stability_definition==='vs_ref';
    const aucLabel=reference?tx('相对保持面积','Relative retention area'):'Stability_AUC';
    const auc=reference?`${((stability.mean-1)*100).toFixed(2)}%`:stability.mean.toFixed(4);
    card.append(el('p',`${label} · ${tx('初始 PCE 相对变化','Relative initial PCE change')} ${(strength.mean*100).toFixed(2)}%, ${aucLabel} ${auc}`));
    const route=result.route==='shared_quantum_cache_hit'?tx('正式缓存复用','Formal cache reuse'):
      result.route==='sandbox_quantum_prediction'?tx('隔离箱 xTB / Multiwfn','Sandbox xTB / Multiwfn'):tx('快速近似','Fast approximation');
    card.append(el('p',`${route} · ${tx('预测标准差','Prediction sigma')} ${strength.sigma.toFixed(4)} / ${stability.sigma.toFixed(4)} · ${tx('适用域风险','Applicability-domain risk')} ${viewerRiskLabel(result.ad_risk)||tx('未知','Unavailable')}`));
  }
  const final=goal.results?.sandbox||goal.results?.fast;
  if(final&&goal.status==='complete'&&final.stability_definition==='vs_ref'){
    const meets=final.Strength.mean>0&&final.Stability_AUC.mean>1;
    const considerable=meets&&['low','medium','moderate'].includes(final.ad_risk)&&final.Strength.mean>final.Strength.sigma
      &&final.Stability_AUC.mean-1>final.Stability_AUC.sigma;
    card.append(el('p',considerable?tx('可考虑优先做器件筛选。两项均值均优于 REF，且差距超过各自一个预测标准差。','Consider for device screening. Both means exceed REF by more than one prediction sigma.'):
      meets?tx('两项均值均优于 REF，结合预测波动和适用域风险暂列备选。','Both means exceed REF. Keep as a reserve given predictive spread or applicability-domain risk.'):
        tx('两项均值未同时优于 REF，按双指标标准暂列备选。','The combined REF criterion is unmet. Keep this molecule as a reserve.')));
  }
  if(goal.results?.sandbox_quantum&&!goal.results?.sandbox)
    card.append(el('p',tx('隔离箱量子结果已保存，器件性能预测待完成。','Sandbox quantum results are saved. Device-performance prediction is pending.')));
  const basic=goal.results?.basic;
  if(basic?.properties){
    const p=basic.properties;
    card.append(el('p',`HOMO ${p.homo_ev.toFixed(4)} eV · LUMO ${p.lumo_ev.toFixed(4)} eV`),
      el('p',`${tx('轨道能隙','Orbital gap')} ${p.gap_ev.toFixed(4)} eV · ${tx('总偶极矩','Dipole moment')} ${p.dipole_debye.toFixed(4)} D`),
      el('p',`${tx('单点方法','Single-point method')} ${basic.methods.single_point}`));
  }
  if(basic?.directory)card.append(el('p',`outputs/quantum/workstation/${goal.id}/`));
  if(goal.error)card.append(el('p',goal.error));
  $('messages').scrollTop=$('messages').scrollHeight;
}
function renderAction(){
  const membership=String(state.result_in_library);
  if($('panel').dataset.membership!==membership){$('panel').dataset.membership=membership;panelKey='';}
  const scope=state.workspace_scope;
  $('brand').textContent=tx('钙钛矿钝化剂筛选 Agent','Perovskite Passivator Screening Agent')+(scope==='test'?tx(' · 测试库',' · TEST LIBRARY'):scope==='protected'?tx(' · 基线源（禁止入库）',' · BASELINE SOURCE (promotion blocked)'):'');
  const p=state.pending,j=state.job,a=$('actionCard');a.replaceChildren();a.hidden=!p&&!j?.error&&!state.execution_available;
  const top=$('executionStatus');top.textContent=tx('执行状态：空闲','Execution: Idle');
  a.setAttribute('aria-label',tx('操作与结果解读','Actions and result analysis'));
  if(p){
    const label=actionNames[p.action_id];a.append(el('strong',label?tx(...label):tx('行动建议','Action proposal')),el('p',p.reason||p.message||''));
    if(p.accepted&&p.ticket_id&&!state.busy)a.append(button('确认执行','Confirm execution',async()=>{
      if(await confirmFull(tx('确认本地执行','Confirm local execution'),tx('仅执行下列已验证动作。','Execute only this validated action.'),p))await run('execute',{ticket_id:p.ticket_id,confirmed:true});
    },true));
  }
  if(j){
    const operation=operationNames[j.operation],statuses={running:['进行中','Running'],pending:['等待中','Pending'],queued:['等待中','Queued'],complete:['已完成','Completed'],failed:['未完成','Failed'],error:['未完成','Failed']};
    const status=statuses[j.status];top.textContent=`${tx('执行状态','Execution')} · ${operation?tx(...operation):tx('本地任务','Local task')}：${status?tx(...status):tx('状态待确认','Status unavailable')}`;
    top.title=top.textContent;
    if(j.operation==='explore_generate'&&j.status==='running')top.textContent+=' · '+(j.phase==='predict'?tx(`快速预测 ${j.progress_current}/${j.progress_total}`,`Fast prediction ${j.progress_current}/${j.progress_total}`):tx('生成结构','Generating structures'));
    if(j.operation==='enrich'&&j.status==='running'){
      const phases={cache_check:['检查 / 复用缓存','Check / reuse cache'],conformers:['构象搜索（ETKDG / AIMNet2）','Conformer search (ETKDG / AIMNet2)'],xtb:['xTB 优化及波函数计算','xTB optimization and wavefunction'],multiwfn:['Multiwfn 提取性质','Multiwfn property extraction'],final_prediction:['预测强度 / 稳定性','Predict Strength / Stability']};
      top.textContent+=' · '+tx(...(phases[j.phase]||['准备计算环境','Preparing calculation environment']));
      if(j.phase_started_at)top.textContent+=tx(` · 本阶段 ${Math.max(0,Math.floor(Date.now()/1000-j.phase_started_at))} 秒`,` · Stage ${Math.max(0,Math.floor(Date.now()/1000-j.phase_started_at))} s`);
    }
    if(j.operation==='viewer'){
      const phases={read_validate:['读取 / 验证身份','Read / validate identities'],reuse:['复用已验证数据','Reuse validated data'],prepare:['准备列表','Prepare list']};
      if(j.status==='running'&&phases[j.phase])top.textContent+=' · '+tx(...phases[j.phase]);
      const seconds=j.status==='running'&&j.started_at?Math.max(0,Date.now()/1000-j.started_at):j.elapsed_seconds;
      if(Number.isFinite(seconds))top.textContent+=` · ${Math.floor(seconds)}s`;
      top.title=top.textContent;
    }
    if(j.error)a.append(el('p',j.error));
  }
  if(state.execution_available&&!state.busy)a.append(el('p',tx('检查已结束。若尚未解读，请点击“解读检查结果”，确认提交输出后查看具体发现。仅执行命令不会生成分析。','A check has finished. If not yet analyzed, click Explain check results and approve sharing to receive findings. Execution alone does not generate analysis.')),button('解读检查结果','Explain check results',()=>send('execution')));
  $('composerHint').textContent=state.settings?.model==='gpt-6.2-sol' ?
    tx('选中分子或粘贴 SMILES，直接说要算什么。待授权的计算可回复“可以”。','Select a molecule or paste SMILES and describe the calculation. Reply “yes” to approve a pending task.') :
    tx('在设置中选用 GPT-6.2 Sol，可从对话直接授权分子计算。','Select GPT-6.2 Sol in Settings to authorize molecular calculations in chat.');
  renderMolecularGoal(state.goal,j);
}

function renderCapabilities(){
  const p=$('panel');p.replaceChildren(el('h2',tx('您可以用这个项目做什么？','What can you do here?')));
  p.append(el('p',tx('按您的目标选择起点。前面三类可直接进入工作区；涉及数据更新或训练的流程，先让助手解释步骤和影响，不会自动修改数据。','Choose a starting point for your goal. The first three open a workspace. For data changes or training, ask the assistant to explain the steps and impact first; no data is changed automatically.')));
  const workflows=[
    {title:['评估一个新分子','Assess a new molecule'],body:['绘制或粘贴结构，校验后快速预测钝化强度与稳定性。需要更详细的性质时，单独确认隔离箱计算。','Draw or paste a structure, validate it, and predict Strength and Stability. For detailed properties, confirm a separate sandbox calculation.'],target:'molecule'},
    {title:['没有目标，随机探索','Explore without a target'],body:['通过 MoLlama 生成铵盐候选并转移头基，挑选感兴趣的分子快速筛选。探索历史保留身份与预测记录，不自动开展量子计算。','Generate an ammonium candidate family with MoLlama and head-group transfer, then screen selected molecules. Exploration history retains identities and predictions; quantum calculation is not automatic.'],target:'exploration'},
    {title:['了解分子库和推荐结果','Review libraries and recommendations'],body:['在全库结果与查看器中浏览预测分布、虚拟库、商业库、正式推荐与 DFT/xTB 结构对比。','Use Full-pool results and viewers to inspect predictions, virtual and commercial libraries, recommendations, and DFT/xTB structures.'],target:'landscape'},
    {title:['补充新实验，改善效果预测','Add experiments to improve predictions'],body:['先核对器件测量、参考组和测试条件，再更新器件数据并规划重新拟合效果预测。器件数据更新不等于必须重做 DFT/xTB 校正。','Check device measurements, reference controls and conditions, then update device data and plan refitting of effect predictions. Device updates do not automatically require DFT/xTB recalibration.'],question:['我新做了一批分子实验，想补充器件数据并改善预测。请先说明需要哪些字段、怎样核对参考组，以及更新后需要重跑哪些步骤。暂时不要修改数据。','I have new molecule experiments and want to improve predictions. Explain the required device-data fields, reference checks and steps to rerun. Do not change data yet.']},
    {title:['增补分子来源与量子数据','Extend source libraries and quantum coverage'],body:['区分商业来源导入、虚拟库增补和缺失量子计算。先检查已有身份与缓存，只补需要的部分；替换来源缓存或正式写入需要明确确认。','Distinguish supplier imports, virtual-library additions and missing quantum calculations. Inspect identities and cache first and add only what is needed. Replacing source caches or formal writes requires explicit confirmation.'],question:['我想增补分子来源或补齐量子数据。请帮我区分商业库导入、虚拟库增补和量子缓存缺失，先建议只读检查，并说明哪些步骤会写入数据。','I want to extend molecular sources or quantum coverage. Distinguish commercial imports, virtual top-ups and missing quantum cache, suggest read-only checks first, and explain which steps write data.']},
    {title:['规划训练和正式推荐','Plan training and formal recommendations'],body:['先完成数据核验与训练资格认证。MoLlama 需要合格结构来源；Uni-Mol2 还需要完整合格量子记录。根据更新内容规划训练与正式预测，不盲目重跑全流程。','Start with data checks and training certification. MoLlama needs eligible structure sources; Uni-Mol2 also needs complete certified quantum records. Plan training and formal predictions based on what changed, rather than rerunning everything.'],question:['请帮我规划模型训练与正式推荐的顺序。说明 MoLlama、Uni-Mol2 和器件效果监督分别需要什么数据，先判断哪些步骤必要，暂时不启动训练。','Plan model training and formal recommendations. Explain the data needed by MoLlama, Uni-Mol2 and measured device supervision, identify necessary steps, and do not start training yet.']}
  ];
  const cards=el('div','','cards');
  for(const workflow of workflows){const card=el('div','','card');card.append(el('h3',tx(...workflow.title)),el('p',tx(...workflow.body)));
    if(workflow.target)card.append(button('进入工作区','Open workspace',()=>{tab=workflow.target;viewData=null;translateTabs();renderPanel();}));
    else{card.append(el('small',tx('引导规划，不会自动执行写入或训练。','Guidance only; no automatic writes or training.')),button('让助手帮我规划','Ask the assistant to plan',()=>{$('input').value=tx(...workflow.question);$('input').focus();notice(tx('问题已填入左侧输入框。您可修改后点击“发送”。','The question is in the chat input. Edit it if needed, then click Send.'));}));}
    cards.append(card);
  }
  p.append(cards,el('h2',tx('可以立即安排的只读检查','Read-only checks you can arrange now')),el('p',tx('点击“准备检查”只生成行动卡；核对后还需点击“确认执行”。完成后点击“解读检查结果”获得分析。','Prepare check creates an action card only. Review it and click Confirm execution. After completion, use Explain check results for analysis.')));
  const checks=[
    ['check_paths',['确认数据、模型及外部工具的路径是否正确。','Verify paths for data, models and external tools.']],
    ['check_model_interfaces',['检查已有模型的接口与特征契约是否匹配。','Check model interfaces and feature contracts.']],
    ['verify_shared_quantum_cache',['查看量子缓存是否存在缺失、失败或不完整记录，不执行修复。','Inspect missing, failed or incomplete quantum records without repairing them.']],
    ['verify_stable_molecule_ids',['核对分子唯一身份及各数据表之间的关联。全库核验可能需要几分钟。','Verify molecular identities and cross-table links. Full-library checks can take a few minutes.']],
    ['run_pipeline',['检查正式预测流程的前置条件，不启动训练或正式预测。','Check prerequisites for the formal pipeline without starting training or prediction.']]
  ];
  const checkCards=el('div','','cards');
  for(const [id,description]of checks){const spec=(state.capabilities||[]).find(c=>c.action_id===id),card=el('div','','card');card.append(el('h3',tx(...actionNames[id])),el('p',tx(...description)));const b=button('准备检查','Prepare check',()=>run('propose',{action_id:id,arguments:spec.arguments||{},reason:tx(...description)}));b.disabled=!spec||Boolean(state.busy);card.append(b);checkCards.append(card);}
  p.append(checkCards);
}
function processJob(j){if(j.error){notice(j.error);return;}const r=j.result;if(j.operation==='models'){const list=Array.isArray(r)?r:r?.models||[];availableModels=[...new Set(list.map(m=>typeof m==='string'?m:m.id).filter(id=>typeof id==='string'&&id.trim()))];renderModels();notice(tx(`已获取 ${availableModels.length} 个模型，当前模型未改变。`,`Fetched ${availableModels.length} models. Current model unchanged.`));}if(j.operation==='validate'){notice(JSON.stringify(r));if(r?.canonical_smiles){smiles=r.canonical_smiles;if($('smiles'))$('smiles').value=smiles;}}if(j.operation==='landscape'){landscape=r;renderPanel();}if(['viewer','artifacts'].includes(j.operation)){viewData=r;renderPanel();}if(j.operation==='enrich_plan')guard(()=>confirmEnrich(r));}
const columnNames={
  mol_id:['分子编号','Molecule ID'],canonical_smiles:['规范化结构','Canonical SMILES'],smiles:['分子结构','SMILES'],
  head_type:['头基类型','Head type'],head:['头基','Head'],source:['来源','Source'],name:['名称','Name'],
  status:['状态','Status'],manual_tag:['人工标注','Manual tag'],effective_tag:['有效标注','Effective tag'],
  suggested_tag:['建议标注','Suggested tag'],execution_status:['执行状态','Execution status'],needs_manual:['需人工审阅','Needs review'],
  reason:['原因','Reason'],failure_reason:['失败原因','Failure reason'],issue:['问题','Issue'],issues:['问题','Issues'],
  risk_level:['适用域风险','Domain risk'],ad_risk_level:['适用域风险','Domain risk'],ad_distance:['适用域距离','Domain distance'],
  Strength:['钝化强度','Strength'],Stability_AUC:['稳定性','Stability'],Strength_mean:['钝化强度均值','Mean Strength'],
  Stability_AUC_mean:['稳定性均值','Mean Stability'],Strength_std:['强度不确定性','Strength uncertainty'],
  Stability_AUC_std:['稳定性不确定性','Stability uncertainty'],pred_strength:['预测强度','Predicted Strength'],
  pred_stability:['预测稳定性','Predicted Stability'],pred_strength_mean:['预测强度','Predicted Strength'],
  pred_stability_mean:['预测稳定性','Predicted Stability'],pred_strength_sigma:['强度不确定性','Strength uncertainty'],
  pred_stability_sigma:['稳定性不确定性','Stability uncertainty'],mu_strength:['强度均值','Mean Strength'],
  mu_stability:['稳定性均值','Mean Stability'],sigma_strength:['强度不确定性','Strength uncertainty'],
  sigma_stability:['稳定性不确定性','Stability uncertainty'],rmsd:['结构偏差 RMSD','RMSD'],
  recommendation_library:['推荐来源库','Recommendation library'],recommendation_tier:['推荐层级','Recommendation tier'],
  recommendation_mode:['推荐分组','Recommendation group'],recommendation_quadrant:['推荐象限','Recommendation quadrant'],
  viewer_candidate_list:['候选清单','Candidate list'],candidate_origin:['候选来源','Candidate origin'],
  is_experimental:['已做过实验','Already tested'],experimental_ids:['实验编号','Experimental IDs'],
  experimental_id:['实验编号','Experimental ID'],batch:['实验批次','Experiment batch'],
  has_device_data:['器件测量记录','Device measurement record'],device_replicates:['器件记录数','Device record count'],
  PLQY:['PLQY 原始值','Measured PLQY'],
  'Aged-PLQY':['老化后 PLQY 原始值','Measured aged PLQY'],
  'Aged-REF':['Aged-REF 原始列','Aged-REF source column'],
  XRD_ratio:['XRD 比值原始值','Measured XRD ratio'],
  counts_toward_untested_quota:['计入未实验推荐名额','Counts toward untested quota'],experiment_status:['实验状态','Experiment status'],
  supplier:['供应商','Supplier'],vendors:['供应商','Vendors'],cas:['CAS 编号','CAS'],product_code:['产品编号','Product code'],
  selected_for_recommendation:['正式推荐','Selected'],selected_for_reserve:['备用候选','Reserve'],
  selection_rank:['选择排名','Selection rank'],pareto_rank:['全库稳健 Pareto 层','Pool-wide steady Pareto layer'],acquisition_score:['采集分数','Acquisition score'],
  selection_policy_tier:['筛选分组','Selection group'],selection_rank_within_tier:['本组清单名次','List rank in group'],
  reserve_rank_within_tier:['组内备选名次','Reserve rank in group'],selection_pareto_rank_within_tier:['组内 Pareto 层','Group Pareto layer'],
  selection_candidate_rank_within_tier:['多样性筛选前的组内名次','Group rank before diversity selection'],
  selection_risk_score:['相对风险评分','Relative risk score'],recommendation_score:['综合评分','Composite score'],
  safe_strength:['风险调整后强度','Adjusted Strength'],safe_stability:['风险调整后稳定性','Adjusted Stability'],
  paired_refits:['配对重拟合总次数','Total paired refits'],valid_refits:['有效重拟合次数','Valid refits'],
  joint_improvement_count:['两项同时改善次数','Joint improvement count'],
  joint_improvement_frequency:['稳健型评分（同时改善频率）','Steady score (joint improvement frequency)'],
  mean_joint_gain:['探索型评分（正增益乘积均值）','Exploratory score (mean product of positive gains)'],
  explanation_summary:['模型解释','Model interpretation'],
  selection_reason:['选择原因','Selection reason'],recommendation_note:['推荐说明','Recommendation note'],
  origin:['探索来源','Exploration origin'],last_seen:['最近访问','Last seen'],created_at:['创建时间','Created at'],
  updated_at:['更新时间','Updated at'],prediction_summary:['预测摘要','Prediction summary'],last_prediction:['最近预测','Last prediction']
};
function table(rows,onSelect){
  const wrap=el('div','','tablewrap');
  if(!rows?.length){wrap.append(el('p',tx('暂无记录','No records')));return wrap;}
  const excluded=new Set(['svg','xyz','dft_xyz','xtb_xyz','xyz_xtb','xyz_dft','atom_mapping']);
  let columns=[...new Set(rows.flatMap(r=>Object.keys(r)))].filter(k=>!excluded.has(k));
  if(columns.includes('viewer_candidate_list')){
    const first=['mol_id','viewer_candidate_list','experiment_status','experimental_ids','counts_toward_untested_quota'];
    columns=[...first.filter(k=>columns.includes(k)),...columns.filter(k=>!first.includes(k))];
  }
  const tableNode=el('table'),head=el('tr');
  columns.forEach(c=>{const th=el('th',columnNames[c]?tx(...columnNames[c]):c);th.title=c;head.append(th);});
  tableNode.append(head);
  rows.forEach(r=>{
    const tr=el('tr','',onSelect?'selectable':'');
    for(const c of columns){
      const v=r[c];let value='';
      if(typeof v==='number')value=Number.isFinite(v)?(Number.isInteger(v)?String(v):v.toFixed(3)):'n/a';
      else if(typeof v==='string'&&/^-?\\d+\\.\\d+(?:e[+-]?\\d+)?$/i.test(v)&&Number.isFinite(+v))value=Number(v).toFixed(3);
      else if(typeof v==='boolean')value=v?tx('是','Yes'):tx('否','No');
      else if(v!==undefined&&v!==null)value=typeof v==='object'?JSON.stringify(v):String(v);
      if(['head_type','head'].includes(c))value=headLabel(v);
      if(['is_experimental','counts_toward_untested_quota'].includes(c))value=String(v).toLowerCase()==='true'?tx('是','Yes'):tx('否','No');
      if(c==='experiment_status')value=v==='already_tested'?tx('已实验，推荐但不占未实验名额','Already tested; recommended outside untested quota'):tx('未实验','Untested');
      if(c==='viewer_candidate_list')value=({selected:tx('入选的未实验推荐','Selected untested recommendations'),experimental:tx('已实验推荐（不占名额）','Already tested recommendations (outside quota)'),reserve:tx('未实验备选','Untested reserve')})[v]||value;
      const cell=el('td',value);cell.title=['head_type','head'].includes(c)?value:typeof v==='object'?JSON.stringify(v):String(v??'');
      if(['mol_id','canonical_smiles','smiles','product_code'].includes(c))cell.className='identity-cell';
      else if(typeof v==='number'||/^(pred_|mu_|sigma_|Strength|Stability|rmsd)/.test(c))cell.className='numeric-cell';
      tr.append(cell);
    }
    if(onSelect)tr.onclick=()=>guard(()=>onSelect(r));
    tableNode.append(tr);
  });
  wrap.append(tableNode);return wrap;
}
function renderPanel(){const p=$('panel');p.replaceChildren(el('h2',tabs[tab][lang==='zh'?0:1]));if(tab==='start'){if(state.result)renderResult(p);else p.append(el('p',tx('先选择一个起点，也可以直接向左侧助手描述您的目标。','Choose a starting point, or describe your goal to the assistant.')));const grid=el('div','','cards');for(const [zh,en,target,prompt]of [['评估新分子','Assess a molecule','molecule','我有一个新分子，想知道它的效果怎么样？'],['随机探索','Explore candidates','exploration',''],['查看全库预测','Compare full-pool predictions','landscape',''],['不知道从哪里开始？','Where should I start?','capabilities','我是第一次使用，没有具体目标，请介绍主要功能并建议一个起点。']]){const c=el('div','','card');c.append(button(zh,en,()=>{tab=target;translateTabs();renderPanel();if(prompt)$('input').value=lang==='zh'?prompt:(target==='molecule'?'I have a new molecule. How can I assess it?':'I am new and have no specific goal. Introduce the workflows and suggest a starting point.');}));grid.append(c);}p.append(grid);}else if(tab==='molecule'){const input=el('textarea');input.id='smiles';input.value=smiles;input.placeholder='SMILES';input.oninput=()=>{smiles=input.value;};p.append(input);const row=el('div','','row');row.append(button('使用绘制结构','Use drawn structure',async()=>{const k=$('editor')?.contentWindow?.ketcher;if(!k)throw Error(tx('编辑器正在加载，请稍候。','The editor is loading; please wait.'));smiles=await k.getSmiles();input.value=smiles;await run('validate',{smiles});}),button('校验结构','Validate',()=>run('validate',{smiles})),button('运行快速预测','Run fast prediction',()=>run('predict',{smiles}),true),button('xTB / Multiwfn 隔离箱','xTB / Multiwfn sandbox',()=>run('enrich_plan',{smiles})));p.append(row,el('p',tx('快速预测不写正式量子缓存。隔离箱计算需单独确认。','Fast predictions do not write formal quantum cache. Sandbox calculation requires separate confirmation.'),'muted'));}else if(tab==='exploration'){p.append(el('p',tx('记录您探索过的分子及预测。点击记录打开分子；随机生成不自动运行量子计算。','Your explored identities and predictions. Click a row to open it. Generation does not automatically calculate quantum properties.')));const row=el('div','','row');row.append(button('刷新','Refresh',refresh),button('随机 MoLlama 探索','Generate with MoLlama',()=>run('explore_generate'),true));p.append(row,table([...(state.candidates||[]),...(state.exploration||[])],async r=>{selected=r.mol_id;smiles=r.canonical_smiles||r.smiles||'';await run('explore_select',{mol_id:selected});tab='molecule';translateTabs();renderPanel();}));}else if(tab==='landscape'){p.append(el('p',tx('横轴为钝化强度，纵轴为稳定性；增益分界为 0 和 1。醒目标记为当前分子，仅用于对比。','Strength is horizontal and Stability vertical. Gain thresholds are 0 and 1. The highlighted marker is the current molecule, for comparison only.')),button('刷新全库结果','Refresh full pool',()=>run('landscape')));if(landscape){p.append(el('p',JSON.stringify(landscape.summary||landscape.source||'')));const c=el('canvas');c.className='plot';p.append(c);requestAnimationFrame(()=>drawLandscape(c));}}else if(tab==='artifacts'){p.append(el('p',tx('正式运行的结果文件记录。图表请在预测空间或查看器查看。','Formal result file records. Use the landscape or viewers for visualization.')),button('刷新结果记录','Refresh result records',()=>run('artifacts')));renderViewData(p);}else if(tab==='viewers'){const row=el('div','','row');for(const [kind,zh,en]of [['virtual','虚拟库','Virtual library'],['commercial','商业库','Commercial library'],['structures','DFT / xTB 结构','DFT / xTB structures'],['recommendations','推荐分子','Recommendations'],['repair','修复标注','Repair curation']])row.append(button(zh,en,()=>run('viewer',{kind})));p.append(row);renderViewData(p);}else{const caps=state.capabilities||[];if(Array.isArray(caps)&&caps.length)p.append(table(caps));p.append(el('p',tx('助手可以引导您评估分子、探索候选、检查数据、更新实验监督和规划训练。只有本地白名单已开放的动作才能执行。','The assistant can guide screening, exploration, data checks, experimental updates and training plans. Only locally enabled allowlisted actions can execute.')));for(const [id,zh,en,args]of [['check_paths','检查资源路径','Check resource paths',{}],['check_model_interfaces','检查模型接口','Check model interfaces',{}],['verify_shared_quantum_cache','检查量子缓存','Check quantum cache',{}],['verify_stable_molecule_ids','检查分子身份','Check molecular identities',{}],['run_pipeline','正式流程预检查','Pipeline preflight',{preflight_only:true,model_dir:'latest'}]])p.append(button(zh,en,()=>run('propose',{action_id:id,arguments:args,reason:tx(zh,en)})));}}
function renderResult(p){const r=state.result,grid=el('div','','cards'),pred=r.predictions||r;for(const [name,keys]of [[tx('钝化强度','Strength'),['Strength','strength']],[tx('稳定性','Stability'),['Stability_AUC','stability']]]){let v=keys.map(k=>pred[k]).find(v=>v!==undefined);if(v&&typeof v==='object')v=v.mean??v.value;const c=el('div','','card');c.append(el('strong',name),el('div',v===undefined?'-':(Number.isFinite(+v)?(+v).toFixed(3):String(v)),'metric'));grid.append(c);}p.append(grid);const identity=r.identity||r;const sm=identity.canonical_smiles||r.canonical_smiles||r.smiles;if(sm){p.append(el('p',sm));const img=el('img');img.className='structure';img.alt=tx('当前结果的分子结构','Molecular structure for this result');p.append(img);api('structure',{smiles:sm}).then(v=>{if(v.svg)img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(v.svg);}).catch(e=>notice(e.message));}p.append(button('解读当前结果','Explain result',()=>send('result')));}
function renderViewData(p){if(!viewData)return;const rows=Array.isArray(viewData)?viewData:viewData.rows||viewData.records||viewData.artifacts||[];if(viewData.message)p.append(el('p',viewData.message));p.append(table(rows,async r=>{if(r.mol_id){selected=r.mol_id;if(viewData.kind==='repair'){const tag=prompt(tx('输入人工 tag（不会直接执行修复）','Enter manual tag (does not execute repair)'),r.tag||'');if(tag!==null&&await confirmFull(tx('确认保存标注','Confirm tag'),tx('仅更新这条修复登记的人工标注。','Update only this repair record tag.'),{mol_id:r.mol_id,tag}))await run('repair_tag',{mol_id:r.mol_id,tag,confirmed:true});}else await run('viewer',{kind:viewData.kind||'structures',mol_id:r.mol_id});}}));if(viewData.dft_xyz||viewData.xtb_xyz){const grid=el('div','','cards');p.append(grid);for(const [label,xyz]of [['DFT',viewData.dft_xyz],['xTB',viewData.xtb_xyz]]){const box=el('div');box.append(el('h3',label));const area=el('div','','structure3d');box.append(area);grid.append(box);if(xyz)load3D().then(()=>{const v=window.$3Dmol.createViewer(area,{backgroundColor:'white'});v.addModel(xyz,'xyz');v.setStyle({},{stick:{},sphere:{scale:.25}});v.zoomTo();v.render();}).catch(e=>{area.textContent=e.message;});else area.textContent=tx('无可用结构','No structure available');}}if(!rows.length&&!viewData.dft_xyz)p.append(el('pre',JSON.stringify(viewData,null,2)));}
let threePromise;function load3D(){return threePromise||(threePromise=new Promise((res,rej)=>{const s=document.createElement('script');s.src='/vendor/3Dmol-min.js';s.onload=res;s.onerror=()=>rej(Error(tx('3D 运行库加载失败','3D runtime failed to load')));document.head.append(s);}));}

// Keep scientific views driven by structured local data, never server-supplied HTML.
let viewerKind='pool',viewerFilters={},detailRow=null,selectedRecommendationMolId='',requestedRecommendationRun='';
function viewerInitialFilters(kind){return kind==='recommendation'?{candidate_list:'selected'}:{};}
function viewerPageLimit(kind,filters){return kind==='recommendation'&&filters.candidate_list==='selected'?100:24;}
let generationCheckRequested=false;
let batchExpanded=false;
const baseProcessJob=processJob;
let firstJobSnapshot=true;
const runAfterLanding=run;
run=function(operation,payload={}){firstJobSnapshot=false;return runAfterLanding(operation,payload);};
processJob=function(j){
  if(j.operation==='interpretation'){
    interpretationLoading=false;interpretationAttempted=true;interpretationError=j.error||'';
    if(!j.error&&j.result){interpretationData=j.result;interpretationSession=state.session_id||null;}
    if(tab==='interpretation')renderPanel();
  }
  if(j.operation==='sandbox_list'&&!j.error){sandboxRecords=j.result?.records||[];sandboxSelection=null;renderPanel();}
  if(['enrich','promote'].includes(j.operation)&&!j.error)sandboxRecords=null;
  const restoringJob=firstJobSnapshot&&!requesting;firstJobSnapshot=false;
  if(j.operation==='landscape'&&j.result){j.result={...j.result,source:j.result.run,points:(j.result.points||[]).map(p=>({...p,risk:p.risk_level==='moderate'?'medium':p.risk_level}))};}
  if(['session_new','session_select','session_delete'].includes(j.operation)&&!j.error){smiles='';selected='';detailRow=null;viewData=null;landscape=null;selectedRecommendationMolId='';requestedRecommendationRun='';interpretationData=null;interpretationSession=null;interpretationLoading=false;interpretationOpenFeatures.clear();interpretationOpenModels.clear();interpretationShowAll=false;panelKey='';renderPanel();}
  if(j.operation==='promote_plan'&&!j.error){guard(()=>confirmEnrich(j.result));return;}
  if(j.operation==='viewer'&&!j.error){detailRow=null;viewerKind=j.result?.kind||viewerKind;if(viewerKind==='recommendation')selectedRecommendationMolId='';}
  baseProcessJob(j);
  if(j.operation==='viewer'&&!j.error&&viewerKind==='recommendation'&&tab==='landscape'&&landscape?.run!==j.result?.run_id&&requestedRecommendationRun!==j.result?.run_id){
    requestedRecommendationRun=j.result.run_id;
    setTimeout(()=>{if(!requesting&&!state.busy&&tab==='landscape'&&viewerKind==='recommendation')guard(()=>run('landscape'));},80);
  }
  if(['explore_generate','explore_result'].includes(j.operation)&&!j.error){if(j.operation==='explore_generate')batchExpanded=!restoringJob;tab='start';translateTabs();renderPanel();}
  if(j.operation==='check_generation_environment'){renderPanel();}
  if(j.operation==='lookup_cas'&&!j.error){
    const r=j.result,values=(r.matches||[]).map(m=>`${m.cas.join(', ')} (PubChem CID: ${m.cid})`).join('; ');
    notice(tx('查询结构：','Queried structure: ')+r.smiles+' — '+(values?tx('PubChem 收录的 CAS 候选：','CAS candidates listed by PubChem: ')+values:tx('PubChem 未找到 CAS 号。','No CAS number found in PubChem.'))+tx(' 请核对盐型和立体化学；同义词记录不等于 CAS 官方认证。',' Verify salt form and stereochemistry; synonyms are not CAS certification.'));
  }
  if(j.operation==='predict'&&!j.error&&!restoringJob){tab='start';translateTabs();renderPanel();}
  if(j.operation==='explore_select'&&!j.error){smiles=j.result?.canonical_smiles||smiles;tab='molecule';translateTabs();renderPanel();}
  if(j.operation==='repair_tag'&&!j.error){
    if(detailRow?.mol_id===j.result?.mol_id)detailRow.manual_tag=j.result.tag;
    for(const row of viewData?.rows||[])if(row.mol_id===j.result?.mol_id)row.manual_tag=j.result.tag;
    renderPanel();notice(tx('人工标注已保存；没有执行修复计算。','Manual tag saved; no repair calculation was executed.'));
  }
  if(j.operation==='enrich'&&!j.error){
    if(j.result?.prediction&&!restoringJob){tab='start';translateTabs();renderPanel();}
    notice(j.result?.prediction_error?tx('量子计算已保存，但效果预测失败：','Quantum result saved, but prediction failed: ')+j.result.prediction_error:tx('隔离箱预测已完成，正式库保持不变。','Sandbox prediction complete. The formal library is unchanged.'));
  }
  if(j.operation==='promote'&&!j.error)notice(j.result?.status==='already_formal'?tx('库里已有，无需重复入库。','Already in library; no promotion needed.'):tx('入库完成。','Promotion completed.'));
};
function interpretationRanking(items){
  return (Array.isArray(items)?items:[]).filter(item=>Number.isFinite(Number(item.importance))).map(item=>({...item,importance:Number(item.importance)})).sort((a,b)=>Math.abs(b.importance)-Math.abs(a.importance));
}
function appendImportanceBar(parent,item,total,maximum,modelInput=false,keyPrefix=''){
  const explanation=item.explanation||{},row=el('details','','interpretation-feature');
  const feature=String(item.feature||''),nameZh=explanation.label_zh||explanation.name||feature,nameEn=explanation.label_en||explanation.name||feature;
  const heading=el('summary','','importance-heading');
  const labels=el('span','','importance-label');
  if(modelInput)labels.append(el('strong',feature));
  else labels.append(el('strong',tx(nameZh,nameEn)),el('code',feature));
  const share=total>0?Math.abs(item.importance)/total*100:0;
  heading.append(labels,el('span',`${share.toFixed(2)}%`,'importance-value'));
  labels.append(el('small',tx('点击展开','Click to expand'),'muted'));
  const track=el('span','','importance-track'),fill=el('span','','importance-fill');
  fill.style.width=`${maximum>0?Math.abs(item.importance)/maximum*100:0}%`;track.append(fill);
  if(modelInput){
    heading.style.flexWrap='wrap';labels.style.flex='1';track.style.flexBasis='100%';heading.append(track);row.append(heading);
    let built=false;row.ontoggle=()=>{if(!row.open||built)return;built=true;
    const entries=interpretationData?.components?.[feature]||[];
    const body=el('div','','feature-explanation');
    body.append(el('p',tx('按载荷绝对值排序；正负号表示主成分方向，不表示性能好坏，也不是预测贡献。','Sorted by absolute loading. Signs indicate component direction, not better performance or predictive contributions.')));
    const definitions=new Map((interpretationData?.targets||[]).flatMap(t=>t.projected||[]).map(r=>[r.feature,r.explanation]));
    const addRows=(container,items,offset)=>{for(const [index,entry]of items.entries()){
      const detail=el('details'),summary=el('summary'),definition=definitions.get(entry.feature)||{};
      summary.textContent=`${offset+index+1}. ${entry.feature} · ${Number(entry.loading).toFixed(4)} · ${tx('点击查看含义','Click for meaning')}`;
      detail.append(summary,el('p',tx(definition.description_zh,definition.description_en)||tx('当前释义不可用。','Definition unavailable.')));container.append(detail);
    }};
    addRows(body,entries.slice(0,15),0);
    if(entries.length>15){const rest=el('details');rest.append(el('summary',tx(`展开全部 ${entries.length} 项`,`Show all ${entries.length} features`)));addRows(rest,entries.slice(15),15);body.append(rest);}
    if(!entries.length)body.append(el('p',tx('当前模型未保存此主成分的载荷表。','No saved loadings are available for this component.'),'muted'));
    row.append(body);};
  }
  else{
    const openKey=keyPrefix+feature;row.open=interpretationOpenFeatures.has(openKey);
    row.ontoggle=()=>{if(!row.isConnected)return;if(row.open)interpretationOpenFeatures.add(openKey);else interpretationOpenFeatures.delete(openKey);};
    heading.style.flexWrap='wrap';labels.style.flex='1';track.style.flexBasis='100%';heading.append(track);row.append(heading);
    const body=el('div','','feature-explanation');
    const description=tx(explanation.description_zh,explanation.description_en),unit=tx(explanation.unit_zh,explanation.unit_en),caveat=tx(explanation.caveat_zh,explanation.caveat_en);
    if(description)body.append(el('p',description));
    if(unit)body.append(el('p',`${tx('单位','Unit')}: ${unit}`,'muted'));
    if(caveat)body.append(el('p',caveat,'interpretation-caveat'));
    if(/^https?:\/\//.test(String(explanation.source_url||''))){const link=el('a',tx('查看特征来源','Feature source'));link.href=explanation.source_url;link.target='_blank';link.rel='noopener noreferrer';body.append(link);}
    row.append(body);
  }
  parent.append(row);
}
function renderInterpretationTarget(target){
  const card=el('section','','interpretation-target'),metadata=target.metadata||{},varianceProxy=metadata.projection_kind==='variance_proxy';
  card.append(el('h3',tx(target.key==='strength'?'强度':'稳定性',target.key==='strength'?'Strength':'Stability')));
  if(target.error){card.append(el('p',target.error,'notice'));return card;}
  const title=varianceProxy?tx('原始特征结构分布参考','Original-feature variation reference'):(lang==='zh'?target.projected_title_zh:target.projected_title_en)||tx('原始特征投影重要性','Projected importance of original features');
  card.append(el('h4',title));
  const projected=interpretationRanking(target.projected),shown=interpretationShowAll?projected:projected.slice(0,15),total=projected.reduce((sum,item)=>sum+Math.abs(item.importance),0),maximum=Math.max(0,...projected.map(item=>Math.abs(item.importance)));
  const note=(lang==='zh'?target.projected_note_zh:target.projected_note_en)||(lang==='zh'?metadata.projection_basis_zh:metadata.projection_basis_en)||(varianceProxy?tx('这是原始特征结构变化的参考，不是该目标的预测归因。','This is a reference for variation in original-feature structure, not predictive attribution for this target.'):tx('这是全局排序；投影值不是效应大小、增益或单个分子的局部贡献。','This is a global ranking. Projected values are not effect sizes, gains, or local contributions for one molecule.'));
  card.append(el('p',note,'interpretation-note'));
  const list=el('div','','importance-list');for(const item of shown)appendImportanceBar(list,item,total,maximum,false,`${target.key}:`);card.append(list);
  if(projected.length)card.append(el('p',tx('百分比是在此完整原始特征排名内归一化的绝对份额，不是效应、增益或因果贡献。','Percentages are normalized absolute shares within this complete original-feature ranking, not effects, gains, or causal contributions.'),'muted'));
  if(!projected.length)card.append(el('p',tx('没有可显示的原始特征排名。','No original-feature ranking is available.'),'muted'));
  if(target.projected_error)card.append(el('p',tx('原始特征排名文件不可用；其他已保存排名仍可查看。','Original-feature ranking unavailable; other saved rankings remain available.'),'notice'));
  const model=interpretationRanking(target.model_importance),modelDetails=el('details','','model-importance');
  modelDetails.open=interpretationOpenModels.has(target.key);modelDetails.ontoggle=()=>{if(!modelDetails.isConnected)return;if(modelDetails.open)interpretationOpenModels.add(target.key);else interpretationOpenModels.delete(target.key);};
  modelDetails.append(el('summary',tx('模型输入重要性（可能为主成分）','Model-input importance (may be principal components)')));
  if(model.length){const modelList=el('div','','importance-list'),modelTotal=model.reduce((sum,item)=>sum+Math.abs(item.importance),0),modelMax=Math.max(...model.map(item=>Math.abs(item.importance)));for(const item of model)appendImportanceBar(modelList,item,modelTotal,modelMax,true);modelDetails.append(modelList,el('p',tx('百分比是在此完整排名内归一化的绝对重要性份额，不是预测效应或增益。','Percentages are normalized absolute-importance shares within this complete ranking, not predictive effects or gains.'),'muted'));}
  else modelDetails.append(el('p',tx('没有可显示的模型输入排名。','No model-input ranking is available.')));
  if(target.model_importance_error)modelDetails.append(el('p',tx('模型输入排名文件不可用。','Model-input ranking file unavailable.'),'notice'));
  card.append(modelDetails);return card;
}
async function loadInterpretation(){
  interpretationAttempted=true;interpretationLoading=true;interpretationError='';
  try{await run('interpretation');}catch(e){interpretationError=e.message;}
  finally{if(!state.busy)interpretationLoading=false;if(tab==='interpretation')renderPanel();}
}
function renderInterpretation(){
  const p=$('panel');p.replaceChildren(el('h2',tx('结果解读','Results interpretation')));
  p.append(el('p',tx('这里展示全局模型排名，不针对当前分子，也不会自动启动训练、预测或解释计算。条形长度和百分比仅表示同一完整排名内的相对份额。','These are global model rankings, not explanations for the current molecule. Opening this view does not start training, prediction, or interpretation computation. Bar lengths and percentages are relative shares within each complete ranking.')));
  if(!interpretationData||interpretationSession!==(state.session_id||null)){
    p.append(el('p',interpretationLoading?tx('正在加载已生成的模型解读。','Loading the generated model interpretation.'):tx('尚未加载模型解读。','Model interpretation has not been loaded.'),'muted'));
    if(interpretationError)p.append(el('p',tx('加载失败，请检查当前模型是否具有解释文件，然后重试。','Loading failed. Check that the current model has explanation files, then retry.'),'notice'));
    if(!interpretationLoading&&!state.busy&&!requesting){
      if(!interpretationAttempted){interpretationAttempted=true;interpretationLoading=true;setTimeout(()=>guard(loadInterpretation),0);}
      else p.append(button('重试加载','Retry loading',loadInterpretation));
    }
    return;
  }
  if(interpretationData.scope&&interpretationData.scope!=='global')p.append(el('p',tx('响应不是全局范围，已停止展示。','The response is not global in scope and is not displayed.'),'notice'));
  else{
    const targets=[...(interpretationData.targets||[])].sort((a,b)=>({strength:0,stability:1}[a.key]??9)-({strength:0,stability:1}[b.key]??9));
    const controls=el('div','','interpretation-controls');
    if(targets.some(target=>(target.projected||[]).length>15))controls.append(button(interpretationShowAll?'仅显示前 15 项':'展开全部',interpretationShowAll?'Show top 15':'Expand all',()=>{interpretationShowAll=!interpretationShowAll;renderPanel();}));
    const share=button('发送给 AI 解读','Send to AI for interpretation',shareInterpretation,true);share.disabled=!targets.some(target=>!target.error&&((target.projected||[]).length||(target.model_importance||[]).length));controls.append(share);p.append(controls);
    const columns=el('div','','interpretation-columns');for(const target of targets)columns.append(renderInterpretationTarget(target));p.append(columns);
    if(!targets.length)p.append(el('p',tx('没有可显示的目标排名。','No target rankings are available.')));
    const caveat=lang==='zh'?interpretationData.caveat_zh:interpretationData.caveat_en;if(caveat)p.append(el('p',caveat,'interpretation-caveat'));
    const methods=el('details','','interpretation-methods');methods.append(el('summary',tx('方法与模型版本','Methods and model version')),el('p',`${tx('模型版本','Model version')}: ${interpretationData.model_version||tx('未知','Unknown')}`));
    for(const target of targets){const section=el('div');section.append(el('strong',target.label||target.key),el('pre',JSON.stringify(target.metadata||{},null,2)));methods.append(section);}p.append(methods);
  }
}
const baseRenderPanel=renderPanel;
let moleculeEditor=null;
const editorParking=el('div');editorParking.hidden=true;document.body.append(editorParking);
renderPanel=function(){
  if((tab!=='landscape'||viewerKind==='pool')&&viewerImageObserver){viewerImageObserver.disconnect();viewerImageObserver=null;}
  if(tab!=='start')batchExpanded=false;
  if(moleculeEditor?.isConnected&&moleculeEditor.parentElement!==editorParking){if(editorParking.moveBefore)editorParking.moveBefore(moleculeEditor,null);else editorParking.append(moleculeEditor);}
  if(tab==='capabilities'){renderCapabilities();return;}
  if(tab==='interpretation'){renderInterpretation();return;}
  if(tab==='sandbox'){
    const p=$('panel');p.replaceChildren(el('h2',tx('隔离箱分子','Sandbox molecules')),el('p',state.fixed_quantum?tx('隔离箱保存独立计算结果。固定几何库为只读。','Sandbox results are stored separately. The fixed-geometry library is read-only.'):tx('保存多个分子的量化结果；新计算不会清空其他分子。正式入库需逐个确认。','Stores quantum results for multiple molecules; new calculations retain other molecules. Promotion requires individual confirmation.')),button('刷新隔离箱','Refresh sandbox',()=>run('sandbox_list')));
    if(sandboxRecords===null){p.append(el('p',tx('正在准备隔离箱列表。','Preparing sandbox list.')));if(!state.busy&&!requesting)guard(()=>run('sandbox_list'));return;}
    p.append(el('p',tx(`共 ${sandboxRecords.length} 条记录；点击一行查看结构。`,`${sandboxRecords.length} records; select a row to view its structure.`)));
    p.append(table(sandboxRecords,row=>{sandboxSelection=row;renderPanel();}));
    if(sandboxSelection){
      const row=sandboxSelection,box=el('div','','card'),target=row.canonical_smiles;
      box.append(el('h3',tx('选中的分子','Selected molecule')),el('p',row.mol_id),el('p',target));
      const img=el('img');img.className='structure';img.alt=tx('隔离箱分子结构','Sandbox molecule structure');box.append(img);
      api('structure',{smiles:target}).then(r=>{if(r.svg)img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(r.svg);}).catch(()=>{img.remove();box.append(el('p',tx('结构图加载失败','Structure preview unavailable')));});
      const actions=el('div','','result-actions');
      actions.append(button('打开分子绘制','Open molecule drawing',()=>{smiles=target;tab='molecule';translateTabs();renderPanel();}),button('继续计算 / 复用并预测','Calculate / reuse and predict',()=>run('enrich_plan',{smiles:target})));
      if(row.in_library){const existing=button('库里已有','Already in library',()=>{});existing.disabled=true;actions.append(existing);}
      else if(row.prediction_ready)actions.append(promotionButton(()=>target));
      box.append(actions);p.append(box);
    }
    return;
  }
  if(tab==='landscape'){
    const p=$('panel');p.replaceChildren(el('h2',tx('全库结果与查看器','Full-pool results and viewers')));
    const kinds=el('div','','viewer-tabs');
    for(const [kind,zh,en]of [['pool','全库分布','Full-pool landscape'],['virtual','虚拟库','Virtual library'],['commercial','商业库','Commercial library'],['experimental','已实验分子','Experimental molecules'],['dft_xtb','DFT / xTB 结构','DFT / xTB structures'],['recommendation','推荐分子','Recommendations'],['repair','修复标注','Repair curation']])kinds.append(button(zh,en,()=>{viewerKind=kind;viewData=null;selectedRecommendationMolId='';if(kind==='pool'){renderPanel();return;}viewerFilters=viewerInitialFilters(kind);renderPanel();return run('viewer',{kind,...viewerFilters,limit:viewerPageLimit(kind,viewerFilters)});},viewerKind===kind));
    p.append(kinds);
    if(viewerKind==='pool'){
      p.append(button('刷新全库结果','Refresh full-pool results',()=>run('landscape')));
      p.append(el('p',tx('横轴为钝化强度，纵轴为稳定性；增益分界为 0 和 1。本次结果以醒目标记显示，点击可查看结构。','Strength is horizontal and Stability vertical; gain thresholds are 0 and 1. Click the highlighted current result to inspect its structure.')));
      if(landscape){
        p.append(el('p',tx('正式运行：','Formal run: ')+String(landscape.run||landscape.source||'')));
        const canvas=el('canvas');canvas.className='plot';p.append(canvas);requestAnimationFrame(()=>drawLandscape(canvas));
        renderCurrentPoolResult(p);
        const files=el('details');files.append(el('summary',tx('结果文件','Result files')));
        if(Array.isArray(landscape.files))files.append(table(landscape.files));
        else files.append(el('p',tx('当前响应未包含文件记录。请重启后台服务，再点击“刷新全库结果”；不能据此判断正式结果文件不存在。','This response contains no file records. Restart the backend and refresh full-pool results; this does not mean the formal files are missing.')));
        p.append(files);
      }else{p.append(el('p',tx('点击刷新，加载最新有效正式运行的图表与文件记录。','Refresh to load the latest valid formal run and its result files.'),'muted'));renderCurrentPoolResult(p);}
      return;
    }
  }
  if(tab!=='landscape'){
    baseRenderPanel();
    if(tab==='start'&&state.exploration_batch?.length){
      const section=el('details','','exploration-batch'),grid=el('div','','cards');section.open=batchExpanded;
      section.append(el('summary',tx('本批随机探索结果','Random exploration batch')));
      section.ontoggle=()=>{if(section.isConnected&&tab==='start')batchExpanded=section.open;};
      for(const entry of state.exploration_batch){
        const c=entry.candidate,card=el('div','','card');card.append(el('h3',headLabel(c.head_type)),el('p',c.canonical_smiles||''));
        if(c.canonical_smiles){const img=el('img');img.className='structure';img.alt=tx('生成的分子结构','Generated molecule');card.append(img);api('structure',{smiles:c.canonical_smiles}).then(result=>{if(result.svg)img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(result.svg);}).catch(()=>{img.remove();});}
        if(entry.error)card.append(el('p',tx('预测失败：','Prediction failed: ')+entry.error));
        else{
          for(const [key,field,label]of [['Strength','strength',tx('强度','Strength')],['Stability_AUC','stability',tx('稳定性','Stability')]]){
            const value=entry.result.predictions?.[key]?.mean,rank=relativeRank(landscape?.points||[],field,value);
            card.append(el('p',label+': '+(rank?(rank.percent<0.1?'Top <0.1%':`Top ${rank.percent.toFixed(1)}%`):tx('暂无全库排名','Pool rank unavailable'))));
          }
          card.append(button('查看详细结果','View result',()=>run('explore_result',{mol_id:c.mol_id})));
        }
        grid.append(card);
      }
      section.append(grid);$('panel').prepend(section);
    }
    if(tab==='molecule'){
      const row=el('div','','row'),generate=button('随机探索并预测','Generate and predict',()=>run('explore_generate'),true),environment=state.generation_environment;
      row.append(generate);$('panel').append(row);
      generate.textContent=tx('随机探索并预测','Generate and predict');
      generate.title=tx('LLM 生成四类头基结构，自动校验并逐个快速预测；不运行 xTB。','Generate four head-group variants, validate and fast-predict each; no xTB.');
      generate.hidden=environment?.available!==true;
      const reason=environment?.reason,descriptions={torch_missing:['未安装 PyTorch，无法使用本地 LLM 生成。','PyTorch is not installed; local LLM generation is unavailable.'],cuda_unavailable:['未检测到可用 CUDA，本地 LLM 随机生成不可用。','CUDA is unavailable; local LLM generation is disabled.'],cuda_initialization_failed:['CUDA 初始化失败，本地 LLM 随机生成不可用。','CUDA initialization failed; local LLM generation is disabled.']};
      if(environment?.available!==true){row.after(el('p',environment?tx(...(descriptions[reason]||descriptions.cuda_unavailable)):tx('正在检查本地 PyTorch / CUDA 环境，历史记录仍可查看。','Checking local PyTorch / CUDA; history remains available.'),'muted'));}
      if(environment?.available!==true)row.append(button('重新检测环境','Recheck environment',()=>run('check_generation_environment')));
      if(!environment&&!generationCheckRequested&&!state.busy&&!requesting){generationCheckRequested=true;setTimeout(()=>guard(()=>run('check_generation_environment')),0);}
    }
    if(tab==='exploration'){
      const p=$('panel'),row=p.querySelector('.row');row.children[1]?.remove();
      p.querySelector('p').textContent=tx('查看曾经探索的分子及预测记录，点击记录可在分子绘制中打开。创建新分子或随机探索请前往“分子绘制”。','Review explored molecules and predictions; select a record to open it in Molecule drawing. Use Molecule drawing for new structures or random exploration.');
      const records=[...(state.candidates||[]),...(state.exploration||[])],tableNode=$('panel').querySelector('table');
      if(tableNode){
        const tableRows=Array.from(tableNode.querySelectorAll('tr'));
        tableRows[0].prepend(el('th',tx('操作','Action')));
        tableRows.slice(1).forEach((tr,index)=>{
          const record=records[index],cell=el('td'),remove=el('button',tx('删除','Delete'));
          remove.disabled=Boolean(state.busy);
          remove.onclick=event=>{event.stopPropagation();guard(async()=>{
            if(await confirmFull(tx('删除探索记录','Delete exploration record'),tx('仅移除此分子的探索记录；正式库、量化缓存、隔离箱文件和聊天历史均保留。再次预测可重新生成记录。','Remove only this exploration record. Formal libraries, quantum cache, sandbox files and chat history are preserved. Predicting again can recreate it.'),{mol_id:record.mol_id,canonical_smiles:record.canonical_smiles}))await run('explore_delete',{mol_id:record.mol_id,confirmed:true});
          });};cell.append(remove);tr.prepend(cell);
        });
      }
    }
    if(tab==='molecule'){
      $('panel').querySelector('.row').append(button('查询 CAS 号','Find CAS number',async()=>{
        const query=$('smiles')?.value.trim()||smiles.trim();
        if(!query)throw Error(tx('请先输入结构或使用绘制结构。','Enter a structure or use the drawn structure first.'));
        if(await confirmFull(tx('查询 PubChem','Search PubChem'),tx('将以下结构发送到 PubChem 查询 CAS，不修改本地数据库。若刚修改绘图，请先点击“使用绘制结构”。','Send this structure to PubChem to find CAS numbers, without changing local databases. Apply the drawn structure first if edited.'),query))await run('lookup_cas',{smiles:query,confirmed:true});
      }));
      const p=$('panel');p.querySelector('.row').append(promotionButton(()=>smiles));
      if(state.validation)p.append(el('p',JSON.stringify(state.validation),'muted'));
      if(!moleculeEditor){moleculeEditor=el('iframe');moleculeEditor.id='editor';moleculeEditor.title=tx('分子编辑器','Molecule editor');moleculeEditor.className='editor';moleculeEditor.src='/editor/index.html';}
      if(moleculeEditor.isConnected&&p.moveBefore)p.moveBefore(moleculeEditor,null);else p.append(moleculeEditor);
    }
    return;
  }
  const p=$('panel');
  if(viewerKind==='experimental')p.append(el('p',tx('来自实验训练表；器件测量状态按实验编号与器件数据表关联。原始 PLQY 与 XRD 数据可在卡片详情查看。','From the measured training table. Device-record status is matched by experimental ID; raw PLQY and XRD values appear in card details.'),'muted'));
  const form=el('form','','viewer-filter-form'),filters=el('div','','viewer-filters'),query=el('input','','viewer-search');
  query.setAttribute('aria-label',viewerKind==='experimental'?tx('搜索实验编号、SMILES 或分子编号','Search experiment ID, SMILES or molecule ID'):tx('搜索 SMILES 或分子编号','Search SMILES or molecule ID'));
  query.placeholder=query.getAttribute('aria-label');query.value=viewerFilters.query||'';filters.append(query);
  const selectFilter=(name,label,values)=>{const s=el('select');s.setAttribute('aria-label',label);for(const value of ['',...values]){let display=value?(name==='head'?headLabel(value):value):label;if(name==='candidate_list'&&value)display=({selected:tx('入选的未实验推荐','Selected untested recommendations'),experimental:tx('已实验推荐（不占名额）','Already tested recommendations (outside quota)'),reserve:tx('未实验备选','Untested reserve')})[value]||display;if(name==='recommendation_mode'&&value)display=viewerModeLabel(value);if(name==='recommendation_tier'&&value)display=viewerTierLabel(value);const o=el('option',display);o.value=value;s.append(o);}s.value=(name==='rmsd_category'?viewerFilters.rmsd_categories?.[0]:viewerFilters[name])||'';s.dataset.filter=name;filters.append(s);return s;};
  const options=viewData?.kind===viewerKind?viewData.filter_options||{}:{};
  selectFilter('head',tx('全部头基','All heads'),options.head||['1','2','3','4']);
  if(viewerKind!=='experimental')selectFilter('source',tx('全部分子来源','All molecule sources'),options.source||[]);
  if(viewerKind==='experimental'&&viewData?.kind==='experimental'&&!viewData.device_status_available)p.append(el('p',tx('器件数据表不可用，无法核对器件测量状态。','Device data is unavailable, so device measurement status cannot be checked.'),'notice'));
  if(viewerKind==='recommendation'){
    const summary=viewData?.summary||{};
    if(summary.untested_selected_total!==undefined){
      const currentQuota=viewData.default_quota_per_mode;
      p.append(el('p',tx(`本次运行入选未实验分子 ${summary.untested_selected_total} 个；已实验推荐另列 ${summary.experimental_selected_total} 个；未实验备选 ${summary.reserve_total} 个。`,`This run selected ${summary.untested_selected_total} untested molecules; ${summary.experimental_selected_total} already-tested recommendations are listed separately, with ${summary.reserve_total} untested reserves.`)));
      p.append(el('p',tx(`商业库和虚拟库各分稳健型、探索型，本次每组 ${summary.quota_per_tier} 个未实验名额。`,`Each library has steady and exploratory groups, with ${summary.quota_per_tier} untested slots per group in this run.`),'muted'));
      if(recommendationQuotaMismatch(summary,currentQuota))p.append(el('p',tx(`本次每组名额与默认值 ${currentQuota} 不同。`,`The saved quota differs from the default of ${currentQuota} per group.`),'notice'));
      if(summary.paired_refits)p.append(el('p',pairedRankingNote(summary.paired_refits.refits),'muted'));
    }
    selectFilter('candidate_list',tx('全部候选清单','All candidate lists'),options.candidate_list||[]);
    selectFilter('recommendation_library',tx('全部来源库','All libraries'),options.recommendation_library||['virtual','commercial']);
    selectFilter('recommendation_tier',tx('全部推荐层级','All tiers'),options.recommendation_tier||[]);
    selectFilter('recommendation_mode',tx('全部推荐分组','All recommendation groups'),options.recommendation_mode||[]);
    selectFilter('ad_risk',tx('全部适用域风险','All domain risks'),options.ad_risk||['low','medium','high']);
  }
  if(viewerKind==='dft_xtb')selectFilter('rmsd_category',tx('全部 RMSD 类别','All RMSD categories'),['excellent','good','deviation','poor','unavailable']);
  let showAll;if(viewerKind==='repair'){const label=el('label','','row');showAll=el('input');showAll.type='checkbox';showAll.checked=Boolean(viewerFilters.show_all);label.append(showAll,el('span',tx('包含已处理条目','Include processed records')));filters.append(label);}
  const submit=el('button',tx('筛选 / 刷新','Filter / refresh'),'primary');submit.type='submit';filters.append(submit);form.append(filters);form.onsubmit=e=>{e.preventDefault();viewerFilters={query:query.value.trim()};for(const s of form.querySelectorAll('select'))if(s.value){if(s.dataset.filter==='rmsd_category')viewerFilters.rmsd_categories=[s.value];else viewerFilters[s.dataset.filter]=s.value;}if(showAll)viewerFilters.show_all=showAll.checked;guard(()=>run('viewer',{kind:viewerKind,...viewerFilters,limit:viewerPageLimit(viewerKind,viewerFilters)}));};p.append(form);renderViewData(p);
};
const viewerSvgCache=new Map(),viewerSvgPending=new Map(),viewerSvgQueue=[];
let viewerSvgActive=0,viewerImageObserver=null;
function viewerDrawNext(){
  while(viewerSvgActive<3&&viewerSvgQueue.length){
    const job=viewerSvgQueue.shift();viewerSvgActive++;
    api('structure',{smiles:job.smiles}).then(result=>{
      if(!result.svg)throw Error('Structure unavailable');
      viewerSvgCache.set(job.smiles,result.svg);
      if(viewerSvgCache.size>120)viewerSvgCache.delete(viewerSvgCache.keys().next().value);
      job.resolve(result.svg);
    }).catch(job.reject).finally(()=>{viewerSvgPending.delete(job.smiles);viewerSvgActive--;viewerDrawNext();});
  }
}
function viewerSvg(smiles){
  if(viewerSvgCache.has(smiles))return Promise.resolve(viewerSvgCache.get(smiles));
  if(viewerSvgPending.has(smiles))return viewerSvgPending.get(smiles);
  const promise=new Promise((resolve,reject)=>viewerSvgQueue.push({smiles,resolve,reject}));
  viewerSvgPending.set(smiles,promise);viewerDrawNext();return promise;
}
function viewerCandidateLabel(value){return ({selected:tx('入选的未实验推荐','Selected untested'),experimental:tx('已实验推荐','Already tested recommendation'),reserve:tx('未实验备选','Untested reserve')})[value]||String(value||'');}
function recommendationQuotaMismatch(summary,currentQuota){return Number.isInteger(summary?.quota_per_tier)&&Number.isInteger(currentQuota)&&summary.quota_per_tier!==currentQuota;}
function recommendationGroups(rows,summary){
  const quadrants=summary?.quadrants||[];
  return [['commercial','low_risk_steady'],['commercial','high_risk_high_return'],['virtual','low_risk_steady'],['virtual','high_risk_high_return']].map(([library,mode])=>({
    library,mode,
    summary:quadrants.find(group=>group.library===library&&group.mode===mode),
    rows:rows.filter(row=>row.recommendation_library===library&&row.recommendation_mode===mode),
  }));
}
function viewerLibraryLabel(value){return ({commercial:tx('商业库','Commercial'),virtual:tx('虚拟库','Virtual')})[value]||String(value||'');}
function viewerModeLabel(value){return ({low_risk_steady:tx('稳健型','Steady'),high_risk_high_return:tx('探索型','Exploratory')})[value]||String(value||'');}
function viewerTierLabel(value){return ({conservative:tx('稳健型','Steady'),exploratory:tx('探索型','Exploratory')})[value]||String(value||'');}
function viewerRiskLabel(value){return ({low:tx('低','Low'),medium:tx('中','Medium'),high:tx('高','High')})[value]||String(value||'');}
function pairedRankingNote(count){
  return tx(
    `两个模型在相同训练子集上配对重拟合 ${count} 次。稳健型按风险调整值划分 Pareto 层，入围后优先按两项同时改善的频率排序。探索型按预测均值分层，入围后优先按正增益乘积的均值排序。仅当重拟合有效且 Strength > 0、Stability_AUC > 1 时，计为同时改善，增益乘积为 Strength × (Stability_AUC - 1)。其余次数均计零，两项评分都以全部重拟合次数为分母。`,
    `Both models were refitted on the same ${count} training subsets. Steady candidates qualify by uncertainty-adjusted Pareto layers and rank first by joint improvement frequency. Exploratory candidates qualify by mean-prediction layers and rank first by the mean product of positive gains. A valid refit with Strength > 0 and Stability_AUC > 1 counts as a joint improvement and contributes Strength × (Stability_AUC - 1). All other refits contribute zero. Both scores use all refits as the denominator.`);
}
function viewerSummary(row,kind,summary){
  const items=[];const add=(label,value)=>{if(value!==undefined&&value!==null&&String(value).trim())items.push({label,value:String(value)});};
  if(kind==='recommendation'){
    add(tx('来源','Library'),viewerLibraryLabel(row.recommendation_library||row.candidate_origin));
    add(tx('分组','Group'),viewerModeLabel(row.recommendation_mode));
    add(tx('清单','List'),viewerCandidateLabel(row.viewer_candidate_list));
    const list=row.viewer_candidate_list,quota=summary?.quota_per_tier;
    if(list==='reserve')add(tx('组内备选名次','Reserve rank in group'),row.reserve_rank_within_tier);
    else if(list==='experimental')add(tx('组内已实验名次','Tested rank in group'),row.selection_rank_within_tier);
    else if(row.selection_rank_within_tier){
      const rank=row.selection_rank_within_tier;
      if(Number.isInteger(quota))add(tx('组内名次 / 名额','Group rank / quota'),`${rank} / ${quota}`);
      else add(tx('组内名次','Group rank'),rank);
    }
    add(tx('组内 Pareto 层','Group Pareto layer'),row.selection_pareto_rank_within_tier);
    if(summary?.paired_refits){
      const frequency=[tx('同时改善频率','Joint improvement frequency'),`${(100*Number(row.joint_improvement_frequency)).toFixed(2)}% (${row.joint_improvement_count}/${row.paired_refits})`];
      const gain=[tx('正增益乘积均值','Mean product of positive gains'),Number(row.mean_joint_gain).toPrecision(5)];
      const scores=row.recommendation_mode==='low_risk_steady'?[frequency,gain]:[gain,frequency];
      add(tx('主评分','Primary')+' · '+scores[0][0],scores[0][1]);
      add(...scores[1]);
      add(tx('有效重拟合','Valid refits'),`${row.valid_refits}/${row.paired_refits}`);
    }
    if(row.ad_risk_level)add(tx('适用域风险','Domain risk'),viewerRiskLabel(row.ad_risk_level));
  }else if(kind==='experimental'){
    add(tx('实验编号','Experiment ID'),row.experimental_id);
    add(tx('批次','Batch'),row.batch);
    add(tx('器件测量','Device records'),row.has_device_data===null?tx('未核对','Unavailable'):row.has_device_data?tx(`${row.device_replicates} 条记录`,`${row.device_replicates} records`):tx('未见记录','No record'));
  }else if(kind==='dft_xtb'){
    add(tx('状态','Status'),row.status);
    if(row.rmsd!==undefined&&row.rmsd!==null&&Number.isFinite(Number(row.rmsd)))add('RMSD',Number(row.rmsd).toFixed(2)+' angstrom');
  }else if(kind==='repair'){
    add(tx('状态','Status'),row.execution_status||row.status);
    add(tx('标注','Tag'),row.manual_tag||row.effective_tag||row.suggested_tag);
  }else{
    add(tx('头基','Head'),(row.head_type||row.head)?headLabel(row.head_type||row.head):'');
    add(tx('来源','Source'),row.source);
  }
  return items;
}
function viewerFieldValue(key,value){
  if(value===undefined||value===null||value==='')return '';
  if(key==='head_type'||key==='head')return headLabel(value);
  if(key==='recommendation_library'||key==='candidate_origin')return viewerLibraryLabel(value);
  if(key==='recommendation_mode')return viewerModeLabel(value);
  if(key==='recommendation_tier'||key==='selection_policy_tier')return viewerTierLabel(value);
  if(key==='experiment_status')return value==='already_tested'?tx('已实验','Already tested'):tx('未实验','Untested');
  if(['is_experimental','selected_for_recommendation','selected_for_reserve','counts_toward_untested_quota'].includes(key))return String(value).toLowerCase()==='true'?tx('是','Yes'):tx('否','No');
  if(key==='recommendation_note')return String(value).replace(/^low-risk steady:/,tx('稳健型：','Steady:')).replace(/^high-risk high-return:/,tx('探索型：','Exploratory:'));
  if(key==='viewer_candidate_list')return viewerCandidateLabel(value);
  if(key==='ad_risk_level')return viewerRiskLabel(value);
  if(typeof value==='boolean')return value?tx('是','Yes'):tx('否','No');
  if(Array.isArray(value))return value.join('、');
  if(typeof value==='object')return JSON.stringify(value);
  return String(value);
}
function viewer3D(card,row){
  const grid=el('div','','cards');
  for(const [title,xyz]of [['DFT',row.xyz_dft],['xTB',row.xyz_xtb]]){
    const box=el('div');box.append(el('h3',title));const area=el('div','','structure3d');box.append(area);grid.append(box);
    if(!xyz){area.textContent=tx('无通过核验的结构','No validated structure');continue;}
    load3D().then(()=>{
      if(!area.isConnected)return;
      const v=window.$3Dmol.createViewer(area,{backgroundColor:'white'});
      v.addModel(xyz,'xyz');v.setStyle({},{stick:{},sphere:{scale:.25}});v.zoomTo();v.render();
      box.append(button('下载 PNG 图片','Download PNG',()=>{v.render();const link=document.createElement('a');link.href=v.pngURI();link.download=title+'_'+String(row.mol_id||'structure')+'.png';link.click();}));
    }).catch(error=>{area.textContent=error.message;});
  }
  card.append(grid);
}
function viewerCard(row,kind,observe){
  const card=el('article','','viewer-molecule-card'),sm=row.canonical_smiles||row.smiles||'';
  const preview=el('div','','viewer-molecule-preview'),placeholder=el('span',tx('结构图加载中','Loading structure'),'muted');preview.append(placeholder);
  if(sm){const img=el('img');img.alt=tx(`${row.mol_id||'分子'} 的二维结构`,`2D structure of ${row.mol_id||'molecule'}`);img.hidden=true;preview.append(img);observe(preview,sm,img,placeholder);}
  else placeholder.textContent=tx('没有可绘制的结构','No drawable structure');
  card.append(preview);
  const detail=el('details','','viewer-molecule-detail');
  const heading=el('summary','','viewer-molecule-summary');heading.append(el('strong',kind==='experimental'?tx(`实验编号 ${row.experimental_id}`,`Experiment ${row.experimental_id}`):row.name||row.mol_id||tx('分子','Molecule')));
  const groups=viewerSummary(row,kind,viewData?.summary),badges=el('span','','viewer-molecule-badges');
  for(const group of groups)badges.append(el('span',`${group.label}：${group.value}`,'viewer-molecule-badge'));
  heading.append(badges,el('small',tx('点击展开详情','Click for details'),'muted'));detail.append(heading);
  const body=el('div','','viewer-molecule-body'),fields=el('dl','','viewer-molecule-fields');
  for(const [key,value]of Object.entries(row)){
    if(['svg','xyz_xtb','xyz_dft','atom_mapping'].includes(key))continue;
    const shown=viewerFieldValue(key,value);if(!shown)continue;
    fields.append(el('dt',columnNames[key]?tx(...columnNames[key]):key),el('dd',shown));
  }
  body.append(fields);
  if(sm)body.append(button('在分子工作区打开','Open in molecule workspace',()=>{smiles=sm;tab='molecule';translateTabs();renderPanel();}));
  if(kind==='repair'){
    const rowControls=el('div','','row'),tags=el('select');
    for(const tag of viewData.tag_options||[]){const option=el('option',tag);option.value=tag;tags.append(option);}tags.value=row.manual_tag||'';
    rowControls.append(tags,button('保存人工标注','Save manual tag',async()=>{
      const payload={mol_id:row.mol_id,tag:tags.value,confirmed:true};
      if(await confirmFull(tx('确认保存人工标注','Confirm manual tag'),tx('只保存标注，不执行修复计算。','Save the tag only; do not execute repair calculations.'),payload))await run('repair_tag',payload);
    },true));body.append(rowControls);
  }
  detail.ontoggle=()=>{
    card.classList.toggle('viewer-molecule-expanded',detail.open);
    if(detail.open&&kind==='dft_xtb'&&!detail.dataset.loaded){detail.dataset.loaded='true';viewer3D(body,row);}
  };
  detail.append(body);card.append(detail);return card;
}
function renderCurrentPoolResult(p){
  const result=state.result;if(!result)return;
  const identity=result.input||result.identity||{},sm=identity.canonical_cation_smiles||identity.canonical_smiles||identity.smiles||result.canonical_smiles||result.smiles;
  const detail=el('details','','current-pool-result');detail.id='currentPoolResult';detail.append(el('summary',tx('本次结果：点击查看分子结构与预测','Current result: inspect structure and predictions')));
  const body=el('div','','current-pool-body');if(identity.mol_id)body.append(el('p',identity.mol_id));if(sm)body.append(el('p',sm));
  const predictions=result.predictions||result;for(const [label,value]of [[tx('钝化强度','Strength'),predictions.Strength??predictions.strength],[tx('稳定性','Stability'),predictions.Stability_AUC??predictions.stability]]){const number=typeof value==='object'?value?.mean??value?.value:value;if(Number.isFinite(+number))body.append(el('p',`${label}: ${(+number).toFixed(3)}`));}
  if(sm){const img=el('img');img.className='structure';img.alt=tx('本次结果的分子结构','Molecular structure for this result');body.append(img);detail.ontoggle=()=>{if(!detail.open||img.dataset.loaded)return;img.dataset.loaded='true';api('structure',{smiles:sm}).then(value=>{if(value.svg)img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(value.svg);else throw Error('Structure unavailable');}).catch(()=>{img.remove();body.append(el('p',tx('结构图不可用','Structure unavailable')));});};}
  body.append(button('查看详细结果','View detailed result',()=>{tab='start';translateTabs();renderPanel();}));detail.append(body);p.append(detail);
}
function recommendationPlotPoints(pool,viewer){
  if(!pool||!viewer||String(pool.run||pool.source)!==String(viewer.run_id))return null;
  const byId=new Map((pool.points||[]).map(point=>[point.mol_id,point]));
  return (viewer.rows||[]).map(row=>({row,point:byId.get(row.mol_id)})).filter(entry=>entry.point&&Number.isFinite(+entry.point.strength)&&Number.isFinite(+entry.point.stability));
}
function drawRecommendationMap(canvas,matches){
  const raw=(landscape.points||[]).filter(point=>Number.isFinite(+point.strength)&&Number.isFinite(+point.stability));
  const rect=canvas.getBoundingClientRect(),w=rect.width,h=rect.height,dpr=devicePixelRatio||1,pad=66;
  if(!w||!h)return;
  canvas.width=w*dpr;canvas.height=h*dpr;
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
  let xmin=0,xmax=0,ymin=1,ymax=1;
  for(const point of raw){xmin=Math.min(xmin,+point.strength);xmax=Math.max(xmax,+point.strength);ymin=Math.min(ymin,+point.stability);ymax=Math.max(ymax,+point.stability);}
  const dx=xmax-xmin||1,dy=ymax-ymin||1;xmin-=dx*.08;xmax+=dx*.08;ymin-=dy*.08;ymax+=dy*.08;
  const X=value=>pad+(value-xmin)/(xmax-xmin)*(w-pad*2),Y=value=>h-pad-(value-ymin)/(ymax-ymin)*(h-pad*2);
  ctx.fillStyle='#f7fafc';ctx.fillRect(pad,pad,w-pad*2,h-pad*2);
  ctx.fillStyle='#aebdc899';for(const point of raw){ctx.beginPath();ctx.arc(X(+point.strength),Y(+point.stability),1.5,0,Math.PI*2);ctx.fill();}
  ctx.strokeStyle='#526d81';ctx.setLineDash([7,5]);ctx.beginPath();ctx.moveTo(X(0),pad);ctx.lineTo(X(0),h-pad);ctx.moveTo(pad,Y(1));ctx.lineTo(w-pad,Y(1));ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle='#21364c';ctx.font='16px Arial';ctx.textAlign='center';ctx.fillText(tx('钝化强度','Strength'),w/2,h-10);ctx.save();ctx.translate(20,h/2);ctx.rotate(-Math.PI/2);ctx.fillText(tx('稳定性','Stability'),0,0);ctx.restore();
  ctx.font='12px Arial';for(let i=0;i<=4;i++){const x=xmin+(xmax-xmin)*i/4,y=ymin+(ymax-ymin)*i/4;ctx.fillText(x.toFixed(2),X(x),h-pad+20);ctx.textAlign='right';ctx.fillText(y.toFixed(2),pad-9,Y(y)+4);ctx.textAlign='center';}
  const colors={commercial:{low_risk_steady:'#126b91',high_risk_high_return:'#ce7731'},virtual:{low_risk_steady:'#278955',high_risk_high_return:'#9a5abd'}};
  const hits=[];for(const {row,point} of matches){const x=X(+point.strength),y=Y(+point.stability),active=row.mol_id===selectedRecommendationMolId;ctx.beginPath();ctx.arc(x,y,active?8:6,0,Math.PI*2);ctx.fillStyle=colors[row.recommendation_library]?.[row.recommendation_mode]||'#a94444';ctx.fill();ctx.lineWidth=active?3:2;ctx.strokeStyle='#fff';ctx.stroke();hits.push({x,y,row});}
  canvas.onpointermove=event=>{const hit=hits.find(({x,y})=>Math.hypot(event.offsetX-x,event.offsetY-y)<=10);canvas.style.cursor=hit?'pointer':'default';canvas.title=hit?`${hit.row.mol_id} · ${viewerLibraryLabel(hit.row.recommendation_library)} / ${viewerModeLabel(hit.row.recommendation_mode)}`:'';};
  canvas.onclick=event=>{const hit=hits.find(({x,y})=>Math.hypot(event.offsetX-x,event.offsetY-y)<=10);if(!hit)return;selectedRecommendationMolId=hit.row.mol_id;renderPanel();requestAnimationFrame(()=>$('selectedRecommendationCard')?.scrollIntoView({block:'nearest',behavior:'smooth'}));};
}
function renderRecommendationPlacement(p,rows,observe){
  const section=el('section','','recommendation-placement');section.append(el('h3',tx('推荐分子在全库中的位置','Recommendations in the full pool')));
  section.append(button('刷新全库定位','Refresh pool positions',()=>run('landscape')));
  const matches=recommendationPlotPoints(landscape,viewData);
  if(!landscape)section.append(el('p',tx('正在加载全库分布；下方推荐卡片仍可浏览。','Loading the full-pool landscape; recommendation cards remain available below.')));
  else if(!matches)section.append(el('p',tx('推荐结果与全库图不是同一次正式运行，不能叠加定位。请刷新最新结果；下方卡片仍可浏览。','Recommendations and the landscape come from different formal runs, so positions are not overlaid. Refresh the latest results; cards remain available below.'),'notice'));
  else{
    section.append(el('p',tx('灰点是全库预测，彩色点是本次入选推荐。点击彩色点展开结构；颜色区分下方四组。','Gray points are full-pool predictions; colored points are selected recommendations. Click a colored point to inspect its structure. Colors distinguish the four groups below.'),'muted'));
    const legend=el('div','','recommendation-map-legend');for(const [library,mode,color]of [['commercial','low_risk_steady','#126b91'],['commercial','high_risk_high_return','#ce7731'],['virtual','low_risk_steady','#278955'],['virtual','high_risk_high_return','#9a5abd']]){const item=el('span',`${viewerLibraryLabel(library)} / ${viewerModeLabel(mode)}`);item.style.borderLeftColor=color;legend.append(item);}section.append(legend);
    const canvas=el('canvas');canvas.className='plot recommendation-plot';canvas.setAttribute('aria-label',tx('推荐分子在全库预测中的位置','Recommended molecules within full-pool predictions'));section.append(canvas);requestAnimationFrame(()=>{if(canvas.isConnected)drawRecommendationMap(canvas,matches);});
    if(matches.length<rows.length)section.append(el('p',tx(`${rows.length-matches.length} 个推荐分子在当前可绘制全库点中没有匹配位置。`,`${rows.length-matches.length} recommendations have no matching drawable point in this full-pool run.`),'muted'));
    const chosen=rows.find(row=>row.mol_id===selectedRecommendationMolId);
    if(chosen){const card=viewerCard(chosen,'recommendation',observe);card.id='selectedRecommendationCard';card.querySelector('details').open=true;section.append(card);card.querySelector('.viewer-molecule-preview')?.loadStructure?.();}
  }
  p.append(section);
}
renderViewData=function(p){
  if(viewerImageObserver){viewerImageObserver.disconnect();viewerImageObserver=null;}
  if(!viewData)return;
  const rows=Array.isArray(viewData)?viewData:viewData.rows||viewData.records||viewData.artifacts||viewData.files||[];
  if(viewData.run||viewData.run_id)p.append(el('p',`${tx('正式运行','Formal run')}: ${viewData.run||viewData.run_id} ${viewData.completed_at||''}`));
  if(tab==='artifacts'){p.append(table(rows));return;}
  if(viewData.kind!==viewerKind)return;
  const total=viewData.total||0,offset=viewData.offset||0,limit=viewData.limit||24;
  const pager=el('div','','row viewer-pager');pager.setAttribute('aria-label',tx('结果翻页','Result pagination'));pager.append(el('span',`${Math.min(offset+1,total)}-${Math.min(offset+rows.length,total)} / ${total}`));
  const prev=button('上一页','Previous',()=>run('viewer',{kind:viewerKind,...viewerFilters,offset:Math.max(0,offset-limit),limit}));prev.disabled=offset===0;
  const next=button('下一页','Next',()=>run('viewer',{kind:viewerKind,...viewerFilters,offset:offset+limit,limit}));next.disabled=offset+rows.length>=total;pager.append(prev,next);
  if(typeof IntersectionObserver==='function'){
    const observer=new IntersectionObserver(entries=>{
      for(const entry of entries)if(entry.isIntersecting){observer.unobserve(entry.target);entry.target.loadStructure();}
    },{rootMargin:'180px'});
    viewerImageObserver=observer;
  }else viewerImageObserver=null;
  const observe=(preview,sm,img,placeholder)=>{
    preview.loadStructure=()=>viewerSvg(sm).then(svg=>{
      if(!img.isConnected)return;img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);img.hidden=false;placeholder.remove();
    }).catch(()=>{if(preview.isConnected)placeholder.textContent=tx('结构图不可用','Structure unavailable');});
    if(viewerImageObserver)viewerImageObserver.observe(preview);else preview.loadStructure();
  };
  if(viewerKind==='recommendation'&&viewerFilters.candidate_list==='selected'){
    renderRecommendationPlacement(p,rows,observe);
    const narrowed=Object.entries(viewerFilters).some(([key,value])=>key!=='candidate_list'&&Boolean(value));
    for(const group of recommendationGroups(rows,viewData.summary)){
      if((narrowed||offset||group.summary?.selected)&&!group.rows.length)continue;
      const section=el('section','','recommendation-group');
      const quota=group.summary?.quota;
      section.append(el('h3',`${viewerLibraryLabel(group.library)} / ${viewerModeLabel(group.mode)}${Number.isInteger(quota)?` Top ${quota}`:''}`));
      if(group.summary)section.append(el('p',tx(`本次入选 ${group.summary.selected} 个，配额 ${quota} 个，本页显示 ${group.rows.length} 个。`,`Selected ${group.summary.selected} in this run, quota ${quota}, showing ${group.rows.length} on this page.`),'muted'));
      const cards=el('div','','viewer-molecule-grid');for(const row of group.rows)cards.append(viewerCard(row,viewerKind,observe));section.append(cards);
      if(!group.rows.length)section.append(el('p',tx('本组没有入选分子。','No selected molecules in this group.'),'muted'));
      p.append(section);
    }
  }else{
    const cards=el('div','','viewer-molecule-grid');for(const row of rows)cards.append(viewerCard(row,viewerKind,observe));p.append(cards);
  }
  if(!rows.length)p.append(el('p',tx('没有符合条件的分子。','No matching molecules.')));
  p.append(pager);
};
const baseRenderResult=renderResult;
function relativeRank(rows,key,value){
  if(typeof value!=='number'||!Number.isFinite(value))return null;
  const seen=new Set(),values=[];
  for(const row of rows){
    if(!row.mol_id||seen.has(row.mol_id))continue;
    const v=row[key];if(typeof v!=='number'||!Number.isFinite(v))continue;
    seen.add(row.mol_id);values.push(v);
  }
  if(!values.length)return null;
  const higher=values.filter(v=>v>value).length,equal=values.filter(v=>v===value).length;
  return {percent:100*(higher+equal/2)/values.length,n:values.length};
}
function approximateInterval(mean,sigma,reference=0){
  return typeof mean==='number'&&Number.isFinite(mean)&&typeof sigma==='number'&&Number.isFinite(sigma)&&sigma>=0
    ?[(mean-reference-1.96*sigma)*100,(mean-reference+1.96*sigma)*100]:null;
}
function appendResultQuantumActions(actions,result,inLibrary=null){
  const identity=result.input||{},target=identity.canonical_cation_smiles||identity.canonical_smiles||identity.smiles;
  if(!target)return;
  actions.append(button('继续 xTB / Multiwfn 计算','Continue with xTB / Multiwfn',()=>run('enrich_plan',{smiles:target})));
  if(inLibrary===true){const b=button('库里已有','Already in library',()=>{});b.disabled=true;actions.append(b);}
  else if(result.route==='sandbox_quantum_prediction'){
    if(inLibrary===false)actions.append(promotionButton(()=>target));
    else{const b=button('入库状态待刷新','Library status unavailable',()=>{});b.disabled=true;actions.append(b);}
  }
}
function promotionButton(getSmiles){
  if(!state.fixed_quantum)return button('隔离箱结果正式入库','Promote sandbox result',()=>run('promote_plan',{smiles:getSmiles()}));
  const readOnly=button('固定几何库只读','Fixed-geometry library is read-only',()=>{});
  readOnly.disabled=true;
  return readOnly;
}
renderResult=function(p){
  baseRenderResult(p);
  const r=state.result,pred=r.predictions||{},ad=pred.applicability_domain||{},grid=p.querySelector('.cards');
  const riskNames={low:['低风险','Low risk'],medium:['中风险','Moderate risk'],moderate:['中风险','Moderate risk'],high:['高风险','High risk']};
  const risk=riskNames[ad.risk_level];
  for(const [label,value]of [[tx('适用域风险','Applicability-domain risk'),risk?tx(...risk):tx('未知','Unknown')],[tx('预测路线','Prediction route'),r.route==='sandbox_quantum_prediction'?tx('隔离箱 xTB / Multiwfn','Sandbox xTB / Multiwfn'):r.route==='shared_quantum_cache_hit'?tx('正式缓存复用','Formal cache reuse'):tx('快速近似筛选','Fast approximate screening')]]){const c=el('div','','card');c.append(el('strong',label),el('div',String(value),'metric'));grid.append(c);}
  for(const [index,key]of ['Strength','Stability_AUC'].entries()){
    const item=pred[key]||{},card=grid.children[index],rank=relativeRank(landscape?.points||[],index===0?'strength':'stability',item.mean);
    card.querySelector('strong').textContent=tx(index===0?'钝化强度 · 相对排名':'稳定性 · 相对排名',index===0?'Strength · Relative rank':'Stability · Relative rank');
    card.querySelector('.metric').textContent=rank?(rank.percent<0.1?'Top <0.1%':`Top ${rank.percent.toFixed(1)}%`):tx('暂无排名','Ranking unavailable');
    card.append(el('small',rank?tx(`比较基准：${rank.n} 个分子；越小越靠前`,`Reference: ${rank.n} molecules; smaller is better`):tx('请加载全库比较基准。','Load the full-pool reference.')));
    {
      const interval=approximateInterval(item.mean,item.sigma,index===0?0:1);
      card.append(el('p',tx(index===0?'预测初始效率变化：':'预测稳定性变化：',index===0?'Predicted initial PCE change: ':'Predicted stability change: ')+(interval?`${interval[0].toFixed(1)}% ~ ${interval[1].toFixed(1)}%`:tx('区间不可用','Interval unavailable'))));
      card.append(el('small',tx('近似 95%预测区间（均值 ± 1.96σ，正态假设）；覆盖率未经验证，并非置信区间。','Approximate 95% prediction interval (mean ± 1.96σ; normality assumed). Coverage is unverified; not a confidence interval.')));
      if(index===1)card.append(el('small',tx('相对参考器件的时间归一化保留率面积变化；不是寿命延长比例。','Change in time-normalized retention area relative to the reference device; not lifetime extension.')));
    }
    const details=el('details');details.append(el('summary',tx('原始预测值','Raw prediction')),el('p',`${tx('均值','Mean')}: ${item.mean??'-'}; σ: ${item.sigma??'-'}`));card.append(details);
  }
  const footer=el('section','','result-footer'),actions=el('div','','result-actions');
  const explain=Array.from(p.children).find(node=>node.tagName==='BUTTON');
  if(explain)actions.append(explain);
  appendResultQuantumActions(actions,r,state.result_in_library);
  actions.append(button('加载 / 刷新全库排名','Load / refresh full-pool ranks',()=>run('landscape')));
  footer.append(actions,el('p',tx('相对排名仅表示当前全库中的位置，不是增益或成功概率；排名高不保证优于参考器件。','Relative rank is position within the current pool, not gain or success probability; a high rank need not outperform the reference.'),'result-caption'));
  const reference=landscape?.run||landscape?.source;
  if(reference){const line=el('p','','result-reference');line.append(el('span',tx('基准版本：','Reference run: ')),el('code',typeof reference==='string'?reference:JSON.stringify(reference)));footer.append(line);}
  p.querySelector('.cards').after(footer);
  if(ad.distance_ratio!==undefined)grid.children[2].append(el('small',`${tx('距离比','Distance ratio')}: ${Number(ad.distance_ratio).toFixed(3)}`));
  const identity=r.input||{},sm=identity.canonical_cation_smiles||identity.canonical_smiles||identity.smiles;
  if(sm&&!p.querySelector('img.structure')){const box=el('div','','card');box.append(el('h3',tx('本次结果的分子结构','Molecule for this result')),el('p',sm),el('small',identity.mol_id||''));const img=el('img');img.className='structure';img.alt=tx('本次结果的分子结构','Molecule for this result');box.append(img);p.append(box);api('structure',{smiles:sm}).then(v=>{if(v.svg)img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(v.svg);}).catch(e=>notice(e.message));}
  p.append(el('p',r.route==='sandbox_quantum_prediction'?tx('本结果使用隔离箱中的量化性质。','This prediction uses quantum properties from the sandbox.'):r.screening_only?tx('本结果仅用于快速筛选，可继续隔离箱量子计算，不自动写入正式数据。','Screening-only result; continue with sandbox quantum calculation if needed. No automatic formal write.'):tx('复用当前有效的正式量子缓存。','Reuses the current valid formal quantum cache.'),'muted'));
};
async function confirmEnrich(r){
  if(r?.already_in_library||r?.plan?.status==='already_formal'){notice(tx('库里已有，无需重复入库。','Already in library; no promotion needed.'));sandboxRecords=null;renderPanel();return;}
  if(!r?.confirmation_id)return;
  const promote=r.operation==='promote',identity=r.identity||{},target=identity.canonical_smiles;
  const testPromotion=promote&&r.plan?.destination_scope==='test';
  const preview=el('div','','quantum-confirm-preview');
  preview.append(el('strong',tx('本次操作的分子','Molecule for this operation')),el('p',identity.mol_id||r.plan?.mol_id||''));
  if(target){
    preview.append(el('p',target));
    const img=el('img');img.className='structure';img.alt=tx('待确认分子的结构图','Structure of the molecule awaiting confirmation');
    preview.append(img);
    api('structure',{smiles:target}).then(v=>{if(v.svg)img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(v.svg);else throw Error('Missing structure');}).catch(()=>{img.remove();preview.append(el('p',tx('结构图加载失败，请核对上方 SMILES。','Structure preview unavailable; verify the SMILES above.')));});
  }else preview.append(el('p',tx('分子预览不可用，请重启后端并重新准备计划。','Molecule preview unavailable; restart the backend and prepare a new plan.')));
  $('confirmPayload').before(preview);
  try{
    if(await confirmFull(testPromotion?tx('确认入测试库','Confirm test library promotion'):tx(promote?'确认写入正式缓存':'确认隔离箱计算',promote?'Confirm formal cache promotion':'Confirm sandbox calculation'),testPromotion?tx('仅写入独立测试工作区，不修改基线。不会覆盖已有记录，也不会自动训练。','Writes only to the independent test workspace, not the baseline. No overwrite or automatic training.'):tx(promote?'将已验证的隔离箱结果写入正式缓存，不覆盖已有记录。':'请核对分子。隔离箱不会覆盖正式缓存，计算可能需要数分钟。',promote?'Promote the validated sandbox result without overwriting existing records.':'Verify the molecule. Sandbox computation does not overwrite formal cache and may take minutes.'),r.plan||{})){
      await run(promote?'promote':'enrich',{confirmation_id:r.confirmation_id,confirmed:true});
    }
  }finally{preview.remove();}
}
function drawLandscape(c){const rows=landscape.points||landscape.rows||[],points=rows.map(r=>Array.isArray(r)?r:[r.strength??r.Strength,r.stability??r.Stability_AUC,r.risk??r.ad_risk]).filter(r=>Number.isFinite(+r[0])&&Number.isFinite(+r[1]));const rect=c.getBoundingClientRect(),dpr=devicePixelRatio||1;c.width=rect.width*dpr;c.height=rect.height*dpr;const ctx=c.getContext('2d');ctx.scale(dpr,dpr);const w=rect.width,h=rect.height,pad=90;let xs=[0,...points.map(p=>+p[0])],ys=[1,...points.map(p=>+p[1])];const current=state.result?.predictions||state.result||{},cx=+(current.Strength?.mean??current.Strength??current.strength),cy=+(current.Stability_AUC?.mean??current.Stability_AUC??current.stability);if(Number.isFinite(cx)&&Number.isFinite(cy)){xs.push(cx);ys.push(cy);}let xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);const dx=(xmax-xmin)||1,dy=(ymax-ymin)||1;xmin-=dx*.08;xmax+=dx*.08;ymin-=dy*.08;ymax+=dy*.08;const X=x=>pad+(x-xmin)/(xmax-xmin)*(w-pad*2),Y=y=>h-pad-(y-ymin)/(ymax-ymin)*(h-pad*2);ctx.fillStyle='#f7fafc';ctx.fillRect(pad,pad,w-pad*2,h-pad*2);for(const p of points){ctx.fillStyle=String(p[2]).includes('high')?'#b75d6590':String(p[2]).includes('medium')?'#d2944390':'#4b89a180';ctx.beginPath();ctx.arc(X(+p[0]),Y(+p[1]),1.7,0,Math.PI*2);ctx.fill();}ctx.strokeStyle='#526d81';ctx.setLineDash([7,5]);ctx.beginPath();ctx.moveTo(X(0),pad);ctx.lineTo(X(0),h-pad);ctx.moveTo(pad,Y(1));ctx.lineTo(w-pad,Y(1));ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#21364c';ctx.font='17px sans-serif';ctx.fillText(tx('钝化强度','Strength'),w/2,h-13);ctx.save();ctx.translate(20,h/2);ctx.textAlign='center';ctx.rotate(-Math.PI/2);ctx.fillText(tx('稳定性','Stability'),0,0);ctx.restore();ctx.font='14px sans-serif';for(let i=0;i<=4;i++){const x=xmin+(xmax-xmin)*i/4,y=ymin+(ymax-ymin)*i/4;ctx.fillText(x.toFixed(2),X(x)-15,h-pad+25);ctx.save();ctx.textAlign='right';ctx.fillText(y.toFixed(2),pad-12,Y(y)+5);ctx.restore();}if(Number.isFinite(cx)&&Number.isFinite(cy)){ctx.beginPath();ctx.arc(X(cx),Y(cy),8,0,Math.PI*2);ctx.fillStyle='#e62c66';ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=3;ctx.stroke();ctx.fillStyle='#172f45';ctx.font='bold 19px sans-serif';ctx.fillText(tx('本次结果','Current result'),Math.min(X(cx)+13,w-155),Math.max(Y(cy)-12,40));}}
const drawLandscapeBase=drawLandscape;
drawLandscape=function(canvas){
  drawLandscapeBase(canvas);
  const prediction=state.result?.predictions||state.result||{},cx=+(prediction.Strength?.mean??prediction.Strength??prediction.strength),cy=+(prediction.Stability_AUC?.mean??prediction.Stability_AUC??prediction.stability);
  if(!Number.isFinite(cx)||!Number.isFinite(cy))return;
  const points=(landscape?.points||[]).filter(point=>Number.isFinite(+point.strength)&&Number.isFinite(+point.stability));
  let xmin=Math.min(0,cx),xmax=Math.max(0,cx),ymin=Math.min(1,cy),ymax=Math.max(1,cy);
  for(const point of points){xmin=Math.min(xmin,+point.strength);xmax=Math.max(xmax,+point.strength);ymin=Math.min(ymin,+point.stability);ymax=Math.max(ymax,+point.stability);}
  const dx=xmax-xmin||1,dy=ymax-ymin||1;xmin-=dx*.08;xmax+=dx*.08;ymin-=dy*.08;ymax+=dy*.08;
  const {width,height}=canvas.getBoundingClientRect(),pad=90,x=pad+(cx-xmin)/(xmax-xmin)*(width-pad*2),y=height-pad-(cy-ymin)/(ymax-ymin)*(height-pad*2);
  canvas.onpointermove=event=>{const active=Math.hypot(event.offsetX-x,event.offsetY-y)<=12;canvas.style.cursor=active?'pointer':'default';canvas.title=active?tx('点击查看本次结果','Click to inspect the current result'):'';};
  canvas.onclick=event=>{if(Math.hypot(event.offsetX-x,event.offsetY-y)>12)return;const detail=$('currentPoolResult');if(detail){detail.open=true;detail.scrollIntoView({block:'nearest',behavior:'smooth'});}};
};
$('language').onchange=e=>{lang=e.target.value;localStorage.setItem('pool_bo_language',lang);translate();};$('send').onclick=()=>guard(()=>send());$('shareResult').onclick=()=>guard(()=>send('result'));$('settingsButton').onclick=settings;$('settingsCancel').onclick=()=>{$('apiKey').value='';$('settings').close();};$('settingsForm').onsubmit=e=>{e.preventDefault();guard(async()=>{await run('configure',{base_url:$('endpoint').value.trim(),model:$('settingsModel').value.trim(),api_key:$('apiKey').value,save_key:$('saveKey').checked});$('apiKey').value='';$('settings').close();});};$('fetchModels').onclick=()=>guard(async()=>{if(await ensureKey())await run('models');});$('model').onchange=()=>guard(()=>run('configure',{model:$('model').value.trim()}));$('newSession').onclick=()=>guard(()=>run('session_new'));$('sessions').onchange=e=>guard(()=>run('session_select',{id:e.target.value}));$('deleteSession').onclick=()=>guard(async()=>{if(await confirmFull(tx('删除当前对话','Delete current conversation'),tx('仅删除本地会话及其附属历史，不影响正式科学数据。此操作不可撤销。','Delete only this local session and its associated history, not formal scientific data. This cannot be undone.'),{session_id:state.session_id}))await run('session_delete',{id:state.session_id,confirmed:true});});$('professionalToggle').onclick=()=>{$('professional').open=!$('professional').open;};let dragging=false;$('splitter').onpointerdown=e=>{dragging=true;$('splitter').setPointerCapture(e.pointerId);};$('splitter').onpointermove=e=>{if(dragging){const rect=$('workspace').getBoundingClientRect(),pct=Math.max(23,Math.min(60,(e.clientX-rect.left)/rect.width*100));document.documentElement.style.setProperty('--chat',pct+'%');}};$('splitter').onpointerup=()=>{dragging=false;};$('splitter').onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();const v=parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--chat'));document.documentElement.style.setProperty('--chat',Math.max(23,Math.min(60,v+(e.key==='ArrowLeft'?-2:2)))+'%');}};window.addEventListener('resize',()=>{if(tab==='landscape'&&landscape)renderPanel();});translate();guard(refresh);setInterval(()=>{if(!requesting)guard(refresh);},1200);
