"use strict";

const $ = id => document.getElementById(id);
const titles = {chat: "모델 추천", plans: "테스트 일정", logs: "실행 로그"};
const stageNames = {analyze: "요구사항 분석", plan: "도구 계획", research: "후보 · 근거 조사",
  evaluate: "조건 평가", answer: "답변 작성", clarify: "추가 질문"};
const labels = {completed: "추천 완료", partial: "확인 필요", no_match: "충족 후보 없음", failed: "조회 실패"};
const bookKey = "model-finder.conversations.v1";
const activeKey = "model-finder.active.v1";
const ownerKey = "model-finder.schedule-owner.v1";
let book = JSON.parse(localStorage.getItem(bookKey) || "{}");
let session = localStorage.getItem(activeKey) || newId();
const owner = localStorage.getItem(ownerKey) || session;
localStorage.setItem(ownerKey, owner);
let events = [], activeRun = null, busy = false, editId = null, logSession = session;
let logVersion = 0, traceVersion = 0, historyVersion = 0, toastTimer;
localStorage.setItem(activeKey, session);

function newId() {
  if (globalThis.crypto.randomUUID) return crypto.randomUUID();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64; bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0,8), hex.slice(8,12), hex.slice(12,16), hex.slice(16,20), hex.slice(20)].join("-");
}
function elem(tag, cls, content) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (content != null) node.textContent = content;
  return node;
}
function action(text, fn, cls = "small-action") {
  const button = elem("button", cls, text); button.type = "button"; button.addEventListener("click", fn); return button;
}
function notify(message) {
  $("notice").textContent = message; $("notice").hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { $("notice").hidden = true; }, 5500);
}
async function api(path, method = "GET", body) {
  const options = {method};
  if (body !== undefined) { options.headers = {"Content-Type":"application/json"}; options.body = JSON.stringify(body); }
  const resp = await fetch(path, options);
  if (resp.status === 204) return {};
  const value = await resp.json();
  if (!resp.ok) {
    const error = value.error || value.detail;
    throw new Error(typeof error === "string" ? error : error?.message || "요청을 처리할 수 없어요. 입력값과 연결을 확인해 주세요.");
  }
  return value;
}
function guarded(fn) {
  return (...args) => Promise.resolve(fn(...args)).catch(err => notify(err.message));
}
function nameOf(id) { return book[id]?.title || "대화 " + id.slice(0, 8); }
function sidebar() {
  const list = $("sessions"); list.replaceChildren();
  const compact = $("compact-sessions"); compact.replaceChildren(); compact.hidden = !Object.keys(book).length;
  const current = elem("option","","현재 대화"); current.value = session; compact.append(current);
  Object.keys(book).sort((a,b) => book[b].time - book[a].time).slice(0, 20).forEach(id => {
    const btn = action(nameOf(id), guarded(() => switchSession(id)), "session" + (id === session ? " current" : ""));
    btn.title = nameOf(id); list.append(btn);
    if (id !== session) {const option = elem("option","",nameOf(id)); option.value = id; compact.append(option);}
  });
}
async function switchSession(id) {
  if (busy) { notify("현재 요청이 끝나면 대화를 전환할 수 있어요."); return; }
  session = id; logSession = id; activeRun = null; events = [];
  localStorage.setItem(activeKey, id); location.hash = "chat";
  $("messages").replaceChildren(); $("welcome").hidden = false; $("plan-feedback").replaceChildren();
  $("message").value = ""; renderTrace(); sidebar(); await loadHistory(); await syncTrace(); $("message").focus();
}
function safeSource(url) {
  try { const u = new URL(url); return ["https:", "http:"].includes(u.protocol) ? u.href : null; }
  catch { return null; }
}
function group(label, nodes) {
  if (!nodes.length) return null;
  const details = elem("details","details-body"); details.append(elem("summary","",label + " (" + nodes.length + ")"));
  const ul = elem("ul"); nodes.forEach(node => {const li = elem("li"); li.append(node); ul.append(li);});
  details.append(ul); return details;
}
function appendMessage(role, content, response, evaluations = []) {
  $("welcome").hidden = true;
  const wrap = elem("article","bubble " + role);
  if (role === "assistant") wrap.append(elem("div","speaker","AI 다나와"));
  wrap.append(elem("p","",content));
  if (response) {
    const rankings = response.ranking || [], reasons = response.reasons || [];
    const citedSources = response.citations || [];
    for (const model of rankings) {
      const data = reasons.find(r => r.model_id === model);
      const card = elem("section","card"), row = elem("div","row");
      row.append(elem("h3","",model), action("테스트 일정에 추가", () => openPlan({model_id:model})));
      card.append(row);
      if (data) card.append(elem("p","",data.text));
      const checked = (evaluations.find(item => item.model_id === model)?.requirement_checks || [])
        .map(item => elem("span","",item.criterion_id + " · " + item.reason));
      const checks = group("조건별 판정", checked); if (checks) card.append(checks);
      wrap.append(card);
    }
    const excluded = reasons.filter(r => !rankings.includes(r.model_id)).map(r => elem("span","",r.model_id + " · " + r.text));
    const sources = citedSources.map(c => {
      const url = safeSource(c.url);
      const link = elem(url ? "a" : "span", "", c.title);
      if (url) { link.href = url; link.target = "_blank"; link.rel = "noopener noreferrer"; }
      const item = elem("span"); item.append(link);
      if (c.chunk_ids?.length) {
        const ids = elem("details","details-body"); ids.append(elem("summary","","근거 조각 " + c.chunk_ids.length + "개"), elem("code","",c.chunk_ids.join(" · "))); item.append(ids);
      }
      return item;
    });
    [group("기타 후보 판정",excluded), group("인용한 출처",sources),
      group("확인할 점",(response.limitations || []).map(item => elem("span","",item)))].filter(Boolean).forEach(el => wrap.append(el));
  }
  $("messages").append(wrap);
}
async function loadHistory() {
  const id = session, version = ++historyVersion;
  const data = await api("/api/sessions/" + id + "/history");
  if (id !== session || version !== historyVersion || busy) return;
  $("messages").replaceChildren(); $("welcome").hidden = !data.messages.length ? false : true;
  for (const m of data.messages) appendMessage(m.role,m.content,m.response,m.evaluations);
}
function traceText(e) {
  const p = e.payload || {};
  if (e.event === "step.enter") return [stageNames[p.step] || p.step, p.agent];
  if (e.event === "step.exit") return [(stageNames[p.step] || p.step) + " 완료", p.output?.status || p.to];
  if (e.event === "tool.request") return [p.tool, p.arguments?.model_id || p.agent];
  if (e.event === "tool.response") return [p.tool, p.error || (p.code + (p.duration_ms == null ? "" : " · " + p.duration_ms + " ms"))];
  if (e.event === "plan.revised") return ["재계획",p.reason];
  if (e.event === "run.finished") return ["실행 종료", labels[p.status] || p.status];
  if (e.event === "run.started") return ["요청 접수",""];
  return [e.event, p.agent || ""];
}
function renderTrace() {
  const box = $("live-trace"); box.replaceChildren();
  const lastRun = activeRun || events.at(-1)?.run_id;
  const selected = events.filter(e => e.run_id === lastRun && ["step.enter","tool.request","tool.response","plan.revised","run.finished","run.failed"].includes(e.event));
  if (!selected.length) {box.append(elem("p","empty","요청을 보내면 담당 에이전트와 도구 호출이 여기에 순서대로 표시돼요.")); return;}
  for (const e of selected) {
    const [title,detail] = traceText(e);
    const row = elem("div","trace-line" + (e.event === "plan.revised" || e.payload?.ok === false ? " warn" : ""));
    row.append(elem("b","",title),elem("small","",detail)); box.append(row);
  }
  box.scrollTop = box.scrollHeight;
}
async function syncTrace() {
  const id = session, version = ++traceVersion, last = events.at(-1)?.id || 0;
  const data = await api("/api/logs/" + id + "?after=" + last);
  if (id !== session || version !== traceVersion) return;
  if (data.events.length) {
    events.push(...data.events); renderTrace();
    const latest = data.events.at(-1);
    if (busy) $("progress").textContent = traceText(latest).filter(Boolean).join(" · ");
  }
}
async function chat(event) {
  event.preventDefault();
  const message = $("message").value.trim(); if (!message || busy) return;
  busy = true; historyVersion++; const id = session;
  if (!book[id]) book[id] = {title:message.slice(0,38)};
  book[id].time = Date.now(); localStorage.setItem(bookKey,JSON.stringify(book)); sidebar();
  activeRun = null; appendMessage("user",message); $("message").value = ""; $("send").disabled = true;
  $("progress").hidden = false; $("progress").textContent = "요청을 분석하고 있어요…";
  $("chat-form").scrollIntoView({block:"nearest"});
  let polling = false;
  const timer = setInterval(async () => { if (polling) return; polling = true;
    try {await syncTrace(); if (location.hash === "#logs" && logSession === id) await renderLogs();} catch {} finally {polling = false;}
  }, 850);
  try {
    const result = await api("/api/chat","POST",{session_id:id,message});
    activeRun = result.run_id; appendMessage("assistant",result.answer,result.response,result.evaluations);
  } catch (err) {
    $("message").value = message; notify(err.message);
    $("messages").lastElementChild?.remove(); $("welcome").hidden = Boolean($("messages").children.length);
  } finally {
    clearInterval(timer); busy = false; $("progress").hidden = true; $("send").disabled = false;
    await syncTrace(); if (location.hash === "#logs") await renderLogs();
    if (!location.hash || location.hash === "#chat") $("message").focus({preventScroll:true});
  }
}
function koreaLocal(value) {
  return new Date(new Date(value).getTime() + 9*3600000).toISOString().slice(0,16);
}
function dateLabel(value) { return koreaLocal(value).replace("T"," "); }
function openPlan(plan = {}) {
  editId = plan.id || null; $("plan-title").textContent = editId ? "테스트 일정 수정" : "테스트 일정 추가";
  const form = $("plan-form"); form.reset(); $("form-error").textContent = "";
  const soon = Math.ceil((Date.now()+60000)/3600000)*3600000;
  form.elements.model_id.value = plan.model_id || ""; form.elements.device.value = plan.device || "";
  form.elements.starts_at.value = koreaLocal(plan.starts_at || soon);
  form.elements.ends_at.value = koreaLocal(plan.ends_at || (soon+3600000));
  $("plan-dialog").showModal();
}
async function savePlan(e) {
  e.preventDefault(); const form = e.currentTarget;
  const values = Object.fromEntries(new FormData(form));
  if (values.starts_at >= values.ends_at) { $("form-error").textContent = "종료 일시는 시작 일시 이후로 입력해 주세요."; return; }
  ["starts_at","ends_at"].forEach(k => {values[k] += ":00+09:00";});
  values.owner_id = owner;
  if (!editId) values.session_id = session;
  const save = form.querySelector("button[type=submit]"); save.disabled = true;
  try {
    const data = await api(editId ? "/api/plans/" + editId : "/api/plans",editId ? "PATCH" : "POST",values);
    $("plan-dialog").close();
    const message = data.conflicts.length ? "일정을 저장했어요. 시간이 겹치는 일정 · " +
      data.conflicts.map(p => p.model_id + " (" + dateLabel(p.starts_at) + ")").join(", ") : "일정을 저장했어요.";
    $("plan-feedback").replaceChildren(elem("p","notice",message));
    location.hash = "plans"; await renderPlans();
  } catch (err) { $("form-error").textContent = err.message; }
  finally { save.disabled = false; }
}
async function renderPlans() {
  const data = await api("/api/plans?owner_id=" + owner);
  const list = $("plans"); list.replaceChildren();
  if (!data.plans.length) list.append(elem("p","empty","아직 저장한 테스트 일정이 없어요."));
  for (const p of data.plans) {
    const card = elem("article","plan-card"), row = elem("div","row"), actions = elem("div","actions");
    actions.append(action("수정",()=>openPlan(p)),action("삭제",guarded(async()=>{
      if (!confirm(p.model_id + " 테스트 일정을 삭제할까요?")) return;
      await api("/api/plans/"+p.id+"?owner_id="+owner,"DELETE"); $("plan-feedback").replaceChildren(); await renderPlans();
    }),"small-action danger"));
    row.append(elem("h3","",p.model_id),actions); card.append(row,elem("p","",p.device),
      elem("p","",dateLabel(p.starts_at) + " – " + dateLabel(p.ends_at) + " (한국 시간)"),
      elem("time","","생성 " + dateLabel(p.created_at))); list.append(card);
  }
}
async function logChoices() {
  const select = $("log-session"), {sessions} = await api("/api/logs"); select.replaceChildren();
  const ids = [session,...sessions.map(s=>s.session_id)];
  [...new Set(ids)].forEach(id => {const option = elem("option","",nameOf(id)); option.value=id; select.append(option);});
  if (!ids.includes(logSession)) logSession = session;
  select.value=logSession; await renderLogs();
}
async function renderLogs() {
  const id = logSession, version = ++logVersion, {events:rows} = await api("/api/logs/"+id);
  if (version !== logVersion || id !== logSession) return;
  const list = $("logs"), opened = new Set(Array.from(list.querySelectorAll("details[open]"),el=>el.dataset.id)); list.replaceChildren();
  $("delete-logs").disabled = !rows.length || busy;
  if (!rows.length) list.append(elem("p","empty","이 대화에 기록된 실행 이벤트가 없어요."));
  if (rows.length && $("json-lines").checked) {
    const lines = rows.map(({event, ts, payload, session_id, run_id}) => JSON.stringify({event,ts,payload,session_id,run_id}));
    list.append(elem("pre","json-lines",lines.join("\n"))); return;
  }
  for (const item of rows) {
    const details=elem("details","log-item"), title=elem("summary");
    details.dataset.id=String(item.id); details.open=opened.has(details.dataset.id);
    title.append(elem("code","",koreaLocal(item.ts).slice(11) + " · " + item.event + "  "),document.createTextNode(traceText(item).filter(Boolean).join(" · ")));
    details.append(title,elem("pre","",JSON.stringify({event:item.event,ts:item.ts,run_id:item.run_id,payload:item.payload},null,2))); list.append(details);
  }
}
async function page() {
  let name=location.hash.slice(1); if (!Object.hasOwn(titles,name)) name="chat";
  for (const key of Object.keys(titles)) $(key+"-page").hidden=key!==name;
  $("crumb").textContent=titles[name]; document.title=titles[name]+" · AI 다나와";
  document.querySelectorAll("[data-page]").forEach(link=>{link.classList.toggle("active",link.dataset.page===name);
    if(link.dataset.page===name)link.setAttribute("aria-current","page");else link.removeAttribute("aria-current");});
  if(name==="plans") await renderPlans();
  if(name==="logs") await logChoices();
}
$("chat-form").addEventListener("submit",guarded(chat));
$("message").addEventListener("keydown",e=>{if(e.key==="Enter" && !e.shiftKey && !e.isComposing && e.keyCode!==229){e.preventDefault();$("chat-form").requestSubmit();}});
document.querySelectorAll("[data-example]").forEach(btn=>btn.addEventListener("click",()=>{$("message").value=btn.dataset.example;$("message").focus();}));
for(const id of ["new-top","new-chat"]) $(id).addEventListener("click",guarded(()=>switchSession(newId())));
$("add-plan").addEventListener("click",()=>openPlan()); $("close-plan").addEventListener("click",()=>$("plan-dialog").close());
$("plan-form").addEventListener("submit",guarded(savePlan));
$("refresh-logs").addEventListener("click",guarded(logChoices)); $("log-session").addEventListener("change",guarded(async e=>{logSession=e.target.value;await renderLogs();}));
$("json-lines").addEventListener("change",guarded(renderLogs));
$("compact-sessions").addEventListener("change",guarded(e=>switchSession(e.target.value)));
$("delete-logs").addEventListener("click",guarded(async()=>{if(!confirm("선택한 대화의 실행 로그를 삭제할까요?"))return;
  await api("/api/logs/"+logSession,"DELETE"); if(logSession===session){events=[];renderTrace();} await logChoices();}));
addEventListener("hashchange",guarded(page));
sidebar(); renderTrace(); guarded(page)(); guarded(loadHistory)(); guarded(syncTrace)();
