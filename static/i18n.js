/* Interface language. Loads /lang/<code>.json (English text -> translation) and swaps exact matches in text, placeholders and tooltips,
   also for content added later. Text with no entry stays English. The choice is remembered per browser. */
(function(){
 const LANGS={en:'English',hi:'हिन्दी'};          // add a code here + a static/lang/<code>.json to offer another language
 let dict=null,code=localStorage.getItem('lang')||(new URLSearchParams(location.search).get('lang'))||'en';
 const norm=s=>s.replace(/\s+/g,' ').trim();
 const ATTR=['placeholder','title','aria-label'];
 function tr(s){if(!dict)return null;const k=norm(s);return k&&dict[k]&&typeof dict[k]==='string'?dict[k]:null}
 function node(n){
  if(n.nodeType===3){const p=n.parentNode;if(!p||/^(SCRIPT|STYLE|TEXTAREA|CODE)$/.test(p.nodeName)||n.__en!==undefined)return;
   const t=tr(n.nodeValue);if(t){const m=n.nodeValue.match(/^(\s*)([\s\S]*?)(\s*)$/);n.__en=n.nodeValue;n.nodeValue=m[1]+t+m[3]}return}
  if(n.nodeType!==1)return;
  for(const a of ATTR){if(n.hasAttribute&&n.hasAttribute(a)){const o=n.__enattr&&n.__enattr[a]!==undefined?n.__enattr[a]:n.getAttribute(a);const t=tr(o);if(t){(n.__enattr=n.__enattr||{})[a]=o;n.setAttribute(a,t)}}}
  n.childNodes.forEach(node)}
 function restore(root){const w=document.createTreeWalker(root,NodeFilter.SHOW_ALL);let n;while(n=w.nextNode()){if(n.nodeType===3&&n.__en!==undefined){n.nodeValue=n.__en;n.__en=undefined}else if(n.nodeType===1&&n.__enattr){for(const a in n.__enattr)n.setAttribute(a,n.__enattr[a]);n.__enattr=null}}}
 let obs=null;
 async function apply(c){
  code=LANGS[c]?c:'en';localStorage.setItem('lang',code);document.documentElement.lang=code;
  if(obs)obs.disconnect();restore(document.body);
  if(code==='en'){dict=null}else{try{dict=await (await fetch('/lang/'+code+'.json')).json()}catch(e){dict=null}}
  if(dict){node(document.body);obs=new MutationObserver(ms=>{obs.disconnect();ms.forEach(m=>{m.addedNodes.forEach(node);if(m.type==='characterData')node(m.target)});obs.observe(document.body,{childList:true,subtree:true,characterData:true})});obs.observe(document.body,{childList:true,subtree:true,characterData:true})}
  const sel=document.getElementById('langsel');if(sel)sel.value=code}
 function picker(){if(document.getElementById('langsel'))return;const s=document.createElement('select');s.id='langsel';s.title='Language';s.style.cssText='position:fixed;bottom:10px;left:10px;z-index:9000;background:#1c1f25;color:#c5c9d2;border:1px solid #333845;border-radius:8px;padding:4px 8px;font-size:12px;width:auto';
  s.innerHTML=Object.entries(LANGS).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');s.onchange=()=>apply(s.value);document.body.appendChild(s);s.value=code}
 function start(){picker();if(code!=='en')apply(code)}
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start);else start();
 window.setLang=apply;
})();
