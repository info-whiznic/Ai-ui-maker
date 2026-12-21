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
 /* Display preferences: language, light/dark, text size. Saved per browser. */
 const css=document.createElement('style');css.textContent=`
  html.light body{filter:invert(1) hue-rotate(180deg);background:#fff}
  html.light img,html.light canvas,html.light video,html.light #acct,html.light #prefbar{filter:invert(1) hue-rotate(180deg)}
  html.light #brandhd img{filter:none}
  #prefbar{position:fixed;bottom:10px;left:10px;z-index:9000;display:flex;gap:6px;align-items:center;background:#1c1f25;border:1px solid #333845;border-radius:99px;padding:3px 8px;font-size:12px;color:#c5c9d2}
  #prefbar select,#prefbar button{width:auto;margin:0;background:#2b2f38;color:#e8e8ea;border:0;border-radius:99px;padding:3px 8px;font-size:12px;font-weight:500;min-height:0;cursor:pointer}`;
 document.head.appendChild(css);
 const SIZES=[1,1.15,1.3];let theme=localStorage.getItem('theme')||'dark',sz=+(localStorage.getItem('tsize')||0);
 function prefs(){document.documentElement.classList.toggle('light',theme==='light');document.body.style.zoom=SIZES[sz]===1?'':SIZES[sz];
  const t=document.getElementById('thbtn');if(t)t.textContent=theme==='light'?'\u263E Dark':'\u2600 Light'}
 function picker(){if(document.getElementById('prefbar'))return;const bar=document.createElement('div');bar.id='prefbar';
  bar.innerHTML='<select id="langsel" title="Language">'+Object.entries(LANGS).map(([k,v])=>`<option value="${k}">${v}</option>`).join('')+'</select><button id="thbtn" type="button" title="Light or dark screen"></button><button id="tsm" type="button" title="Smaller text">A-</button><button id="tbg" type="button" title="Larger text">A+</button>';
  document.body.appendChild(bar);const s=bar.querySelector('#langsel');s.value=code;s.onchange=()=>apply(s.value);
  bar.querySelector('#thbtn').onclick=()=>{theme=theme==='light'?'dark':'light';localStorage.setItem('theme',theme);prefs()};
  bar.querySelector('#tsm').onclick=()=>{sz=Math.max(0,sz-1);localStorage.setItem('tsize',sz);prefs()};
  bar.querySelector('#tbg').onclick=()=>{sz=Math.min(SIZES.length-1,sz+1);localStorage.setItem('tsize',sz);prefs()};prefs()}
 function start(){picker();if(code!=='en')apply(code)}
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start);else start();
 window.setLang=apply;
})();
